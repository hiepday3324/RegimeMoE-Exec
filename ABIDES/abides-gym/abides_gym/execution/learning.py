"""Staged Monte-Carlo actor-critic training on the original execution MDP.

The ABIDES training partition is an explicit research adaptation: label market
seeds by the sign of the observed oracle fundamental change during a separate
inactive baseline episode. It is a privileged, retrospective TRAIN-ONLY proxy,
not a ground-truth order-flow regime or a change to rmsc04's market dynamics.
"""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from .actor_critic import LogisticNormalActorCritic
from .distributions import logistic_transform
from .moe import RegimeMoEPolicy, SymbolicRouter, ObservableSignals, SignalNormalizer
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv


LABEL_RULE = 'train-only inactive-baseline oracle endpoint change; positive F, negative A, zero G'


def make_env(levels=2):
    # Keep original rmsc04 population, observation, reward and timing defaults.
    return OriginalGymAllocationEnv(limit_levels=levels)


def finite_observation(obs):
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape != (11,) or not np.all(np.isfinite(obs)):
        raise ValueError('expected 11 finite original Gym observation features')
    return obs


def classify_training_seeds(seeds, levels=2):
    rows, observations = [], []
    for seed in seeds:
        env = make_env(levels)
        try:
            env.seed(int(seed))
            obs = env.reset()
            # Read cached oracle values only; do not query/advance it or its RNG.
            initial = float(env.kernel.oracle.f_log['ABM'][-1]['FundamentalValue'])
            action = np.zeros(levels + 2)
            action[-1] = 1.
            for _ in range(100):
                observations.append(finite_observation(obs))
                obs, _, done, _ = env.step(action)
                if done:
                    break
            else:
                raise RuntimeError('baseline episode failed to terminate')
            change = float(env.kernel.oracle.f_log['ABM'][-1]['FundamentalValue']) - initial
            row = {'seed': int(seed), 'fundamental_change': change,
                   'label': 'F' if change > 0 else 'A' if change < 0 else 'G'}
            rows.append(row)
            print(json.dumps(dict(event='training_partition', **row)), flush=True)
        finally:
            env.close()
    x = np.stack(observations)
    # Fit preprocessing only on training trajectories, shared across experts.
    return rows, x.mean(0), np.maximum(x.std(0), 1.)


class LearnedExpert:
    def __init__(self, model, mean, scale, std):
        self.model = model.eval()
        self.mean, self.scale, self.std = np.asarray(mean), np.asarray(scale), float(std)
        self.action_dim = model.action_dim
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def act(self, observation, rng):
        x = (finite_observation(observation) - self.mean) / self.scale
        with torch.no_grad():
            mu = self.model.actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
        return logistic_transform(rng.normal(mu, self.std))


def train_stage(model, seeds, episodes, mean, scale, std, learning_rate, sampling_seed, name):
    if not seeds or episodes < 1:
        raise ValueError('each training stage needs seeds and positive episodes')
    model.train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(sampling_seed)
    torch.manual_seed(sampling_seed)
    before = [p.detach().clone() for p in model.actor.parameters()]
    metrics = []
    for episode in range(episodes):
        seed = int(seeds[episode % len(seeds)])
        env = make_env(model.action_dim - 2)
        states, latents, rewards = [], [], []
        try:
            env.seed(seed)
            obs = env.reset()
            for _ in range(100):
                x = (finite_observation(obs) - mean) / scale
                with torch.no_grad():
                    mu = model.actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
                latent = rng.normal(mu, std)
                states.append(x)
                latents.append(latent)
                obs, reward, done, info = env.step(logistic_transform(latent))
                rewards.append(float(reward))
                if done:
                    break
            else:
                raise RuntimeError('training episode failed to terminate')
        finally:
            env.close()
        # Positive constant scaling is training-side conditioning; env rewards
        # and recorded episode returns remain in their original units.
        returns = np.cumsum(np.asarray(rewards)[::-1])[::-1].copy() / 1000.
        log_prob, values = model.evaluate_latent(
            torch.as_tensor(np.stack(states), dtype=torch.float32),
            torch.as_tensor(np.stack(latents), dtype=torch.float32), std)
        target = torch.as_tensor(returns, dtype=torch.float32)
        advantage = (target - values).detach()
        actor_loss = -(log_prob * advantage).mean()
        critic_loss = .5 * (values - target).square().mean()
        loss = actor_loss + critic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite training loss')
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        row = dict(stage=name, episode=episode+1, seed=seed, reward=sum(rewards),
                   remaining=info['remaining_quantity'], loss=float(loss.detach()), gradient_norm=float(norm))
        metrics.append(row)
        print(json.dumps(dict(event='update', **row)), flush=True)
    delta = sum(float((p.detach()-old).abs().sum()) for p, old in zip(model.actor.parameters(), before))
    if not np.isfinite(delta) or delta <= 0:
        raise RuntimeError('actor parameters did not update')
    return metrics, delta


def evaluate(experts, seeds, router=None, mode='moe'):
    results = []
    for seed in seeds:
        env = make_env(experts[0].action_dim - 2)
        moe = RegimeMoEPolicy(experts, router=router, seed=int(seed))
        signals = ObservableSignals()
        rng = np.random.default_rng(int(seed))
        total = 0.
        try:
            env.seed(int(seed))
            obs = env.reset()
            for step in range(100):
                action = (moe.act(obs, signals.observe(env.gym_agent))[0]
                          if mode == 'moe' else experts[1].act(obs, rng))
                obs, reward, done, info = env.step(action)
                total += float(reward)
                if done:
                    break
            else:
                raise RuntimeError('evaluation episode failed to terminate')
            results.append(dict(seed=int(seed), mode=mode, reward=total,
                                executed=info['executed_quantity'], remaining=info['remaining_quantity'], steps=step+1))
        finally:
            env.close()
    return results


def save_bundle(path, models, mean, scale, std, metadata, router):
    if router.normalizer.source != 'training_only' or router.normalizer.sample_count < 2:
        raise ValueError('saved learned router requires training-fitted signal statistics')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name, model in zip(('F', 'G', 'A'), models):
        torch.save(model.state_dict(), path / (name + '.pt'))
    manifest = dict(metadata, format_version=2, router_formula=SymbolicRouter.FORMULA, action_dim=models[0].action_dim,
                    hidden_size=models[0].hidden_size, observation_mean=np.asarray(mean).tolist(),
                    observation_scale=np.asarray(scale).tolist(), gaussian_std=std,
                    router=router.as_dict())
    (path / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def load_experts(path):
    path = Path(path)
    m = json.loads((path / 'manifest.json').read_text())
    if m['format_version'] not in (1, 2):
        raise ValueError('unsupported checkpoint format')
    mean, scale = np.asarray(m['observation_mean']), np.asarray(m['observation_scale'])
    if mean.shape != (11,) or scale.shape != (11,) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError('invalid checkpoint observation preprocessing')
    std = float(m['gaussian_std'])
    if not np.isfinite(std) or std <= 0:
        raise ValueError('invalid checkpoint Gaussian scale')
    experts = []
    for name in ('F', 'G', 'A'):
        model = LogisticNormalActorCritic(11, m['action_dim'], m['hidden_size'])
        model.load_state_dict(torch.load(path / (name + '.pt'), map_location='cpu', weights_only=True))
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('nonfinite checkpoint parameters')
        experts.append(LearnedExpert(model, mean, scale, std))
    return experts, m


def load_bundle(path):
    # Reject legacy product routers; changing formula silently invalidates the
    # recorded calibration. Use calibrate_execution.py to keep expert weights.
    manifest = json.loads((Path(path) / 'manifest.json').read_text())
    if manifest.get('format_version') != 2 or manifest.get('router_formula') != SymbolicRouter.FORMULA:
        raise ValueError('legacy/different router formula; run calibrate_execution.py into a NEW checkpoint directory')
    experts, m = load_experts(path)
    config = dict(m['router'])
    config['normalizer'] = SignalNormalizer(**config['normalizer'])
    if config['normalizer'].source != 'training_only' or config['normalizer'].sample_count < 2:
        raise ValueError('checkpoint lacks training-fitted router normalization')
    return experts, SymbolicRouter(**config), m


def fit_router_normalizer(experts, training_seeds):
    """Eq. (33): fit raw signal statistics on frozen-G TRAIN trajectories only."""
    samples = []
    for seed in training_seeds:
        env = make_env(experts[1].action_dim - 2)
        signals = ObservableSignals()
        rng = np.random.default_rng(int(seed))
        try:
            env.seed(int(seed))
            obs = env.reset()
            for _ in range(100):
                z = signals.observe(env.gym_agent)
                if z is not None:
                    samples.append(z.copy())
                obs, _, done, _ = env.step(experts[1].act(obs, rng))
                if done:
                    break
            else:
                raise RuntimeError('router statistics episode did not terminate')
        finally:
            env.close()
    return SignalNormalizer.from_training(samples)


def calibrate_router(experts, training, validation, bo_calls=4, seed=7):
    if not training or not validation or set(training) & set(validation):
        raise ValueError('nonempty disjoint train/validation seeds required')
    if bo_calls < 2:
        raise ValueError('at least two BO calls required')
    normalizer = fit_router_normalizer(experts, training)
    from skopt import gp_minimize
    from skopt.space import Real
    trials = []
    def objective(parameters):
        router = SymbolicRouter.from_vector(parameters, normalizer)
        values = evaluate(experts, validation, router)
        score = float(np.mean([x['reward'] for x in values]))
        trials.append(dict(parameters=[float(x) for x in parameters], mean_reward=score, episodes=values))
        print(json.dumps(dict(event='router_trial', **trials[-1])), flush=True)
        return -score
    # Eq. (85) order: beta I/M/P, theta I/M/P, tau I/M/P.
    # Bounds are explicit numerical search choices, not specified in the PDF.
    bounds = ([Real(-3., 3.) for _ in range(3)] +
              [Real(.01, 3.) for _ in range(3)] +
              [Real(.05, 2., prior='log-uniform') for _ in range(3)])
    result = gp_minimize(objective, bounds, n_calls=bo_calls,
                         n_initial_points=min(2, bo_calls-1), random_state=seed)
    return SymbolicRouter.from_vector(result.x, normalizer), trials



def run_training(output, seed=7, train_seeds=12, episodes=8, bo_calls=4):
    if train_seeds < 4 or episodes < 1 or bo_calls < 2 or seed < 0:
        raise ValueError('need >=4 train seeds, positive episodes, >=2 BO calls, nonnegative seed')
    # Model/sampler seed is independent of the three disjoint market-seed ranges.
    training = list(range(seed, seed+train_seeds))
    validation = list(range(seed+train_seeds, seed+train_seeds+2))
    testing = list(range(seed+train_seeds+2, seed+train_seeds+4))
    rows, mean, scale = classify_training_seeds(training)
    fseeds = [r['seed'] for r in rows if r['label'] == 'F']
    aseeds = [r['seed'] for r in rows if r['label'] == 'A']
    if not fseeds or not aseeds:
        raise RuntimeError('training seed pool lacks one direction; increase --train-seeds')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generalist = LogisticNormalActorCritic(11, 4, hidden_size=64)
    metrics, dg = train_stage(generalist, training, episodes, mean, scale, .5, 3e-4, seed, 'G')
    favorable, adverse = copy.deepcopy(generalist), copy.deepcopy(generalist)
    fm, df = train_stage(favorable, fseeds, episodes, mean, scale, .5, 3e-4, seed+1, 'F')
    am, da = train_stage(adverse, aseeds, episodes, mean, scale, .5, 3e-4, seed+2, 'A')
    models = [favorable, generalist, adverse]
    experts = [LearnedExpert(m, mean, scale, .5) for m in models]
    router, trials = calibrate_router(experts, training, validation, bo_calls, seed)
    # Test seeds never select parameters or influence preprocessing.
    test_results = evaluate(experts, testing, router) + evaluate(experts, testing, router, mode='single')
    metadata = dict(trained=True, status='short training smoke run; not a validated execution strategy',
                    algorithm='Monte Carlo actor-critic, fixed diagonal Gaussian std, gamma=1',
                    label_rule=LABEL_RULE, seed=seed, training_seeds=training,
                    validation_seeds=validation, test_seeds=testing, training_partition=rows,
                    episodes_per_stage=episodes, actor_parameter_l1_change={'G': dg, 'F': df, 'A': da},
                    updates=metrics+fm+am, router_trials=trials, test_results=test_results,
                    market='rmsc04 original defaults', router_label_access=False)
    save_bundle(output, models, mean, scale, .5, metadata, router)
    print(json.dumps(dict(event='saved', output=str(output), test_results=test_results)), flush=True)
    return metadata
