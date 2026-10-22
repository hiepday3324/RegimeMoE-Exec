"""Staged Monte-Carlo actor-critic training on the original execution MDP.

F/A pools are selected using signed aggressive order flow from inactive
TRAIN-only baseline rollouts; the router never receives those seed labels.
"""
import copy
import math
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from .actor_critic import LogisticNormalActorCritic
from .device import prepare_device, synchronize, memory_stats, emit
from .distributions import logistic_transform
from .moe import (
    RegimeMoEPolicy,
    SymbolicRouter,
    ObservableSignals,
    SignalNormalizer,
    observed_flow_volumes,
    FLOW_DEFINITION,
)
from .config import market_environment_kwargs
from .fills import reconcile_fills
from .execution_cost import DEFINITION as COST_DEFINITION, cost_from_ledger, step_cost
from .mode_selection import select_expert_index
from .seed_screening import select_fa_pools, summarize_flow_bins
from . import provenance
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
from abides_core.utils import str_to_ns


LABEL_RULE = (
    'train-only inactive baseline; signed aggressive executed-volume tails '
    'and directional persistence at the recorded selection thresholds; otherwise G'
)


def make_env(levels=2, profile='xu2025'):
    """Create an unchanged SELL execution MDP on a named market profile."""
    env = OriginalGymAllocationEnv(
        limit_levels=levels,
        **market_environment_kwargs(profile),
    )
    if profile == 'xu2025':
        slots = (env.first_interval + env.execution_window) / env.timestep_duration
        if (
            env.mkt_close != str_to_ns('16:00:00')
            or env.parent_order_size != 1000
            or env.timestep_duration != str_to_ns('00:05:00')
            or slots != 78
        ):
            env.close()
            raise RuntimeError('Xu profile must provide 78 five-minute slots through 16:00')
    return env


def finite_observation(obs):
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape != (11,) or not np.all(np.isfinite(obs)):
        raise ValueError('expected 11 finite original Gym observation features')
    return obs


def screen_training_seeds(
    seeds, levels=2, profile='xu2025', tail_fraction=0.25, min_persistence=0.60,
    diagnostics_path=None,
):
    """Screen F/A pools from inactive-rollout signed order flow, never oracle data."""
    if not 0 < tail_fraction <= 0.5 or not 0.5 <= min_persistence <= 1.0:
        raise ValueError('invalid F/A flow-screening thresholds')
    seeds = list(seeds)
    if not seeds:
        raise ValueError('need at least one training seed to screen')
    started = monotonic()
    if diagnostics_path is not None:
        diagnostics_path = Path(diagnostics_path)
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(event, **fields):
        record = dict(event=event, elapsed_seconds=round(monotonic() - started, 3), **fields)
        line = json.dumps(record)
        print(line, flush=True)
        if diagnostics_path is not None:
            with diagnostics_path.open('a', encoding='utf-8') as stream:
                stream.write(line + '\n')

    emit('screening_start', profile=profile, seeds=[int(seed) for seed in seeds],
         flow_definition=FLOW_DEFINITION)
    rows, observations = [], []
    for seed_index, seed in enumerate(seeds, 1):
        emit('screen_seed_start', seed=int(seed), seed_index=seed_index, total_seeds=len(seeds))
        env = make_env(levels, profile)
        flow_bins = []
        last_flow_timestamp = None
        missing_snapshots = stale_snapshots = duplicate_snapshots = 0
        try:
            env.seed(int(seed))
            obs = env.reset()
            action = np.zeros(levels + 2)
            action[-1] = 1.
            emit('screen_seed_ready', seed=int(seed), sim_time_ns=int(env.gym_agent.current_time))
            for step in range(100):
                observations.append(finite_observation(obs))
                flow = env.gym_agent.parsed_volume_data
                exchange_ts = flow.get('exchange_ts') if flow else None
                if exchange_ts is None:
                    missing_snapshots += 1
                elif exchange_ts == last_flow_timestamp:
                    duplicate_snapshots += 1
                else:
                    age = int(env.gym_agent.current_time) - int(exchange_ts)
                    max_age = max(str_to_ns('00:01:00'), env.timestep_duration)
                    if 0 <= age <= max_age:
                        buy, sell, excluded = observed_flow_volumes(flow)
                        if not excluded:
                            raise RuntimeError(
                                'screening requires self-excluded aggressive-volume fields; '
                                'check that the patched exchange and message modules are installed'
                            )
                        flow_bins.append([buy, sell])
                    else:
                        stale_snapshots += 1
                    last_flow_timestamp = exchange_ts
                obs, _, done, _ = env.step(action)
                if step == 0 or (step + 1) % 10 == 0 or done:
                    emit('screen_seed_progress', seed=int(seed), step=step + 1,
                         sim_time_ns=int(env.gym_agent.current_time), sampled_bins=len(flow_bins),
                         **summarize_flow_bins(flow_bins))
                if done:
                    break
            else:
                raise RuntimeError('baseline episode failed to terminate')
            row = dict(seed=int(seed), flow_bins=flow_bins, sampled_bins=len(flow_bins),
                       missing_snapshots=missing_snapshots, stale_snapshots=stale_snapshots,
                       duplicate_snapshots=duplicate_snapshots)
            row.update(summarize_flow_bins(flow_bins))
            rows.append(row)
            emit('screen_seed_complete', **row)
        except Exception as error:
            emit('screen_seed_error', seed=int(seed), error=str(error))
            raise
        finally:
            env.close()
    try:
        selection = select_fa_pools(rows, tail_fraction, min_persistence)
    except ValueError as error:
        emit('screening_error', error=str(error),
             sampled_bins=sum(row['sampled_bins'] for row in rows),
             active_bins=sum(row['active_bins'] for row in rows),
             missing_snapshots=sum(row['missing_snapshots'] for row in rows),
             stale_snapshots=sum(row['stale_snapshots'] for row in rows))
        raise
    for row in rows:
        emit('training_partition', **row)
    emit('training_pool_selection', **selection)
    x = np.stack(observations)
    # Fit preprocessing only on training trajectories, shared across experts.
    return rows, x.mean(0), np.maximum(x.std(0), 1.), selection


def classify_training_seeds(
    seeds, levels=2, profile='xu2025', tail_fraction=0.25, min_persistence=0.60
):
    """Compatibility alias; labels now come from observed directional flow."""
    return screen_training_seeds(seeds, levels, profile, tail_fraction, min_persistence)


class LearnedExpert:
    def __init__(self, model, mean, scale, std):
        self.model = model.eval()
        self.mean, self.scale, self.std = np.asarray(mean), np.asarray(scale), float(std)
        self.action_dim = model.action_dim
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def act(self, observation, rng):
        x = (finite_observation(observation) - self.mean) / self.scale
        with torch.no_grad():
            mu = self.model.actor(torch.as_tensor(x, dtype=torch.float32, device=self.device)).cpu().numpy()
        return logistic_transform(rng.normal(mu, self.std))


def train_stage(model, seeds, episodes, mean, scale, std, learning_rate, sampling_seed, name, profile='xu2025'):
    if not seeds or episodes < 1:
        raise ValueError('each training stage needs seeds and positive episodes')
    model.train()
    device = next(model.parameters()).device
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(sampling_seed)
    torch.manual_seed(sampling_seed)
    before = [p.detach().clone() for p in model.actor.parameters()]
    metrics = []
    for episode in range(episodes):
        rollout_started = monotonic()
        policy_seconds = 0.
        seed = int(seeds[episode % len(seeds)])
        print(json.dumps(dict(event='episode_start', stage=name,
                              episode=episode + 1, total_episodes=episodes, seed=seed,
                              policy_device=str(device))), flush=True)
        env = make_env(model.action_dim - 2, profile)
        states, latents, rewards = [], [], []
        try:
            env.seed(seed)
            obs = env.reset()
            for _ in range(100):
                x = (finite_observation(obs) - mean) / scale
                policy_started = monotonic()
                with torch.no_grad():
                    mu = model.actor(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
                latent = rng.normal(mu, std)
                policy_seconds += monotonic() - policy_started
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
        rollout_seconds = monotonic() - rollout_started
        update_started = monotonic()
        # Positive constant scaling is training-side conditioning; env rewards
        # and recorded episode returns remain in their original units.
        returns = np.cumsum(np.asarray(rewards)[::-1])[::-1].copy() / 1000.
        log_prob, values = model.evaluate_latent(
            torch.as_tensor(np.stack(states), dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(latents), dtype=torch.float32, device=device), std)
        target = torch.as_tensor(returns, dtype=torch.float32, device=device)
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
        synchronize(device)
        row = dict(stage=name, episode=episode+1, seed=seed, reward=sum(rewards),
                   remaining=info['remaining_quantity'], loss=float(loss.detach()), gradient_norm=float(norm),
                   policy_device=str(device), rollout_seconds=rollout_seconds,
                   policy_seconds=policy_seconds, update_seconds=monotonic()-update_started,
                   **memory_stats(device))
        metrics.append(row)
        print(json.dumps(dict(event='update', **row)), flush=True)
    delta = sum(float((p.detach()-old).abs().sum()) for p, old in zip(model.actor.parameters(), before))
    if not np.isfinite(delta) or delta <= 0:
        raise RuntimeError('actor parameters did not update')
    return metrics, delta


def evaluate(experts, seeds, router=None, mode='moe', profile='xu2025',
             progress=None, progress_every=10, fill_callback=None):
    """Evaluate frozen policies and reconcile exchange-timestamped fills.

    ``fill_callback(seed, records, result)`` receives an episode's reconciled
    rows before its aggregate result is returned. Progress/export callbacks do
    not alter policy sampling.
    """
    if progress_every < 1:
        raise ValueError('progress_every must be positive')
    # Independent selection of frozen F/G/A; 'single' aliases G for legacy callers.
    expert_index = select_expert_index(mode, len(experts))
    results = []
    for seed in seeds:
        started = monotonic()
        env = None

        def report(event, **fields):
            if progress is not None:
                progress(dict(event=event, seed=int(seed), mode=mode,
                              episode_elapsed_seconds=round(monotonic() - started, 3),
                              **fields))

        def clock():
            value = getattr(getattr(env, 'kernel', None), 'current_time', None)
            return int(value) if value is not None else None

        total = 0.
        slippage_reward = 0.
        terminal_penalty = 0.
        step_costs, decision_steps = [], []
        try:
            report('evaluation_start', step=0)
            env = make_env(experts[0].action_dim - 2, profile)
            moe = RegimeMoEPolicy(experts, router=router, seed=int(seed))
            signals = ObservableSignals()
            rng = np.random.default_rng(int(seed))
            env.seed(int(seed))
            report('reset_start', step=0)
            obs = env.reset()
            report('reset_complete', step=0, simulation_time=clock())
            for step in range(100):
                action = (moe.act(obs, signals.observe(env.gym_agent))[0]
                          if mode == 'moe' else experts[expert_index].act(obs, rng))
                obs, reward, done, info = env.step(action)
                total += float(reward)
                slippage_reward += float(info.get('slippage_reward', 0.))
                terminal_penalty += float(info.get('late_penalty_reward', 0.))
                step_costs.append(step_cost(float(info['slippage_reward']) * env.parent_order_size,
                                            env.parent_order_size))
                # Capture which env.step actually consumed each fill. Do not
                # guess this later from exchange/receipt timestamps.
                decision_steps.extend([step + 1] *
                                      (len(env.gym_agent.execution_fills) - len(decision_steps)))
                if progress is not None and (step == 0 or (step + 1) % progress_every == 0 or done):
                    allocation = info.get('allocation') or {}
                    report('evaluation_step', step=step+1, simulation_time=clock(),
                           executed=int(info['executed_quantity']),
                           remaining=int(info['remaining_quantity']),
                           outstanding=int(info.get('outstanding_quantity', 0)),
                           allocation_phase=allocation.get('phase'),
                           allocation_note=allocation.get('note'), done=bool(done))
                if done:
                    break
            else:
                raise RuntimeError('evaluation episode failed to terminate')
            fills = tuple(env.gym_agent.execution_fills)
            if len(fills) != len(env.gym_agent.episode_executed_orders):
                raise ValueError('fill ledger and execution callback counts disagree')
            records, fill_pnl = reconcile_fills(
                fills, seed=int(seed), entry_price_cents=float(env.entry_price),
                parent_order_size=env.parent_order_size,
                executed=info['executed_quantity'], remaining=info['remaining_quantity'],
                slippage_reward=slippage_reward, terminal_penalty=terminal_penalty,
                reward=total, direction=env.direction, decision_steps=decision_steps,
            )
            execution_cost = math.fsum(step_costs)
            audited_cost = cost_from_ledger(records, env.parent_order_size, step + 1)
            if not math.isclose(execution_cost, audited_cost, rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError('step execution cost does not reconcile with fill ledger')
            if 'execution_cost' in info and not math.isclose(
                    execution_cost, float(info['execution_cost']), rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError('environment execution cost does not reconcile')
            result = dict(
                seed=int(seed), mode=mode, market_profile=profile,
                reward=total, slippage_reward=slippage_reward,
                terminal_penalty=terminal_penalty,
                executed=info['executed_quantity'], remaining=info['remaining_quantity'],
                fill_count=len(fills), fill_quantity=sum(fill.quantity for fill in fills),
                realized_fill_pnl=fill_pnl, steps=step+1,
                execution_cost=execution_cost, execution_cost_definition=COST_DEFINITION,
            )
            if fill_callback is not None:
                fill_callback(int(seed), records, result)
            results.append(result)
        finally:
            if env is not None:
                env.close()
    return results


def save_bundle(path, models, mean, scale, std, metadata, router):
    if router.normalizer.source != 'training_only' or router.normalizer.sample_count < 2:
        raise ValueError('saved learned router requires training-fitted signal statistics')
    path = Path(path)
    for name in provenance.CHECKPOINT_FILES:
        if (path / name).exists():
            raise FileExistsError('checkpoint output already exists: ' + str(path / name))
    path.mkdir(parents=True, exist_ok=True)
    for name, model in zip(('F', 'G', 'A'), models):
        # Portable checkpoints: save CPU copies without moving the live model.
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        with (path / (name + '.pt')).open('xb') as stream:
            torch.save(state, stream)
    manifest = dict(metadata, format_version=2, router_formula=SymbolicRouter.FORMULA, action_dim=models[0].action_dim,
                    hidden_size=models[0].hidden_size, observation_mean=np.asarray(mean).tolist(),
                    observation_scale=np.asarray(scale).tolist(), gaussian_std=std,
                    router=router.as_dict())
    manifest['inference'] = provenance.inference_metadata(manifest)
    manifest['checkpoint_weights_sha256'] = {
        name + '.pt': provenance.digest(path / (name + '.pt')) for name in ('F', 'G', 'A')}
    manifest.setdefault('research_readiness', dict(convergence_verified=False,
                                                  stopping_criterion='not established',
                                                  model_selection='final update per stage; validation router calibration'))
    with (path / 'manifest.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')


def load_experts(path, device='cpu', report=None):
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
    selected, compute = prepare_device(device, report)
    experts = []
    for name in ('F', 'G', 'A'):
        model = LogisticNormalActorCritic(11, m['action_dim'], m['hidden_size'])
        model.load_state_dict(torch.load(path / (name + '.pt'), map_location='cpu', weights_only=True))
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('nonfinite checkpoint parameters')
        model.to(selected)
        expert = LearnedExpert(model, mean, scale, std)
        expert.compute = dict(compute)
        # Exercise the loaded actor on its actual device, without sampling actions.
        with torch.no_grad():
            output = model.actor(torch.zeros(11, dtype=torch.float32, device=selected))
            if not bool(torch.isfinite(output).all().item()):
                raise ValueError('nonfinite loaded actor output')
        experts.append(expert)
    synchronize(selected)
    emit(dict(event='experts_ready', policy_device=str(selected),
              actor_forward_verified=True, expert_count=len(experts), **memory_stats(selected)), report)
    return experts, m


def load_bundle(path, device='cpu', report=None):
    # Reject legacy product routers; changing formula silently invalidates the
    # recorded calibration. Use calibrate_execution.py to keep expert weights.
    manifest = json.loads((Path(path) / 'manifest.json').read_text())
    if manifest.get('format_version') != 2 or manifest.get('router_formula') != SymbolicRouter.FORMULA:
        raise ValueError('legacy/different router formula; run calibrate_execution.py into a NEW checkpoint directory')
    experts, m = load_experts(path, device=device, report=report)
    config = dict(m['router'])
    config['normalizer'] = SignalNormalizer(**config['normalizer'])
    if config['normalizer'].source != 'training_only' or config['normalizer'].sample_count < 2:
        raise ValueError('checkpoint lacks training-fitted router normalization')
    return experts, SymbolicRouter(**config), m


def fit_router_normalizer(experts, training_seeds, profile='xu2025'):
    """Eq. (33): fit raw signal statistics on frozen-G TRAIN trajectories only."""
    samples = []
    for seed in training_seeds:
        env = make_env(experts[1].action_dim - 2, profile)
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


def _load_router_optimizer():
    """Fail before market rollouts if Bayesian-optimization imports are missing."""
    try:
        from skopt import gp_minimize
        from skopt.space import Real
    except ImportError as error:
        raise RuntimeError(
            'Router calibration requires scikit-optimize (import name: skopt). '
            'In this Python environment, run: '
            'python -m pip install "scikit-optimize==0.10.2". '
            'Original import error: ' + str(error)
        ) from error
    return gp_minimize, Real


def calibrate_router(experts, training, validation, bo_calls=4, seed=7, profile='xu2025'):
    if not training or not validation or set(training) & set(validation):
        raise ValueError('nonempty disjoint train/validation seeds required')
    if bo_calls < 2:
        raise ValueError('at least two BO calls required')
    gp_minimize, Real = _load_router_optimizer()
    normalizer = fit_router_normalizer(experts, training, profile)
    trials = []
    def objective(parameters):
        router = SymbolicRouter.from_vector(parameters, normalizer)
        values = evaluate(experts, validation, router, profile=profile)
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



def run_training(
    output, seed=7, train_seeds=12, episodes=8, bo_calls=4, profile='xu2025',
    fa_tail_fraction=0.25, min_directional_persistence=0.60,
    screen_only=False, device='cpu',
):
    if train_seeds < (1 if screen_only else 4) or episodes < 1 or bo_calls < 2 or seed < 0:
        raise ValueError('need >=4 train seeds (>=1 for --screen-only), positive episodes, >=2 BO calls, nonnegative seed')
    if not 0 < fa_tail_fraction <= 0.5 or not 0.5 <= min_directional_persistence <= 1.0:
        raise ValueError('invalid F/A flow-screening thresholds')
    if not screen_only:
        _load_router_optimizer()
        print(json.dumps(dict(event='dependencies_ready', router_optimizer='skopt')), flush=True)
        selected, compute = prepare_device(device)
    else:
        print(json.dumps(dict(event='screening_device', simulator_device='cpu',
                              note='screen-only does not run a neural policy')), flush=True)
    # Model/sampler seed is independent of the three disjoint market-seed ranges.
    training = list(range(seed, seed+train_seeds))
    validation = list(range(seed+train_seeds, seed+train_seeds+2))
    testing = list(range(seed+train_seeds+2, seed+train_seeds+4))
    seed_metadata = dict(training_seeds=training, validation_seeds=validation, test_seeds=testing,
                         gaussian_std=.5, status='short training smoke run; not a validated execution strategy')
    provenance.seed_partitions(seed_metadata)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('training output is not empty; select a fresh directory: ' + str(output))
    training_provenance = provenance.generation_provenance(
        seed_metadata,
        dict(output=str(output.resolve()), seed=seed, train_seeds=train_seeds,
             episodes=episodes, bo_calls=bo_calls, profile=profile,
             fa_tail_fraction=fa_tail_fraction, min_directional_persistence=min_directional_persistence,
             screen_only=screen_only, device=str(device)), profile=profile)
    training_provenance['checkpoint_training_provenance'] = 'new_training_run'
    training_provenance['optimization'] = dict(
        learning_rate=3e-4, gaussian_std=.5, discount_gamma=1.,
        training_return_divisor=1000., gradient_clip_norm=1.,
        sampler_seeds=dict(G=seed, F=seed + 1, A=seed + 2),
        stopping_rule='fixed requested episodes per stage; convergence not established',
        expert_selection='final update', router_selection='validation mean environment reward',
        internal_test_used_for_selection=False)
    if screen_only:
        training_provenance['inference'] = None
        training_provenance['policy_note'] = 'inactive screening actions; no neural policy'
    rows, mean, scale, selection = screen_training_seeds(
        training,
        profile=profile,
        tail_fraction=fa_tail_fraction,
        min_persistence=min_directional_persistence,
        diagnostics_path=Path(output) / 'screening.jsonl',
    )
    if screen_only:
        summary = dict(trained=False, market_profile=profile, flow_definition=FLOW_DEFINITION,
                       provenance=training_provenance,
                       training_seeds=training, training_partition=rows,
                       training_pool_selection=selection)
        summary_path = Path(output) / 'screening_summary.json'
        summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(dict(event='screening_saved', output=str(summary_path), trained=False)), flush=True)
        return summary
    fseeds = selection['favorable_seeds']
    aseeds = selection['adverse_seeds']
    if not fseeds or not aseeds:
        raise RuntimeError(
            'training seed pool lacks an F or A direction; increase --train-seeds '
            'or reconsider the flow-screening thresholds'
        )
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Initialize on CPU to preserve the existing model-initialization RNG stream.
    generalist = LogisticNormalActorCritic(11, 4, hidden_size=64).to(selected)
    metrics, dg = train_stage(generalist, training, episodes, mean, scale, .5, 3e-4, seed, 'G', profile)
    favorable, adverse = copy.deepcopy(generalist), copy.deepcopy(generalist)
    fm, df = train_stage(favorable, fseeds, episodes, mean, scale, .5, 3e-4, seed+1, 'F', profile)
    am, da = train_stage(adverse, aseeds, episodes, mean, scale, .5, 3e-4, seed+2, 'A', profile)
    models = [favorable, generalist, adverse]
    experts = [LearnedExpert(m, mean, scale, .5) for m in models]
    router, trials = calibrate_router(experts, training, validation, bo_calls, seed, profile)
    # Test seeds never select parameters or influence preprocessing.
    test_results = evaluate(experts, testing, router, profile=profile) + evaluate(experts, testing, router, mode='single', profile=profile)
    metadata = dict(trained=True, status='short training smoke run; not a validated execution strategy',
                    training_provenance=training_provenance,
                    compute=compute,
                    algorithm='Monte Carlo actor-critic, fixed diagonal Gaussian std, gamma=1',
                    label_rule=LABEL_RULE, market_profile=profile, seed=seed, training_seeds=training,
                    validation_seeds=validation, test_seeds=testing, training_partition=rows,
                    training_pool_selection=selection,
                    episodes_per_stage=episodes, actor_parameter_l1_change={'G': dg, 'F': df, 'A': da},
                    updates=metrics+fm+am, router_trials=trials, test_results=test_results,
                    market=('Xu 2025 population on local RMSC-4 behavior' if profile == 'xu2025' else 'rmsc04 original defaults'),
                    router_label_access=False,
                    flow_definition=FLOW_DEFINITION,
                    router_flow_source=FLOW_DEFINITION,
                    seed_screening_flow_excludes_execution_agent=True)
    save_bundle(output, models, mean, scale, .5, metadata, router)
    print(json.dumps(dict(event='saved', output=str(output), test_results=test_results)), flush=True)
    return metadata
