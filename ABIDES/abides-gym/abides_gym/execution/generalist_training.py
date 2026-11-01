"""G-only full-episode actor-critic training, independent of MoE calibration."""
import copy
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from . import provenance
from .device import prepare_device, synchronize
from .generalist_evaluation import evaluate_generalist
from .generalist_config import (config_partitions, fixed_observation_normalizer,
                                normalization_metadata, resolve_config, training_seed)
from .generalist_math import LNGeneralist, episode_returns, generalist_loss, ln_std
from .generalist_rollout import require_complete_episode
from .generalist_parallel import ParallelCollector
from .generalist_storage import GeneralistStorage, load_artifact, _write_json
from .learning import finite_observation, make_env


def validate_config(config):
    """Validate resolved or partial configuration and return its seed partitions."""
    return config_partitions(resolve_config(config))


def fit_observation_normalizer(seeds, profile, env_factory=make_env, limit_levels=2):
    """Fit once from inactive trajectories in the training partition only."""
    observations = []
    for seed in seeds:
        env = env_factory(limit_levels, profile)
        try:
            env.seed(seed)
            obs = env.reset()
            for _ in range(100):
                observations.append(finite_observation(obs))
                inactive = np.zeros(limit_levels + 2)
                inactive[-1] = 1.
                obs, _, done, info = env.step(inactive)
                if done:
                    require_complete_episode(info)
                    break
            else:
                raise RuntimeError('normalizer episode failed to terminate')
        finally:
            env.close()
        print(json.dumps(dict(event='normalizer_episode', seed=int(seed))), flush=True)
    values = np.stack(observations)
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1.0)


def collect_episode(model, seed, mean, scale, std, profile, env_factory=make_env):
    env = env_factory(model.action_dim - 2, profile)
    observations, latents, rewards = [], [], []
    device = next(model.parameters()).device
    try:
        env.seed(int(seed))
        obs = env.reset()
        for _ in range(100):
            x = (finite_observation(obs) - mean) / scale
            with torch.no_grad():
                action, latent, _ = model.act(torch.as_tensor(x, dtype=torch.float32,
                                                              device=device).unsqueeze(0), std)
            observations.append(x.copy())
            latents.append(latent.squeeze(0).cpu().numpy())
            obs, reward, done, info = env.step(action.squeeze(0).cpu().numpy())
            if done:
                require_complete_episode(info)
            rewards.append(float(reward))
            if done:
                break
        else:
            raise RuntimeError('training episode failed to terminate')
    finally:
        env.close()
    return observations, latents, rewards, int(info['remaining_quantity'])


def _source_fingerprint():
    # Git status includes the output directory and changes during a run. Compare
    # source contents and actual imported runtime versions instead.
    runtime = provenance.runtime_fingerprint()
    return dict(source_tree_sha256=runtime['source_tree_sha256'],
                versions=runtime['versions'], python=platform.python_version(),
                numpy_runtime=np.__version__, torch_runtime=str(torch.__version__),
                torch_cuda_build=torch.version.cuda, executable=runtime['python_executable'])


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _write_status(store, status, error=None):
    """Mirror committed progress only; caller must hold the run directory lock."""
    path = store.directory / 'status.json'
    identity = provenance.value_digest(store.identity)
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(previous, dict) or previous.get('schema') != 'generalist-status-v1'
                or previous.get('run_identity_sha256') != identity):
            raise ValueError('existing status file does not belong to this run')
    checkpoint = store.directory / 'training_resume.pt'
    committed = store.load_resume(restore_rng=False) if checkpoint.is_file() else None
    record = dict(schema='generalist-status-v1', run_identity_sha256=identity,
                  status=status, updated_at_utc=datetime.now(timezone.utc).isoformat(),
                  checkpoint_available=committed is not None,
                  committed_updates=committed['update'] if committed is not None else 0,
                  committed_episodes=committed['episodes'] if committed is not None else 0,
                  committed_transitions=committed['transitions'] if committed is not None else 0)
    if error is not None:
        record['error'] = dict(type=type(error).__name__, message=str(error))
    _write_json(path, record)


@contextmanager
def _track_status(store):
    _write_status(store, 'running')
    try:
        yield
    except BaseException as error:
        try:
            _write_status(store, 'failed', error)
        except Exception as status_error:
            # Never obscure the training failure or interruption with a logging failure.
            print('could not record generalist run status: {}'.format(status_error), file=sys.stderr)
        raise
    else:
        _write_status(store, 'complete')


def run_generalist(output, config, resume=False, env_factory=make_env,
                   evaluator=evaluate_generalist, fingerprint=None):
    config = resolve_config(config)
    partitions = config_partitions(config)
    setup = config['training_setup']
    limit_levels = config['limit_levels']
    normalization = normalization_metadata(config)
    batch_contract = dict(unit='complete_episodes', requested_episodes=config['batch_episodes'],
                          minimum_transitions=1 if setup == 'paper' else 2,
                          optimizer_steps_per_batch=1, parallel_environments=config['workers'],
                          transition_count='determined by episode termination')
    if config['collection'] == 'parallel':
        batch_contract.update(policy_rng='episode-seedsequence-cpu-v1',
                              policy_version='frozen for entire update',
                              inference='central batched', start_method='spawn')
    selected, compute = prepare_device(config['device'])
    torch.set_num_threads(1)
    fingerprint = fingerprint if fingerprint is not None else _source_fingerprint()
    # These values affect replay and must not silently change on resume.
    identity = dict(config=config, selected_device=str(selected), partitions=partitions,
                    normalizer=normalization, algorithm='ln_full_episode_v1',
                    training_setup=setup, limit_levels=limit_levels, batch_contract=batch_contract)
    collector_context = (ParallelCollector(config['workers'], env_factory, limit_levels, config['profile'])
                         if config['collection'] == 'parallel' else nullcontext(None))
    with GeneralistStorage(output, identity, fingerprint, resume=resume) as store, _track_status(store), collector_context as collector:
        if collector is not None:
            compute['collector'] = collector.runtime()
            print(json.dumps(dict(event='collector_ready', policy_device=str(selected),
                                  **compute['collector'])), flush=True)
        torch.manual_seed(config['seed'])
        model = LNGeneralist(observation_dim=11, action_dim=limit_levels+2,
                             initialization=setup).to(selected)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, eps=1e-5)
        sampler = np.random.default_rng(config['seed'])
        if resume:
            state = store.load_resume()
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            sampler.bit_generator.state = state['sampler_state']
            mean = None if state['mean'] is None else np.asarray(state['mean'])
            scale = None if state['scale'] is None else np.asarray(state['scale'])
            pending_path = Path(output) / 'artifact_pending.json'
            if pending_path.exists():
                if state['update'] != config['updates'] or state['best_model'] is None:
                    raise ValueError('artifact publication intent precedes completed training')
                manifest = store.finish_pending(state['best_model'])
                print(json.dumps(dict(event='publication_recovered', output=str(output))), flush=True)
                return manifest['metadata']
            manifest_path = Path(output) / 'manifest.json'
            if manifest_path.exists():
                weights, manifest = load_artifact(output)
                if (manifest['run_identity'] != store.identity
                        or state['update'] != config['updates']
                        or state['best_model'] is None
                        or any(not torch.equal(weights[key], value.cpu())
                               for key, value in state['best_model'].items())
                        or set(weights) != set(state['best_model'])):
                    raise ValueError('completed artifact differs from resume state')
                print(json.dumps(dict(event='already_complete', output=str(output))), flush=True)
                return manifest['metadata']
        else:
            state = dict(update=0, transitions=0, episodes=0, metrics=[], best_score=None,
                         best_model=None, best_update=None, best_validation=None,
                         mean=None, scale=None)
            mean, scale = None, None

        def checkpoint():
            state.update(model=_cpu_state(model), optimizer=optimizer.state_dict(),
                         sampler_state=copy.deepcopy(sampler.bit_generator.state),
                         mean=None if mean is None else mean.tolist(),
                         scale=None if scale is None else scale.tolist())
            store.save_resume(state)
            _write_status(store, 'running')

        if not resume:
            checkpoint()
        if mean is None:
            if config['observation_normalization'] == 'fixed-units':
                mean, scale = fixed_observation_normalizer()
            else:
                calibration_seeds = range(config['train_start'],
                                          config['train_start'] + config['normalizer_seeds'])
                mean, scale = fit_observation_normalizer(
                    calibration_seeds, config['profile'], env_factory, limit_levels=limit_levels)
            checkpoint()
        for index in range(state['update'], config['updates']):
            started = monotonic()
            std = ln_std(index, config['updates'], schedule=setup)
            all_obs, all_latents, all_returns, episode_rows = [], [], [], []
            # RLTE normalizes advantages using sample standard deviation, which
            # requires at least two transitions. Early liquidation can end an
            # ABIDES episode on its first step, even for a valid one-episode
            # batch. Collect another complete episode rather than drop data or
            # change the normalization estimator; count all actual episodes.
            episode = 0
            if collector is not None:
                print(json.dumps(dict(event='batch_start', update=index+1, std=std,
                                      episodes=config['batch_episodes'], workers=config['workers'])),
                      flush=True)
                seeds = [(training_seed(config, state['episodes'], i)
                          if config['seed_strategy'] == 'fresh'
                          else int(sampler.choice(partitions['training_seeds'])))
                         for i in range(config['batch_episodes'])]

                def completed(i, seed, transitions):
                    print(json.dumps(dict(event='episode_complete', update=index+1,
                                          episode=i+1, seed=seed, transitions=transitions)), flush=True)

                collected = collector.collect(model, seeds, mean, scale, std, config['seed'],
                                              state['episodes'], progress=completed)
                for seed, (obs, latent, rewards, remaining) in zip(seeds, collected):
                    all_obs.extend(obs)
                    all_latents.extend(latent)
                    all_returns.extend(episode_returns(rewards).tolist())
                    episode_rows.append(dict(seed=seed, transitions=len(rewards),
                                             reward=sum(rewards), remaining=remaining))
                episode = len(collected)
            while episode < config['batch_episodes'] or (setup == 'rlte-code' and len(all_returns) < 2):
                seed = (training_seed(config, state['episodes'], episode)
                        if config['seed_strategy'] == 'fresh'
                        else int(sampler.choice(partitions['training_seeds'])))
                print(json.dumps(dict(event='episode_start', update=index+1,
                                      episode=episode+1, seed=seed, std=std)), flush=True)
                obs, latent, rewards, remaining = collect_episode(
                    model, seed, mean, scale, std, config['profile'], env_factory)
                all_obs.extend(obs)
                all_latents.extend(latent)
                all_returns.extend(episode_returns(rewards).tolist())
                episode_rows.append(dict(seed=seed, transitions=len(rewards),
                                         reward=sum(rewards), remaining=remaining))
                episode += 1
            observations = torch.as_tensor(np.asarray(all_obs), dtype=torch.float32, device=selected)
            latents = torch.as_tensor(np.asarray(all_latents), dtype=torch.float32, device=selected)
            returns = torch.as_tensor(all_returns, dtype=torch.float32, device=selected)
            model.train()
            losses = generalist_loss(model, observations, latents, returns, std, objective=setup)
            optimizer.zero_grad()
            losses['loss'].backward()
            squared = sum(float(p.grad.detach().square().sum().item()) for p in model.parameters()
                          if p.grad is not None)
            grad_norm = squared ** 0.5
            if not np.isfinite(grad_norm):
                raise FloatingPointError('nonfinite gradient')
            optimizer.step()
            synchronize(selected)
            state['update'] = index + 1
            state['episodes'] += len(episode_rows)
            state['transitions'] += len(all_returns)
            row = dict(update=index+1, std=std, transitions=state['transitions'],
                       episodes=state['episodes'], batch_episodes=len(episode_rows),
                       batch_transitions=len(all_returns), loss=float(losses['loss'].detach()),
                       actor_loss=float(losses['actor_loss'].detach()),
                       value_loss=float(losses['value_loss'].detach()),
                       advantage_mean=float(losses['advantage_mean'].detach()),
                       advantage_std=float(losses['advantage_std'].detach()),
                       gradient_norm=grad_norm, episode_results=episode_rows,
                       seconds=monotonic()-started)
            if (index+1) % config['validation_every'] == 0 or index+1 == config['updates']:
                model.eval()
                validation = evaluator(model, partitions['validation_seeds'], mean, scale,
                                       profile=config['profile'], env_factory=env_factory)
                score = float(np.mean([r['reward'] for r in validation]))
                if not np.isfinite(score):
                    raise FloatingPointError('nonfinite validation reward')
                row['validation_mean_reward'] = score
                if ((setup == 'paper' and index+1 == config['updates']) or
                        (setup == 'rlte-code' and
                         (state['best_score'] is None or score > state['best_score']))):
                    state.update(best_score=score, best_update=index+1,
                                 best_model=_cpu_state(model), best_validation=validation)
            state['metrics'].append(row)
            checkpoint()
            print(json.dumps(dict(event='update_complete', **row)), flush=True)
        model.load_state_dict(state['best_model'])
        model.eval()
        test = evaluator(model, partitions['test_seeds'], mean, scale,
                         profile=config['profile'], env_factory=env_factory)
        metadata = dict(trained=True, status=('training completed' if setup == 'paper' else
                                             'training completed; convergence not established'),
                        market_profile=config['profile'], observation_mean=mean.tolist(),
                        observation_scale=scale.tolist(), observation_dim=11, action_dim=limit_levels+2,
                        hidden_size=128, inference='deterministic Gaussian mean',
                        training_setup=setup, limit_levels=limit_levels,
                        observation_normalization=normalization,
                        seed_strategy=config['seed_strategy'], batch_contract=batch_contract,
                        collection=config['collection'] + ' complete episodes in ABIDES',
                        selection=('final update' if setup == 'paper' else 'maximum validation mean reward'),
                        best_update=state['best_update'],
                        best_validation=state['best_validation'], test_results=test,
                        updates=state['update'], transitions=state['transitions'],
                        episodes=state['episodes'], metrics=state['metrics'],
                        partitions=partitions, compute=compute, configuration=config,
                        source_fingerprint=fingerprint,
                        caveats=['full-episode batches differ from RLTE fixed-length rollouts',
                                 'ABIDES observation and environment differ from RLTE',
                                 'execution timing and terminal receipt compliance unverified'])
        store.save_artifact(_cpu_state(model), metadata)
        print(json.dumps(dict(event='training_complete', output=str(output),
                              updates=state['update'], transitions=state['transitions'],
                              best_update=state['best_update'])), flush=True)
        return metadata
