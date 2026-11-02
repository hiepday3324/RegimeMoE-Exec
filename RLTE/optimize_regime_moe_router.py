"""Flow20 router-only BO. Imports native frozen experts/router; never trains them.

Research defaults: 20 trials, 2000 fixed unconditioned validation episodes,
V6 bounds/GP/EI, plus G/F-best/A-best controls. Final test is a separate command.
Completed trials are immutable; partial attempts are retained on exact resume.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evaluate_regime_moe_specialists_v2 as seed_tools

t = seed_tools.training
v6 = t.v6
ROOT = t.ROOT
require = t.require
read_json = t.read_json
write_json = seed_tools.write_json
write_csv = seed_tools.write_csv
fingerprint = v6.configuration_fingerprint
DEFAULT_TRAIN = seed_tools.DEFAULT_TRAIN
CAPACITY = 1000000
LOWER = np.array([-2.] * 3 + [.05] * 6)
UPPER = np.array([2.] * 9)
ORDER = ('favorable', 'generalist', 'adverse')


def sealed(value):
    return dict(value, payload_sha256=t.tree_hash(value))


def unseal(value):
    content = {k: v for k, v in value.items() if k != 'payload_sha256'}
    require(value.get('payload_sha256') == t.tree_hash(content), 'Payload checksum mismatch.')
    return content


def load_frozen(train_dir=DEFAULT_TRAIN, device='cpu'):
    train_dir = Path(train_dir).resolve()
    run = read_json(train_dir / 'run_config.json')
    cfg = run['config']
    require(cfg['mode'] == 'research' and fingerprint(cfg) == run['config_sha256'], 'Expected completed research F/A run.')
    base, g, g_info = t.load_generalist(t.GENERALIST, device)
    hashes = seed_tools.legacy.verify_training_run(train_dir, cfg, g_info)
    hashes.update(g_info['checked_artifacts'])
    experts, provenance = {'generalist': g}, {'generalist': dict(checkpoint=g_info['checkpoint'],
        file_sha256=g_info['checkpoint_sha256'], state_sha256=g_info['expert_sha256'], selected_update=400)}
    for stage in ('favorable', 'adverse'):
        path = train_dir / stage / 'best_checkpoint.pt'
        expert, metadata = t.load_specialist(path, cfg, stage, 'validation_best', base, device)
        experts[stage] = expert
        provenance[stage] = dict(checkpoint=str(path), file_sha256=t.hash_file(path),
            state_sha256=t.state_hash(expert), selected_update=metadata['selected_update'], selection='validation_best')
    normalizer = base.SignalNormalizer()
    normalizer.load_state_dict(g_info['router_normalizer_state'], strict=True)
    normalizer.to(device).eval().requires_grad_(False)
    require(int(normalizer.count) >= 2 and bool((normalizer.std > 0).all()), 'Invalid G all-step normalizer.')
    model = base.RegimeMoE(experts, normalizer).to(device).eval().requires_grad_(False)
    for module in (t, seed_tools, seed_tools.legacy):
        hashes[str(Path(module.__file__).resolve())] = t.hash_file(module.__file__)
    hashes[str(Path(__file__).resolve())] = t.hash_file(__file__)
    identity = dict(experts={name: t.state_hash(model.experts[name]) for name in ORDER},
        expert_variance={name: float(model.experts[name].variance) for name in ORDER},
        normalizer=t.state_hash(model.normalizer))
    guard(model, identity, hashes)
    return SimpleNamespace(model=model, config=cfg, g_info=g_info, identity=identity, provenance=provenance, hashes=hashes)


def guard(model, identity, hashes=None):
    for name in ORDER:
        t.original.freeze_check(model.experts[name], identity['experts'][name])
        require(float(model.experts[name].variance) == identity['expert_variance'][name], 'Expert scale changed.')
    require(not model.normalizer.training and t.state_hash(model.normalizer) == identity['normalizer'], 'G normalizer changed.')
    require(not any(p.requires_grad for p in model.parameters()), 'MoE has trainable parameters.')
    if hashes is not None:
        t.original.check_unchanged(hashes)


def seed_blocks(validation_start, test_start):
    blocks = dict(router_validation=dict(start=validation_start, capacity=CAPACITY),
                  final_test=dict(start=test_start, capacity=CAPACITY))
    a, b = blocks.values()
    require(all(isinstance(v['start'], int) and 0 <= v['start'] < v['start'] + CAPACITY <= 2**32 for v in blocks.values()), 'Invalid seed blocks.')
    require(a['start'] + CAPACITY <= b['start'] or b['start'] + CAPACITY <= a['start'], 'Validation/test blocks overlap.')
    for value in blocks.values():
        for retired in (280000000, 290000000):
            require(value['start'] + CAPACITY <= retired or value['start'] >= retired + CAPACITY, 'Analyzed F/A held-out block cannot be reused.')
    return blocks


def audit(inputs, blocks, *, owner=None, owner_config=None, phase='new'):
    report = seed_tools.audit_seed_history([ROOT], blocks, bound_config=inputs.config, g_info=inputs.g_info)
    accepted = []
    if owner is not None:
        owner = Path(owner).resolve()
        known = {str(owner / 'run_config.json'), str(owner / 'selected_router.pt')}
        val = owner_config['seed_blocks']['router_validation']
        for candidate in report['candidates'].values():
            remaining = []
            for hit in candidate['overlaps']:
                source = hit['source']
                is_own_reservation = False
                if source in known and hit['evidence_type'] == 'reserved_configured':
                    for name, span in owner_config['seed_blocks'].items():
                        if (hit['context'].endswith('/seed_blocks/' + name) and hit['seed_start'] == span['start']
                                and hit['seed_end'] == span['start'] + span['capacity'] - 1):
                            is_own_reservation = True
                if (phase == 'resume' and source == str(owner / 'validation_seed_manifest.json')
                        and hit['evidence_type'] == 'reserved_configured' and hit['context'] == 'root/candidate_block'
                        and hit['seed_start'] == val['start'] and hit['seed_end'] == val['start'] + val['capacity'] - 1):
                    is_own_reservation = True
                is_validation_replay = False
                if phase == 'resume' and val['start'] <= hit['seed_start'] <= hit['seed_end'] < val['start'] + owner_config['validation_episodes']:
                    path = Path(source)
                    relative = path.relative_to(owner) if path.is_relative_to(owner) else None
                    is_validation_replay = (relative is not None and (
                        (relative.as_posix() == 'validation_seed_manifest.json' and hit['evidence_type'] == 'selected_manifest') or
                        (len(relative.parts) == 4 and relative.parts[0] in ('controls', 'trials') and relative.parts[2].startswith('attempt_')
                         and relative.name == 'episodes.csv' and hit['evidence_type'] in ('executed_episode_reward', 'configured_seed_without_reward'))))
                if is_own_reservation or is_validation_replay:
                    accepted.append(dict(hit, reason='Verified same-run reservation' if is_own_reservation else 'Same fixed validation stream on resume'))
                else:
                    remaining.append(hit)
            candidate['overlaps'] = remaining
            candidate['local_status'] = 'collision' if remaining else 'no_unapproved_local_collision_found'
    report['accepted_same_run_evidence'] = accepted
    seed_tools.require_clean_audit(report)
    return report


def settings(args, inputs):
    blocks = seed_blocks(args.validation_seed_start, args.test_seed_start)
    return dict(schema=1, mode='pipeline_check' if args.check_pipeline else 'research', market='flow', lots=20,
        specialist_train_dir=str(args.train_dir.resolve()),
        terminal_time=150, time_delta=15, drop_feature=None, forced_liquidation=True, deterministic=True,
        device=args.device, workers=args.workers, seed=args.seed, trials=args.bo_trials,
        validation_episodes=args.validation_episodes, final_episodes=4 if args.check_pipeline else 10000,
        bo_initial_points=args.bo_initial_points, bo_candidates=args.bo_candidates,
        lower=LOWER.tolist(), upper=UPPER.tolist(), expected_improvement_xi=.01,
        bo_algorithm='V6 ConstantKernel*Matern(nu=2.5)+WhiteKernel; EI over fixed uniform candidate set',
        gp_random_state=args.seed, bo_rng_seed=args.seed + 700000, seed_blocks=blocks,
        validation_population='unconditioned Flow20; no regime filtering',
        selection='max completed router validation mean; earliest trial wins ties; controls excluded from candidate selection',
        expert_order=list(ORDER), frozen_identity=inputs.identity, checkpoints=inputs.provenance,
        training_config_sha256=fingerprint(inputs.config), source_sha256=inputs.hashes,
        versions=v6.load_backend(ROOT).runtime_metadata()['versions'], global_history='unverified', test_used_for_selection=False)


def initial_rng(config):
    return np.random.default_rng(config['bo_rng_seed']).bit_generator.state


def propose(records, rng_state, config, default):
    from scipy.stats import norm as gaussian
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(rng_state)
    trial = len(records)
    gp_state = None
    if trial == 0:
        params, origin = np.asarray(default, dtype=float), 'default'
    elif trial < min(config['bo_initial_points'], config['trials']):
        params, origin = rng.uniform(LOWER, UPPER), 'warmup'
    else:
        xs = (np.asarray([r['parameters'] for r in records]) - LOWER) / (UPPER - LOWER)
        ys = np.asarray([r['summary']['mean_reward'] for r in records])
        kernel = ConstantKernel(1., (.01, 100)) * Matern(np.ones(9), (.05, 10), nu=2.5) + WhiteKernel(.01, (1e-6, 1))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=config['gp_random_state'], alpha=1e-6)
        gp.fit(xs, ys)
        candidates = rng.uniform(0, 1, size=(config['bo_candidates'], 9))
        mean, sd = gp.predict(candidates, return_std=True)
        improvement = mean - max(ys) - config['expected_improvement_xi']
        z = improvement / np.maximum(sd, 1e-12)
        ei = improvement * gaussian.cdf(z) + sd * gaussian.pdf(z)
        ei[sd < 1e-12] = 0
        params, origin = LOWER + candidates[int(np.argmax(ei))] * (UPPER - LOWER), 'GP_expected_improvement'
        gp_state = dict(x_normalized=xs.tolist(), rewards=ys.tolist(), fitted_kernel=str(gp.kernel_),
                        fitted_kernel_log_theta=gp.kernel_.theta.tolist())
    return params.tolist(), dict(origin=origin, bo_rng_state_after=rng.bit_generator.state, fitted_gp=gp_state)


def inference(model, label, allocations, trace_seeds=()):
    names = {'G': 'generalist', 'F_best': 'favorable', 'A_best': 'adverse'}
    if label in names:
        def infer(x, signals):
            actions = model.experts[names[label]].sample(x, True)[0]
            allocations.add(actions)
            return actions, None
        return infer
    def infer(x, signals):
        actions, details = model(x, signals, deterministic=True)
        allocations.add(actions)
        if infer.trace_seeds:
            details['normalized_signals'] = model.normalizer(signals)
            infer.last_details = details
        return actions, details['weights']
    infer.trace_seeds = set(trace_seeds)
    if infer.trace_seeds:
        infer.trace_constants = {key: value.detach().cpu().tolist() for key, value in dict(
            training_signal_mean=model.normalizer.mean, training_signal_std=model.normalizer.std, signal_signs=model.normalizer.signs,
            beta=model.router.beta, theta=model.router.theta, tau=model.router.tau).items()}
    return infer


def evaluate_policy(pool, inputs, label, jobs, device, *, collect_router=False, journal=None):
    model = inputs.model
    allocations = t.original.ActionStatistics()
    infer = inference(model, label, allocations, [j[1] for j in jobs] if collect_router else ())
    rows, next_progress = [], 1000
    with t.isolated_rng():
        for start in range(0, len(jobs), 128):
            chunk = jobs[start:start + 128]
            torch.manual_seed(50000000 + chunk[0][1])
            part = v6.rollout_jobs(pool, infer, chunk, device)
            for row in part:
                require(row['market'] == 'flow' and row['remaining_volume'] == 0 and row['reward'] == row['discounted_return'], 'Invalid Flow20 episode.')
                pressure = float(v6.start_pressure(row['initial_signals'], inputs.config['calibration']))
                row['t0_pressure'] = pressure
                row['t0_regime'] = 'favorable' if pressure > 0 else 'adverse' if pressure < 0 else 'neutral'
                # Native V6 audits each full trace against the actual fused action.
                # Retain only the signals/weights needed for distribution reports.
                row['router_decisions'] = [dict(time=d['time'], raw_signals=d['raw_signals'], normalized_signals=d['normalized_signals'],
                                                weights=d['weights']) for d in row['decision_trace']]
                row['decision_trace'] = []
            rows.extend(part)
            if journal is not None:
                journal.add(part)
            if len(rows) >= next_progress or len(rows) == len(jobs):
                print(f'[evaluation] {label}: {len(rows)}/{len(jobs)}', flush=True)
                while next_progress <= len(rows):
                    next_progress += 1000
    require([r['seed'] for r in rows] == [j[1] for j in jobs], 'Episode pairing/order changed.')
    guard(model, inputs.identity)
    summary = t.original.reward_summary(rows)
    fills = np.array([r['passive_fill_rate'] for r in rows])
    summary.update(passive_fill_rate_mean=float(fills.mean()), passive_fill_rate_std=float(fills.std(ddof=1)),
                   action_allocations=allocations.summary(rows))
    return rows, summary


def attempt_directory(parent):
    parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while (parent / f'attempt_{index:04d}').exists():
        index += 1
    result = parent / f'attempt_{index:04d}'
    result.mkdir()
    return result


def check_reward_csv(path, seeds, summary):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([int(r['seed']) for r in rows] == seeds and all(r['market'] == 'flow' for r in rows), 'Saved validation pairing/market mismatch.')
    actual = t.original.reward_summary([dict(reward=float(r['reward'])) for r in rows])
    require(all(actual[key] == summary[key] for key in actual), 'Saved validation reward summary mismatch.')


def read_records(output, config):
    output = Path(output)
    sha = fingerprint(config)
    seeds = list(range(config['seed_blocks']['router_validation']['start'], config['seed_blocks']['router_validation']['start'] + config['validation_episodes']))
    manifest = read_json(output / 'validation_seed_manifest.json')
    require(manifest['seeds'] == seeds and manifest['population'] == 'unconditioned Flow20', 'Validation manifest changed.')
    records, previous = [], sha
    for path in sorted((output / 'trials').glob('trial_*/result.json')):
        record = unseal(read_json(path))
        require(record['trial'] == len(records) and path.parent.name == f'trial_{len(records):04d}', 'BO ledger has a gap or wrong trial.')
        require(record['config_sha256'] == sha and record['previous_result_sha256'] == previous
                and record['frozen_identity'] == config['frozen_identity']
                and record['validation_manifest_sha256'] == t.hash_file(output / 'validation_seed_manifest.json'), 'BO trial provenance mismatch.')
        csv_path = output / record['episode_csv']
        require(csv_path.resolve().is_relative_to(output.resolve()) and t.hash_file(csv_path) == record['episode_csv_sha256'], 'Trial reward artifact changed.')
        check_reward_csv(csv_path, seeds, record['summary'])
        previous = t.tree_hash(record)
        records.append(record)
    require(len(records) <= config['trials'], 'BO ledger exceeds budget.')
    state_path = output / 'optimizer_resume.json'
    if state_path.exists():
        state = unseal(read_json(state_path))
        n = len(state['completed_result_sha256'])
        require(state['config_sha256'] == sha and n <= len(records)
                and state['completed_result_sha256'] == [t.tree_hash(r) for r in records[:n]], 'Optimizer resume prefix mismatch.')
        expected_rng = records[n-1]['optimizer_state']['bo_rng_state_after'] if n else initial_rng(config)
        require(state['bo_rng_state'] == expected_rng, 'BO RNG state changed.')
    return records


def save_optimizer_state(output, config, records):
    t.atomic_json(Path(output) / 'optimizer_resume.json', sealed(dict(config_sha256=fingerprint(config),
        completed_result_sha256=[t.tree_hash(r) for r in records],
        bo_rng_state=records[-1]['optimizer_state']['bo_rng_state_after'] if records else initial_rng(config))))


def replay_proposals(records, config, default):
    prefix, state = [], initial_rng(config)
    for record in records:
        parameters, optimizer_state = propose(prefix, state, config, default)
        require(parameters == record['parameters'] and optimizer_state == record['optimizer_state'], 'BO proposal replay changed; no evaluation will run.')
        prefix.append(record)
        state = optimizer_state['bo_rng_state_after']


def run_optimization(args):
    output = args.output_dir.resolve()
    require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
    require(not output.is_relative_to(args.train_dir.resolve()) and not output.is_relative_to(t.GENERALIST.parent.parent), 'Cannot write into expert experiments.')
    require(args.resume or not output.exists(), 'Use a NEW directory or exact --resume.')
    torch.set_num_threads(1)
    inputs = load_frozen(args.train_dir, args.device)
    config = settings(args, inputs)
    sha = fingerprint(config)
    if args.resume:
        old = read_json(output / 'run_config.json')
        require(old == dict(config=config, config_sha256=sha), 'BO scientific configuration/source/checkpoints differ.')
        records = read_records(output, config)
        replay_proposals(records, config, type(inputs.model.router)().parameter_vector().tolist())
    else:
        records = []
    print('[preflight] Flow20 router validation + reserved final-test blocks; global history unverified', flush=True)
    report = audit(inputs, config['seed_blocks'], owner=output if args.resume else None,
                   owner_config=config, phase='resume' if args.resume else 'new')
    guard(inputs.model, inputs.identity, inputs.hashes)
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'run_config.json', dict(config=config, config_sha256=sha))
        write_json(output / 'seed_provenance.json', report)
        start = config['seed_blocks']['router_validation']['start']
        write_json(output / 'validation_seed_manifest.json', dict(population='unconditioned Flow20',
            seeds=list(range(start, start + config['validation_episodes'])), evidence_type='selected_manifest',
            candidate_block=config['seed_blocks']['router_validation'], config_sha256=sha))
    seeds = read_json(output / 'validation_seed_manifest.json')['seeds']
    jobs = [('flow', seed, None) for seed in seeds]
    default = type(inputs.model.router)().parameter_vector().tolist()
    pool = v6.CpuMarketPool(ROOT, 20, min(args.workers, 128), allowed_market='flow')
    try:
        with t.output_lock(output):
            # Re-read after acquiring the lock; another resume cannot overwrite us.
            records = read_records(output, config)
            controls = {}
            for label in ('G', 'F_best', 'A_best'):
                parent = output / 'controls' / label
                result_path = parent / 'result.json'
                if result_path.exists():
                    control = unseal(read_json(result_path))
                    require(control['config_sha256'] == sha and control['frozen_identity'] == inputs.identity, 'Control provenance changed.')
                    path = output / control['episode_csv']
                    require(t.hash_file(path) == control['episode_csv_sha256'], 'Control reward artifact changed.')
                    check_reward_csv(path, seeds, control['summary'])
                else:
                    attempt = attempt_directory(parent)
                    with seed_tools.EpisodeJournal(attempt / 'episodes.csv') as journal:
                        rows, summary = evaluate_policy(pool, inputs, label, jobs, args.device, journal=journal)
                    control = dict(config_sha256=sha, frozen_identity=inputs.identity, summary=summary,
                        episode_csv=(attempt / 'episodes.csv').relative_to(output).as_posix(), episode_csv_sha256=t.hash_file(attempt / 'episodes.csv'))
                    guard(inputs.model, inputs.identity, inputs.hashes)
                    write_json(result_path, sealed(control))
                controls[label] = control['summary']
            for index in range(len(records), config['trials']):
                if args.stop_after_trials is not None and index >= args.stop_after_trials:
                    save_optimizer_state(output, config, records)
                    print(f'[BO] stopped after {len(records)} committed trials', flush=True)
                    return records
                rng = records[-1]['optimizer_state']['bo_rng_state_after'] if records else initial_rng(config)
                parameters, optimizer_state = propose(records, rng, config, default)
                inputs.model.router.set_parameters(parameters)
                attempt = attempt_directory(output / 'trials' / f'trial_{index:04d}')
                with seed_tools.EpisodeJournal(attempt / 'episodes.csv') as journal:
                    rows, summary = evaluate_policy(pool, inputs, 'MoE_trial_' + str(index), jobs, args.device, journal=journal)
                actual = inputs.model.router.parameter_vector().tolist()
                record = dict(trial=index, config_sha256=sha, previous_result_sha256=t.tree_hash(records[-1]) if records else sha,
                    parameters=parameters, applied_parameters=actual, beta=actual[:3], theta=actual[3:6], tau=actual[6:],
                    optimizer_state=optimizer_state, summary=summary, frozen_identity=inputs.identity,
                    validation_manifest_sha256=t.hash_file(output / 'validation_seed_manifest.json'),
                    episode_csv=(attempt / 'episodes.csv').relative_to(output).as_posix(), episode_csv_sha256=t.hash_file(attempt / 'episodes.csv'))
                guard(inputs.model, inputs.identity, inputs.hashes)
                write_json(attempt.parent / 'result.json', sealed(record))  # authoritative commit
                records.append(record)
                save_optimizer_state(output, config, records)
                print(f'[BO] trial={index + 1}/{config["trials"]} mean={summary["mean_reward"]:.6f} std={summary["std_reward"]:.6f}', flush=True)
            best = max(records, key=lambda r: r['summary']['mean_reward'])
            inputs.model.router.set_parameters(best['parameters'])
            guard(inputs.model, inputs.identity, inputs.hashes)
            payload = sealed(dict(kind='frozen_flow20_router', config=config, config_sha256=sha, frozen_identity=inputs.identity,
                selected_trial=best['trial'], selected_result_sha256=t.tree_hash(best), validation_summary=best['summary'],
                router_state_dict=t.cpu_state(inputs.model.router), selection_uses_validation_only=True))
            checkpoint = output / 'selected_router.pt'
            if checkpoint.exists():
                stored = torch.load(checkpoint, map_location='cpu', weights_only=True)
                unseal(stored)
                require(stored['payload_sha256'] == payload['payload_sha256'], 'Existing selected router differs.')
            else:
                t.atomic_save(checkpoint, payload)
            controls['MoE_default'] = records[0]['summary']
            completed = sealed(dict(config_sha256=sha, selected_trial=best['trial'],
                selected_checkpoint_sha256=t.hash_file(checkpoint), completed_result_sha256=[t.tree_hash(r) for r in records],
                validation_controls=controls, frozen_identity=inputs.identity, final_test_run=False))
            if (output / 'complete.json').exists():
                require(read_json(output / 'complete.json') == completed, 'Existing BO completion differs.')
            else:
                write_json(output / 'complete.json', completed)
            return records
    finally:
        pool.close()
        guard(inputs.model, inputs.identity, inputs.hashes)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run-optimization', action='store_true')
    mode.add_argument('--check-pipeline', action='store_true')
    parser.add_argument('--train-dir', type=Path, default=DEFAULT_TRAIN)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--validation-seed-start', type=int)
    parser.add_argument('--test-seed-start', type=int)
    parser.add_argument('--bo-trials', type=int, default=20)
    parser.add_argument('--validation-episodes', type=int, default=2000)
    parser.add_argument('--bo-initial-points', type=int, default=5)
    parser.add_argument('--bo-candidates', type=int, default=512)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-trials', type=int)
    args = parser.parse_args()
    if args.check_pipeline:
        args.bo_trials, args.validation_episodes, args.bo_initial_points, args.bo_candidates = 4, 4, 2, 16
    default = (1500000000, 1510000000) if args.check_pipeline else (300000000, 310000000)
    args.validation_seed_start = default[0] if args.validation_seed_start is None else args.validation_seed_start
    args.test_seed_start = default[1] if args.test_seed_start is None else args.test_seed_start
    require(args.workers > 0 and 0 <= args.seed < 100000 and args.validation_episodes >= 2
            and args.validation_episodes <= CAPACITY and 2 <= args.bo_initial_points <= args.bo_trials and args.bo_candidates > 0, 'Invalid BO settings.')
    require(args.stop_after_trials is None or 1 <= args.stop_after_trials <= args.bo_trials, 'Invalid operational stop.')
    if args.check_pipeline:
        require(all(abs(start - proposed) >= CAPACITY for start in (args.validation_seed_start, args.test_seed_start)
                    for proposed in (300000000, 310000000)), 'Smoke cannot consume research seed blocks.')
    return args


if __name__ == '__main__':
    run_optimization(parse_args())
