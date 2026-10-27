"""Read-only evaluation of the validation-selected Flow/20 Generalists L and I.

Only this standalone file is needed. The trainer and native simulator/model are
imported, never edited. No training, optimizer, specialist, router or BO is run.

Start with --audit-only, --self-test and --smoke-test (each needs a NEW output
directory). --run-evaluation is a separate explicit operation, after agreeing the
test protocol. Seed history defaults to unverified; local absence of records is
never evidence that seeds were unseen outside the audited directories.
Tests live in this file to avoid changing any existing source or test file.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import io
import json
import math
import random
import re
import sys
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import train_regime_moe_market_v6 as v6

ROOT = Path(__file__).resolve().parent
VERSION = 1
TEST_EPISODES = 10000
TEST_BATCH = 1000
INFERENCE_BATCH = 128
CANDIDATES = (6000000, 30000000, 60000000)
SMOKE_SEEDS = tuple(range(90000001, 90000005))
ACTION_NAMES = ('market', 'limit_1', 'limit_2', 'limit_3', 'limit_4',
                'limit_5', 'inactive', 'limit_total')
INIT_DIFFERENCES = {'generalist_network_init', 'initialization_gains',
                    'initialization_implementation'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    # Output directory is exclusively created; individual files also never replace.
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path, rows):
    require(bool(rows), 'Cannot write an empty episode table.')
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def freeze_check(model, expected):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            'Evaluation expert is not frozen.')
    require(v6.state_fingerprint(model) == expected, 'Frozen expert tensors changed.')


def load_generalist(path, base, device, expected_mode):
    """Load the exported selected state, with all adjacent provenance checks."""
    path = Path(path).resolve()
    directory = path.parent
    paths = dict(checkpoint=path, run_config=directory.parent/'run_config.json',
                 complete=directory/'complete.json', selected=directory/'generalist'/'selected.pt',
                 stage=directory/'generalist'/'stage_complete.json',
                 normalizer=directory/'generalist'/'normalizer.pt')
    require(all(p.is_file() for p in paths.values()), 'Missing Generalist provenance artifacts: '+str(directory))
    hashes = {str(p): v6.file_hash(p) for p in paths.values()}
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    require(isinstance(payload, dict) and payload.get('checkpoint_kind') == 'generalist'
            and payload.get('format_version') == 1, 'Expected an exported V6 Generalist checkpoint.')
    require(payload.get('architecture') == dict(observation_dim=67, action_dim=7, hidden_dim=128),
            'Expected full-observation Flow/20, seven actions and native 2x128 networks.')
    config = payload['training_config']
    run = read_json(paths['run_config'])
    fingerprint = v6.configuration_fingerprint(config)
    require(config == run.get('config') and fingerprint == payload.get('config_sha256')
            == run.get('config_sha256'), 'Checkpoint/run_config fingerprint mismatch.')
    expected = dict(version=6, target_market='flow', lots=[20], training_scope='generalist',
                    run_kind='generalist_training', terminal_time=150, time_delta=15,
                    drop_feature=None, forced_liquidation=True, gamma=1.,
                    generalist_network_init=expected_mode, generalist_updates=400,
                    batch_trajectories=1280, evaluation_mode='deterministic')
    for key, value in expected.items():
        require(key in config and config[key] == value, 'Incompatible training setting: '+key)
    require(payload.get('source_sha256') == config.get('source_sha256')
            and payload.get('runner_sha256') == config.get('runner_sha256'), 'Conflicting source metadata.')
    sources = config['source_sha256']
    required_sources = set(base.runtime_metadata()['source_sha256'])
    require(set(sources) == required_sources, 'Native source hash coverage differs from V6.')
    for relative, digest in sources.items():
        native_path = (base.PROJECT_ROOT/relative).resolve()
        require(native_path.is_relative_to(base.PROJECT_ROOT) and native_path.is_file()
                and v6.file_hash(native_path) == digest, 'Native source mismatch: '+relative)
        hashes[str(native_path)] = digest
    runner = Path(v6.__file__).resolve()
    require(runner == base.PROJECT_ROOT/'train_regime_moe_market_v6.py'
            and v6.file_hash(runner) == config['runner_sha256'], 'Trainer source hash mismatch.')
    hashes[str(runner)] = config['runner_sha256']
    stats, complete = payload['training_stats'], read_json(paths['complete'])
    require(stats == read_json(paths['stage']), 'Selected-stage statistics mismatch.')
    require(stats.get('training_complete') is True and stats.get('stage') == 'generalist'
            and stats.get('num_lots') == 20 and stats.get('optimizer_updates') == 400
            and stats.get('episodes') == 512000 and 0 <= stats.get('selected_update', -1) <= 400
            and stats.get('validation_evaluation_mode') == 'deterministic'
            and math.isfinite(stats.get('best_validation_mean', float('nan'))), 'Incomplete/invalid selected stage.')
    require(stats.get('provenance') == dict(schema=1, config_sha256=fingerprint, stage='generalist',
                                          num_lots=20, parent_generalist_sha256=None), 'Stage provenance mismatch.')
    require(complete.get('status') == 'complete' and complete.get('training_scope') == 'generalist'
            and complete.get('config_sha256') == fingerprint and complete.get('optimizer_updates') == 400
            and complete.get('episodes') == 512000 and complete.get('selected_update') == stats['selected_update']
            and complete.get('checkpoint_sha256') == hashes[str(path)], 'Completion/checkpoint checksum mismatch.')
    state = payload['model_state_dict']
    require(isinstance(state, dict) and all(isinstance(t, torch.Tensor) and torch.isfinite(t).all()
                                           for t in state.values()), 'Non-finite/invalid model tensors.')
    require(v6.tensor_state_fingerprint(state) == payload.get('expert_sha256'), 'Expert fingerprint mismatch.')
    require(v6.file_hash(paths['selected']) == stats['selected_sha256'], 'Selected file checksum mismatch.')
    selected = torch.load(str(paths['selected']), map_location='cpu', weights_only=True)
    require(v6.tensor_state_fingerprint(selected) == payload['expert_sha256'], 'Export is not the selected expert.')
    require(v6.file_hash(paths['normalizer']) == stats['normalizer_sha256'], 'Normalizer file checksum mismatch.')
    normalizer = torch.load(str(paths['normalizer']), map_location='cpu', weights_only=True)
    require(v6.tensor_state_fingerprint(normalizer) == v6.tensor_state_fingerprint(payload['normalizer_state_dict']),
            'Normalizer export mismatch.')
    # This is the native wrapper. Strict loading replaces every initialized tensor.
    # Normalizer is audited above but never applied to expert observations.
    model = base.LogisticNormalExpert(**payload['architecture'])
    model.load_state_dict(state, strict=True)
    require((model.action_std > 0).all().item(), 'Invalid Normal scale buffer.')
    model.to(device).eval().requires_grad_(False)
    freeze_check(model, payload['expert_sha256'])
    info = dict(checkpoint=str(path), checkpoint_sha256=hashes[str(path)],
                expert_sha256=payload['expert_sha256'], training_config=config,
                config_sha256=fingerprint, training_stats=stats,
                checkpoint_selection=payload['checkpoint_selection'], training_runtime=payload['runtime'],
                checked_artifacts=hashes)
    check_unchanged(hashes)
    return model, info


def check_unchanged(hashes):
    for name, digest in hashes.items():
        require(v6.file_hash(name) == digest, 'Input artifact/source changed: '+name)


def check_pair(left, right):
    differences = {key for key in set(left) | set(right) if left.get(key) != right.get(key)}
    require(differences == INIT_DIFFERENCES, 'L/I differ beyond the gains ablation: '+str(sorted(differences)))
    return sorted(differences)


def audit_seed_history(roots, starts=CANDIDATES, episodes=TEST_EPISODES, exclude=()):
    """Inventory local evidence, including archives, without inferring unseen history.

    Observed episode seeds, configured intervals and source references are separate.
    Safe-loading failures are coverage gaps, never silently treated as clean files.
    The report intentionally remains globally UNVERIFIED even with no local hits.
    """
    roots = sorted({Path(p).resolve() for p in roots})
    excluded = [Path(p).resolve() for p in exclude]
    inventory, evidence, gaps = [], [], []
    references, seen_paths = [], set()
    configurations, stages = {}, []
    def interval(source, kind, start, end, context):
        if isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer)) and end >= start:
            evidence.append(dict(source=source, kind=kind, seed_start=int(start), seed_end=int(end),
                                 context=re.sub(r'/\d+(?=/|$)', '/*', context)))
    def values(source, kind, seeds, context):
        seeds = sorted({int(s) for s in seeds})
        if not seeds:
            return
        start = previous = seeds[0]
        for seed in seeds[1:]:
            if seed != previous+1:
                interval(source, kind, start, previous, context);start = seed
            previous = seed
        interval(source, kind, start, previous, context)
    def numeric(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    def walk(obj, source, context='root'):
        if isinstance(obj, dict):
            # These records contain proposed intervals, not observations.
            if obj.get('audit_schema') == 'generalist_seed_history_v1':
                return
            if isinstance(obj.get('seed_offsets'), dict) and numeric(obj.get('seed')):
                configurations[v6.configuration_fingerprint(obj)] = obj
            if obj.get('stage') in ('generalist', 'favorable', 'adverse') and numeric(obj.get('episodes')):
                stages.append((source, obj))
            first = obj.get('seed_start', obj.get('validation_seed_start'))
            if numeric(first):
                count = next((obj[k] for k in ('episodes', 'count', 'test_episodes', 'validation_episodes',
                                             'episodes_per_case_per_policy') if numeric(obj.get(k))), None)
                end = obj.get('seed_end', first+count-1 if count is not None else first)
                interval(source, 'configured_interval', first, end, context)
                if count is None and 'seed_end' not in obj:
                    gaps.append(dict(source=source, reason='Seed start with unknown extent: '+context))
            for key in ('seed', 'episode_seed', 'environment_seed', 'test_seed', 'eval_seed'):
                if numeric(obj.get(key)):
                    observed = any(k in obj for k in ('reward', 'remaining_volume', 'start_signals', 'initial_signals'))
                    interval(source, 'observed_episode' if observed else 'configured_seed', obj[key], obj[key], context+'/'+key)
            if isinstance(obj.get('seeds'), (list, np.ndarray)):
                values(source, 'observed_seed_array', [s for s in obj['seeds'] if numeric(s)], context+'/seeds')
            if numeric(obj.get('seed')) and isinstance(obj.get('seed_offsets'), dict):
                for name, offset in obj['seed_offsets'].items():
                    if not numeric(offset):
                        continue
                    if name.startswith('train_'):
                        count = obj.get('generalist_updates', 0) if name == 'train_G' else obj.get('specialist_updates', 0)
                        count *= obj.get('batch_trajectories', obj.get('num_envs', 128)*obj.get('trajectories_per_env', 10))
                    elif name.startswith('expert_'):
                        count = obj.get('validation_episodes', 1)
                    elif name.startswith('test_'):
                        count = obj.get('test_episodes', 10000)
                    elif name == 'router_validation':
                        count = obj.get('bo_validation_episodes', 1)
                    else:
                        count = obj.get('specialization_episodes', 1)
                    interval(source, 'configured_or_reserved', obj['seed']+offset,
                             obj['seed']+offset+max(1, count)-1, context+'/seed_offsets/'+name)
            for key, value in obj.items():
                # Audit/test CLI defaults are proposals, not simulator seed use.
                # Keep their inherited training configs auditable below policies.
                if key == 'arguments' and 'evaluator_version' in obj and not value.get('run_evaluation'):
                    continue
                if not isinstance(value, torch.Tensor):
                    walk(value, source, context+'/'+str(key))
        elif isinstance(obj, (list, tuple)):
            for index, value in enumerate(obj):
                if isinstance(value, (dict, list, tuple)):
                    walk(value, source, context+'/'+str(index))
    def parse_csv(text, source):
        grouped = {}
        for row in csv.DictReader(io.StringIO(text)):
            for key in ('seed', 'episode_seed', 'environment_seed', 'seed_start', 'seed_end'):
                value = row.get(key, '')
                if re.fullmatch(r'\d+', value or ''):
                    grouped.setdefault(key, []).append(int(value))
        for key, seeds in grouped.items():
            values(source, 'observed_episode' if key in ('seed', 'episode_seed', 'environment_seed')
                   else 'configured_seed', seeds, 'csv/'+key)
    def parse_text(text, source, suffix):
        if suffix == '.json':
            walk(json.loads(text), source)
        elif suffix == '.csv':
            parse_csv(text, source)
        # References are not evidence of execution, and numerical reward substrings
        # are not seeds. This also covers formulas in notebooks, scripts and logs.
        for number, line in enumerate(text.splitlines() if suffix not in ('.json', '.csv') else (), 1):
            if 'seed' not in line.lower():
                continue
            literals = [int(s.replace('_', '')) for s in re.findall(r'(?<![\w.])\d[\d_]*(?![\w.])', line)]
            relevant = [s for s in literals if s >= 1000000]
            if relevant:
                references.append(dict(source=source, line=number, seed_literals=relevant, text=line.strip()[:500]))
    def parse_npz(stream, source):
        with np.load(stream, allow_pickle=False) as arrays:
            for key in arrays.files:
                if 'seed' in key.lower():
                    data = arrays[key]
                    require(np.issubdtype(data.dtype, np.integer), 'Noninteger seed array: '+source)
                    values(source, 'observed_seed_array', data.ravel(), key)
    suffixes = {'.json', '.csv', '.py', '.sh', '.ps1', '.md', '.txt', '.log', '.ipynb', '.toml', '.yaml', '.yml'}
    for root in roots:
        require(root.is_dir(), 'Missing audit root: '+str(root))
        for path in sorted(root.rglob('*')):
            if not path.is_file() or any(p in ('.git', '__pycache__', '.venv', 'node_modules') for p in path.parts):
                continue
            resolved = path.resolve()
            if resolved in seen_paths or any(resolved.is_relative_to(p) for p in excluded):
                continue
            seen_paths.add(resolved)
            source, suffix = str(resolved), path.suffix.lower()
            inventory.append(dict(path=source, bytes=path.stat().st_size, sha256=v6.file_hash(path)))
            try:
                if suffix in suffixes or path.name == '.gitignore':
                    parse_text(path.read_text(encoding='utf-8-sig'), source, suffix)
                elif suffix == '.npz':
                    parse_npz(path, source)
                elif suffix in ('.pt', '.pth'):
                    walk(torch.load(str(path), map_location='cpu', weights_only=True), source)
                elif suffix == '.zip':
                    with zipfile.ZipFile(path) as archive:
                        for member in archive.infolist():
                            if member.is_dir():
                                continue
                            inner = source+'!'+member.filename
                            ext = Path(member.filename).suffix.lower()
                            if member.file_size > 64*1024*1024:
                                gaps.append(dict(source=inner, reason='Archive member exceeds 64 MiB audit limit.'))
                            elif ext in suffixes:
                                parse_text(archive.read(member).decode('utf-8-sig'), inner, ext)
                            elif ext == '.npz':
                                parse_npz(io.BytesIO(archive.read(member)), inner)
                            else:
                                gaps.append(dict(source=inner, reason='Unparsed archive member.'))
                elif suffix not in ('.lock', '.png', '.jpg', '.pdf', '.npy'):
                    gaps.append(dict(source=source, reason='Unparsed file type.'))
            except Exception as exc:
                gaps.append(dict(source=source, reason=type(exc).__name__+': '+str(exc)[:350]))
    for source, stage in stages:
        cfg = configurations.get(stage.get('provenance', {}).get('config_sha256'))
        if cfg is None:
            continue
        name = stage['stage']
        first = cfg['seed']+cfg['seed_offsets']['train_'+{'generalist':'G', 'favorable':'F', 'adverse':'A'}[name]]
        count = (stage.get('regime_candidate_cursor', 0) if name != 'generalist'
                 and cfg.get('target_market') != 'strategic' else stage['episodes'])
        if count:
            interval(source, 'observed_training_range', first, first+count-1,
                     'completed stage '+name+'; market='+str(cfg.get('target_market')))
    # Merge only overlapping/adjacent intervals with the same source and meaning.
    # Do not fill gaps in sparse observed seeds.
    grouped = {}
    for record in evidence:
        key = (record['source'], record['kind'], record['context'])
        grouped.setdefault(key, []).append((record['seed_start'], record['seed_end']))
    evidence = []
    for (source, kind, context), ranges in sorted(grouped.items()):
        merged = []
        for first, last in sorted(ranges):
            if merged and first <= merged[-1][1]+1:
                merged[-1][1] = max(merged[-1][1], last)
            else:
                merged.append([first, last])
        for first, last in merged:
            interval(source, kind, first, last, context)
    candidates = []
    for start in sorted(set(starts)):
        end = start+episodes-1
        hits = [e for e in evidence if e['seed_start'] <= end and start <= e['seed_end']]
        refs = [r for r in references if any(start <= value <= end for value in r['seed_literals'])]
        candidates.append(dict(seed_start=start, seed_end=end, local_interval_hits=hits,
                               source_references=refs, local_status='overlap_or_reservation_found' if hits else 'no_local_interval_hit',
                               global_history='unverified'))
    return dict(audit_schema='generalist_seed_history_v1', audited_at_utc=datetime.now(timezone.utc).isoformat(),
                roots=[str(p) for p in roots], excluded=[str(p) for p in excluded],
                inventory=inventory, evidence=evidence, source_references=references, coverage_gaps=gaps,
                candidates=candidates, global_history='unverified',
                limitations=['Only available local files are audited; missing/deleted/external runs and human use are unknown.',
                             'Configured/reserved ranges do not prove execution. Source references do not prove seed use.',
                             'Safe-load failures are not opened with unsafe pickle; adjacent configs remain available.',
                             'Specialist rejection sampling may exceed configured accepted-episode seed ranges.'])


def validate_seed_protocol(start, episodes, infos, audit, usage, history_note):
    require(episodes == TEST_EPISODES, 'Research evaluation requires exactly 10000 paired episodes.')
    require(0 <= start <= 2**32-episodes, 'Environment seeds must fit unsigned 32-bit integers.')
    end = start+episodes-1
    for info in infos:
        cfg, stats = info['training_config'], info['training_stats']
        training_start = cfg['seed']+cfg['seed_offsets']['train_G']
        selection_start = cfg['seed']+cfg['seed_offsets']['expert_G_selection']
        for name, first, count in (('training', training_start, stats['episodes']),
                                   ('validation', selection_start, cfg['validation_episodes'])):
            require(end < first or start > first+count-1, 'Test block overlaps '+name+' seeds.')
    candidate = next(c for c in audit['candidates'] if c['seed_start'] == start)
    observed = [e for e in candidate['local_interval_hits'] if e['kind'].startswith('observed')]
    require(not observed or usage == 'historical', 'Previously observed episode seeds require --seed-usage historical.')
    if usage == 'confirmatory':
        require(bool(history_note.strip()), 'Confirmatory status requires an explicit external seed-history statement.')
        require(not candidate['local_interval_hits'], 'Confirmatory seeds collide with locally configured/observed ranges.')
        # This is a recorded human declaration, not a machine-certified fact.
    return dict(seed_start=start, seed_end=end, episodes=episodes, requested_usage=usage,
                local_candidate=candidate, external_history_statement=history_note,
                status_basis='human declaration plus local checks' if usage == 'confirmatory' else usage,
                machine_certifies_globally_unseen=False)


@contextmanager
def isolated_rng():
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
        if state['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


class ActionStatistics:
    """Statistics of intended simplex fractions, not rounded/executed volumes."""
    def __init__(self):
        self.count = 0
        self.total = np.zeros(8, dtype=np.float64)
        self.square = np.zeros(8, dtype=np.float64)

    def add(self, actions):
        data = actions.detach().cpu().numpy().astype(np.float64)
        require(data.ndim == 2 and data.shape[1] == 7 and np.isfinite(data).all()
                and (data >= 0).all() and np.allclose(data.sum(-1), 1., atol=1e-6), 'Invalid evaluation actions.')
        data = np.column_stack((data, data[:, 1:6].sum(-1)))
        self.count += len(data);self.total += data.sum(0);self.square += np.square(data).sum(0)

    def summary(self, rows):
        require(self.count == sum(r['steps'] for r in rows) and self.count > 0, 'Action/transition counts differ.')
        episode = np.asarray([r['mean_action'] for r in rows], dtype=np.float64)
        episode = np.column_stack((episode, episode[:, 1:6].sum(-1)))
        mean = self.total/self.count
        variance = np.maximum(0., (self.square-self.total*self.total/self.count)/max(1, self.count-1))
        return dict(semantics='intended action fractions; excludes rounding, actual fills and forced-liquidation orders',
                    transitions=self.count, episodes=len(rows), standard_deviation_ddof=1,
                    allocations={name:dict(mean_episode_weighted=float(episode[:, i].mean()),
                                          std_episode_means=float(episode[:, i].std(ddof=1)),
                                          mean_decision_weighted=float(mean[i]), std_decision_weighted=float(math.sqrt(variance[i])))
                                 for i, name in enumerate(ACTION_NAMES)})


def expert_infer(model, allocations=None):
    def infer(states, signals):
        actions = model.sample(states, deterministic=True)[0]
        if allocations is not None:
            allocations.add(actions)
        return actions, None
    return infer


def evaluate_jobs(pool, infer, jobs, device):
    """Exact batching and policy-RNG isolation of V6 execute().evaluate()."""
    rows = []
    with isolated_rng():
        for start in range(0, len(jobs), INFERENCE_BATCH):
            chunk = jobs[start:start+INFERENCE_BATCH]
            policy_seed = 50000000+int(chunk[0][1])
            torch.manual_seed(policy_seed)
            part = v6.rollout_jobs(pool, infer, chunk, device)
            for row in part:
                row['policy_rng_batch_seed'] = policy_seed
            rows.extend(part)
    return rows


def evaluate_policy(pool, model, seeds, device, directory=None, input_hashes=None):
    expected = v6.state_fingerprint(model)
    freeze_check(model, expected)
    allocations, rows = ActionStatistics(), []
    for start in range(0, len(seeds), TEST_BATCH):
        if input_hashes:
            check_unchanged(input_hashes)
        chunk = seeds[start:start+TEST_BATCH]
        part = evaluate_jobs(pool, expert_infer(model, allocations), [('flow', s, None) for s in chunk], device)
        require([r['seed'] for r in part] == list(chunk), 'Episode count/order differs from seed manifest.')
        require(all(r['market'] == 'flow' and r['remaining_volume'] == 0 and math.isfinite(r['reward'])
                    and r['reward'] == r['discounted_return'] and 1 <= r['steps'] <= 10 for r in part),
                'Invalid/incomplete Flow evaluation episode.')
        if directory is not None:
            write_json(directory/f'batch_{start:06d}.json', dict(rows=part))
        rows.extend(part)
        print(f'[deterministic evaluation] {len(rows)}/{len(seeds)}', flush=True)
    freeze_check(model, expected)
    return rows, allocations.summary(rows)


def reward_summary(rows):
    rewards = np.asarray([r['reward'] for r in rows], dtype=np.float64)
    require(len(rewards) >= 2 and np.isfinite(rewards).all(), 'Need at least two finite episode rewards.')
    return dict(episodes=len(rewards), mean_reward=float(rewards.mean()), std_reward=float(rewards.std(ddof=1)),
                standard_error=float(rewards.std(ddof=1)/math.sqrt(len(rewards))), standard_deviation_ddof=1)


def paired_statistics(left, right, bootstrap_seed, replicates=10000):
    seeds = [r['seed'] for r in left]
    require(seeds == [r['seed'] for r in right] and len(seeds) == len(set(seeds)), 'Unpaired/duplicate episode seeds.')
    require(len(seeds) >= 2 and replicates >= 100, 'Insufficient episodes/bootstrap replicates.')
    l = np.asarray([r['reward'] for r in left], dtype=np.float64)
    i = np.asarray([r['reward'] for r in right], dtype=np.float64)
    difference = i-l
    require(np.isfinite(difference).all(), 'Non-finite paired rewards.')
    rng = np.random.default_rng(bootstrap_seed)  # independent of policy/simulator RNG
    means = np.empty(replicates)
    for start in range(0, replicates, 128):
        indices = rng.integers(0, len(seeds), size=(min(128, replicates-start), len(seeds)))
        means[start:start+len(indices)] = difference[indices].mean(axis=1)
    tolerance = 1e-12
    result = dict(episodes=len(seeds), difference_definition='I minus L', mean_difference=float(difference.mean()),
                  std_difference=float(difference.std(ddof=1)), paired_bootstrap_ci95=np.quantile(means, [.025, .975]).tolist(),
                  bootstrap=dict(method='paired episode percentile bootstrap', replicates=replicates, seed=bootstrap_seed,
                                 numpy_quantile_method='linear'),
                  i_win_rate=float((difference > tolerance).mean()), l_win_rate=float((difference < -tolerance).mean()),
                  tie_rate=float((np.abs(difference) <= tolerance).mean()), tie_absolute_tolerance=tolerance,
                  inference_scope='conditional on these two selected checkpoints and their shared training seed; not training-seed uncertainty')
    paired = [dict(seed=s, reward_L=float(a), reward_I=float(b), difference_I_minus_L=float(b-a))
              for s, a, b in zip(seeds, l, i)]
    return result, paired


def v6_evaluation_oracle(device):
    """TEST ONLY: compile the actual nested V6 functions, not a copied oracle."""
    module = ast.parse(Path(v6.__file__).read_text(encoding='utf-8'))
    execute = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    names = {'rng', 'restore', 'isolated_rng', 'expert_infer', 'evaluate', 'summary'}
    functions = [copy.deepcopy(n) for n in execute.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in functions} == names, 'V6 deterministic test oracle structure changed.')
    scope = dict(torch=torch, np=np, random=random, contextmanager=contextmanager, math=math,
                 device=device, rollout_jobs=v6.rollout_jobs)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(v6.__file__), 'exec'), scope)
    return SimpleNamespace(**scope)


def run_unit_tests(models, infos, base, output):
    """No simulator episodes; all fixtures are temporary, never existing artifacts."""
    class EvaluatorTests(unittest.TestCase):
        def test_selected_checkpoint_strict_frozen(self):
            for model, info in zip(models, infos):
                freeze_check(model, info['expert_sha256'])
                self.assertEqual(info['training_stats']['optimizer_updates'], 400)
        def test_deterministic_actions_and_rng(self):
            observations = torch.linspace(-1., 1., 4*67).reshape(4, 67).to(next(models[0].parameters()).device)
            for model in models:
                before = torch.get_rng_state().clone()
                cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                with torch.no_grad():
                    actual = expert_infer(model)(observations, None)[0]
                    expected = model.deterministic_action(observations)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all()
                                                                                    if cuda_before else [])))
        def test_v6_batch_boundaries_and_rng_isolation(self):
            oracle = v6_evaluation_oracle('cpu')
            def fake(pool, infer, jobs, device):
                return [dict(seed=s, reward=float(torch.rand(()))) for market, s, direction in jobs]
            jobs = [('flow', 91000000+s, None) for s in range(1003)]
            before = torch.get_rng_state().clone()
            with patch.object(v6, 'rollout_jobs', side_effect=fake):
                actual = [r for j in range(0, len(jobs), TEST_BATCH)
                          for r in evaluate_jobs(None, None, jobs[j:j+TEST_BATCH], 'cpu')]
            oracle.evaluate.__globals__['rollout_jobs'] = fake
            expected = [r for j in range(0, len(jobs), TEST_BATCH)
                        for r in oracle.evaluate(None, None, jobs[j:j+TEST_BATCH])]
            self.assertEqual(actual, expected)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
        def test_paired_bootstrap_known_difference(self):
            left = [dict(seed=s, reward=float(s)) for s in range(6)]
            right = [dict(seed=s, reward=float(s)+2) for s in range(6)]
            stats, paired = paired_statistics(left, right, 27, 200)
            self.assertEqual(stats['paired_bootstrap_ci95'], [2., 2.])
            self.assertEqual(stats['mean_difference'], 2.)
            self.assertEqual(stats['i_win_rate'], 1.)
            self.assertEqual(len(paired), 6)
            self.assertEqual(paired_statistics(left, right, 27, 200)[0], stats)
            with self.assertRaises(ValueError):
                paired_statistics(left, right[::-1], 27)
        def test_ties_and_reference_bootstrap(self):
            left = [dict(seed=s, reward=0.) for s in range(4)]
            right = [dict(seed=s, reward=r) for s, r in enumerate((-1., 0., 1., 2.))]
            actual, _ = paired_statistics(left, right, 19, 257)
            rng = np.random.default_rng(19)
            samples = np.array([np.array([-1., 0., 1., 2.])[rng.integers(0, 4, 4)].mean() for _ in range(257)])
            np.testing.assert_array_equal(actual['paired_bootstrap_ci95'], np.quantile(samples, [.025, .975]))
            self.assertEqual(actual['i_win_rate'], .5);self.assertEqual(actual['tie_rate'], .25)
        def test_action_weighting(self):
            actions = ActionStatistics()
            actions.add(torch.tensor([[1., 0, 0, 0, 0, 0, 0], [0., 1, 0, 0, 0, 0, 0], [0., 1, 0, 0, 0, 0, 0]]))
            rows = [dict(steps=1, mean_action=[1., 0, 0, 0, 0, 0, 0]), dict(steps=2, mean_action=[0., 1, 0, 0, 0, 0, 0])]
            stats = actions.summary(rows)['allocations']
            self.assertEqual(stats['market']['mean_episode_weighted'], .5)
            self.assertEqual(stats['market']['mean_decision_weighted'], 1/3)
            self.assertEqual(stats['limit_total']['mean_decision_weighted'], 2/3)
        def test_pair_configuration_rejection(self):
            self.assertEqual(set(check_pair(infos[0]['training_config'], infos[1]['training_config'])), INIT_DIFFERENCES)
            bad = copy.deepcopy(infos[1]['training_config']);bad['learning_rate'] *= 2
            with self.assertRaises(ValueError):
                check_pair(infos[0]['training_config'], bad)
        def test_loader_rejects_source_config_mode_and_tampering(self):
            original = torch.load(infos[0]['checkpoint'], map_location='cpu', weights_only=True)
            with tempfile.TemporaryDirectory(prefix='g_eval_loader_') as temp:
                run = Path(temp)/'run';directory = run/'flow_lots_20';stage = directory/'generalist'
                stage.mkdir(parents=True)
                import shutil
                src = Path(infos[0]['checkpoint']).parent
                for name in ('complete.json', 'generalist/selected.pt', 'generalist/normalizer.pt', 'generalist/stage_complete.json'):
                    shutil.copyfile(src/name, directory/name)
                shutil.copyfile(src.parent/'run_config.json', run/'run_config.json')
                checkpoint = directory/'generalist_checkpoint.pt'
                def store(payload):
                    torch.save(payload, checkpoint)
                    complete = read_json(directory/'complete.json');complete['checkpoint_sha256'] = v6.file_hash(checkpoint)
                    (directory/'complete.json').write_text(json.dumps(complete), encoding='utf-8')
                def rebind(payload):
                    payload['config_sha256'] = v6.configuration_fingerprint(payload['training_config'])
                    (run/'run_config.json').write_text(json.dumps(dict(config=payload['training_config'],
                                                                      config_sha256=payload['config_sha256'])), encoding='utf-8')
                    store(payload)
                store(original)
                load_generalist(checkpoint, base, 'cpu', 'legacy')
                with self.assertRaises(ValueError):
                    load_generalist(checkpoint, base, 'cpu', 'rlte-gains')
                bad = copy.deepcopy(original);bad['model_state_dict']['actor_mean.4.bias'][0] += 1
                store(bad)
                with self.assertRaises(ValueError):load_generalist(checkpoint, base, 'cpu', 'legacy')
                bad = copy.deepcopy(original);bad['training_config']['learning_rate'] *= 2;store(bad)
                with self.assertRaises(ValueError):load_generalist(checkpoint, base, 'cpu', 'legacy')
                bad = copy.deepcopy(original);bad['runner_sha256'] = '0'*64;bad['training_config']['runner_sha256'] = '0'*64;rebind(bad)
                with self.assertRaises(ValueError):load_generalist(checkpoint, base, 'cpu', 'legacy')
                bad = copy.deepcopy(original);key = next(iter(bad['source_sha256']))
                bad['source_sha256'][key] = '0'*64;bad['training_config']['source_sha256'][key] = '0'*64;rebind(bad)
                with self.assertRaises(ValueError):load_generalist(checkpoint, base, 'cpu', 'legacy')
        def test_audit_archive_csv_npz_and_conservative_status(self):
            with tempfile.TemporaryDirectory(prefix='g_eval_seeds_') as temp:
                root = Path(temp)
                write_json(root/'config.json', dict(seed_start=130000000, episodes=4))
                (root/'episodes.csv').write_text('seed,reward\n160000000,1\n160000001,0\n', encoding='utf-8')
                np.savez(root/'seeds.npz', seeds=np.array([190000001, 190000002]))
                with zipfile.ZipFile(root/'archive.zip', 'w') as archive:
                    archive.writestr('manifest.json', json.dumps(dict(seed_start=190000010, seed_end=190000012)))
                report = audit_seed_history([root], starts=(130000000, 160000000, 190000000))
                self.assertEqual(len(report['inventory']), 4)
                self.assertEqual(report['global_history'], 'unverified')
                self.assertTrue(all(c['local_interval_hits'] for c in report['candidates']))
        def test_seed_overlap_and_provenance_rejection(self):
            audit = dict(candidates=[dict(seed_start=130000000, local_interval_hits=[])])
            protocol = validate_seed_protocol(130000000, 10000, infos, audit, 'unverified', '')
            self.assertFalse(protocol['machine_certifies_globally_unseen'])
            with self.assertRaises(ValueError):validate_seed_protocol(130000000, 10000, infos, audit, 'confirmatory', '')
            for start in (10000000, 5000000):
                with self.assertRaises(ValueError):validate_seed_protocol(start, 10000, infos, audit, 'unverified', '')
        def test_seed_audit_does_not_treat_technical_defaults_as_observed(self):
            with tempfile.TemporaryDirectory(prefix='g_eval_audit_') as temp:
                write_json(Path(temp)/'evaluation_config.json', dict(evaluator_version=1,
                    arguments=dict(run_evaluation=False, seed_start=130000000, episodes=10000)))
                report = audit_seed_history([temp], starts=(130000000,))
                self.assertEqual(report['candidates'][0]['local_interval_hits'], [])
        def test_csv_export_roundtrip(self):
            rows = [dict(seed=130000000+i, reward=r, mean_action=[1., 0, 0, 0, 0, 0, 0])
                    for i, r in enumerate((-1., 0., 1.))]
            with tempfile.TemporaryDirectory(prefix='g_eval_csv_') as temp:
                path = Path(temp)/'episodes.csv';write_csv(path, rows)
                with path.open(newline='', encoding='utf-8') as stream:
                    actual = list(csv.DictReader(stream))
                self.assertEqual([int(r['seed']) for r in actual], [r['seed'] for r in rows])
                self.assertEqual([float(r['reward']) for r in actual], [-1., 0., 1.])
                self.assertEqual(json.loads(actual[0]['mean_action']), rows[0]['mean_action'])
        def test_no_overwrite(self):
            with tempfile.TemporaryDirectory(prefix='g_eval_output_') as temp:
                p = Path(temp)/'test.json';write_json(p, dict(value=1))
                with self.assertRaises(FileExistsError):write_json(p, dict(value=2))
                self.assertEqual(read_json(p), dict(value=1))
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EvaluatorTests))
    report = dict(tests_run=result.testsRun, passed=result.wasSuccessful(),
                  failures=[dict(test=str(t), detail=msg) for t, msg in result.failures+result.errors])
    write_json(output/'unit_tests.json', report)
    require(result.wasSuccessful(), 'Evaluator unit tests failed.')
    return report


def run_smoke(models, infos, base, device, output, final_start):
    require(all(not start <= seed < start+TEST_EPISODES for start in set(CANDIDATES+(final_start,)) for seed in SMOKE_SEEDS),
            'Smoke seeds overlap a proposed final block.')
    oracle = v6_evaluation_oracle(device)
    pool = v6.CpuMarketPool(base.PROJECT_ROOT, 20, workers=2, allowed_market='flow')
    results = []
    try:
        for label, model, info in zip(('L', 'I'), models, infos):
            rows, allocations = evaluate_policy(pool, model, SMOKE_SEEDS, device)
            expected = oracle.evaluate(pool, oracle.expert_infer(model, deterministic=True),
                                       [('flow', seed, None) for seed in SMOKE_SEEDS])
            require(rows == expected, 'V6 deterministic rollout parity failed for '+label)
            require(reward_summary(rows) == dict(oracle.summary(expected), standard_deviation_ddof=1), 'V6 summary parity failed.')
            repeated, _ = evaluate_policy(pool, model, SMOKE_SEEDS, device)
            require(rows == repeated, 'Deterministic repeatability failed for '+label)
            for index, name in enumerate(ACTION_NAMES[:7]):
                weighted = sum(r['steps']*r['mean_action'][index] for r in rows)/sum(r['steps'] for r in rows)
                require(math.isclose(weighted, allocations['allocations'][name]['mean_decision_weighted'], abs_tol=1e-7),
                        'Action statistics differ from actual rollout rows.')
            freeze_check(model, info['expert_sha256'])
            results.append(dict(policy=label, episode_count=len(rows), exact_v6_row_parity=True,
                                repeated_rows_identical=True, zero_final_inventory=True, weights_unchanged=True))
    finally:
        pool.close()
    report = dict(passed=True, seeds=list(SMOKE_SEEDS), results=results, functional_check_only=True,
                  simulator_episodes=3*len(SMOKE_SEEDS)*len(models), final_test_episodes_run=0)
    write_json(output/'smoke_tests.json', report)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('audit-only', 'self-test', 'smoke-test', 'run-evaluation'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--checkpoint-l', type=Path, default=ROOT/'regime_market_runs/flow20_L_seed0/flow_lots_20/generalist_checkpoint.pt')
    parser.add_argument('--checkpoint-i', type=Path, default=ROOT/'regime_market_runs/flow20_I_seed0/flow_lots_20/generalist_checkpoint.pt')
    parser.add_argument('--output-dir', type=Path, required=True, help='Must not already exist.')
    parser.add_argument('--audit-root', action='append', type=Path, default=[], help='Additional local artifact/archive directories.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--episodes', type=int, default=TEST_EPISODES)
    parser.add_argument('--seed-start', type=int, default=60000000)
    parser.add_argument('--seed-usage', choices=('unverified', 'historical', 'confirmatory'), default='unverified')
    parser.add_argument('--seed-history-note', default='', help='External history declaration; required to request confirmatory status.')
    parser.add_argument('--protocol-note', default='', help='Record the agreed protocol; required for --run-evaluation.')
    parser.add_argument('--bootstrap-seed', type=int, default=20261026)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    return parser.parse_args()


def main():
    args = parse_args()
    require(args.workers > 0 and args.bootstrap_replicates >= 100 and args.bootstrap_seed >= 0, 'Invalid execution/statistics settings.')
    require(args.episodes == TEST_EPISODES, 'Final protocol fixes 10000 episodes; smoke uses its own four seeds.')
    require(args.device != 'cuda' or torch.cuda.is_available(), 'Requested CUDA is unavailable; no silent CPU fallback.')
    if args.run_evaluation:
        require(bool(args.protocol_note.strip()), '--run-evaluation requires an agreed --protocol-note.')
    output = args.output_dir.resolve()
    require(not output.exists(), 'Output directory already exists; choose a new path.')
    for checkpoint in (args.checkpoint_l, args.checkpoint_i):
        require(not output.is_relative_to(checkpoint.resolve().parent.parent), 'Keep evaluation outputs outside training run directories.')
    torch.set_num_threads(1)  # same parent inference setting as V6 main()
    base = v6.load_backend(ROOT)
    models, infos = [], []
    for path, mode in ((args.checkpoint_l, 'legacy'), (args.checkpoint_i, 'rlte-gains')):
        model, info = load_generalist(path, base, args.device, mode)
        models.append(model);infos.append(info)
    differences = check_pair(infos[0]['training_config'], infos[1]['training_config'])
    hashes = {k: v for info in infos for k, v in info['checked_artifacts'].items()}
    hashes[str(Path(__file__).resolve())] = v6.file_hash(__file__)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'evaluation_config.json', dict(evaluator_version=VERSION,
        started_at_utc=datetime.now(timezone.utc).isoformat(), arguments={k:str(v) if isinstance(v, Path)
        else [str(p) for p in v] if k == 'audit_root' else v for k, v in vars(args).items()},
        policies=dict(L=infos[0], I=infos[1]), permitted_scientific_config_differences=differences,
        market='flow', num_lots=20, inference_mode='deterministic', training=False,
        terminal_time=150, time_delta=15, drop_feature=None, gamma=1., forced_liquidation=True,
        test_batch=TEST_BATCH, inference_batch=INFERENCE_BATCH, runtime=base.runtime_metadata(),
        evaluator_sha256=v6.file_hash(__file__), trainer_sha256=v6.file_hash(v6.__file__),
        action_statistics_semantics='intended allocations, not executed lots', no_test_based_tuning=True))
    if args.self_test:
        result = run_unit_tests(models, infos, base, output)
    elif args.smoke_test:
        result = run_smoke(models, infos, base, args.device, output, args.seed_start)
    else:
        audit = audit_seed_history([ROOT]+args.audit_root, starts=CANDIDATES+(args.seed_start,), exclude=[output])
        write_json(output/'seed_provenance.json', audit)
        if args.audit_only:
            result = dict(mode='audit_only', inventory_files=len(audit['inventory']),
                          coverage_gaps=len(audit['coverage_gaps']), global_seed_history='unverified', episodes_run=0)
        else:
            protocol = validate_seed_protocol(args.seed_start, args.episodes, infos, audit, args.seed_usage, args.seed_history_note)
            seeds = list(range(args.seed_start, args.seed_start+args.episodes))
            write_json(output/'seed_manifest.json', dict(protocol=protocol, seeds=seeds))
            pool = v6.CpuMarketPool(ROOT, 20, args.workers, allowed_market='flow')
            rows = {}
            try:
                for label, model in zip(('L', 'I'), models):
                    directory = output/label;directory.mkdir()
                    rows[label], allocations = evaluate_policy(pool, model, seeds, args.device, directory, hashes)
                    write_csv(directory/'episodes.csv', rows[label])
                    write_json(directory/'summary.json', reward_summary(rows[label]))
                    write_json(directory/'action_allocations.json', allocations)
            finally:
                pool.close()
            comparison, paired = paired_statistics(rows['L'], rows['I'], args.bootstrap_seed, args.bootstrap_replicates)
            write_csv(output/'paired_rewards.csv', paired)
            write_json(output/'comparison.json', comparison)
            result = dict(mode='evaluation', episodes_per_policy=len(seeds), seed_usage=args.seed_usage,
                          comparison=comparison, protocol_note=args.protocol_note)
    for model, info in zip(models, infos):
        freeze_check(model, info['expert_sha256'])
    check_unchanged(hashes)
    write_json(output/'complete.json', dict(passed=True, result=result, all_inputs_and_weights_unchanged=True,
                                          input_sha256=hashes, finished_at_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(output_dir=str(output), result=result), indent=2), flush=True)


if __name__ == '__main__':
    main()
