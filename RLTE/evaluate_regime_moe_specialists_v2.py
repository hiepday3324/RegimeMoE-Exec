"""Frozen Flow20 F/A evaluation with conservative seed preflight.

Only this new file is used; pinned trainers, loaders and evaluator stay intact.
A selected seed manifest proves selection, not completed policy episodes. Both
selection and reservation collisions still block reuse. External history stays
unverified. Audit reports themselves are proposals, never execution evidence.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import evaluate_regime_moe_specialists as legacy

training = legacy.training
ROOT = training.ROOT
require = training.require
read_json = training.read_json
write_json = legacy.write_json
write_csv = legacy.write_csv
DEFAULT_TRAIN = ROOT / 'regime_market_runs/flow20_FA300_from_A1I_seed0'
CANDIDATE_STARTS = (280000000, 290000000)
SMOKE_STARTS = (1280000000, 1290000000)
LEGACY_SHA = 'a2580be88882dbc090328b7bf80d53729364c2cd50a451cbfc545f0eb0973264'
SEED_KEYS = ('seed', 'episode_seed', 'environment_seed', 'test_seed', 'eval_seed')
REWARD_KEYS = ('reward', 'reward_L', 'reward_I', 'reward_reference', 'reward_candidate',
               'reward_G', 'reward_F', 'reward_A', 'terminal_reward', 'episode_reward')


def integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def finite(value):
    try:
        return not isinstance(value, (bool, dict, list, tuple, torch.Tensor)) and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def candidate_blocks(config, favorable, adverse):
    blocks = {regime: dict(start=int(start), capacity=int(config['seed_plan']['test_' + regime]['capacity']))
              for regime, start in zip(training.REGIMES, (favorable, adverse))}
    for block in blocks.values():
        require(block['capacity'] > 0 and 0 <= block['start'] < block['start'] + block['capacity'] <= 2**32,
                'Candidate seed block exceeds uint32 bounds.')
    f, a = blocks.values()
    require(f['start'] + f['capacity'] <= a['start'] or a['start'] + a['capacity'] <= f['start'],
            'Favorable and adverse candidate blocks overlap.')
    return blocks


class SeedCollisionError(ValueError):
    def __init__(self, report):
        self.report = report
        hits = [dict(candidate=name, **hit) for name, item in report['candidates'].items() for hit in item['overlaps']]
        lines = ['Seed preflight rejected %d evidence intervals; no evaluation output was created.' % len(hits)]
        for hit in hits[:30]:
            lines.append('{candidate}: {seed_start}-{seed_end} [{evidence_type}] {source} ({context})'.format(**hit))
        if len(hits) > 30:
            lines.append('Additional intervals are in the audit report.')
        super().__init__('\n'.join(lines))


def audit_seed_history(roots, blocks, *, exclude=(), bound_config=None, g_info=None):
    """Audit real artifacts and archives without treating seed-only arrays as rewards.

    Keep exact contiguous runs for collisions (never fill sparse-seed gaps).
    Inventory every file, but skip parsing derived audit/integrity reports.
    Only candidate overlaps are retained; large reward histories are summarized
    by evidence type/source, without retaining or inspecting reward magnitudes.
    Safe-load failures remain coverage gaps; unsafe pickle is never enabled.
    """
    roots = sorted({Path(p).resolve() for p in roots})
    excluded = [Path(p).resolve() for p in exclude]
    candidates = {name: dict(seed_start=b['start'], seed_end=b['start'] + b['capacity'] - 1,
                            capacity=b['capacity'], overlaps=[]) for name, b in blocks.items()}
    inventory, gaps, summaries, incomplete, references = [], [], [], [], []
    evidence_counts = Counter()
    source_summary = defaultdict(Counter)
    configurations, stages = {}, []

    def interval(source, kind, first, last, context):
        if not (integer(first) and integer(last) and 0 <= first <= last < 2**32):
            gaps.append(dict(source=source, reason='Invalid seed interval', context=context))
            return
        first, last = int(first), int(last)
        evidence_counts[kind] += 1
        source_summary[source][kind] += last - first + 1
        record = dict(source=source, evidence_type=kind, seed_start=first, seed_end=last, context=context)
        for candidate in candidates.values():
            if first <= candidate['seed_end'] and candidate['seed_start'] <= last:
                candidate['overlaps'].append(record)

    def values(source, kind, seeds, context):
        ordered = sorted({int(seed) for seed in seeds if integer(seed)})
        if not ordered:
            return
        start = previous = ordered[0]
        for seed in ordered[1:]:
            if seed != previous + 1:
                interval(source, kind, start, previous, context)
                start = seed
            previous = seed
        interval(source, kind, start, previous, context)

    def walk(obj, source, grouped, context='root'):
        if isinstance(obj, dict):
            # These are analyses of other files, not new reservations/executions.
            if 'audit_schema' in obj:
                return
            if integer(obj.get('seed')) and isinstance(obj.get('seed_offsets'), dict):
                configurations[training.v6.configuration_fingerprint(obj)] = obj
                for name, offset in obj['seed_offsets'].items():
                    if not integer(offset):
                        continue
                    if name.startswith('train_'):
                        count = obj.get('generalist_updates', 0) if name == 'train_G' else obj.get('specialist_updates', 0)
                        count *= obj.get('batch_trajectories', obj.get('num_envs', 128) * obj.get('trajectories_per_env', 10))
                    elif name.startswith('expert_'):
                        count = obj.get('validation_episodes', 1)
                    elif name.startswith('test_'):
                        count = obj.get('test_episodes', 10000)
                    elif name == 'router_validation':
                        count = obj.get('bo_validation_episodes', 1)
                    else:
                        count = obj.get('specialization_episodes', 1)
                    interval(source, 'reserved_configured', obj['seed'] + offset,
                             obj['seed'] + offset + max(1, count) - 1, context + '/seed_offsets/' + name)
            if obj.get('stage') in ('generalist', 'favorable', 'adverse') and integer(obj.get('episodes')):
                stages.append((source, obj))
            # Covers new F/A seed_plan entries and candidate_block manifests.
            if integer(obj.get('start')) and integer(obj.get('capacity')):
                interval(source, 'reserved_configured', obj['start'], obj['start'] + obj['capacity'] - 1, context)
            first = obj.get('seed_start', obj.get('validation_seed_start'))
            if integer(first):
                count = next((obj[k] for k in ('episodes', 'count', 'test_episodes', 'validation_episodes',
                                               'episodes_per_case_per_policy', 'capacity') if integer(obj.get(k))), None)
                end = obj.get('seed_end', first + count - 1 if count is not None else first)
                interval(source, 'reserved_configured', first, end, context)
                if count is None and 'seed_end' not in obj:
                    gaps.append(dict(source=source, reason='Configured seed start with unknown extent', context=context))
            if isinstance(obj.get('candidate_reset_interval'), dict):
                span = obj['candidate_reset_interval']
                interval(source, 'candidate_reset_exposure', span['first'], span['last'], context + '/candidate_reset_interval')
            has_reward = any(finite(obj.get(key)) for key in REWARD_KEYS)
            for key in SEED_KEYS:
                if integer(obj.get(key)):
                    kind = 'executed_episode_reward' if has_reward else 'configured_seed_without_reward'
                    # A reset observation proves exposure, but not a completed episode.
                    if not has_reward and any(k in obj for k in ('initial_signals', 'start_signals', 'remaining_volume')):
                        kind = 'candidate_reset_exposure'
                    grouped[kind].add(int(obj[key]))
            for key in ('seeds', 'selected_seeds'):
                if isinstance(obj.get(key), (list, np.ndarray)):
                    seeds = obj[key]
                    rewards = obj.get('rewards', obj.get('episode_rewards'))
                    paired_rewards = isinstance(rewards, (list, np.ndarray)) and len(rewards) == len(seeds) and all(finite(r) for r in rewards)
                    kind = 'executed_episode_reward' if paired_rewards else 'selected_manifest'
                    grouped[kind].update(int(s) for s in seeds if integer(s))
            for key, part in obj.items():
                if key == 'arguments' and 'evaluator_version' in obj and isinstance(part, dict) and not part.get('run_evaluation'):
                    continue
                if not isinstance(part, torch.Tensor):
                    walk(part, source, grouped, context + '/' + str(key))
        elif isinstance(obj, (list, tuple)):
            for index, item in enumerate(obj):
                if isinstance(item, (dict, list, tuple)):
                    walk(item, source, grouped, context + '/' + str(index))

    def parse_text(text, source, suffix):
        grouped = defaultdict(set)
        if suffix == '.json':
            walk(json.loads(text), source, grouped)
        elif suffix == '.csv':
            for row in csv.DictReader(io.StringIO(text)):
                reward = any(finite(row.get(key)) for key in REWARD_KEYS)
                for key in SEED_KEYS:
                    value = row.get(key, '')
                    if re.fullmatch(r'\d+', value or ''):
                        grouped['executed_episode_reward' if reward else 'configured_seed_without_reward'].add(int(value))
        else:
            # Source literals/log commands do not prove simulator execution.
            for number, line in enumerate(text.splitlines(), 1):
                if 'seed' not in line.lower():
                    continue
                literals = [int(s.replace('_', '')) for s in re.findall(r'(?<![\w.])\d[\d_]*(?![\w.])', line)]
                if any(c['seed_start'] <= n <= c['seed_end'] for c in candidates.values() for n in literals):
                    references.append(dict(source=source, line=number, evidence_type='source_reference_only', text=line.strip()[:400]))
        for kind, seeds in grouped.items():
            values(source, kind, seeds, 'seed records; reward values not retained')

    def parse_npz(stream, source):
        with np.load(stream, allow_pickle=False) as arrays:
            for key in arrays.files:
                if 'seed' not in key.lower():
                    continue
                data = arrays[key]
                require(np.issubdtype(data.dtype, np.integer), 'Noninteger seed array: ' + source)
                reward_key = next((k for k in ('rewards', 'episode_rewards', 'reward') if k in arrays.files), None)
                reward = None if reward_key is None else arrays[reward_key]
                kind = ('executed_episode_reward' if reward is not None and reward.shape == data.shape
                        and np.isfinite(reward).all() else 'selected_or_unknown_seed_array')
                values(source, kind, data.ravel(), key)

    text_suffixes = {'.json', '.csv', '.py', '.sh', '.ps1', '.md', '.txt', '.log', '.ipynb', '.toml', '.yaml', '.yml'}

    def parse_stream(stream, source, suffix):
        if suffix in text_suffixes:
            # Avoid decoding 100+ MiB legacy provenance reports recursively.
            prefix = stream.read(4096)
            if suffix == '.json' and b'"audit_schema"' in prefix:
                return
            parse_text((prefix + stream.read()).decode('utf-8-sig'), source, suffix)
        elif suffix == '.npz':
            parse_npz(stream, source)
        elif suffix in ('.pt', '.pth'):
            grouped = defaultdict(set)
            walk(torch.load(stream, map_location='cpu', weights_only=True), source, grouped)
            for kind, seeds in grouped.items():
                values(source, kind, seeds, 'safe-loaded checkpoint metadata')

    seen = set()
    for root in roots:
        require(root.is_dir(), 'Missing audit root: ' + str(root))
        for path in sorted(root.rglob('*')):
            if not path.is_file() or any(p in ('.git', '__pycache__', '.venv', 'node_modules') for p in path.parts):
                continue
            path = path.resolve()
            if path in seen or any(path.is_relative_to(p) for p in excluded):
                continue
            seen.add(path)
            source, suffix = str(path), path.suffix.lower()
            inventory.append(dict(path=source, bytes=path.stat().st_size, sha256=training.hash_file(path)))
            try:
                if suffix == '.zip':
                    with zipfile.ZipFile(path) as archive:
                        for member in archive.infolist():
                            if member.is_dir():
                                continue
                            inner = source + '!' + member.filename
                            ext = Path(member.filename).suffix.lower()
                            if member.file_size > 64 * 1024**2:
                                gaps.append(dict(source=inner, reason='Archive member exceeds 64 MiB audit limit'))
                            elif ext in text_suffixes | {'.npz', '.pt', '.pth'}:
                                with archive.open(member) as stream:
                                    # Seekable in-memory stream is needed by torch/npz.
                                    content = io.BytesIO(stream.read()) if ext in ('.npz', '.pt', '.pth') else stream
                                    parse_stream(content, inner, ext)
                            else:
                                gaps.append(dict(source=inner, reason='Unparsed archive member'))
                elif suffix in text_suffixes | {'.npz', '.pt', '.pth'}:
                    with path.open('rb') as stream:
                        parse_stream(stream, source, suffix)
                elif suffix not in ('.png', '.jpg', '.pdf', '.npy', '.lock', '.pyc') and path.name != '.gitignore':
                    gaps.append(dict(source=source, reason='Unparsed file type'))
            except Exception as error:
                gaps.append(dict(source=source, reason=type(error).__name__ + ': ' + str(error)[:350]))
            if path.name == 'evaluation_config.json':
                parent = path.parent
                reward_files = sorted(p.name for p in parent.glob('*episodes.csv'))
                manifests = sorted(p.name for p in parent.glob('*seed_manifest.json'))
                if not (parent / 'complete.json').is_file():
                    incomplete.append(dict(directory=str(parent), selected_manifests=manifests, reward_files=reward_files,
                        execution_history='incomplete_or_unknown',
                        interpretation='No completion marker. Missing reward files do not prove the simulator never executed.'))

    for source, stage in stages:
        config = configurations.get(stage.get('provenance', {}).get('config_sha256'))
        if config is None:
            continue
        name = stage['stage']
        first = config['seed'] + config['seed_offsets']['train_' + {'generalist': 'G', 'favorable': 'F', 'adverse': 'A'}[name]]
        cursor = stage.get('regime_candidate_cursor', 0) if name != 'generalist' and config.get('target_market') != 'strategic' else stage['episodes']
        if cursor:
            interval(source, 'candidate_reset_exposure', first, first + cursor - 1, 'completed native V6 stage candidate stream')

    # Explicitly bind the target training reservations even if a historical
    # safe-load failed or its configuration uses a newer metadata schema.
    if bound_config is not None:
        for name, block in bound_config['seed_plan'].items():
            interval('bound F/A run_config', 'reserved_configured', block['start'], block['start'] + block['capacity'] - 1, name)
    if g_info is not None:
        cfg, stats = g_info['training_config'], g_info['training_stats']
        for name, first, count in (
                ('G training', cfg['seed'] + cfg['seed_offsets']['train_G'], stats['episodes']),
                ('G validation', cfg['seed'] + cfg['seed_offsets']['expert_G_selection'], cfg['validation_episodes'])):
            interval(g_info['checkpoint'], 'reserved_configured', first, first + count - 1, name)

    for source, counts in sorted(source_summary.items()):
        summaries.append(dict(source=source, evidence_seed_counts=dict(counts)))
    for candidate in candidates.values():
        candidate['local_status'] = 'collision' if candidate['overlaps'] else 'no_local_collision_found'
    return dict(audit_schema='specialist_seed_preflight_v2', audited_at_utc=datetime.now(timezone.utc).isoformat(),
        roots=[str(r) for r in roots], excluded=[str(p) for p in excluded], inventory=inventory,
        candidates=candidates, evidence_interval_counts=dict(evidence_counts), source_evidence=summaries,
        incomplete_runs=incomplete, coverage_gaps=gaps, source_references=references,
        global_history='unverified', machine_certifies_globally_unseen=False,
        interpretation=dict(selected_manifest='Selection evidence only; never automatically a completed policy episode.',
                            executed_episode_reward='Seed plus finite episode reward evidence.',
                            reserved_configured='Full configured reservation, including rejection-sampling capacity.',
                            candidate_reset_exposure='Reset/candidate exposure; not necessarily a full episode.'),
        limitations=['Local available artifacts only; deleted/external runs and human use remain unknown.',
                     'Safe-load/parse coverage gaps are listed, not interpreted as clean history.',
                     'All artifact collisions block reuse, including manifests and reservations.'])


def require_clean_audit(report):
    if any(c['overlaps'] for c in report['candidates'].values()):
        raise SeedCollisionError(report)


def load_inputs(train_dir, device='cpu'):
    require(training.hash_file(legacy.__file__) == LEGACY_SHA, 'Immutable specialist evaluator source changed.')
    train_dir = Path(train_dir).resolve()
    run = read_json(train_dir / 'run_config.json')
    config = run['config']
    require(run['config_sha256'] == training.v6.configuration_fingerprint(config), 'Run config fingerprint mismatch.')
    base, g, g_info = training.load_generalist(training.GENERALIST, device)
    hashes = legacy.verify_training_run(train_dir, config, g_info)
    hashes.update(g_info['checked_artifacts'])
    for module in (legacy, training):
        hashes[str(Path(module.__file__).resolve())] = training.hash_file(module.__file__)
    hashes[str(Path(__file__).resolve())] = training.hash_file(__file__)
    models = {'G': g}
    provenance = {'G': dict(checkpoint=g_info['checkpoint'], file_sha256=g_info['checkpoint_sha256'],
                             state_sha256=g_info['expert_sha256'], selected_update=400)}
    for stage, prefix in (('favorable', 'F'), ('adverse', 'A')):
        for suffix, selection in (('best', 'validation_best'), ('final', 'final_update')):
            path = train_dir / stage / (suffix + '_checkpoint.pt')
            model, metadata = training.load_specialist(path, config, stage, selection, base, device)
            label = prefix + ('_best' if suffix == 'best' else '_final300')
            models[label] = model
            provenance[label] = dict(checkpoint=str(path), file_sha256=training.hash_file(path),
                state_sha256=training.state_hash(model), selected_update=metadata['selected_update'], selection=selection)
    return config, g_info, models, provenance, hashes


def diagnostic_evaluate(pool, model, jobs, device, regime, calibration, normalizer, *,
                        policy_label='policy', progress_every=1000, row_sink=None):
    """Same native 128-job batches and policy seeds; only add I/O after a batch."""
    rows = []
    next_progress = progress_every
    for start in range(0, len(jobs), 128):
        part = legacy.diagnostic_evaluate(pool, model, jobs[start:start + 128], device, regime, calibration, normalizer)
        rows.extend(part)
        if row_sink is not None:
            row_sink(part)
        if progress_every and (len(rows) >= next_progress or len(rows) == len(jobs)):
            print(f'[evaluation] {regime} {policy_label}: {len(rows)}/{len(jobs)}', flush=True)
            while next_progress <= len(rows):
                next_progress += progress_every
    return rows


class EpisodeJournal:
    """New, append-only reward evidence, flushed after each native batch."""
    def __init__(self, path):
        self.stream = Path(path).open('x', newline='', encoding='utf-8')
        self.writer = None

    def add(self, rows):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(rows[0]))
            self.writer.writeheader()
        for row in rows:
            self.writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
        self.stream.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


def preflight(config, g_info, blocks, roots=None):
    roots = [ROOT] + ([] if roots is None else list(roots))
    return audit_seed_history(roots, blocks, bound_config=config, g_info=g_info)


def run_evaluation(train_dir, output, device='cpu', workers=8, *, favorable_start=None, adverse_start=None,
                   check_pipeline=False, bootstrap_seed=20261101, replicates=10000, protocol_note='',
                   history_note='', audit_roots=None):
    train_dir, output = Path(train_dir).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(train_dir), 'Use a NEW output outside training artifacts.')
    require(not output.is_relative_to(training.GENERALIST.parent.parent), 'Cannot write inside the G experiment.')
    require(workers > 0 and replicates >= 100 and bootstrap_seed >= 0, 'Invalid execution/statistics settings.')
    require(check_pipeline or bool(protocol_note.strip()), 'Record the held-out protocol before full evaluation.')
    require(device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; no silent fallback.')
    torch.set_num_threads(1)
    config, g_info, models, provenance, hashes = load_inputs(train_dir, device)
    starts = SMOKE_STARTS if check_pipeline else CANDIDATE_STARTS
    blocks = candidate_blocks(config, starts[0] if favorable_start is None else favorable_start,
                              starts[1] if adverse_start is None else adverse_start)
    if check_pipeline:
        for block in blocks.values():
            for reserved in CANDIDATE_STARTS:
                require(block['start'] + block['capacity'] <= reserved or block['start'] >= reserved + 1000000,
                        'Smoke seeds cannot consume the proposed final test blocks.')
    episodes = 4 if check_pipeline else 10000
    print(f'[preflight] audit full candidate capacities; Flow20, {len(models)} frozen policies, device={device}, workers={workers}', flush=True)
    audit = preflight(config, g_info, blocks, audit_roots)
    require_clean_audit(audit)  # NO evaluation directory/file exists before this point.
    training.original.check_unchanged(hashes)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'seed_provenance.json', audit)
    write_json(output / 'evaluation_config.json', dict(evaluator_version=2, training_config=config, policies=provenance,
        candidate_seed_blocks=blocks, episodes_per_regime=episodes, device=device, workers=workers,
        bootstrap_seed=bootstrap_seed, bootstrap_replicates=replicates, deterministic=True, frozen_weights=True,
        seed_status='functional_check_only' if check_pipeline else 'unverified', global_history='unverified',
        external_history_note=history_note, protocol_note=protocol_note, source_sha256=hashes,
        checkpoint_selection_uses_validation_only=True, test_used_for_tuning=False, router_or_bo_run=False,
        calibration=config['calibration'],
        all_step_router_normalizer={k: v.cpu().tolist() for k, v in g_info['router_normalizer_state'].items()}))
    pool = training.v6.CpuMarketPool(ROOT, 20, workers, allowed_market='flow')
    report = dict(scenarios={}, comparisons={}, best_vs_final={}, policies=provenance, global_history='unverified')
    try:
        for index, regime in enumerate(training.REGIMES):
            print(f'[selection] {regime}: {episodes} episodes by t0 pressure, before policy actions', flush=True)
            jobs = training.selected_jobs(pool, regime, episodes, blocks[regime], config['calibration'])
            seeds = [j[1] for j in jobs]
            require(len(seeds) == len(set(seeds)) == episodes, 'Invalid selected episode count/seeds.')
            span = blocks[regime]
            scanned = math.ceil((max(seeds) - span['start'] + 1) / 128) * 128
            write_json(output / (regime + '_seed_manifest.json'), dict(regime=regime, candidate_block=span, seeds=seeds,
                evidence_type='selected_manifest', selection_only_does_not_attest_policy_execution=True,
                candidate_reset_interval=dict(first=span['start'], last=span['start'] + scanned - 1),
                selection='t0 pressure only, fixed across all five policies; no reward-based selection'))
            results = {}
            report['scenarios'][regime], report['comparisons'][regime], report['best_vs_final'][regime] = {}, {}, {}
            for label, model in models.items():
                training.original.check_unchanged(hashes)
                training.original.freeze_check(model, provenance[label]['state_sha256'])
                with EpisodeJournal(output / (regime + '_' + label + '_episodes.csv')) as journal:
                    rows = diagnostic_evaluate(pool, model, jobs, device, regime, config['calibration'],
                        g_info['router_normalizer_state'], policy_label=label, row_sink=journal.add)
                require([r['seed'] for r in rows] == seeds, 'Unpaired episode order.')
                training.original.freeze_check(model, provenance[label]['state_sha256'])
                results[label] = rows
                summary = legacy.policy_summary(rows)
                report['scenarios'][regime][label] = summary
                print(f'[specialization] {regime} {label}: mean={summary["mean_reward"]:.6f} std={summary["std_reward"]:.6f}', flush=True)
            for j, label in enumerate(('F_best', 'A_best', 'F_final300', 'A_final300')):
                stats, paired = legacy.compare(results['G'], results[label], 'G', label, bootstrap_seed + 100 * index + j, replicates)
                report['comparisons'][regime][label + '_minus_G'] = stats
                write_csv(output / (regime + '_' + label + '_minus_G_paired.csv'), paired)
            for j, prefix in enumerate(('F', 'A')):
                final, best = prefix + '_final300', prefix + '_best'
                stats, paired = legacy.compare(results[final], results[best], final, best, bootstrap_seed + 100 * index + 10 + j, replicates)
                report['best_vs_final'][regime][prefix] = stats
                write_csv(output / (regime + '_' + prefix + '_best_minus_final_paired.csv'), paired)
    except BaseException as error:
        write_json(output / 'incomplete.json', dict(error_type=type(error).__name__, error=str(error),
            execution_history='incomplete; flushed episode CSV rows are reward evidence; unsaved execution remains unknown'))
        raise
    finally:
        pool.close()
    training.original.check_unchanged(hashes)
    for label, model in models.items():
        training.original.freeze_check(model, provenance[label]['state_sha256'])
    report.update(primary_comparisons=dict(delta_F=report['comparisons']['favorable']['F_best_minus_G'],
                                          delta_A=report['comparisons']['adverse']['A_best_minus_G']),
        training_routing_mismatch_scope='Same V6 pressure/normalizer diagnostic proxies; no actual router or BO.',
        inference_scope='Conditional on fixed checkpoints/training seed; no training-seed uncertainty estimate.')
    write_json(output / 'specialization_report.json', report)
    write_json(output / 'complete.json', dict(passed=True, check_pipeline=check_pipeline, all_input_files_unchanged=True,
        episodes_per_regime=episodes, policy_episode_count=episodes * 10, router_or_bo_run=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--audit-only', action='store_true')
    modes.add_argument('--check-pipeline', action='store_true')
    modes.add_argument('--run-evaluation', action='store_true')
    parser.add_argument('--train-dir', type=Path, default=DEFAULT_TRAIN)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--audit-report', type=Path, help='NEW standalone audit report, not an evaluation output directory.')
    parser.add_argument('--audit-root', type=Path, action='append', default=[], help='Additional history roots; project root is always audited.')
    parser.add_argument('--test-favorable-seed-start', type=int)
    parser.add_argument('--test-adverse-seed-start', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--bootstrap-seed', type=int, default=20261101)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    parser.add_argument('--seed-status', choices=('unverified',), default='unverified')
    parser.add_argument('--seed-history-note', default='')
    parser.add_argument('--protocol-note', default='')
    args = parser.parse_args()
    if args.audit_only:
        config, g_info, models, provenance, hashes = load_inputs(args.train_dir, 'cpu')
        blocks = candidate_blocks(config, CANDIDATE_STARTS[0] if args.test_favorable_seed_start is None else args.test_favorable_seed_start,
                                  CANDIDATE_STARTS[1] if args.test_adverse_seed_start is None else args.test_adverse_seed_start)
        report = preflight(config, g_info, blocks, args.audit_root)
        if args.audit_report is not None:
            write_json(args.audit_report, report)
        print(json.dumps(dict(candidates=report['candidates'], global_history='unverified',
                              coverage_gaps=len(report['coverage_gaps'])), indent=2), flush=True)
        require_clean_audit(report)
        training.original.check_unchanged(hashes)
        return
    require(args.output_dir is not None, '--output-dir is required for smoke/full evaluation.')
    require(args.audit_report is None, '--audit-report is only used with --audit-only.')
    run_evaluation(args.train_dir, args.output_dir, args.device, args.workers,
        favorable_start=args.test_favorable_seed_start, adverse_start=args.test_adverse_seed_start,
        check_pipeline=args.check_pipeline, bootstrap_seed=args.bootstrap_seed, replicates=200 if args.check_pipeline else args.bootstrap_replicates,
        protocol_note=args.protocol_note, history_note=args.seed_history_note, audit_roots=args.audit_root)


if __name__ == '__main__':
    main()
