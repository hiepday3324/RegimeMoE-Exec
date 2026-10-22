"""Four-way frozen checkpoint evaluation report, with Xu Table 1 as literature reference.

This NEVER evaluates Xu's original MoE-DPO policy. It summarizes locally
rerun RegimeMoE-Exec, G, F, A on the same seeds and checkpoint, then quotes
published Xu Table 1 values without claiming numeric comparability.
Python 3.8+, stdlib only (no ABIDES simulation imports).
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reporting = load_script('xu_metric_report_for_comparison', ROOT / 'xu_metric_report.py')
provenance = load_script('xu_provenance_for_comparison',
                         ROOT / 'abides-gym/abides_gym/execution/provenance.py')
MODES = ('moe', 'g', 'f', 'a')
METRICS = (
    ('profit_cents_per_parent_share', 'local_normalized_profit_cents_per_parent_share', 'cents/share'),
    ('execution_cost_cents_per_parent_share', 'local_execution_cost_cents_per_parent_share', 'cents/share'),
    ('fill_pnl_usd', 'local_fill_pnl_usd', 'USD'),
    ('reward', 'local_reward', 'local reward units'),
    ('fill_rate', 'local_fill_rate', 'fraction'),
    ('remaining', 'local_remaining_shares', 'shares'),
    ('terminal_penalty', 'local_terminal_penalty', 'local reward units'),
)


class ComparisonError(ValueError):
    pass


def read_benchmark(csv_file, mode, checkpoint, checkpoint_hashes, expected_count):
    path = Path(csv_file).resolve()
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_count:
        raise ComparisonError('{}: expected {} trajectories; found {}'.format(mode, expected_count, len(rows)))
    metrics = reporting.build_metric_report(rows)
    if metrics['policy_mode'] != mode:
        raise ComparisonError('{}: expected mode {}, got {}'.format(path, mode, metrics['policy_mode']))
    summary_path = path.with_suffix('.summary.json')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if (summary.get('status') != 'complete' or summary.get('market_profile') != 'xu2025'
            or summary.get('policy_mode') != mode):
        raise ComparisonError('{}: missing/incomplete/wrong-mode generation summary'.format(mode))
    if Path(summary.get('checkpoint', '')).resolve() != checkpoint:
        raise ComparisonError('{}: checkpoint path is not the requested frozen checkpoint'.format(mode))
    if summary.get('seeds') != metrics['seeds'] or summary.get('trajectory_count') != expected_count:
        raise ComparisonError('{}: CSV seeds/count disagree with summary'.format(mode))
    generation = summary.get('provenance') or {}
    if generation.get('schema_version') != provenance.SCHEMA_VERSION:
        raise ComparisonError('{}: missing/unsupported generation provenance'.format(mode))
    if generation.get('checkpoint_sha256') != checkpoint_hashes:
        raise ComparisonError('{}: checkpoint hashes differ'.format(mode))
    if generation.get('seed_partitions') != provenance.seed_partitions(
            provenance.validate_checkpoint(checkpoint), metrics['seeds']):
        raise ComparisonError('{}: train/validation/test/evaluation seed partition conflict'.format(mode))
    if generation.get('environment') != provenance.effective_environment('xu2025'):
        raise ComparisonError('{}: generated environment differs from current environment'.format(mode))
    if summary.get('outputs', {}).get('csv') != provenance.output_identity(path):
        raise ComparisonError('{}: CSV hash/path does not match generation summary'.format(mode))
    if generation.get('arguments', {}).get('mode') != mode:
        raise ComparisonError('{}: evaluation mode not recorded in provenance'.format(mode))
    ledger_index = summary.get('fill_ledgers', {})
    if set(ledger_index) != set(str(seed) for seed in metrics['seeds']):
        raise ComparisonError('{}: incomplete per-seed fill ledger'.format(mode))
    for row in rows:
        seed = str(int(row['seed']))
        identity = ledger_index[seed]
        ledger_path = Path(identity['path'])
        if identity != provenance.output_identity(ledger_path):
            raise ComparisonError('{}: fill ledger hash/path changed for seed {}'.format(mode, seed))
        with ledger_path.open(newline='', encoding='utf-8') as stream:
            fills = list(csv.DictReader(stream))
        provenance.validate_fill_records(fills, row)
    return dict(source_csv=str(path), source_summary=str(summary_path),
                csv_sha256=provenance.digest(path), summary_sha256=provenance.digest(summary_path),
                source_tree_sha256=generation.get('runtime', {}).get('source_tree_sha256'),
                versions=generation.get('runtime', {}).get('versions'),
                environment_sha256=generation['environment']['sha256'],
                policy_device=summary.get('compute', {}).get('policy_device'),
                rows=rows, metrics=metrics)


def stats(values):
    values = list(values)
    missing = sum(value is None for value in values)
    values = [value for value in values if value is not None]
    deviation = statistics.stdev(values) if len(values) > 1 else None
    return dict(mean=statistics.mean(values) if values else None,
                std=deviation,
                standard_error=(deviation / math.sqrt(len(values)) if deviation is not None else None),
                count=len(values), missing_count=missing)


def build_comparison(sources):
    if set(sources) != set(MODES):
        raise ComparisonError('require exactly moe, g, f, a')
    first = sources['moe']
    keys = ('source_tree_sha256', 'versions', 'environment_sha256', 'policy_device')
    for mode in MODES:
        item = sources[mode]
        if item['metrics']['seeds'] != first['metrics']['seeds']:
            raise ComparisonError('all policies must use exactly the same evaluation seeds in the same order')
        for key in keys:
            if item.get(key) is None or item[key] != first.get(key):
                raise ComparisonError('different/unknown {} for mode {}'.format(key, mode))
    by_mode = {mode: [reporting.local_values(row) for row in sources[mode]['rows']]
               for mode in MODES}
    summary_rows, paired_rows = [], []
    for metric, column, unit in METRICS:
        moe = [item[column] for item in by_mode['moe']]
        for mode in MODES:
            values = [item[column] for item in by_mode[mode]]
            summary_rows.append(dict(metric=metric, policy=mode, unit=unit,
                                     **stats(values)))
        for mode in ('g', 'f', 'a'):
            delta = [a-b if a is not None and b is not None else None
                     for a, b in zip(moe, (item[column] for item in by_mode[mode]))]
            paired_rows.append(dict(metric=metric, comparison='moe_minus_' + mode,
                                    unit=unit, **stats(delta)))
    return dict(
        schema_version=2, comparison_type='local_MoE_vs_G_F_A_with_published_Xu_reference',
        trajectory_count=len(first['metrics']['seeds']),
        seeds=first['metrics']['seeds'],
        local_results=summary_rows, paired_local_differences=paired_rows,
        source_records={mode: {k:v for k,v in sources[mode].items() if k not in ('rows','metrics')}
                        for mode in MODES},
        xu_reference=reporting.XU_REFERENCE,
        xu_directly_comparable=False,
        xu_profit_difference=None,
        xu_execution_cost_equivalent=None,
        known_limitations=[
            'Xu MoE-DPO was NOT rerun. The published Table 1 numbers are external literature references, not results on the same seeds, implementation or market paths.',
            'Local Profit is cents per original parent-order share. Published Xu Table 1 Profit scaling/units and entry-price alignment remain unverified.',
            'Local Execution Cost = sum(abs(step PnL))/parent size, from the author public code. Table 1 experiment/scaling equivalence and numerical differences remain N/A.',
            'Execution Cost is an absolute deviation measure, not signed shortfall or fees; lower alone need not mean better execution. Check fill rate and Profit. Historical missing costs stay N/A.',
            'For local paired Execution Cost differences (MoE minus expert), a negative value means lower measured cost. Pairs with missing cost are excluded and counted.',
            'Xu Table 1 MoE-DPO Execution Quality can buy and sell, but local policies use SELL-only Logistic-Normal allocation.',
            'Accepted timing deviation: decision at 09:30:30; 77 x 300s + 1 x 270s (not 78 full 300s periods).',
            'Paired evaluation seeds couple random initialization, not necessarily realized market paths: policy actions can change the ABIDES market.',
            'This report does not independently certify expert specialization or convergence.',
        ],
    )


def markdown(comp):
    p = comp['xu_reference']
    lines = [
        '# Xu-profile benchmark: RegimeMoE-Exec and Xu et al. (2025)', '',
        '**What was run:** LOCAL RegimeMoE-Exec MoE, G, F, A using the same frozen checkpoint and {} held-out seeds.'.format(comp['trajectory_count']),
        '**What was not run:** Xu et al. MoE-DPO. Published Table 1 values appear as a qualified external reference.', '',
        '## Four local policies (mean ± standard error)', '',
        '| Metric (unit) | MoE | G | F | A |', '|---|---:|---:|---:|---:|',
    ]
    def cell(v):
        if v['mean'] is None:
            return 'N/A (n=0)'
        return '{:.6g} ± {} (n={})'.format(v['mean'], ('N/A' if v['standard_error'] is None else '{:.6g}'.format(v['standard_error'])), v['count'])
    for metric, _col, unit in METRICS:
        values = {row['policy']: row for row in comp['local_results'] if row['metric'] == metric}
        lines.append('| {} ({}) | {} | {} | {} | {} |'.format(metric, unit, *(cell(values[x]) for x in MODES)))
    lines += ['', '## Paired local differences (MoE minus expert, mean ± SE)', '',
              '| Metric (unit) | MoE − G | MoE − F | MoE − A |', '|---|---:|---:|---:|']
    for metric, _col, unit in METRICS:
        values = {row['comparison']: row for row in comp['paired_local_differences'] if row['metric'] == metric}
        lines.append('| {} ({}) | {} | {} | {} |'.format(metric, unit,
                     *(cell(values['moe_minus_' + x]) for x in ('g','f','a'))))
    lines += ['', '## Published Xu et al. Table 1 — Baseline, MoE-DPO Execution Quality', '',
              '| Published metric | Mean ± SE | Equivalent local measurement |', '|---|---:|---|',
              '| Profit | {} ± {} | SELL normalized Profit formula available; numeric published unit/scale not established |'.format(
                  p['profit']['mean'], p['profit']['standard_error']),
              '| Execution Cost | {} ± {} | Public-code formula implemented; Table 1 equivalence **N/A** |'.format(
                  p['execution_cost']['mean'], p['execution_cost']['standard_error']),
              '', '**No direct numerical performance delta against Xu MoE-DPO is calculated.**', '',
              '## Interpretation and limitations', '']
    lines.extend('- ' + note for note in comp['known_limitations'])
    lines += ['', '## Provenance', '',
              '- Checkpoint and per-fill ledger SHA-256 hashes were verified for each policy.',
              '- Simulation-source fingerprints, environment hashes, device and dependency versions match across all four local runs.',
              '- Evaluation seeds: `{}`.'.format(','.join(map(str, comp['seeds']))),
              '- Sources: Xu et al. (2025), pp. 765, 767, 769; Benchmark-Setup-ABIDES (section 4, 6); Training-phase-ABIDES (section 7).', '']
    return '\n'.join(lines)


def export(comp, out_prefix):
    stem = Path(out_prefix)
    paths = dict(json=Path(str(stem)+'.json'), markdown=Path(str(stem)+'.md'),
                 local_csv=Path(str(stem)+'.local_metrics.csv'),
                 paired_csv=Path(str(stem)+'.paired_differences.csv'))
    for path in paths.values():
        if path.exists():
            raise FileExistsError('comparison output already exists: ' + str(path))
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths['json'].write_text(json.dumps(comp, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    paths['markdown'].write_text(markdown(comp), encoding='utf-8')
    for kind, items in (('local_csv', comp['local_results']), ('paired_csv', comp['paired_local_differences'])):
        with paths[kind].open('x', newline='', encoding='utf-8') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    return paths


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', required=True)
    for mode in MODES:
        ap.add_argument('--'+mode, required=True, help='{} runner CSV'.format(mode))
    ap.add_argument('--expected-trajectories', type=int, default=100)
    ap.add_argument('--output-prefix', required=True)
    args=ap.parse_args(argv)
    if args.expected_trajectories < 1:
        ap.error('--expected-trajectories must be positive')
    checkpoint=Path(args.checkpoint).resolve()
    provenance.validate_checkpoint(checkpoint)
    hashes={name:provenance.digest(checkpoint/name) for name in provenance.CHECKPOINT_FILES}
    sources={mode:read_benchmark(getattr(args,mode),mode,checkpoint,hashes,args.expected_trajectories)
             for mode in MODES}
    result=build_comparison(sources)
    for kind,path in export(result,args.output_prefix).items():
        print('{}: {}'.format(kind,path))


if __name__=='__main__':
    main()
