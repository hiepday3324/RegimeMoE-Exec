"""Auditable Xu-reference reporting for local SELL ABIDES-Gym evaluations.

Pure-stdlib postprocessing: does not initialize ABIDES, alter the policy, or
claim that Xu's Table 1 Profit scale/Execution Cost formula is reproducible.
Xu et al. (ICAIF 2025), pp. 765, 767, 769.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


PARENT_SHARES = 1000
XU_REFERENCE = {
    'source': 'Xu et al. (2025), Table 1, Baseline, MoE-DPO Execution Quality, p. 769',
    'trajectories': 100,
    'profit': {'mean': 67.59, 'standard_error': 1.31, 'unit': None},
    'execution_cost': {'mean': 1.445, 'standard_error': 0.006,
                       'unit': None, 'definition': None},
}


class MetricReportError(ValueError):
    """A source CSV cannot be reported without a trustworthy local mapping."""


def _finite(row, field):
    try:
        number = float(row[field])
    except (KeyError, ValueError, TypeError) as exc:
        raise MetricReportError('missing/non-numeric {} for seed {}'.format(
            field, row.get('seed', '?'))) from exc
    if not math.isfinite(number):
        raise MetricReportError('nonfinite {} for seed {}'.format(field, row.get('seed', '?')))
    return number


def _integer(row, field):
    number = _finite(row, field)
    if not number.is_integer() or number < 0:
        raise MetricReportError('{} must be a nonnegative integer'.format(field))
    return int(number)


def local_values(row):
    """Recalculate Profit from fill totals rather than trust a reward label.

    Local fill prices and pnl are recorded in CENTS. For a SELL order,
    profit_score_cents_per_parent_share = sum(q_i*(P_i-P_entry)) / Q.
    This is the Xu paper's SELL normalized PnL construction, but the
    numerical scale of the published Table 1 Profit column is unverified.
    """
    if row.get('mode') not in ('moe', 'single', 'g', 'f', 'a') or row.get('market_profile') != 'xu2025':
        raise MetricReportError('requires xu2025 mode=moe, g, f, a or legacy single, not other policy/profile')
    seed = _integer(row, 'seed')
    executed, remaining = _integer(row, 'executed'), _integer(row, 'remaining')
    if executed + remaining != PARENT_SHARES:
        raise MetricReportError('inventory does not reconcile for seed {}'.format(seed))
    if _integer(row, 'fill_quantity') != executed:
        raise MetricReportError('fill quantity does not reconcile for seed {}'.format(seed))
    if _integer(row, 'steps') not in range(1, 79):
        raise MetricReportError('expected 1..78 steps for seed {}'.format(seed))
    raw_pnl_cents = _finite(row, 'realized_fill_pnl')
    normalized_cents = raw_pnl_cents / PARENT_SHARES
    slippage = _finite(row, 'slippage_reward')
    penalty, reward = _finite(row, 'terminal_penalty'), _finite(row, 'reward')
    if not math.isclose(normalized_cents, slippage, rel_tol=1e-9, abs_tol=1e-6):
        raise MetricReportError('fill PnL does not match slippage_reward for seed {}'.format(seed))
    if not math.isclose(slippage + penalty, reward, rel_tol=1e-9, abs_tol=1e-6):
        raise MetricReportError('reward components do not reconcile for seed {}'.format(seed))
    return dict(seed=seed, local_normalized_profit_cents_per_parent_share=normalized_cents,
                local_normalized_profit_usd_per_parent_share=normalized_cents / 100.0,
                local_fill_pnl_usd=raw_pnl_cents / 100.0,
                local_reward=reward, local_terminal_penalty=penalty,
                local_remaining_shares=remaining, local_fill_rate=executed / PARENT_SHARES)


def _stats(values, unit, definition):
    std = statistics.stdev(values) if len(values) > 1 else None
    return dict(mean=statistics.mean(values), std=std,
                standard_error=std / math.sqrt(len(values)) if std is not None else None,
                count=len(values), unit=unit, definition=definition)


def build_metric_report(rows, source_summary=None):
    """Summarize verified local measures; never compute an unsupported Xu delta."""
    if not rows:
        raise MetricReportError('no trajectory rows')
    local = [local_values(row) for row in rows]
    seeds = [entry['seed'] for entry in local]
    if len(set(seeds)) != len(seeds):
        raise MetricReportError('duplicate evaluation seeds')
    modes = set(row['mode'] for row in rows)
    if len(modes) != 1:
        raise MetricReportError('cannot aggregate different policy modes')
    summary = source_summary or {}
    if summary:
        if summary.get('market_profile') not in (None, 'xu2025'):
            raise MetricReportError('source summary profile mismatch')
        if summary.get('status') not in (None, 'complete'):
            raise MetricReportError('source summary is not complete')
        if summary.get('seeds') is not None and summary['seeds'] != seeds:
            raise MetricReportError('source summary seeds differ from CSV')
    specs = {
        'local_normalized_profit_cents_per_parent_share': ('cents/parent-order share',
            'SUM(fill quantity * (fill price - entry price) in cents) / 1000'),
        'local_normalized_profit_usd_per_parent_share': ('USD/parent-order share',
            'Local normalized profit cents per share / 100'),
        'local_fill_pnl_usd': ('USD', 'SUM(fill-level SELL PnL in cents) / 100; excludes fees and terminal penalty'),
        'local_reward': ('local reward unit', 'slippage_reward + terminal_penalty'),
        'local_terminal_penalty': ('local reward unit', 'penalty for unsold inventory'),
        'local_remaining_shares': ('shares', '1000 - executed shares at episode termination'),
        'local_fill_rate': ('fraction', 'executed shares / 1000'),
    }
    metrics = {name: _stats([value[name] for value in local], *spec)
               for name, spec in specs.items()}
    return {
        'schema_version': 1,
        'scope': 'Local ABIDES-Gym Xu-profile SELL evaluation; reporting only',
        'policy_mode': next(iter(modes)),
        'trajectory_count': len(rows),
        'seeds': seeds,
        'source_summary_status': summary.get('status') or 'not_provided',
        'source_generation_provenance': ('present_not_independently_reverified_by_this_report'
            if summary.get('provenance') else 'not_provided'),
        'published_reference': XU_REFERENCE,
        'local_metrics': metrics,
        'published_comparison': {
            'Profit': {
                'local_metric': 'local_normalized_profit_cents_per_parent_share',
                'formula_status': 'SELL normalized fill PnL formula aligned',
                'status': 'NOT_DIRECTLY_COMPARABLE_PUBLISHED_UNITS_UNVERIFIED',
                'difference': None,
                'reason': 'Xu Table 1 Profit column scale/units and entry-price alignment are not verified.'},
            'Execution Cost': {
                'local_metric': None,
                'status': 'N_A_PUBLISHED_DEFINITION_UNVERIFIED',
                'local_equivalent_value': None, 'difference': None,
                'reason': 'Xu Table 1 Execution Cost equation, normalization and units are not specified.'},
        },
        'limitations': [
            'Configured Xu-profile timing begins at 09:30:30: 77 full 300-second periods and one 270-second period ending 16:00, not 78 full periods. Seed-123 preflight confirmed the deviation; this report does not independently replay timing for every seed.',
            'At 09:30:00 on seed 123 the exchange book and agent market-data buffers were empty; the zero-delay reset raised IndexError. This is accepted as a documented deviation, not repaired by reporting.',
            'Simulator inherits local RMSC-4 behavior; exact equivalence to Xu market dynamics is not established.',
            'Xu Table 1 Profit numeric scale/units and entry reference are unverified: do not calculate a published-minus-local gap or rank absolute values.',
            'Xu Execution Cost formula/units are unverified; do not substitute negative PnL, reward or a guessed cost.',
            'Profit excludes unsold inventory penalty; local reward includes it. PnL omits explicit fees.',
            'The 100 trajectory count is a recommended test size; fewer runs are diagnostics, not a final benchmark.',
            'A saved checkpoint may be a short smoke-trained model; this report does not establish convergence.',
        'This postprocessor checks trajectory-level fill totals against slippage_reward; it does not independently verify the original individual fill ledger if one is absent.',
        ],
    }


def report_paths(csv_path):
    base = Path(csv_path)
    return dict(json=base.with_suffix('.metrics.json'),
                markdown=base.with_suffix('.metrics.md'),
                comparison_csv=base.with_suffix('.published_comparison.csv'))


def _display(value):
    return 'N/A' if value is None else '{:.6g}'.format(value)


def _seed_description(seeds):
    if len(seeds) > 4 and seeds == list(range(seeds[0], seeds[0] + len(seeds))):
        return '{}..{} ({} consecutive seeds)'.format(seeds[0], seeds[-1], len(seeds))
    return ', '.join(map(str, seeds))


def render_markdown(report):
    metrics = report['local_metrics']
    published = report['published_reference']
    lines = [
        '# Xu-profile execution benchmark: metric audit', '',
        '**Status:** local SELL Profit formula reconciles across recorded trajectory-level fill totals; '
        'published Xu Profit scale and Execution Cost formula **not verified**.', '',
        'Policy mode: `{}`. Trajectories: **{}**. Seeds: `{}`.'.format(
            report['policy_mode'], report['trajectory_count'], _seed_description(report['seeds'])), '',
        '## Locally defined metrics (mean ± standard error)', '',
        '| Metric | Mean ± SE | Unit |', '|---|---:|---|',
    ]
    for key in ('local_normalized_profit_cents_per_parent_share',
                'local_normalized_profit_usd_per_parent_share', 'local_fill_pnl_usd',
                'local_reward', 'local_terminal_penalty', 'local_remaining_shares', 'local_fill_rate'):
        item = metrics[key]
        lines.append('| `{}` | {} ± {} | {} |'.format(
            key, _display(item['mean']), _display(item['standard_error']), item['unit']))
    lines += [
        '', 'A single trajectory has **N/A** standard error (not zero uncertainty).', '',
        '## Xu et al. (2025) Baseline, MoE-DPO Execution Quality (Table 1)', '',
        '| Published metric | Xu mean ± SE | Local comparison |', '|---|---:|---|',
        '| Profit | {} ± {} | Same SELL normalized fill-PnL construction, but published scale/units and entry reference unverified; **do not subtract** |'.format(
            published['profit']['mean'], published['profit']['standard_error']),
        '| Execution Cost | {} ± {} | **N/A**: paper does not define reproducible formula/units |'.format(
            published['execution_cost']['mean'], published['execution_cost']['standard_error']),
        '', '## Profit computation', '',
        'For SELL: `SUM(quantity * (fill_price_cents - entry_price_cents)) / 1000` '
        'gives **cents per original parent-order share**. Divide by 100 for USD/share; '
        'multiply by 1000 and divide by 100 for the total PnL in USD. '
        'Reconciliation checks assert `local_normalized_profit == slippage_reward` '
        'and `reward == slippage_reward + terminal_penalty` for every row.', '',
        'No Xu-equivalent Execution Cost value or Profit difference is calculated.', '',
        '## Known limitations', '',
    ]
    lines += ['- ' + item for item in report['limitations']]
    lines += ['', '## Sources', '',
              '- Xu et al. (2025), *Learning to Trade with Preferences*, pp. 765, 767 (SELL PnL normalization), p. 769 (Table 1).',
              '- Benchmark-Setup-ABIDES proposal, pp. 3–4 (unit verification and N/A requirement).',
              '- Training-phase ABIDES proposal, p. 5 (100 held-out, unfiltered trajectories).',
              '- Local `abides_gym/execution/fills.py`, `learning.py` and `provenance.py`.', '']
    return '\n'.join(lines)


def export_metric_report(rows, source_csv, source_summary=None):
    """Write new audit artifacts; refuse overwriting existing artifacts."""
    paths = report_paths(source_csv)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('metric report output exists; use a fresh CSV/output name')
    report = build_metric_report(rows, source_summary=source_summary)
    # Compute/validate in memory before writing any files.
    rows_for_csv = [
        dict(metric='Profit', local_metric='local_normalized_profit_cents_per_parent_share',
             local_mean=report['local_metrics']['local_normalized_profit_cents_per_parent_share']['mean'],
             local_unit='cents/parent-order share', published_mean=67.59, published_se=1.31,
             published_unit='unverified', status='FORMULA_ALIGNED_UNITS_UNVERIFIED',
             numeric_difference='', note=report['published_comparison']['Profit']['reason']),
        dict(metric='Execution Cost', local_metric='', local_mean='', local_unit='',
             published_mean=1.445, published_se=0.006, published_unit='unverified',
             status='N_A_DEFINITION_UNVERIFIED', numeric_difference='',
             note=report['published_comparison']['Execution Cost']['reason']),
    ]
    paths['json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths['markdown'].write_text(render_markdown(report), encoding='utf-8')
    with paths['comparison_csv'].open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_for_csv[0]))
        writer.writeheader()
        writer.writerows(rows_for_csv)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, help='existing xu2025 benchmark trajectory CSV')
    args = parser.parse_args(argv)
    source = Path(args.csv)
    with source.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    summary_path = source.with_suffix('.summary.json')
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else None
    paths = export_metric_report(rows, source, summary)
    for name, path in paths.items():
        print('{}: {}'.format(name, path))


if __name__ == '__main__':
    main()
