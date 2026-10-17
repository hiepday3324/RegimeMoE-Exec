"""Evaluate a Xu-profile ABIDES checkpoint on fresh trajectories.

The output contains local environment reward/fill measures. It intentionally
does not relabel them as Xu et al.'s Profit or Execution Cost metrics.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / package))


def summarize(rows):
    keys = (
        'reward', 'slippage_reward', 'terminal_penalty', 'executed', 'remaining',
        'fill_count', 'fill_quantity', 'realized_fill_pnl', 'steps',
    )
    result = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        result[key] = {
            'mean': float(values.mean()),
            'std': float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            'standard_error': float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='trained format-v2 checkpoint directory')
    parser.add_argument('--output', default=str(ROOT / 'results' / 'xu2025-baseline.csv'))
    parser.add_argument('--trajectories', type=int, default=100)
    parser.add_argument('--seed-start', type=int, default=None,
                        help='first held-out seed; default is one past every seed in the checkpoint manifest')
    args = parser.parse_args()
    if args.trajectories < 1 or (args.seed_start is not None and args.seed_start < 0):
        parser.error('--trajectories must be positive and --seed-start nonnegative')

    from abides_gym.execution.learning import evaluate, load_bundle

    experts, router, metadata = load_bundle(args.checkpoint)
    if metadata.get('market_profile') != 'xu2025':
        parser.error('checkpoint was not trained/calibrated with --profile xu2025')
    used_seeds = list(metadata.get('training_seeds', []))
    used_seeds += list(metadata.get('validation_seeds', []))
    used_seeds += list(metadata.get('test_seeds', []))
    seed_start = args.seed_start if args.seed_start is not None else max(used_seeds, default=-1) + 1
    seeds = list(range(seed_start, seed_start + args.trajectories))
    rows = evaluate(experts, seeds, router, profile='xu2025')

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        'market_profile': 'xu2025',
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'trajectory_count': len(rows),
        'seeds': seeds,
        'metrics': summarize(rows),
        'comparison_note': (
            'These ABIDES-Gym rewards and fill measures are not asserted equivalent '
            'to Xu et al. (2025) Profit or Execution Cost.'
        ),
    }
    summary_path = output.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'csv': str(output), 'summary': str(summary_path), 'metrics': summary['metrics']}, indent=2))


if __name__ == '__main__':
    main()
