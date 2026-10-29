"""Evaluate a standalone G artifact on a new, disjoint set of market seeds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))

from abides_gym.execution import provenance
from abides_gym.execution.device import prepare_device
from abides_gym.execution.fills import write_fill_ledger
from abides_gym.execution.generalist_evaluation import evaluate_generalist
from abides_gym.execution.generalist_math import LNGeneralist
from abides_gym.execution.generalist_config import seed_partitions
from abides_gym.execution.generalist_storage import load_artifact


def run_evaluation(checkpoint, output, seeds, device='cpu', evaluator=evaluate_generalist):
    """Load G safely and write a new JSON report plus per-seed fill ledgers."""
    state, artifact = load_artifact(checkpoint)
    metadata = artifact['metadata']
    if metadata.get('trained') is not True or metadata.get('market_profile') not in ('xu2025', 'rmsc04'):
        raise ValueError('artifact must contain a trained G and a supported market profile')
    seeds = provenance.validate_seeds(seeds, 'evaluation')
    partitions = seed_partitions(metadata['partitions'], evaluation=seeds)
    dimensions = (metadata['observation_dim'], metadata['action_dim'], metadata['hidden_size'])
    if (any(isinstance(value, bool) or not isinstance(value, int) for value in dimensions)
            or dimensions[0] != 11 or dimensions[1] < 3 or dimensions[2] != 128):
        raise ValueError('unsupported generalist model dimensions')
    levels = metadata.get('limit_levels', dimensions[1] - 2)
    if isinstance(levels, bool) or not isinstance(levels, int) or levels != dimensions[1] - 2:
        raise ValueError('artifact limit_levels and action_dim disagree')
    setup = metadata.get('training_setup', 'rlte-code')
    if setup not in ('paper', 'rlte-code'):
        raise ValueError('unsupported generalist training setup')
    mean = np.asarray(metadata['observation_mean'], dtype=np.float32)
    scale = np.asarray(metadata['observation_scale'], dtype=np.float32)
    if (mean.shape != (11,) or scale.shape != (11,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('invalid generalist observation preprocessing')
    output = Path(output)
    ledger_dir = output.with_suffix('.fills')
    if output.exists() or ledger_dir.exists():
        raise FileExistsError('output report or fill directory already exists')
    selected, compute = prepare_device(device)
    model = LNGeneralist(*dimensions, initialization=setup)
    model.load_state_dict(state, strict=True)
    model.to(selected).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation reserves the report and avoids clobbering another run.
    with output.open('x', encoding='utf-8') as stream:
        try:
            ledger_dir.mkdir()
            written = set()
            def fill_callback(seed, records, result):
                if seed not in seeds or seed in written:
                    raise ValueError('unexpected or duplicate fill ledger seed')
                write_fill_ledger(ledger_dir / ('seed-{}.csv'.format(seed)), records)
                written.add(seed)

            results = evaluator(model, seeds, mean, scale, profile=metadata['market_profile'],
                                fill_callback=fill_callback,
                                progress=lambda row: print(json.dumps(row), flush=True))
            if len(results) != len(seeds) or [int(row['seed']) for row in results] != seeds:
                raise ValueError('evaluator results do not match requested seeds')
            if written != set(seeds):
                raise ValueError('evaluator did not export every fill ledger')
            report = dict(status='complete', checkpoint=str(Path(checkpoint).resolve()),
                          checkpoint_weights_sha256=artifact['weights_sha256'],
                          action_selection='deterministic_transform_of_latent_mean',
                          model_dimensions=dict(observation=dimensions[0], action=dimensions[1],
                                                hidden=dimensions[2], limit_levels=levels),
                          training_setup=metadata.get('training_setup', 'legacy-unspecified'),
                          observation_normalization=metadata.get('observation_normalization'),
                          market_profile=metadata['market_profile'], seed_partitions=partitions,
                          training_source_fingerprint=metadata.get('source_fingerprint'),
                          evaluation_runtime=provenance.runtime_fingerprint(),
                          evaluation_environment=provenance.effective_environment(metadata['market_profile']),
                          compute=compute, results=results,
                          fill_ledgers={str(seed): str((ledger_dir / ('seed-{}.csv'.format(seed))).resolve())
                                        for seed in seeds})
            stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
        except BaseException as error:
            stream.write(json.dumps(dict(status='error', error=type(error).__name__,
                                         message=str(error)), indent=2) + '\n')
            raise
    print(json.dumps(dict(event='evaluation_complete', output=str(output),
                          trajectories=len(results))), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='standalone G artifact directory')
    parser.add_argument('--output', required=True, help='new JSON report path')
    parser.add_argument('--seed-start', type=int, required=True, help='first new held-out market seed')
    parser.add_argument('--trajectories', type=int, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.seed_start < 0 or args.trajectories < 1:
        parser.error('seed-start must be nonnegative and trajectories positive')
    run_evaluation(args.checkpoint, args.output,
                   list(range(args.seed_start, args.seed_start + args.trajectories)), args.device)


if __name__ == '__main__':
    main()
