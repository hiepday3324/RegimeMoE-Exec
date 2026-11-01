"""Train standalone ABIDES G using the RLTE paper setup (or explicit legacy mode)."""
import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))


def parse_config(argv=None):
    from abides_gym.execution.generalist_config import resolve_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='new G-only run directory')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--profile', choices=('xu2025', 'rmsc04'), default=None,
                        help='market profile (default xu2025)')
    parser.add_argument('--device', default=None, help='learner device (default cpu)')
    parser.add_argument('--training-setup', choices=('paper', 'rlte-code'), default=None,
                        help='paper follows RLTE publication; rlte-code retains prior setup')
    parser.add_argument('--limit-levels', type=int, default=None,
                        help='limit order levels (default 5 for paper, 2 for rlte-code)')
    parser.add_argument('--seed', type=int, default=None, help='model/policy RNG seed (default 7)')
    parser.add_argument('--train-start', type=int, default=None, help='first training market seed (default 7)')
    parser.add_argument('--train-seeds', type=int, default=None,
                        help='reserved training seed count (fresh: automatic budget; replay: 1024)')
    parser.add_argument('--seed-strategy', choices=('fresh', 'replay'), default=None,
                        help='fresh uses each market seed once; replay samples with replacement')
    parser.add_argument('--validation-start', type=int, default=None, help='default 1000000')
    parser.add_argument('--validation-seeds', type=int, default=None, help='default 2')
    parser.add_argument('--test-start', type=int, default=None, help='default 2000000')
    parser.add_argument('--test-seeds', type=int, default=None,
                        help='test episodes (paper default 10000, rlte-code 2; override for smoke runs)')
    parser.add_argument('--observation-normalization',
                        choices=('fixed-units', 'training-inactive'), default=None,
                        help='paper: fixed ABIDES feature units; legacy: train-only inactive calibration')
    parser.add_argument('--normalizer-seeds', type=int, default=None,
                        help='calibration seeds (fixed-units: 0; training-inactive default: 1)')
    parser.add_argument('--updates', type=int, default=None,
                        help='gradient updates (default 400 for paper, 2 for rlte-code)')
    parser.add_argument('--batch-episodes', type=int, default=None,
                        help='complete episodes per update (default 1280 for paper, 2 for rlte-code)')
    parser.add_argument('--collection', choices=('sequential', 'parallel'), default=None,
                        help='parallel uses spawned CPU simulators and central batched inference')
    parser.add_argument('--workers', type=int, default=None,
                        help='simulator processes for parallel collection (default 1)')
    parser.add_argument('--validation-every', type=int, default=None,
                        help='validation interval (default final update for paper, 1 for rlte-code)')
    args = parser.parse_args(argv)
    config = vars(args).copy()
    config.pop('output')
    config.pop('resume')
    try:
        config = resolve_config(config)
    except ValueError as error:
        parser.error(str(error))
    return args, config


def main():
    args, config = parse_config()
    from abides_gym.execution.generalist_training import run_generalist
    run_generalist(args.output, config, resume=args.resume)


if __name__ == '__main__':
    main()
