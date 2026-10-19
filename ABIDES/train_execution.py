"""Train G then F/A on a market profile, calibrate and evaluate the router."""
import argparse
import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(root / 'checkpoints' / 'xu2025-draft-trained'))
    parser.add_argument('--profile', choices=('xu2025', 'rmsc04'), default='xu2025')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu', help='policy device: cpu, cuda, cuda:N, or auto')
    parser.add_argument('--train-seeds', type=int, default=12)
    parser.add_argument('--episodes', type=int, default=8, help='episodes per G/F/A stage; increase for research runs')
    parser.add_argument('--bo-calls', type=int, default=4, help='validation BO budget; increase for research runs')
    parser.add_argument('--fa-tail-fraction', type=float, default=0.25,
                        help='training seed fraction in each signed-flow tail')
    parser.add_argument('--min-directional-persistence', type=float, default=0.60,
                        help='minimum fraction of traded bins aligned with F or A')
    parser.add_argument('--screen-only', action='store_true',
                        help='collect and report seed flow only; no model training (allows one seed)')
    args = parser.parse_args()
    if (Path(args.output) / 'manifest.json').exists():
        parser.error('output already contains a checkpoint; select a new --output directory')
    print(json.dumps(dict(event='initializing', profile=args.profile,
                          train_seeds=args.train_seeds, screen_only=args.screen_only)), flush=True)
    from abides_gym.execution.learning import run_training
    run_training(
        args.output, args.seed, args.train_seeds, args.episodes, args.bo_calls,
        args.profile, args.fa_tail_fraction, args.min_directional_persistence,
        screen_only=args.screen_only, device=args.device,
    )
