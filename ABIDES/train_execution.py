"""Train G then F/A on rmsc04, calibrate router, save and evaluate checkpoints."""
import argparse
from pathlib import Path
import sys
root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(root / 'checkpoints' / 'rmsc04-draft-trained'))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--train-seeds', type=int, default=12)
    parser.add_argument('--episodes', type=int, default=8, help='episodes per G/F/A stage; increase for research runs')
    parser.add_argument('--bo-calls', type=int, default=4, help='validation BO budget; increase for research runs')
    args = parser.parse_args()
    if (Path(args.output) / 'manifest.json').exists():
        parser.error('output already contains a checkpoint; select a new --output directory')
    from abides_gym.execution.learning import run_training
    run_training(args.output, args.seed, args.train_seeds, args.episodes, args.bo_calls)
