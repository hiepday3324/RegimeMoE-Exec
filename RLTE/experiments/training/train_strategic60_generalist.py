"""Train scratch Strategic60 G400; optionally continue with natural BUY/SELL F/A.

Examples (run from RLTE with the r l t e Python environment)::
    python -B -m experiments.training.train_strategic60_generalist --preflight-only --device cuda --workers 8
    python -B -m experiments.training.train_strategic60_generalist --self-test --device cpu
    python -u -B -m experiments.training.train_strategic60_generalist --device cuda --workers 8
    python -u -B -m experiments.training.train_strategic60_generalist --then-specialists --device cuda --workers 8

--check-pipeline uses private verification seeds and only two updates of four
episodes. It never produces research-compatible parents. --stop-after-updates
is operational: research exploration still has the full 400-update horizon.
"""
from __future__ import annotations

import subprocess
import sys

from regimemoe.training.strategic60 import strategic60_training_common as s


def main():
    args = s.arguments('generalist')
    if args.self_test:
        return s.self_tests()
    if args.preflight_only:
        return s.preflight(args, 'generalist')
    checkpoint = s.generalist(args)
    if args.then_specialists and checkpoint is not None:
        output = args.specialists_output_dir
        command = [sys.executable, '-u', '-B', '-m', 'experiments.training.train_strategic60_specialists',
                   '--generalist-checkpoint', str(checkpoint), '--output-dir', str(output),
                   '--device', args.device, '--workers', str(args.workers), '--seed-offset', str(args.seed_offset)]
        if args.check_pipeline:
            command.append('--check-pipeline')
        if args.resume and output.exists():
            command.append('--resume')
        subprocess.run(command, cwd=s.ROOT, check=True)


if __name__ == '__main__':
    main()
