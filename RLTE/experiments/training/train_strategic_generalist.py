"""Scratch Strategic20 G400, optionally followed by natural-conditioned F/A300."""
from __future__ import annotations
import subprocess
import sys
from regimemoe.training.strategic20 import strategic_training_common as s


def main():
    args=s.arguments('generalist')
    checkpoint=s.generalist(args)
    if args.then_specialists and checkpoint is not None:
        name = args.output_dir.name
        specialists_owner = name.replace('G400', 'FA300_from_G400')
        if specialists_owner == name:
            specialists_owner = f'{name}_FA300'
        output = args.output_dir.parent / specialists_owner
        command=[sys.executable,'-u','-B','-m','experiments.training.train_strategic_specialists',
            '--generalist-checkpoint',str(checkpoint),'--output-dir',str(output),'--device',args.device,'--workers',str(args.workers),'--seed-offset',str(args.seed_offset)]
        if args.check_pipeline:command+=['--check-pipeline']
        if args.resume and output.exists():command+=['--resume']
        subprocess.run(command,cwd=s.ROOT,check=True)


if __name__=='__main__':main()
