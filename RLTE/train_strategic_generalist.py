"""Scratch Strategic20 G400, optionally followed by natural-conditioned F/A300."""
from __future__ import annotations
import subprocess
import sys
import strategic_training_common as s


def main():
    args=s.arguments('generalist')
    checkpoint=s.generalist(args)
    if args.then_specialists and checkpoint is not None:
        output=args.output_dir.parent/(args.output_dir.name.replace('G400','FA300_from_G400'))
        command=[sys.executable,'-u','-B',str(s.ROOT/'train_strategic_specialists.py'),
            '--generalist-checkpoint',str(checkpoint),'--output-dir',str(output),'--device',args.device,'--workers',str(args.workers)]
        if args.check_pipeline:command+=['--check-pipeline']
        if args.resume and output.exists():command+=['--resume']
        subprocess.run(command,check=True)


if __name__=='__main__':main()
