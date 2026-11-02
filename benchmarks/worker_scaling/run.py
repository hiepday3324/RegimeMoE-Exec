"""Compare worker counts with a frozen checkpoint; never modifies training files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / 'ABIDES' / package))
import numpy as np
import torch
from abides_gym.execution.generalist_parallel import ParallelCollector
from abides_gym.execution.generalist_math import LNGeneralist, ln_std
from abides_gym.execution.learning import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--contended', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checkpoint = Path(__file__).with_name('checkpoint_snapshot.pt')
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = data['state']
    config = data['identity']['config']['config']
    model = LNGeneralist(action_dim=config['limit_levels'] + 2).to(args.device)
    model.load_state_dict(state['model'])
    model.eval()
    if args.device.startswith('cuda'):
        torch.ones(1, device=args.device).sum().item()
        torch.cuda.synchronize()
    metadata = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    checkpoint_update=state['update'], device=str(next(model.parameters()).device),
                    gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                    contended=args.contended, profile=config['profile'], episodes_per_trial=24,
                    counts=[4, 6, 8, 10, 12], repeats=2,
                    std=ln_std(state['update'], config['updates'], schedule='paper'),
                    collector_sha256=hashlib.sha256((ROOT/'ABIDES/abides-gym/abides_gym/execution/generalist_parallel.py').read_bytes()).hexdigest())
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    results = []
    for repeat, counts in enumerate(([6, 4, 8, 12, 10], [10, 12, 8, 4, 6])):
        seeds = list(range(7 + repeat*24, 31 + repeat*24))
        reference = None
        for workers in counts:
            started = time.monotonic()
            with ParallelCollector(workers, make_env, config['limit_levels'], config['profile']) as collector:
                collection_started = time.monotonic()
                rows = collector.collect(model, seeds, state['mean'], state['scale'],
                    metadata['std'], config['seed'], repeat*24,
                    progress=lambda i,s,n: print(json.dumps(dict(event='episode',repeat=repeat,workers=workers,seed=s,steps=n)), flush=True))
                if args.device.startswith('cuda'): torch.cuda.synchronize()
                collection_seconds = time.monotonic()-collection_started
                runtime = collector.runtime()
            seconds = time.monotonic()-started
            if reference is None: reference = rows
            matching = True
            max_delta = 0.
            for first, second in zip(reference, rows):
                matching = matching and first[3] == second[3]
                for a,b in zip(first[:3],second[:3]):
                    if np.shape(a) != np.shape(b):
                        matching = False
                        continue
                    max_delta = max(max_delta,float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
                    matching = matching and np.allclose(a,b,rtol=1e-5,atol=1e-5)
            record = dict(repeat=repeat,workers=workers,seconds=seconds,
                          collection_seconds=collection_seconds,episodes=len(rows),
                          transitions=sum(len(r[2]) for r in rows),
                          remaining_quantity=[r[3] for r in rows],
                          matches_repeat_reference=bool(matching),max_abs_delta=max_delta,runtime=runtime)
            torch.save(rows,args.output/('trajectories_r{}_w{}.pt'.format(repeat,workers)))
            results.append(record)
            (args.output/'results.json').write_text(json.dumps(results,indent=2))
            print(json.dumps(dict(event='trial_complete',**record)),flush=True)
    summary = [dict(workers=w,mean_seconds=float(np.mean([r['seconds'] for r in results if r['workers']==w])),
                    episodes_per_second=48/sum(r['seconds'] for r in results if r['workers']==w))
               for w in metadata['counts']]
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
