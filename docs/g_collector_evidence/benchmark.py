import sys, importlib.util, json, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
for package in ('abides-core','abides-markets','abides-gym'):
    sys.path.insert(0,str(root/'ABIDES'/package))
import numpy as np
import torch
from abides_gym.execution.generalist_parallel import ParallelCollector
from abides_gym.execution.generalist_math import LNGeneralist
from abides_gym.execution.generalist_config import fixed_observation_normalizer
from abides_gym.execution.learning import make_env
spec=importlib.util.spec_from_file_location('abides_gym.execution.legacy_parallel',str(Path(__file__).with_name('baseline_collector.py')))
legacy=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=legacy
spec.loader.exec_module(legacy)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model=LNGeneralist()
    mean,scale=fixed_observation_normalizer()
    output=Path('g_collector_baseline_rerun.json' if '--baseline-only' in sys.argv else 'g_collector_benchmark_rerun.json')
    if output.exists():
        raise FileExistsError(str(output))
    results=[]
    reference=None
    variants = [('original',legacy.ParallelCollector,4)] if '--baseline-only' in sys.argv else [('original',legacy.ParallelCollector,4),('ready',ParallelCollector,4),('ready',ParallelCollector,6)]
    for name, cls, workers in variants:
        t=time.monotonic()
        with cls(workers,make_env,5,'xu2025') as c:
            rows=c.collect(model,list(range(7,19)),mean,scale,1.,7,0,
                progress=lambda i,s,n: print(json.dumps({'event':'episode','variant':name,'workers':workers,'seed':s,'steps':n}),flush=True))
        elapsed=time.monotonic()-t
        if reference is None: reference=rows
        matching=True
        max_delta=0.
        for a,b in zip(reference,rows):
            for x,y in zip(a[:3],b[:3]):
                if np.shape(x)!=np.shape(y): matching=False; continue
                max_delta=max(max_delta,float(np.max(np.abs(np.asarray(x)-np.asarray(y)))))
                matching=matching and np.allclose(x,y,rtol=1e-5,atol=1e-5)
        results.append(dict(variant=name,workers=workers,seconds=elapsed,episodes=len(rows),transitions=sum(len(r[2]) for r in rows),complete=all(r[3]==0 for r in rows),matches_reference=bool(matching),max_abs_delta=max_delta,device='cpu'))
        print(json.dumps(results[-1]),flush=True)
        output.write_text(json.dumps(results,indent=2))
