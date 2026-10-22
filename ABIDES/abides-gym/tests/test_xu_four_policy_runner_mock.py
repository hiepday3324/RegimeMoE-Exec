"""Benchmark-to-comparison smoke without ABIDES/Gym simulation dependencies."""
import importlib.util
import json
import csv
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

runner=module('runner_for_four_policy',ROOT/'benchmark_xu2025_baseline.py')
comparison=module('comparison_for_runner_mock',ROOT/'compare_xu2025_policies.py')


def checkpoint(tmp_path):
    path=tmp_path/'checkpoints'/'trained'
    path.mkdir(parents=True)
    meta=dict(market_profile='xu2025', trained=True,format_version=2,
              router_formula=runner.provenance.ROUTER_FORMULA, action_dim=4,hidden_size=8,
              gaussian_std=.5,observation_mean=[0.]*11,observation_scale=[1.]*11,
              training_seeds=list(range(7,19)),validation_seeds=[19,20],test_seeds=[21,22],
              router={'normalizer':{'source':'training_only','sample_count':2}})
    (path/'manifest.json').write_text(json.dumps(meta))
    for name in ('F','G','A'):
        (path/(name+'.pt')).write_bytes(b'fixture weights '+name.encode())
    return path,meta


def test_four_runners_reconcile_and_produce_qualified_comparison(tmp_path, monkeypatch):
    cp,meta=checkpoint(tmp_path)
    modes=[]
    # Source price cents=102, entry=100, 1000 shares => 2000 pnl cents
    # Distinct fake prices per policy make policy routing directly observable.
    prices={'moe':104.,'g':102.,'f':103.,'a':101.}
    def evaluate(experts, seeds, router=None, mode='moe', profile=None,
                 progress=None,progress_every=10,fill_callback=None):
        modes.append(mode)
        pnl=1000*(prices[mode]-100.)
        row=dict(seed=seeds[0],mode=mode,market_profile=profile,reward=pnl/1000,
                 slippage_reward=pnl/1000,terminal_penalty=0.,executed=1000,
                 remaining=0,fill_count=1,fill_quantity=1000,realized_fill_pnl=pnl,
                 steps=78, execution_cost=abs(pnl)/1000,
                 execution_cost_definition=runner.metric_report.COST['DEFINITION'])
        fill=dict(seed=seeds[0],fill_id=1,order_id=1,side='SELL',
                  execution_time_ns=100,receipt_time_ns=101,quantity=1000,
                  price_cents=prices[mode],entry_price_cents=100,pnl_cents=pnl,decision_step=1)
        fill_callback(seeds[0],[fill],row)
        return [row]
    # Mock only the writer imported lazily by the runner; preserve the real
    # provenance validator and all aggregate/report logic.
    fill_mod=types.ModuleType('abides_gym.execution.fills')
    def write_fill_ledger(path, records):
        with Path(path).open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=runner.provenance.FILL_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
    fill_mod.write_fill_ledger=write_fill_ledger
    monkeypatch.setitem(sys.modules,'abides_gym',types.ModuleType('abides_gym'))
    monkeypatch.setitem(sys.modules,'abides_gym.execution',types.ModuleType('abides_gym.execution'))
    monkeypatch.setitem(sys.modules,'abides_gym.execution.fills',fill_mod)
    monkeypatch.setattr(runner,'_load_execution',lambda: (
        evaluate,lambda *a,**k:([SimpleNamespace(compute={'policy_device':'cpu'})],None,meta)))
    paths={}
    for mode in ('moe','g','f','a'):
        csv_file=tmp_path/'results'/('seed_200_'+mode+'.csv')
        result=runner.run_benchmark(cp,csv_file,trajectories=1,seed_start=200,
                                     mode=mode,heartbeat_seconds=0)
        assert result['status']=='complete'
        assert result['metrics']['execution_cost']['mean'] == abs(1000*(prices[mode]-100))/1000
        assert result['policy_mode']==mode
        assert result['provenance']['arguments']['mode']==mode
        assert csv_file.with_suffix('.metrics.md').exists()
        paths[mode]=str(csv_file)
    assert modes==['moe','g','f','a']
    hashes={name:runner.provenance.digest(cp/name) for name in runner.provenance.CHECKPOINT_FILES}
    src={mode:comparison.read_benchmark(path,mode,cp.resolve(),hashes,1)
         for mode,path in paths.items()}
    result=comparison.build_comparison(src)
    assert result['xu_execution_cost_equivalent'] is None
    assert result['trajectory_count']==1
    assert result['xu_profit_difference'] is None
    by_policy={x['policy']:x['mean'] for x in result['local_results']
               if x['metric']=='profit_cents_per_parent_share'}
    assert by_policy=={'moe':4.,'g':2.,'f':3.,'a':1.}
    costs = {x['policy']: x['mean'] for x in result['local_results']
             if x['metric'] == 'execution_cost_cents_per_parent_share'}
    assert costs == by_policy
    pairs = {x['comparison']: x['mean'] for x in result['paired_local_differences']
             if x['metric'] == 'execution_cost_cents_per_parent_share'}
    assert pairs == {'moe_minus_g': 2., 'moe_minus_f': 1., 'moe_minus_a': 3.}
    outputs=comparison.export(result,tmp_path/'results'/'fourway')
    assert 'Published Xu' in outputs['markdown'].read_text()


def test_invalid_mode_fails_before_writing_files(tmp_path):
    cp,_=checkpoint(tmp_path)
    result_path=tmp_path/'should-not-exist.csv'
    with pytest.raises(runner.BenchmarkSetupError,match='mode must be'):
        runner.run_benchmark(cp,result_path,mode='invalid')
    assert not result_path.exists()
