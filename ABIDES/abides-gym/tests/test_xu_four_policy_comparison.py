"""Pure stdlib four-policy reporting checks. Does not import Gym or Torch."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('four_way_report_under_test', ROOT / 'compare_xu2025_policies.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def row(mode, seed, pnl, remaining=0):
    return dict(seed=seed, mode=mode, market_profile='xu2025',
                slippage_reward=pnl / 1000., terminal_penalty=-remaining,
                reward=pnl / 1000. - remaining,
                executed=1000-remaining, remaining=remaining, fill_quantity=1000-remaining,
                realized_fill_pnl=pnl, steps=78)


def make_sources():
    sources = {}
    for mode, pnl in zip(compare.MODES, (2000., 1000., 1200., 800.)):
        data = [row(mode, 200, pnl), row(mode, 201, pnl + 2000)]
        sources[mode] = dict(rows=data, metrics=compare.reporting.build_metric_report(data),
                             source_tree_sha256='same tree', versions={'python':'3.8'},
                             environment_sha256='same market', policy_device='cpu')
    return sources


def test_four_way_mean_and_paired_profit():
    result = compare.build_comparison(make_sources())
    assert result['trajectory_count'] == 2
    assert result['seeds'] == [200, 201]
    p = {(x['metric'], x['policy']): x for x in result['local_results']}
    assert p['profit_cents_per_parent_share', 'moe']['mean'] == 3.
    assert p['profit_cents_per_parent_share', 'g']['mean'] == 2.
    assert p['profit_cents_per_parent_share', 'f']['mean'] == 2.2
    assert p['profit_cents_per_parent_share', 'a']['mean'] == pytest.approx(1.8)
    deltas = {(x['metric'], x['comparison']): x for x in result['paired_local_differences']}
    assert deltas['profit_cents_per_parent_share','moe_minus_g']['mean'] == 1.
    assert deltas['profit_cents_per_parent_share','moe_minus_f']['mean'] == pytest.approx(.8)
    assert deltas['profit_cents_per_parent_share','moe_minus_a']['mean'] == pytest.approx(1.2)
    assert result['xu_profit_difference'] is None
    assert result['xu_execution_cost_equivalent'] is None
    assert result['xu_reference']['profit']['mean'] == 67.59
    assert result['xu_reference']['execution_cost']['mean'] == 1.445


def test_mismatched_seeds_rejected():
    data=make_sources()
    data['f']['rows'][0]['seed']=1000
    data['f']['metrics']=compare.reporting.build_metric_report(data['f']['rows'])
    with pytest.raises(compare.ComparisonError,match='same evaluation seeds'):
        compare.build_comparison(data)


def test_mismatched_source_or_device_rejected():
    for key,value in (('source_tree_sha256','changed'),('versions',{'gym':'other'}),
                      ('environment_sha256','changed'),('policy_device','cuda')):
        data=make_sources()
        data['a'][key]=value
        with pytest.raises(compare.ComparisonError,match=key):
            compare.build_comparison(data)


def test_malformed_f_or_a_metrics_rejected():
    for mode in ('f','a'):
        data = make_sources()
        data[mode]['rows'][0]['mode'] = 'g'
        with pytest.raises(compare.reporting.MetricReportError,match='different policy modes'):
            compare.reporting.build_metric_report(data[mode]['rows'])


def test_exports_refuse_overwrite_and_do_not_invent_xu_difference(tmp_path):
    result=compare.build_comparison(make_sources())
    paths=compare.export(result,tmp_path/'four_policy')
    report=paths['markdown'].read_text()
    assert 'Xu et al.' in report
    assert 'not run' in report.lower()
    assert '**N/A**' in report
    with paths['local_csv'].open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==4*len(compare.METRICS)
    with paths['paired_csv'].open(newline='') as stream:
        pairs=list(csv.DictReader(stream))
    assert len(pairs)==3*len(compare.METRICS)
    saved=json.loads(paths['json'].read_text())
    assert saved['xu_profit_difference'] is None
    with pytest.raises(FileExistsError):
        compare.export(result,tmp_path/'four_policy')


def test_standalone_metric_report_accepts_experts():
    for mode in ('f','g','a'):
        result=compare.reporting.build_metric_report([row(mode,200,1000.)])
        assert result['policy_mode']==mode
        assert result['local_metrics']['local_fill_pnl_usd']['mean'] == 10.
