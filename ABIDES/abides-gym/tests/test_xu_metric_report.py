"""Pure-reporting tests: no ABIDES market, Gym, Torch or checkpoint required."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('xu_metric_report_under_test', ROOT / 'xu_metric_report.py')
reporting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporting)


def row(seed, pnl_cents=2000., remaining=0, terminal_penalty=0.):
    return dict(seed=seed, mode='moe', market_profile='xu2025',
                reward=pnl_cents / 1000 + terminal_penalty,
                slippage_reward=pnl_cents / 1000,
                terminal_penalty=terminal_penalty, executed=1000 - remaining,
                remaining=remaining, fill_quantity=1000 - remaining,
                realized_fill_pnl=pnl_cents, steps=78)


def test_profit_is_derived_from_fill_pnl_in_cents_and_has_explicit_units():
    result = reporting.build_metric_report([row(200, 2000.), row(201, -1000.)])
    local = result['local_metrics']
    assert local['local_normalized_profit_cents_per_parent_share']['mean'] == .5
    assert local['local_normalized_profit_usd_per_parent_share']['mean'] == .005
    assert local['local_fill_pnl_usd']['mean'] == 5.
    assert local['local_normalized_profit_cents_per_parent_share']['standard_error'] == pytest.approx(1.5)
    assert result['published_comparison']['Profit']['difference'] is None
    assert result['published_comparison']['Execution Cost']['local_equivalent_value'] is None
    assert result['published_reference']['execution_cost']['mean'] == 1.445


def test_reward_and_profit_are_not_merged():
    result = reporting.build_metric_report([row(200, 2000., remaining=10, terminal_penalty=-10)])
    assert result['local_metrics']['local_reward']['mean'] == -8
    assert result['local_metrics']['local_normalized_profit_cents_per_parent_share']['mean'] == 2
    assert result['local_metrics']['local_fill_pnl_usd']['mean'] == 20
    assert result['local_metrics']['local_reward']['standard_error'] is None


@pytest.mark.parametrize('edit,reason', [
    ({'slippage_reward': 10}, 'slippage_reward'),
    ({'realized_fill_pnl': float('nan')}, 'nonfinite'),
    ({'reward': 123}, 'reward components'),
    ({'executed': 400}, 'inventory'),
    ({'fill_quantity': 1}, 'fill quantity'),
    ({'market_profile': 'rmsc04'}, 'xu2025'),
])
def test_invalid_rows_cannot_be_passed_as_reconciled(edit, reason):
    bad = dict(row(200), **edit)
    with pytest.raises(reporting.MetricReportError, match=reason):
        reporting.build_metric_report([bad])


def test_report_writes_no_xu_difference_and_preserves_source(tmp_path):
    csv_path = tmp_path / 'run.csv'
    original = b'seed,mode\n200,moe\n'
    csv_path.write_bytes(original)
    paths = reporting.export_metric_report(
        [row(200), row(201, -1000.)], csv_path,
        source_summary=dict(status='complete', market_profile='xu2025', seeds=[200, 201]))
    assert csv_path.read_bytes() == original
    contents = json.loads(paths['json'].read_text())
    assert contents['seeds'] == [200, 201]
    assert contents['published_comparison']['Profit']['difference'] is None
    assert '09:30:30' in paths['markdown'].read_text()
    with paths['comparison_csv'].open(newline='') as stream:
        lines = list(csv.DictReader(stream))
    assert lines[0]['published_mean'] == '67.59'
    assert lines[0]['numeric_difference'] == ''
    assert lines[1]['local_mean'] == ''
    assert 'N_A' in lines[1]['status']
    with pytest.raises(FileExistsError):
        reporting.export_metric_report([row(200)], csv_path)


def test_duplicate_seeds_and_incomplete_summary_fail(tmp_path):
    with pytest.raises(reporting.MetricReportError, match='duplicate'):
        reporting.build_metric_report([row(200), row(200)])
    with pytest.raises(reporting.MetricReportError, match='not complete'):
        reporting.build_metric_report([row(200)], {'status': 'running'})
    with pytest.raises(reporting.MetricReportError, match='seeds differ'):
        reporting.build_metric_report([row(200)], {'status': 'complete', 'seeds': [201]})
