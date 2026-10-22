"""Counterexamples for step-netted cost, legacy data and audit tampering."""
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cost = load('cost_test', ROOT / 'abides-gym/abides_gym/execution/execution_cost.py')
provenance = load('cost_provenance_test', ROOT / 'abides-gym/abides_gym/execution/provenance.py')
reporting = load('cost_reporting_test', ROOT / 'xu_metric_report.py')


def example():
    # Within step 1, +500 and -500 net to zero. Later steps +1000 and
    # -1000 cost 1 each. Episode PnL=0; abs-per-fill/Q=3; correct cost=2.
    fills = [dict(seed=200, fill_id=i, order_id=i, side='SELL',
                  execution_time_ns=1612517430000000123,
                  receipt_time_ns=1612517430000000124,
                  quantity=250, price_cents=price, entry_price_cents=100,
                  pnl_cents=(price-100)*250, decision_step=step)
             for i, (price, step) in enumerate(((102, 1), (98, 1), (104, 2), (96, 3)), 1)]
    row = dict(seed=200, mode='moe', market_profile='xu2025', executed=1000,
               remaining=0, fill_quantity=1000, fill_count=4, steps=3,
               realized_fill_pnl=0., slippage_reward=0., terminal_penalty=0., reward=0.,
               execution_cost=2., execution_cost_definition=cost.DEFINITION)
    return fills, row


def test_net_within_step_absolute_between_steps():
    fills, row = example()
    assert cost.cost_from_ledger(fills, 1000, 3) == 2
    assert abs(sum(f['pnl_cents'] for f in fills))/1000 == 0
    assert sum(abs(f['pnl_cents']) for f in fills)/1000 == 3
    provenance.validate_fill_records(fills, row)


def test_csv_strings_and_large_timestamp_do_not_change_step_membership():
    fills, row = example()
    provenance.validate_fill_records([{k: str(v) for k, v in f.items()} for f in fills],
                                     {k: str(v) for k, v in row.items()})


def test_terminal_penalty_is_excluded_for_partial_and_empty_execution():
    fills, row = example()
    fills = fills[:3]
    row.update(executed=750, remaining=250, fill_quantity=750, fill_count=3,
               realized_fill_pnl=1000., slippage_reward=1., terminal_penalty=-.25,
               reward=.75, execution_cost=1.)
    provenance.validate_fill_records(fills, row)
    assert cost.cost_from_ledger([], 1000, 78) == 0
    row.update(executed=0, remaining=1000, fill_quantity=0, fill_count=0,
               realized_fill_pnl=0., slippage_reward=0., terminal_penalty=-1.,
               reward=-1., execution_cost=0.)
    provenance.validate_fill_records([], row)


@pytest.mark.parametrize('replacement', [None, '', 0, -1, 1.5, True, float('nan'), 4])
def test_missing_or_invalid_step_membership_is_rejected(replacement):
    fills, _ = example()
    fills[0]['decision_step'] = replacement
    with pytest.raises(ValueError, match='decision_step'):
        cost.cost_from_ledger(fills, 1000, 3)


@pytest.mark.parametrize('parent', [0, -1, 1.5, True, float('nan'), float('inf')])
def test_invalid_normalization_is_rejected(parent):
    with pytest.raises(ValueError, match='parent_order_size'):
        cost.step_cost(100, parent)


def test_same_step_positive_negative_and_buy_sign_reversal():
    assert cost.step_cost(-1000, 1000) == cost.step_cost(1000, 1000) == 1
    fills, _ = example()
    for fill in fills:
        fill['pnl_cents'] *= -1
    assert cost.cost_from_ledger(fills, 1000, 3) == 2


def test_cost_and_grouping_tampering_are_detected():
    fills, row = example()
    with pytest.raises(ValueError, match='execution_cost differs'):
        provenance.validate_fill_records(fills, dict(row, execution_cost=3.))
    fills[-1]['decision_step'] = 2  # now the last two fills cancel within a step
    with pytest.raises(ValueError, match='execution_cost differs'):
        provenance.validate_fill_records(fills, row)


@pytest.mark.parametrize('changes', [
    {'execution_cost': -1}, {'execution_cost': float('nan')},
    {'execution_cost': float('inf')}, {'execution_cost_definition': 'unknown'},
    {'execution_cost_definition': ''},
])
def test_bad_aggregate_cost_rejected(changes):
    _, row = example()
    with pytest.raises(reporting.MetricReportError):
        reporting.local_values(dict(row, **changes))


def test_triangle_inequality_and_legacy_unavailable():
    _, row = example()
    with pytest.raises(ValueError, match='smaller'):
        cost.validated_cost(dict(row, slippage_reward=3))
    old = dict(row)
    del old['execution_cost']
    del old['execution_cost_definition']
    assert cost.validated_cost(old) is None
    report = reporting.build_metric_report([old])
    item = report['local_metrics']['local_execution_cost_cents_per_parent_share']
    assert item['mean'] is None and item['count'] == 0 and item['missing_count'] == 1


def test_cost_report_mean_se_units_and_no_published_delta(tmp_path):
    _, row = example()
    report = reporting.build_metric_report([row, dict(row, seed=201, execution_cost=4.)])
    metric = report['local_metrics']['local_execution_cost_cents_per_parent_share']
    assert metric['mean'] == 3. and metric['standard_error'] == 1.
    assert metric['count'] == 2 and metric['missing_count'] == 0
    assert metric['unit'] == 'cents/parent-order share'
    assert report['local_metrics']['local_execution_cost_usd_per_parent_share']['mean'] == .03
    assert report['published_comparison']['Execution Cost']['difference'] is None
    source = tmp_path / 'source.csv'
    source.write_text('original')
    paths = reporting.export_metric_report([row], source, output_prefix=tmp_path/'new'/'cost')
    assert source.read_text() == 'original'
    assert 'SUM_t ABS(pnl_t)' in paths['markdown'].read_text()
