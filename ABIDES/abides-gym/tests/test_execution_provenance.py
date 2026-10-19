"""Metadata/preflight checks that never initialize the market or train policies."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'standalone_execution_provenance', ROOT / 'abides-gym/abides_gym/execution/provenance.py')
provenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provenance)


def metadata():
    return dict(trained=True, market_profile='xu2025', format_version=2,
                router_formula=provenance.ROUTER_FORMULA, action_dim=4, hidden_size=8,
                observation_mean=[0.] * 11, observation_scale=[1.] * 11, gaussian_std=.5,
                router=dict(normalizer=dict(source='training_only', sample_count=2)),
                training_seeds=[7, 8], validation_seeds=[19, 20], test_seeds=[21, 22])


def checkpoint(tmp_path, manifest):
    for name in ('F.pt', 'G.pt', 'A.pt'):
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    return tmp_path


@pytest.mark.parametrize('bad', [None, [], [True], [-1], [7.0], ['7'], [7, 7], [2 ** 32]])
def test_invalid_seeds_rejected(bad):
    m = metadata()
    m['training_seeds'] = bad
    with pytest.raises(ValueError):
        provenance.seed_partitions(m)


def test_uint32_seed_limit_and_partition_exclusion():
    m = metadata()
    assert provenance.seed_partitions(m, [2 ** 32 - 1])['evaluation_seeds'] == [2 ** 32 - 1]
    with pytest.raises(ValueError, match='overlap checkpoint'):
        provenance.seed_partitions(m, [7])


def test_inference_metadata_is_explicit_and_must_agree(tmp_path):
    m = metadata()
    m['inference'] = provenance.inference_metadata(m)
    assert m['inference']['parameters_frozen']
    assert not m['inference']['training_at_evaluation']
    assert 'SeedSequence' in m['inference']['moe_rng']
    assert provenance.validate_checkpoint(checkpoint(tmp_path, m)) == m
    m['inference']['action_sampling'] = 'deterministic'
    checkpoint(tmp_path, m)
    with pytest.raises(ValueError, match='inference metadata differs'):
        provenance.validate_checkpoint(tmp_path)


def test_generation_captures_source_config_weights_command_and_units(tmp_path):
    m = metadata()
    path = checkpoint(tmp_path, m)
    generated = provenance.generation_provenance(m, dict(trajectories=2), checkpoint=path)
    assert generated['schema_version'] == 1
    assert generated['command_argv'] == list(sys.argv)
    assert generated['checkpoint_sha256']['G.pt'] == provenance.digest(path / 'G.pt')
    assert generated['environment']['environment_kwargs']['parent_order_size'] == 1000
    assert generated['environment']['declared_background_population']['num_noise_agents'] == 300
    assert generated['runtime']['source_tree_sha256']
    assert generated['runtime']['python_executable'] == sys.executable
    assert generated['runtime']['versions']['python']
    assert not generated['research_readiness']['convergence_verified']
    assert generated['checkpoint_training_provenance'] == 'legacy_missing'
    assert not generated['environment']['timing_contract']['full_period_compliance_established']


def test_ledger_schema_agrees_with_writer_without_importing_gym():
    fill_spec = importlib.util.spec_from_file_location(
        'standalone_fills', ROOT / 'abides-gym/abides_gym/execution/fills.py')
    fills = importlib.util.module_from_spec(fill_spec)
    sys.modules[fill_spec.name] = fills
    fill_spec.loader.exec_module(fills)
    assert provenance.FILL_COLUMNS == fills.FILL_COLUMNS


def test_empty_fill_episode_reconciles_without_fabricated_reference():
    row = dict(seed=23, fill_count=0, fill_quantity=0, executed=0, remaining=1000,
               realized_fill_pnl=0., slippage_reward=0., terminal_penalty=-1., reward=-1.)
    provenance.validate_fill_records([], row)


def test_exported_fill_quantity_and_reward_cannot_bypass_reconciliation():
    row = dict(seed=23, fill_count=1, fill_quantity=1000, executed=1000, remaining=0,
               realized_fill_pnl=2000., slippage_reward=2., terminal_penalty=0., reward=2.)
    record = dict(seed=23, fill_id=1, order_id=10, side='SELL', execution_time_ns=100,
                  receipt_time_ns=101, quantity=1000, price_cents=102,
                  entry_price_cents=100, pnl_cents=2000)
    provenance.validate_fill_records([record], row)
    for change in ({'quantity': 999}, {'execution_time_ns': 102}, {'price_cents': float('inf')},
                   {'fill_id': 2}, {'side': 'BUY'}, {'pnl_cents': 1}):
        with pytest.raises(ValueError):
            provenance.validate_fill_records([dict(record, **change)], row)


def test_large_realistic_nanosecond_timestamps_are_not_rounded_to_float():
    # The exchange's timestamps are int nanoseconds (~1.6e18). Not all such
    # integers are exactly representable as Python floats.
    ns = 1612517430000000123
    assert int(float(ns)) != ns  # regression reproducer
    row = dict(seed=200, fill_count=1, fill_quantity=1000, executed=1000,
               remaining=0, realized_fill_pnl=2000., slippage_reward=2.,
               terminal_penalty=0., reward=2.)
    fill = dict(seed=200, fill_id=1, order_id=10, side='SELL',
                execution_time_ns=ns, receipt_time_ns=ns + 1000,
                quantity=1000, price_cents=102, entry_price_cents=100,
                pnl_cents=2000)
    provenance.validate_fill_records([fill], row)
    # CSV-decoded decimal strings remain exact, too.
    provenance.validate_fill_records([dict(fill, execution_time_ns=str(ns),
                                           receipt_time_ns=str(ns + 1000))], row)


@pytest.mark.parametrize('bad_time', [True, 1612517430000000123.0,
                                      '1612517430000000123.0', 'nan', 'bad'])
def test_lossy_or_invalid_fill_timestamps_are_rejected(bad_time):
    row = dict(seed=200, fill_count=1, fill_quantity=1000, executed=1000,
               remaining=0, realized_fill_pnl=2000., slippage_reward=2.,
               terminal_penalty=0., reward=2.)
    record = dict(seed=200, fill_id=1, order_id=10, side='SELL',
                  execution_time_ns=bad_time, receipt_time_ns=1612517430000002000,
                  quantity=1000, price_cents=102, entry_price_cents=100,
                  pnl_cents=2000)
    with pytest.raises(ValueError, match='noninteger execution_time_ns'):
        provenance.validate_fill_records([record], row)
