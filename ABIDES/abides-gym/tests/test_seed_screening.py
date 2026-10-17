from pathlib import Path
import sys

import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))

from abides_gym.execution.seed_screening import select_fa_pools, summarize_flow_bins
from abides_gym.execution.config import market_environment_kwargs


def test_summarize_flow_bins_uses_volume_and_persistence():
    summary = summarize_flow_bins([[90, 10], [20, 80], [0, 0], [60, 40]])
    assert summary["active_bins"] == 3
    assert summary["buy_volume"] == 170
    assert summary["sell_volume"] == 130
    assert summary["pressure"] == pytest.approx(40 / 300)
    assert summary["buy_persistence"] == pytest.approx(2 / 3)
    assert summary["sell_persistence"] == pytest.approx(1 / 3)


def test_select_fa_pools_requires_directional_tail_and_persistence():
    pressures = [0.9, 0.7, 0.2, -0.1, -0.5, -0.9, 0.8, -0.8]
    rows = []
    for seed, pressure in enumerate(pressures):
        rows.append({
            "seed": seed,
            "pressure": pressure,
            "active_bins": 10,
            "buy_persistence": 0.8 if pressure > 0 else 0.2,
            "sell_persistence": 0.8 if pressure < 0 else 0.2,
        })
    # A high endpoint pressure without persistent buying is intentionally rejected.
    rows[0]["buy_persistence"] = 0.5
    pools = select_fa_pools(rows)
    assert pools["favorable_seeds"] == [6]
    assert pools["adverse_seeds"] == [5, 7]
    assert [row["label"] for row in rows].count("G") == 5


def test_empty_or_invalid_flow_bins_fail_closed():
    assert summarize_flow_bins([[0, 0]])["active_bins"] == 0
    with pytest.raises(ValueError):
        summarize_flow_bins([[1, -1]])
    with pytest.raises(ValueError):
        select_fa_pools([])


def test_xu_profile_timing_has_exact_78_slot_horizon():
    config = market_environment_kwargs('xu2025')
    assert config['background_config'] == 'xu2025'
    assert config['mkt_close'] == '16:00:00'
    assert config['timestep_duration'] == '00:05:00'
    assert config['first_interval'] == '00:00:30'
    assert config['execution_window'] == '06:29:30'
    assert config['parent_order_size'] == 1000
    assert (30 + (6 * 60 + 29) * 60 + 30) // 300 == 78
