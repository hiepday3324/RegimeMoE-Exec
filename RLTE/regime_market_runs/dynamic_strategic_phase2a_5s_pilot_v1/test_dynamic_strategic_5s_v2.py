from types import SimpleNamespace

import numpy as np
import pytest

import run_dynamic_strategic_5s as base
import run_dynamic_strategic_5s_v2 as retry


def logs(buy, sell):
    return SimpleNamespace(time_stamps=[-15, -5, 0],
        market_buy=[3, 2, 1], market_sell=[1, 1, 0],
        limit_buy=[0, 2, 2], limit_sell=[1, 1, 0],
        cancellation_limit_buy=buy, cancellation_limit_sell=sell,
        best_bid_prices=[100, 102, 104], best_ask_prices=[102, 104, 106])


@pytest.mark.parametrize("lookback,expected", [(5, .5), (15, -1 / 7)])
def test_native_cancellation_sign(lookback, expected):
    data = logs([3, 1, 0], [0, 2, 1])
    result = retry.native_window(data, 0, lookback)
    first = base.native_window(data, 0, lookback)
    assert result[2] == pytest.approx(expected)
    assert np.array_equal(result[[0, 1, 3]], first[[0, 1, 3]])
    assert first[2] == -result[2]


def test_native_cancellation_positive_zero():
    result = retry.native_window(logs([1, 2, 0], [1, 0, 2]), 0, 5)
    assert result[2] == 0. and not np.signbit(result[2])


def test_git_root_representation_preserves_all_metadata_files(monkeypatch):
    files = [".git/HEAD", ".git/logs/refs/remotes/origin/HEAD", "RLTE/native.py"]
    links = {"RLTE/example": "native.py"}
    monkeypatch.setattr(retry.phase1, "workspace_paths",
                        lambda owner: (files, [".git", ".git/logs", "RLTE"], links))
    assert retry.git_inventory_paths(retry.OWNER) == (files, [".git/logs", "RLTE"], links)
