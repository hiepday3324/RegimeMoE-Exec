"""Production allocation regressions for small residual SELL inventory."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / package))

from abides_gym.execution.allocation import integer_targets
from abides_gym.execution.config import ExecutionConfig
from abides_gym.execution.fixture import fixture_config
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv


@pytest.mark.parametrize('action,expected', [
    ([.25, .25, .25, .25], [1, 0, 0, 0]),
    ([.1, .4, .1, .4], [0, 1, 0, 0]),
    ([.1, .1, .1, .7], [0, 0, 0, 1]),
    ([0., 0., 0., 1.], [0, 0, 0, 1]),
    ([.5, 0., 0., .5], [0, 0, 0, 1]),
])
def test_single_share_respects_combined_active_intent(action, expected):
    np.testing.assert_array_equal(integer_targets(action, 1, 2), expected)


def test_small_inventory_allocations_conserve_quantity():
    rng = np.random.default_rng(43)
    for remaining in (0, 1, 2, 7, 100, 999, 1000):
        for _ in range(40):
            targets = integer_targets(rng.dirichlet(np.ones(4)), remaining, 2)
            assert targets.sum() == remaining
            assert np.all(targets >= 0)
    # Preserve existing sequential rounding outside the final-share correction.
    np.testing.assert_array_equal(integer_targets([.26, .26, .26, .22], 2, 2),
                                  [1, 1, 0, 0])


def test_policy_can_finish_last_share_without_terminal_liquidation():
    env = OriginalGymAllocationEnv()
    config = ExecutionConfig(initial_inventory=1000, limit_levels=2,
                             step_seconds=60, horizon_steps=10)
    env.background_config_pair = (lambda seed, **kw: fixture_config(seed, config, 30), {})
    env.seed(7)
    try:
        env.reset()
        _, _, done, info = env.step([.999, 0., 0., .001])
        assert not done
        assert info['executed_quantity'] == 999
        assert info['remaining_quantity'] == 1
        # Deliberate inactivity continues to keep the share unallocated.
        _, _, done, info = env.step([0., 0., 0., 1.])
        assert not done and info['remaining_quantity'] == 1
        # Majority active intent must survive integer conversion at quantity=1.
        _, _, done, info = env.step([.25, .25, .25, .25])
        assert done and info['executed_quantity'] == 1000
        assert info['remaining_quantity'] == info['outstanding_quantity'] == 0
        assert env.custom_metrics_tracker.late_penalty_reward == 0
    finally:
        env.close()
