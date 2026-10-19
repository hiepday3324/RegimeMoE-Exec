"""Real kernel/exchange checks for the original Gym integration, no Ray or Torch."""

from collections import deque
import numpy as np
import pytest

from abides_ln.original_gym import make_original_gym_env
from abides_ln.abides_runtime import fixture_config
from abides_ln.config import ExecutionConfig
from abides_ln.distributions import logistic_transform


@pytest.fixture
def original(abides_repo):
    pytest.importorskip("gym")
    env = make_original_gym_env(abides_repo)
    config = ExecutionConfig(initial_inventory=1000, limit_levels=2,
                             step_seconds=60, horizon_steps=10)
    env.background_config_pair = (
        lambda seed, **unused: fixture_config(seed, config, 30), {}
    )
    env.seed(7)
    yield env
    env.close()


def test_inherits_original_mdp(original):
    from abides_gym.envs.markets_execution_environment_v0 import SubGymMarketsExecutionEnv_v0 as Base
    for method in ("raw_state_to_state", "raw_state_to_reward",
                   "raw_state_to_update_reward"):
        assert getattr(type(original), method) is getattr(Base, method)
    assert original.parent_order_size == 1000
    assert original.timestep_duration == 60_000_000_000
    assert original.execution_window == 600_000_000_000
    assert original.direction == "SELL"


@pytest.mark.parametrize("parent_done,at_close,expected", [
    (False, False, False), (True, False, True),
    (False, True, True), (True, True, True),
])
def test_done_preserves_parent_result_and_enforces_market_close(
        original, monkeypatch, parent_done, at_close, expected):
    from abides_gym.envs.markets_execution_environment_v0 import SubGymMarketsExecutionEnv_v0 as Base
    original.reset()
    raw = object()
    delegated = []

    def parent_check(env, value):
        assert env is original
        delegated.append(value)
        return parent_done

    monkeypatch.setattr(Base, "raw_state_to_done", parent_check)
    original.gym_agent.current_time = original.gym_agent.mkt_close - (0 if at_close else 1)
    assert original.raw_state_to_done(raw) is expected
    assert delegated == [raw]


def test_market_completion_and_episode_reset(original):
    initial = original.reset()
    state, reward, done, info = original.step([1, 0, 0, 0])
    assert state.shape == initial.shape == (11, 1)
    assert done and info["executed_quantity"] == 1000
    assert info["outstanding_quantity"] == 0
    assert original.custom_metrics_tracker.late_penalty_reward == 0
    with pytest.raises(RuntimeError):
        original.step([1, 0, 0, 0])
    original.entry_price = -999
    original.seed(7)
    again = original.reset()
    np.testing.assert_array_equal(initial, again)
    assert original.step_index == 1
    assert original.entry_price > 0
    assert original.custom_metrics_tracker.action_counter == {"allocation": 0}
    assert not original.done


def test_one_step_splits_quantity_and_advances_once(original):
    original.reset()
    before = original.gym_agent.current_time
    _, _, done, info = original.step([0.2, 0.3, 0.1, 0.4])
    assert not done
    assert original.gym_agent.current_time - before == original.timestep_duration
    assert info["allocation"]["targets"] == (200, 300, 100, 400)
    assert info["executed_quantity"] == 200
    assert info["outstanding_quantity"] == 400
    prices = sorted((o.limit_price, o.quantity) for o in original.gym_agent.orders.values())
    assert prices == [(10001, 300), (10002, 100)]


def test_cancellation_acknowledged_before_budget_reuse(original):
    original.reset()
    original.step([0, 1, 0, 0])
    ids = set(original.gym_agent.orders)
    _, _, _, hold = original.step([0, 1, 0, 0])
    assert hold["allocation"]["phase"] == "hold"
    assert set(original.gym_agent.orders) == ids
    _, _, _, cancel = original.step([1, 0, 0, 0])
    assert cancel["allocation"]["phase"] == "cancel"
    assert cancel["executed_quantity"] == 0
    assert cancel["outstanding_quantity"] == 0
    _, _, done, filled = original.step([1, 0, 0, 0])
    assert done and filled["executed_quantity"] == 1000


def test_inactive_keeps_original_deadline_and_penalty(original):
    original.reset()
    total = 0
    for step in range(10):
        _, reward, done, info = original.step([0, 0, 0, 1])
        total += reward
        assert done == (step == 9)
    assert info["remaining_quantity"] == 1000
    assert total == original.not_enough_reward_update


@pytest.mark.parametrize("holdings,expected", [(0, -1000), (-400, -600), (-1000, 0), (-1100, -10)])
def test_sell_terminal_quantity_arithmetic(original, holdings, expected):
    raw = deque([{"internal_data": {"holdings": holdings}, "parsed_mkt_data": []}])
    assert original.raw_state_to_update_reward(raw) == expected


def test_simplex_validation_prevents_simulation_mutation(original):
    original.reset()
    now = original.kernel.current_time
    for bad in ([0.5]*4, [np.nan, 0, 0, 1], [-1, 0, 0, 2], [1, 0]):
        with pytest.raises(ValueError):
            original.step(bad)
        assert original.kernel.current_time == now
    assert not original.gym_agent.orders


def test_seeded_logistic_normal_rollout_conserves_inventory(original):
    trajectories = []
    for _ in range(2):
        original.seed(19)
        original.reset()
        rng = np.random.RandomState(19)
        trace = []
        for step in range(10):
            action = logistic_transform(rng.normal(size=3))
            state, reward, done, info = original.step(action)
            assert 0 <= info["outstanding_quantity"] <= info["remaining_quantity"] <= 1000
            trace.append((state.tolist(), reward, done, info["executed_quantity"], info["allocation"]["phase"]))
            if done:
                break
        assert done
        trajectories.append(trace)
    assert trajectories[0] == trajectories[1]
