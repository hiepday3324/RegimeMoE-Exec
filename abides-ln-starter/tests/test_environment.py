import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from abides_ln.config import ExecutionConfig
from abides_ln.observations import sell_reward, residual_penalty
from abides_ln.toy_env import ToyExecutionEnv
from abides_ln.smoke import rollout


def test_gymnasium_contract():
    check_env(ToyExecutionEnv(), skip_render_check=True)


def test_space_samples_are_valid_simplex_actions():
    env = ToyExecutionEnv()
    for _ in range(100):
        assert env.action_space.contains(env.action_space.sample())
    assert not env.action_space.contains(np.ones(env.config.action_dim))


def test_market_order_completes_without_sell_sign_penalty():
    result = rollout(ToyExecutionEnv(), "market")
    assert result["remaining_inventory"] == 0
    assert result["terminal_penalty"] == 0
    assert result["summed_reward"] == 0
    assert result["terminated"] and not result["truncated"]


def test_inactive_hits_intrinsic_horizon_with_explicit_penalty():
    env = ToyExecutionEnv()
    result = rollout(env, "inactive")
    assert result["steps"] == env.config.horizon_steps
    assert result["remaining_inventory"] == env.config.initial_inventory
    assert result["summed_reward"] == -100
    assert result["terminated"] and not result["truncated"]


def test_reward_sign_units_and_quantity_normalization():
    assert sell_reward([(20, 102), (30, 99)], 100, 100) == pytest.approx(0.1)
    assert residual_penalty(25, ExecutionConfig(tick_size=2)) == -50


def test_seeded_rollouts_repeat():
    assert rollout(ToyExecutionEnv(), seed=5) == rollout(ToyExecutionEnv(), seed=5)


def test_random_rollouts_never_oversell():
    for seed in range(30):
        result = rollout(ToyExecutionEnv(), seed=seed)
        assert 0 <= result["remaining_inventory"] <= 100
        assert np.isfinite(result["summed_reward"])


def test_step_after_terminal_is_rejected():
    env = ToyExecutionEnv()
    rollout(env, "market")
    with pytest.raises(RuntimeError):
        env.step([1, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit_levels": 0},
        {"initial_inventory": -1},
        {"step_seconds": 0},
        {"terminal_penalty_ticks": np.nan},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ExecutionConfig(**kwargs)
