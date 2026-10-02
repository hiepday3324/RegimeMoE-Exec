import pytest
from abides_ln.live_abides import AbidesLogisticNormalEnv
from abides_ln.smoke import rollout


@pytest.fixture
def env(abides_repo):
    instance = AbidesLogisticNormalEnv(repo_root=abides_repo)
    yield instance
    instance.close()


def test_real_kernel_market_fill(env):
    result = rollout(env, "market")
    assert result["backend"] == "abides-fixture"
    assert result["filled_quantity"] == 100
    assert result["cash_received"] == 1_000_000
    assert result["terminal_penalty"] == 0
    assert result["outstanding_quantity"] == 0
    assert result["terminated"] and not result["truncated"]


def test_real_kernel_cancel_ack_before_market_submission(env):
    env.reset(seed=7)
    passive = [0, 1, 0, 0, 0, 0, 0]
    market = [1, 0, 0, 0, 0, 0, 0]
    _, _, done, _, first = env.step(passive)
    assert not done and first["outstanding_quantity"] == 100
    _, _, done, _, second = env.step(market)
    assert second["phase"] == "cancel" and second["filled_quantity"] == 0
    assert second["outstanding_quantity"] == 0  # real acknowledgement has arrived
    _, _, done, _, third = env.step(market)
    assert third["phase"] == "submit" and third["filled_quantity"] == 100 and done


def test_real_kernel_identical_target_preserves_order_id(env):
    env.reset(seed=7)
    passive = [0, 1, 0, 0, 0, 0, 0]
    env.step(passive)
    ids = set(env.agent.orders)
    _, _, _, _, info = env.step(passive)
    assert info["phase"] == "hold" and set(env.agent.orders) == ids


def test_real_kernel_inactive_terminal_penalty(env):
    result = rollout(env, "inactive")
    assert result["remaining_inventory"] == 100
    assert result["summed_reward"] == -100
    assert result["terminated"] and not result["truncated"]


def test_real_kernel_external_stop_is_truncation(env):
    env.reset(seed=7)
    env.kernel.stop_time = env.kernel.current_time - 1
    _, reward, terminated, truncated, info = env.step([0, 0, 0, 0, 0, 0, 1])
    assert truncated and not terminated
    assert reward == 0 and info["terminal_penalty"] == 0


def test_real_kernel_random_allocation(env):
    result = rollout(env, "random")
    assert 0 <= result["remaining_inventory"] <= 100
    assert result["outstanding_quantity"] <= result["remaining_inventory"]
