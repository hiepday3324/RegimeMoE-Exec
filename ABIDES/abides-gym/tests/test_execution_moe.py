from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))
from abides_gym.execution.moe import SymbolicRouter, RegimeMoEPolicy, ObservableSignals, demo_experts
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
from abides_gym.execution.fixture import fixture_config
from abides_gym.execution.config import ExecutionConfig


def test_report2_router():
    router = SymbolicRouter()
    np.testing.assert_allclose(router.weights([0, 0, 0]), [1/9, 7/9, 1/9])
    assert router.weights([100, 100, 100])[0] > .999
    assert router.weights([-100, -100, -100])[2] > .999
    np.testing.assert_array_equal(router.weights(None), [0, 1, 0])
    with pytest.raises(ValueError):
        router.weights([np.nan, 0, 0])


def test_convex_mixture_and_seed():
    a = RegimeMoEPolicy(demo_experts(4), seed=9)
    b = RegimeMoEPolicy(demo_experts(4), seed=9)
    for _ in range(5):
        action, info = a.act(np.zeros((11, 1)), [.5, .2, 1])
        np.testing.assert_array_equal(action, b.act(np.zeros((11, 1)), [.5, .2, 1])[0])
        np.testing.assert_allclose(action, np.array(info['router_weights']) @ info['expert_actions'])
        assert np.all(action >= 0) and np.isclose(action.sum(), 1)


def test_causal_signals_and_reset():
    signals = ObservableSignals(max_age_ns=10)
    agent = SimpleNamespace(current_time=1, parsed_mkt_data={'bids': [(100, 30)], 'asks': [(102, 10)], 'exchange_ts': 1},
                            parsed_volume_data={'bid_volume': 9, 'ask_volume': 1, 'exchange_ts': 1})
    assert signals.observe(agent) is None
    assert signals.observe(agent) is None
    agent.current_time = 2
    agent.parsed_mkt_data.update(bids=[(102, 30)], asks=[(104, 10)], exchange_ts=2)
    np.testing.assert_allclose(signals.observe(agent), [.5, .8, 2])
    agent.current_time = 20
    assert signals.observe(agent) is None
    signals.reset()
    agent.current_time = 1
    assert signals.observe(agent) is None


@pytest.mark.parametrize('mode', ['moe', 'single'])
def test_original_environment_episode(mode):
    env = OriginalGymAllocationEnv(limit_levels=2)
    config = ExecutionConfig(initial_inventory=1000, limit_levels=2, step_seconds=60)
    env.background_config_pair = (lambda seed, **kw: fixture_config(seed, config, 30), {})
    experts = demo_experts(4)
    moe = RegimeMoEPolicy(experts)
    signals = ObservableSignals()
    env.seed(7)
    obs = env.reset()
    assert obs.shape == (11, 1)
    start = env.gym_agent.current_time
    try:
        for step in range(10):
            if mode == 'moe':
                action, info = moe.act(obs, signals.observe(env.gym_agent))
            else:
                action = experts[1].act(obs, np.random.default_rng(step))
            obs, reward, done, info = env.step(action)
            assert 0 <= info['outstanding_quantity'] <= info['remaining_quantity']
            assert info['executed_quantity'] + info['remaining_quantity'] == 1000
            if step == 0:
                assert env.gym_agent.current_time - start == 60_000_000_000
            if done:
                break
        assert done
    finally:
        env.close()


def test_empty_bid_book_waits_without_order_mutation():
    from abides_gym.execution.bridge import dispatch_sell_allocation
    agent = SimpleNamespace(symbol='ABM', orders={}, parsed_mkt_data={'bids': []}, get_holdings=lambda symbol: 0)
    result = dispatch_sell_allocation(agent, [.2,.3,.1,.4], ExecutionConfig(), set(), 'ASK')
    assert result.phase == 'wait'
    assert result.targets == (200,300,100,400)
    assert not result.submissions and not result.cancellations
    assert 'no observed best bid' in result.note
