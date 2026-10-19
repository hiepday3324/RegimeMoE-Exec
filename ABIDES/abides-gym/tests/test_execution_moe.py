from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))
from abides_gym.execution.moe import SymbolicRouter, RegimeMoEPolicy, ObservableSignals, demo_experts, SignalNormalizer
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
from abides_gym.execution.fixture import fixture_config
from abides_gym.execution.config import ExecutionConfig
from abides_gym.execution.config import market_environment_kwargs
from abides_core.utils import str_to_ns


def test_draft_router_neutral_and_directional_limits():
    router = SymbolicRouter(thresholds=[np.log(3)]*3)
    # Each membership = 1/4, EF=EA=1/4, EG=1, denominator=3/2.
    np.testing.assert_allclose(router.weights([0, 0, 0]), [1/6, 2/3, 1/6])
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
                            parsed_volume_data={'bid_volume': 9, 'ask_volume': 1,
                                                'bid_volume_excluding_agent': 9,
                                                'ask_volume_excluding_agent': 1,
                                                'bid_market_order_volume_excluding_agent': 9,
                                                'ask_market_order_volume_excluding_agent': 1,
                                                'exchange_ts': 1})
    assert signals.observe(agent) is None
    assert signals.observe(agent) is None
    agent.current_time = 2
    agent.parsed_mkt_data.update(bids=[(102, 30)], asks=[(104, 10)], exchange_ts=2)
    np.testing.assert_allclose(signals.observe(agent), [.5, .8, 2])
    assert signals.flow_excludes_agent
    agent.current_time = 20
    assert signals.observe(agent) is None
    signals.reset()
    agent.current_time = 1
    assert signals.observe(agent) is None


def test_router_signal_includes_marketable_limits_excluding_subscriber():
    from abides_gym.execution.moe import observed_flow_volumes
    buy, sell, excluded = observed_flow_volumes({
        'bid_volume': 100,
        'ask_volume': 100,
        'bid_volume_excluding_agent': 30,
        'ask_volume_excluding_agent': 10,
        'bid_market_order_volume_excluding_agent': 3,
        'ask_market_order_volume_excluding_agent': 1,
    })
    assert (buy, sell, excluded) == (30, 10, True)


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


def test_xu_profile_caps_final_period_at_close_but_is_not_78_full_periods():
    env = OriginalGymAllocationEnv(**market_environment_kwargs('xu2025'))
    config = ExecutionConfig(
        initial_inventory=1000, limit_levels=2, step_seconds=300, horizon_steps=78
    )
    env.background_config_pair = (lambda seed, **kw: fixture_config(
        seed, config, 30, market_close_ns=str_to_ns('16:00:00')
    ), {})
    env.seed(17)
    obs = env.reset()
    first_offset = env.gym_agent.current_time - env.gym_agent.mkt_open
    assert str_to_ns('00:00:30') <= first_offset < str_to_ns('00:00:31')
    boundaries = [int(env.gym_agent.current_time)]
    try:
        for index in range(78):
            obs, _, done, info = env.step([0., 0., 0., 1.])
            boundaries.append(int(env.gym_agent.current_time))
            assert info['timing']['decision_time_ns'] == boundaries[-2]
            assert info['timing']['transition_time_ns'] == boundaries[-1]
            assert done is (index == 77)
        assert boundaries[-1] == str_to_ns('16:00:00')
        assert np.diff(boundaries).tolist() == [str_to_ns('00:05:00')] * 77 + [str_to_ns('00:04:30')]
        assert info['timing']['termination_reason'] == 'deadline'
        assert info['remaining_quantity'] == 1000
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


def test_weighted_evidence_with_conflicting_signals():
    # Dominant signal favorable, another adverse, third neutral. Product-rule
    # evidence would collapse; the draft weighted sum must retain both sides.
    router = SymbolicRouter(thresholds=[np.log(3)]*3, betas=np.log([.6,.3,.1]))
    weights, details = router.route([100.,-100.,0.])
    np.testing.assert_allclose(details['signal_importance'], [.6,.3,.1])
    np.testing.assert_allclose(details['evidence'], [.625,.7,.325])
    np.testing.assert_allclose(weights, np.array([.625,.7,.325])/1.65)


def test_normalization_frozen_and_distinct_softness():
    samples = np.array([[8.,16.,25.], [12.,24.,35.]])
    norm = SignalNormalizer.from_training(samples)
    np.testing.assert_allclose(norm.mean, [10.,20.,30.])
    np.testing.assert_allclose(norm.scale, [2.,4.,5.])
    theta = np.array([.2,.4,.6])
    tau = np.array([.5,1.,2.])
    beta = np.log([.2,.3,.5])
    router = SymbolicRouter.from_vector(np.r_[beta, theta, tau], norm)
    weights, details = router.route([12.,16.,40.])
    z = np.array([1.,-1.,2.])
    mf = 1/(1+np.exp(-(z-theta)/tau))
    ma = 1/(1+np.exp(-(-z-theta)/tau))
    ef, ea = [.2,.3,.5] @ mf, [.2,.3,.5] @ ma
    expected = np.array([ef,1-abs(ef-ea),ea])
    np.testing.assert_allclose(details['normalized_signals'], z)
    np.testing.assert_allclose(weights, expected/expected.sum())
    router.weights([999.,999.,999.])
    np.testing.assert_array_equal(norm.mean, [10.,20.,30.])
    assert norm.sample_count == 2


def test_router_parameter_constraints_and_constant_signal():
    for kwargs in ({'thresholds':[0,1,1]}, {'temperatures':[1,-1,1]}, {'betas':[1,2]}):
        with pytest.raises(ValueError):
            SymbolicRouter(**kwargs)
    with pytest.raises(ValueError):
        SymbolicRouter.from_vector([1]*4, SignalNormalizer())
    norm = SignalNormalizer.from_training([[1,2,3],[1,2,3]])
    np.testing.assert_array_equal(norm.transform([1,2,3]), [0,0,0])


def test_additive_logistic_matches_draft_equations_10_15():
    from abides_gym.execution.distributions import logistic_transform, inverse_logistic
    latent = np.log([1.,2.,4.])
    action = logistic_transform(latent)
    np.testing.assert_allclose(action, [1/8,2/8,4/8,1/8])
    np.testing.assert_allclose(inverse_logistic(action), latent, atol=1e-15)
