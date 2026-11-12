from types import SimpleNamespace

import numpy as np
import pytest

import run_dynamic_strategic_5s as run
import temporal_router20 as t20
import temporal_router60 as t60


@pytest.mark.parametrize("lots,module", [(20, t20), (60, t60)])
def test_isolated_history_changes_clock_only(lots, module):
    reference, adapted = module.CausalHistory(), run.five_second_history(module.CausalHistory)()
    for i in range(30):
        obs = np.zeros(run.d.LOTS[lots], dtype=np.float32)
        obs[0], obs[1], obs[5] = i / 30, 1., -.4
        obs[-4], obs[-1] = (i % 5) / 5, i
        features = adapted.observe(obs)
        if i < 10:
            ref_obs = obs.copy()
            ref_obs[0] = i / 10
            assert np.array_equal(features, reference.observe(ref_obs))
        assert len(adapted.recent) == min(3, i + 1)
    assert module.N_DECISIONS == 10
    with pytest.raises(ValueError, match="out-of-order"):
        adapted.observe(obs)
    fresh = run.five_second_history(module.CausalHistory)()
    with pytest.raises(ValueError, match="out-of-order|first pre-action observation"):
        fresh.observe(obs)
    assert fresh.timestep == 0 and not fresh.recent


@pytest.mark.parametrize("lots", [20, 60])
def test_native_factory_decouples_clocks_without_mutating_config(lots):
    baseline = run.phase1.native_config_identity()
    plan = run.d.materialize_schedule(42, run.d.RegimeConfig(mode="fixed", switch_times_seconds=[30, 66, 102]))
    env = run.make_market_5s(lots, plan)
    try:
        run.verify_runtime_env(env, lots, plan)
        assert env.agents["strategic_agent"].plan.effective_times == (30, 66, 102)
        assert env.agents["strategic_agent"].initial_event() == (-15, 2, "strategic_agent")
        assert env.agents["observation_agent"].new_event(140, "observation_agent") == (145, -1, "observation_agent")
        assert env.agents["observation_agent"].new_event(145, "observation_agent") is None
        assert run.phase1.native_config_identity() == baseline
    finally:
        env.close()


def test_window_uses_left_boundary_and_rejects_future_rows():
    log = SimpleNamespace(time_stamps=[-10, -5, 0],
        market_buy=[10, 2, 1], market_sell=[0, 0, 3],
        limit_buy=[1, 0, 0], limit_sell=[0, 1, 1],
        cancellation_limit_buy=[0, 0, 1], cancellation_limit_sell=[0, 0, 0],
        best_bid_prices=[100, 102, 104], best_ask_prices=[102, 104, 106])
    assert run.native_window(log, 0, 5).tolist() == pytest.approx([0., -1., 1., .2])
    assert run.native_window(log, 0, 15).tolist() == pytest.approx([.625, -1 / 3, 1., .4])
    with pytest.raises(ValueError, match="future"):
        run.native_window(log, -1, 5)


@pytest.mark.parametrize("switch_time", [45, 66])
def test_event_window_requires_post_event_observations_and_two_nominations(switch_time):
    first_post = (switch_time // 5 + 1) * 5
    episode = dict(lots=20, scenario="test", seed=11, policy="Hybrid-Temporal",
                   episode_id="20/test/11/Hybrid-Temporal", initial_direction="buy")
    steps = [dict(time_before=t, expert="F" if t <= first_post else "A",
                  nominee="F" if t < first_post else "A", probability_buy=.8 if t < first_post else .1,
                  pending_expert="A" if t == first_post else None, pending_count=int(t == first_post),
                  classifier_source="Static-Old20" if t == 0 else "Temporal20",
                  observed_direction="buy" if t <= switch_time else "sell")
             for t in range(0, first_post + 10, 5)]
    reversal = dict(requested_switch_time=switch_time, effective_strategic_event_time=switch_time,
                    direction_before="buy", direction_after="sell", actual_transition_executed=True,
                    censoring=None, first_post_transition_decision_time=first_post,
                    superseded_before_next_decision=False, queue_events_at_effective_time=[],
                    actual_strategic_event=dict(strategic_orders=[
                        dict(type="market", side="bid"), dict(type="limit", side="ask")],
                        applied_order_count=2, market_filled_volume=1, resting_before={}, resting_after={},
                        new_limit_order=dict(order_id=3)))
    events = run.analysis.routing_events(episode, steps, [reversal], 5)
    assert events[0]["target_nomination_delay_s"] == first_post - switch_time
    assert events[0]["confirmed_delay_s"] == first_post + 5 - switch_time
    assert sum(row["event_type"] == "confirmed_expert_switch" for row in events) == 1
    with pytest.raises(ValueError, match="cadence"):
        run.analysis.routing_events(episode, steps, [reversal], 15)
    if switch_time % 5 == 0:
        steps[switch_time // 5]["observed_direction"] = "sell"
        with pytest.raises(ValueError, match="regime timing"):
            run.analysis.routing_events(episode, steps, [reversal], 5)


def test_paired_resample_rejects_duplicates_and_is_reproducible():
    rows = [dict(seed=1, delta=-1.), dict(seed=2, delta=1.), dict(seed=3, delta=0.)]
    args = "20/one", "ALL", "hybrid_minus_static_5s"
    result = run.analysis.paired_metrics(*args, rows)
    assert result == run.analysis.paired_metrics(*args, rows)
    assert result["n"] == 3 and result["mean"] == 0 and result["tie_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="bootstrap"):
        run.analysis.paired_metrics(*args, rows + rows[:1])


def test_native_same_action_prefix_fails_on_reward_change():
    a = dict(action="a", time_before=0, reward=0, done=False, after={"state": 1})
    b = dict(action="b", time_before=5, reward=1, done=True, after={"state": 2})
    static = dict(steps=[a, b])
    assert run.same_action_prefix(static, static, "seed") == (2, True)
    assert run.same_action_prefix(static, dict(steps=[a, dict(b, action="c")]), "seed") == (1, False)
    with pytest.raises(ValueError, match="native same-action prefix"):
        run.same_action_prefix(static, dict(steps=[a, dict(b, reward=2)]), "seed")
