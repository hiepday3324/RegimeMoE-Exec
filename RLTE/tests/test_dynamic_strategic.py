"""Synthetic schedule, factory and RNG tests for the isolated dynamic environment."""
from types import SimpleNamespace

import numpy as np
import pytest

from regimemoe.environments.dynamic import dynamic_strategic as d


@pytest.mark.parametrize("requested,effective", [
    ((45, 75, 120), (45, 75, 120)),
    ((75,), (75,)),
    ((76,), (78,)),
    ((30, 66, 102), (30, 66, 102)),
])
def test_fixed_schedule_uses_inclusive_native_event_grid(requested, effective):
    cfg = d.RegimeConfig(mode="fixed", switch_times_seconds=list(requested))
    plan = d.materialize_schedule(123, cfg)
    assert plan.requested_times == requested
    assert plan.effective_times == effective
    assert len(plan.record()["sha256"]) == 64


@pytest.mark.parametrize("fields", [
    dict(mode="fixed", switch_times_seconds=(45, 44)),
    dict(mode="fixed", switch_times_seconds=(45, 45)),
    dict(mode="fixed", switch_times_seconds=(44, 45), min_regime_duration_seconds=3),
    dict(mode="fixed", switch_times_seconds=(0,)),
    dict(mode="fixed", switch_times_seconds=(150,)),
    dict(mode="fixed", switch_times_seconds=(149,), min_regime_duration_seconds=3),
    dict(mode="fixed", switch_times_seconds=(136,)),
    dict(mode="fixed", switch_times_seconds=(30, 36)),
    dict(mode="fixed", switch_times_seconds=(30.0,)),
    dict(mode="fixed", switch_times_seconds=(True,)),
    dict(mode="stationary", switch_times_seconds=(75,)),
    dict(mode="stationary", num_switches=1),
    dict(mode="seeded_random", num_switches=10),
    dict(mode="seeded_random", num_switches=-1),
    dict(mode="seeded_random", num_switches=1, min_regime_duration_seconds=2),
    dict(mode="fixed", initial_direction="BUY"),
    dict(mode="unknown"),
])
def test_schedule_validation_is_strict(fields):
    with pytest.raises(ValueError):
        d.RegimeConfig(**fields)


def test_random_schedule_isolated_and_versioned():
    native = np.random.default_rng(42)
    native_before = native.bit_generator.state
    global_before = np.random.get_state()
    cfg = d.RegimeConfig(mode="seeded_random", num_switches=3)
    plans = [d.materialize_schedule(seed, cfg) for seed in range(15)]
    assert plans == [d.materialize_schedule(seed, cfg) for seed in range(15)]
    assert len({plan.effective_times for plan in plans}) > 1
    assert native.bit_generator.state == native_before
    global_after = np.random.get_state()
    assert global_before[0] == global_after[0]
    np.testing.assert_array_equal(global_before[1], global_after[1])
    assert global_before[2:] == global_after[2:]
    for plan in plans:
        boundaries = (0, *plan.effective_times, 150)
        assert all(b - a >= 15 and b % 3 == 0 for a, b in zip(boundaries, boundaries[1:]))
        assert plan.record()["rng"] == d.SCHEDULE_RNG
    largest = d.materialize_schedule(19, d.RegimeConfig(mode="seeded_random", num_switches=9))
    assert largest.effective_times == tuple(range(15, 150, 15))


@pytest.mark.parametrize("cfg", [
    d.RegimeConfig(), d.RegimeConfig(mode="fixed"), d.RegimeConfig(mode="seeded_random")
])
def test_empty_modes_use_native_instance_without_schedule_rng(monkeypatch, cfg):
    def prohibited(*_args, **_kwargs):
        pytest.fail("Empty schedule initialized a schedule RNG")

    monkeypatch.setattr(d.np.random, "SeedSequence", prohibited)
    original = object()
    env = SimpleNamespace(agents={d.STRATEGIC_ID: original})
    calls = []
    monkeypatch.setattr(d, "native_strategic_market", lambda *args: calls.append(args) or env)
    plan = d.materialize_schedule(7, cfg)
    assert d.make_dynamic_strategic_market(20, plan) is env
    assert env.agents[d.STRATEGIC_ID] is original
    assert calls == [(20, 7, None)]
    assert plan.record()["rng"] is None


def test_subclass_preserves_rng_and_native_scheduling(monkeypatch):
    def original():
        return d.StrategicAgent(-15, 3, 1, 2, 150, np.random.default_rng(11), priority=2)

    native = original()
    reference = original()
    env = SimpleNamespace(agents={d.STRATEGIC_ID: native, "other": object()})
    other = env.agents["other"]
    monkeypatch.setattr(d, "native_strategic_market", lambda *_: env)
    plan = d.materialize_schedule(11, d.RegimeConfig(mode="fixed", switch_times_seconds=(45, 76, 120)))
    assert d.make_dynamic_strategic_market(60, plan) is env
    agent = env.agents[d.STRATEGIC_ID]
    assert isinstance(agent, d.DynamicStrategicAgent)
    assert env.agents["other"] is other
    assert agent.rng is native.rng
    assert agent.initial_event() == reference.initial_event()
    assert agent.new_event(45, d.STRATEGIC_ID) == reference.new_event(45, d.STRATEGIC_ID)
    assert agent.reset() is reference.reset() is None
    assert agent.direction == reference.direction
    assert agent.rng.bit_generator.state == reference.rng.bit_generator.state
    sampled = str(reference.direction)
    opposite = "sell" if sampled == "buy" else "buy"
    book = SimpleNamespace(get_best_price=lambda side: 100 if side == "bid" else 103)
    for time, expected in ((42, sampled), (45, opposite), (75, opposite), (78, sampled), (120, opposite)):
        market, limit = agent.generate_order(book, time)
        assert agent.direction == expected
        assert (market.side, limit.side, limit.price) == (
            ("ask", "bid", 102) if expected == "buy" else ("bid", "ask", 101))
        assert (market.volume, limit.volume) == (1, 2)
        assert agent.rng.bit_generator.state == reference.rng.bit_generator.state
    assert [row.effective_strategic_event_time for row in agent.transitions] == [45, 78, 120]
    agent.reset()
    reference.reset()
    assert agent.transitions == []
    assert agent.direction == reference.direction
    assert agent.rng.bit_generator.state == reference.rng.bit_generator.state


def test_rejects_invalid_seed_or_materialized_plan():
    for seed in (-1, 2**32, True, 1.25):
        with pytest.raises(ValueError, match="uint32"):
            d.materialize_schedule(seed)
    with pytest.raises(TypeError):
        d.SchedulePlan(123, d.RegimeConfig(mode="fixed", switch_times_seconds=(76,)), (76,), (75,))
