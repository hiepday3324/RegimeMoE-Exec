"""Native LOB probe regressions and optional validation-receipt verification."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from regimemoe.environments.dynamic import dynamic_strategic as d
from experiments.dynamic import evaluate_dynamic_strategic as run
from limit_order_book.limit_order_book import LimitOrder, LimitOrderBook


def test_transition_keeps_old_resting_order_and_native_self_match():
    # Synthetic book and native order engine, without a market reset or rollout.
    cfg = d.RegimeConfig(mode="fixed", initial_direction="buy", switch_times_seconds=(75,))
    original = d.StrategicAgent(-15, 3, 1, 2, 150, np.random.default_rng(1), priority=2, forced_direction="buy")
    agent = d.DynamicStrategicAgent(original, d.materialize_schedule(1, cfg))
    book = LimitOrderBook(list_of_agents=["counterparty", d.STRATEGIC_ID], level=5)
    book.process_order_list([LimitOrder("counterparty", "bid", 99, 10, -16),
                             LimitOrder("counterparty", "ask", 102, 10, -16)])
    probe = run.EventRecorder(SimpleNamespace(agents={d.STRATEGIC_ID: agent}))
    agent.reset()
    before_orders = agent.generate_order(lob=book, time=72)
    book.process_order_list(before_orders)
    old_id = before_orders[1].order_id
    new_orders = agent.generate_order(lob=book, time=75)
    fills = book.process_order_list(new_orders)
    assert (new_orders[0].side, new_orders[1].side) == ("bid", "ask")
    assert fills[0].passive_fills[d.STRATEGIC_ID][0].filled_volume == 1
    assert book.order_map[old_id].volume == 1
    assert book.order_map[old_id] is before_orders[1]
    assert book.order_map[new_orders[1].order_id].volume == 2
    _, switch = probe.drain()
    assert switch["applied_order_count"] == 2
    assert switch["resting_before"][str(old_id)]["volume"] == 2
    assert switch["resting_after"][str(old_id)]["volume"] == 1
    assert len(switch["native_self_matches"]) == 1


def test_carryover_check_rejects_a_disappearing_order():
    before = {"7": {"order_id": 7, "volume": 2}}
    with pytest.raises(ValueError, match="Resting order 7 changed"):
        run.verify_carryover(before, {}, [])
    run.verify_carryover(before, before, [])
    run.verify_carryover(before, {}, [{"order": {"order_id": 7}, "filled_volume": 2}])


def test_bit_exact_array_comparison_catches_signed_zero_and_type_difference():
    positive = run.array_record(np.array([0], dtype=np.float32))
    negative = run.array_record(np.array([-0.0], dtype=np.float32))
    with pytest.raises(ValueError, match="bytes_hex"):
        run.exact(positive, negative, "Obs")
    with pytest.raises(ValueError, match="dtype"):
        run.exact(positive, run.array_record(np.array([0], dtype=np.float64)), "Obs")
    assert run.array_from_record(negative).tobytes().hex() == negative["bytes_hex"]


def test_probe_neutrality_retains_the_untraced_frame_schema_and_native_fields():
    frame = dict(observation={"bytes_hex": "01"}, info={"volume": 20}, snapshot={"rng_sha256": "abc"},
                 events=[], transitions=[])
    untraced = dict(initial=frame, terminal={"reward": 0.}, steps=[{"after": frame}])
    traced_frame = dict(frame, events=[{"time": 0, "agent": "observation_agent"}])
    traced = dict(untraced, initial=traced_frame, steps=[{"after": traced_frame}])
    run.exact(run.without_events(traced), untraced, "Probe-only envelope difference")
    changed = dict(untraced, initial=dict(frame, snapshot={"rng_sha256": "def"}))
    with pytest.raises(ValueError, match=r"initial.snapshot.rng_sha256"):
        run.exact(run.without_events(traced), changed, "Genuine native state difference")


def test_ground_truth_sidecar_mutation_does_not_change_route_or_action():
    class Router:
        def decide(self, observation):
            assert isinstance(observation, np.ndarray)
            return dict(probability_buy=float(observation[1]), selected_expert="F", classifier_expert="F")

    class Provider:
        @staticmethod
        def rng_identity(lots):
            assert lots == 20
            return "unchanged"

        @staticmethod
        def action(lots, route, observation, selected):
            assert selected == "F" and observation.shape == (67,)
            return np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    observation = np.zeros(67, dtype=np.float32)
    observation[1] = 1.
    first = run.Frame(observation, dict(native_direction="buy", reward=7), {}, [], [])
    second = run.Frame(observation, dict(native_direction="sell", reward=-4), {}, [], [{"event_time": 75}])
    choice1, action1 = run.policy_step(Provider(), 20, Router(), first)
    choice2, action2 = run.policy_step(Provider(), 20, Router(), second)
    run.exact(choice1, choice2, "Ground truth mutation")
    run.exact(run.array_record(action1), run.array_record(action2), "Ground truth mutation")


def test_routing_rng_guard_fails_closed():
    class Provider:
        rng = 0

        def rng_identity(self, _lots):
            return self.rng

        def action(self, *_args):
            self.rng += 1
            return np.zeros(7, dtype=np.float32)

    frame = run.Frame(np.zeros(67, dtype=np.float32), {}, {}, [], [])
    router = SimpleNamespace(decide=lambda _: {"selected_expert": "F"})
    with pytest.raises(ValueError, match="consumed RNG"):
        run.policy_step(Provider(), 20, router, frame)


@pytest.mark.skipif(not os.environ.get("DYNAMIC_PHASE1_OWNER"), reason="Run the bounded validation CLI first")
def test_sealed_native_validation_evidence():
    owner = Path(os.environ["DYNAMIC_PHASE1_OWNER"])
    done = run.c.read_sealed(owner / "complete.json")
    assert done["status"] == "PASS" and done["phase2_technical_go"] is True and done["phase2_run"] is False
    for name, digest in done["artifact_sha256"].items():
        assert run.stable_sha(run.c.inside(owner, name)) == digest
    if owner.name == run.TRACE_SCHEMA_RETRY:
        retry = run.c.read_sealed(owner / "retry_provenance.json")
        assert retry["same_owner_seed_replay"] is True
        assert retry["seed_reuse_is_independent_sample"] is False
        for name, digest in retry["previous_files_sha256"].items():
            assert run.stable_sha(run.c.inside(owner.parent, name)) == digest
    parity = run.c.read_sealed(owner / "stationary_parity.json")
    cases = parity["cases"]
    assert parity["equality"] == "exact"
    assert {row["lots"] for row in cases} == {20, 60}
    assert {row["terminal"]["native_direction"] for row in cases} == {"buy", "sell"}
    order = run.c.read_sealed(owner / "event_order_verification.json")["transitions"]
    for lots in (20, 60):
        for direction in ("buy", "sell"):
            on_grid, = order[f"{lots}/{direction}/one/hold"]
            off_grid, = order[f"{lots}/{direction}/off_grid/hold"]
            assert on_grid["effective_strategic_event_time"] == 75
            assert [row["agent"] for row in on_grid["queue_events_at_effective_time"]][:2] == ["observation_agent", "rl_agent"]
            assert off_grid["effective_strategic_event_time"] == 78
            assert on_grid["first_post_transition_decision_time"] == off_grid["first_post_transition_decision_time"] == 90
    assert run.c.read_sealed(owner / "replay_verification.json")["workers"] == [1, 8]
    assert run.c.read_sealed(owner / "frozen_model_verification.json")["unchanged"] is True
    assert run.c.read_sealed(owner / "integrity_verification.json")["includes_git_metadata"] is True
