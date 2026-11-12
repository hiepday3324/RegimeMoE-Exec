
"""Unit checks for the pilot-only diagnostics and full matched analysis."""
from pathlib import Path
import sys

import pytest

OWNER = Path(__file__).resolve().parent
sys.path.insert(0, str(OWNER.parents[1]))
import analyze_pilot as a
import run_pilot as run


def episode(policy=a.HYBRID, seed=1, direction="buy", reward=0.):
    return dict(lots=20, scenario="two", seed=seed, policy=policy, episode_id=f"{seed}/{policy}",
                initial_direction=direction, reward=reward, completion_time_s=90,
                passive_fill_share=.5, expert_switches=0, executed_switches=1, expert_path=["F"])


def reversal(time=45, before="buy", executed=True, first_post=60):
    after = "sell" if before == "buy" else "buy"
    mside, lside = ("bid", "ask") if after == "sell" else ("ask", "bid")
    return dict(requested_switch_time=time, effective_strategic_event_time=time, direction_before=before,
        direction_after=after, actual_transition_executed=executed, first_post_transition_decision_time=first_post,
        superseded_before_next_decision=False, censoring=None if executed else "terminated_before_effective_time",
        queue_events_at_effective_time=[],
        actual_strategic_event=dict(strategic_orders=[dict(type="market", side=mside), dict(type="limit", side=lside)],
            applied_order_count=2, market_filled_volume=1., resting_before={"a": {}}, resting_after={"a": {}},
            new_limit_order=dict(order_id=10)))


def steps(nominees, executed=(45,), initial="buy"):
    result = []
    selected, pending = nominees[0], None
    for i, nominee in enumerate(nominees):
        t = i * 15
        direction = initial
        for event_time in executed:
            if event_time < t:
                direction = "sell" if direction == "buy" else "buy"
        if i > 0:
            if nominee == selected:
                pending = None
            elif nominee == pending:
                selected, pending = nominee, None
            else:
                pending = nominee
        result.append(dict(time_before=t, observed_direction=direction, nominee=nominee, expert=selected,
            pending_expert=pending, pending_count=int(pending is not None),
            probability_buy={"F": .8, "A": .1, "G": .4}[nominee], classifier_source="Temporal20" if i else "Static-Old20"))
    return result


def events_of(rows, kind):
    return [r for r in rows if r["event_type"] == kind]


def test_same_time_observation_and_post_confirmation():
    rows = a.routing_events(episode(), steps("FFFFAAAFF", executed=(45, 90)),
                            [reversal(), reversal(90, "sell", first_post=105)])
    native = events_of(rows, "regime_transition")
    assert native[0]["pre_time"] == 45
    assert native[0]["first_post_time"] == 60
    assert native[0]["post_observations"] == 3  # t=90 still observes the sell regime.
    assert native[0]["target_nomination_delay_s"] == 15
    assert native[0]["confirmed_delay_s"] == 30
    assert native[1]["confirmed_delay_s"] == 30
    assert len(events_of(rows, "temporal_nomination")) == 8
    assert [r["time"] for r in events_of(rows, "confirmed_expert_switch")] == [75, 120]


def test_pre_reversal_pending_challenger_carries():
    rows = a.routing_events(episode(), steps("FFFAAA"), [reversal()])
    assert events_of(rows, "regime_transition")[0]["confirmed_delay_s"] == 15
    switch, = events_of(rows, "confirmed_expert_switch")
    assert switch["nomination_time"] == 45
    assert switch["used_pre_reversal_nomination"] is True


@pytest.mark.parametrize(("choices", "count", "enough", "miss"), [
    ("FFFF", 0, False, False),
    ("FFFFA", 1, False, False),
    ("FFFFFF", 2, True, True),
    ("FFFFAG", 2, True, True),
])
def test_observation_opportunity_and_censoring(choices, count, enough, miss):
    record = reversal(first_post=60 if count else None)
    row, = events_of(a.routing_events(episode(), steps(choices), [record]), "regime_transition")
    assert row["post_observations"] == count
    assert row["sufficient_opportunity"] is enough
    assert row["missed_with_sufficient_opportunity"] is miss
    assert row["confirmed_delay_s"] is None
    assert row["nomination_censoring"] == (None if "A" in choices else "target_not_nominated" if count else "no_observation")


def test_termination_before_requested_reversal_has_no_detection_delay():
    rows = a.routing_events(episode(), steps("FFF"), [reversal(executed=False, first_post=None)])
    row, = events_of(rows, "regime_transition")
    assert not row["executed"] and "confirmed_delay_s" not in row
    assert row["censoring"] == "terminated_before_effective_time"


def test_false_specialist_and_g_abstention_are_distinct():
    rows = a.routing_events(episode(), steps("FAAGG", executed=()), [])
    switches = events_of(rows, "confirmed_expert_switch")
    assert [r["match_class"] for r in switches] == ["wrong_specialist", "G_abstention"]


def test_wrong_same_time_ground_truth_fails_closed():
    observed = steps("FFFFA")
    observed[3]["observed_direction"] = "sell"
    with pytest.raises(ValueError, match="Observation regime timing differs"):
        a.routing_events(episode(), observed, [reversal()])


def test_all_matched_episodes_and_bootstrap_are_reproducible():
    groups = []
    for i, delta in enumerate([-2., 0., .5, 1.5]):
        direction = "buy" if i % 2 else "sell"
        group = {policy: episode(policy, i, direction, delta if policy == a.HYBRID else 0.) for policy in a.POLICIES}
        group[a.STATIC]["executed_switches"] = 0  # Early terminal remains in the matched population.
        groups.append(group)
    paired, metrics = a.paired_cell("20/two", groups)
    assert a.paired_cell("20/two", groups) == (paired, metrics)
    assert paired["ALL"]["matched_seeds"] == 4 and paired["ALL"]["mean"] == 0.
    assert [paired["ALL"][k] for k in ("win_rate", "loss_rate", "tie_rate")] == [.5, .25, .25]
    assert paired["ALL"]["worst_negative_cases"][0]["delta"] == -2.
    assert metrics["ALL"][a.HYBRID]["reward"]["n"] == 4
    assert metrics["BUY"][a.HYBRID]["reward"]["n"] == metrics["SELL"][a.HYBRID]["reward"]["n"] == 2


def test_existing_phase1_trace_schema_is_accepted_without_rollout():
    old = run.c.read_sealed(run.PARENT / "dynamic_smoke_results.json")["episodes"]
    transitions = run.c.read_sealed(run.PARENT / "event_order_verification.json")["transitions"]
    checked = 0
    for row in old:
        if row["policy"] not in a.POLICIES:
            continue
        ep = dict(row, episode_id=row["job"])
        decisions = [dict(time_before=r["time_before"], observed_direction=r["direction_before"],
            expert=r["decision"]["selected_expert"], nominee=r["decision"]["classifier_expert"],
            pending_expert=r["decision"].get("pending_expert"), pending_count=r["decision"].get("pending_count"),
            classifier_source=r["decision"].get("classifier_source"), probability_buy=r["decision"]["probability_buy"])
            for r in row["steps"]]
        a.routing_events(ep, decisions, transitions[row["job"]])
        checked += 1
    assert checked == 20


def test_pilot_matrix_is_exact():
    assert run.TOTAL == 7680
    assert run.WORKERS == 8
    assert run.MATCHED_PER_CELL == 256
    assert [run.phase1.FIXED_CASES[case] for lots, case in run.PILOT_CELLS if lots == 20] == [(75,), (45, 90), (30, 66, 102)]
