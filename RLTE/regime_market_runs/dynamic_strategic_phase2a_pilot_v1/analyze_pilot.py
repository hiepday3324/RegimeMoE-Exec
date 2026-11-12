
"""Analyze fixed Phase 2A pilot records without importing a simulator."""
from collections import Counter, defaultdict
import math

import numpy as np
import analyze_strategic_router_phase4b as stats
from strategic_router_phase4b import choose_probability, require

POLICIES = ("G", "F", "A", "Static-Old", "Hybrid-Temporal")
EXPERTS = ("G", "F", "A")
HYBRID, STATIC = "Hybrid-Temporal", "Static-Old"
TARGET = {"buy": "F", "sell": "A"}
BOOTSTRAP_SEED = 20261106
BOOTSTRAP_REPLICATES = 20_000
TIE_TOLERANCE = 1e-12

ADAPTATION_SPEC = {
    "window": "Pre-action observations strictly after an executed reversal and at or before the next executed reversal. At equal timestamps observation precedes reversal.",
    "pre_assignment": "The last pre-action decision at or before the reversal, including a same-time decision made before the Strategic event.",
    "target": {"buy": "F", "sell": "A", "G": "abstention"},
    "sufficient_opportunity": "At least two available post-reversal observations in the new regime and a pre-reversal assignment different from the target.",
    "nomination": "First temporal classifier nomination of the new direction's specialist in the window.",
    "confirmation": "First observed change to the target specialist in that window, when the pre-reversal expert differed from target. A confirming nomination already pending before the reversal is flagged separately.",
    "delays": "Seconds since actual effective event, reported only for observed nominations or matching confirmations. Unobserved events are censored.",
    "miss": "A reversal with sufficient observation opportunity and no matching confirmed change.",
    "unmatched": "Wrong specialist for the observed regime, switch to G, or a correct specialist change without an eligible unmatched reversal.",
}


def identity(row):
    return {key: row[key] for key in ("lots", "scenario", "seed", "policy", "episode_id")}


def assignment_status(expert, direction):
    if expert == "G":
        return "G_abstention"
    return "correct_specialist" if expert == TARGET[direction] else "wrong_specialist"


def routing_events(episode, steps, reversals):
    """Keep ex-post ground truth and router nominations/confirmations in separate records."""
    key = identity(episode)
    policy = episode["policy"]
    require(bool(steps) and all(s["expert"] in EXPERTS for s in steps), f"Missing decisions at {key}")
    times = [s["time_before"] for s in steps]
    require(times == list(range(0, 15 * len(steps), 15)), f"Decision cadence differs at {key}")
    actual = [r for r in reversals if r["actual_transition_executed"]]
    for step in steps:
        observed = episode["initial_direction"]
        for reversal in actual:
            if reversal["effective_strategic_event_time"] < step["time_before"]:
                observed = reversal["direction_after"]
        require(observed == step["observed_direction"], f"Observation regime timing differs at {key}")

    nominations, switches = [], {}
    if policy in EXPERTS or policy == STATIC:
        selected = policy if policy in EXPERTS else steps[0]["expert"]
        require(all(s["expert"] == selected for s in steps), f"Frozen or Static expert changed at {key}")
    else:
        require(policy == HYBRID, f"Unknown policy at {key}")
        first = steps[0]
        require(first["expert"] == first["nominee"] == choose_probability(first["probability_buy"])
                and first["pending_expert"] is None and first["pending_count"] == 0,
                f"Static initialization differs at {key}")
        selected, pending, pending_since = first["expert"], None, None
        for step in steps[1:]:
            t, nominee = step["time_before"], step["nominee"]
            require(step["classifier_source"] in ("Temporal20", "Temporal") and
                    nominee == choose_probability(step["probability_buy"]), f"Temporal classifier trace differs at {key}, t={t}")
            previous = selected
            if nominee == selected:
                pending, pending_since = None, None
                outcome = "active_expert_nominated"
            elif pending == nominee:
                switches[t] = dict(key, event_type="confirmed_expert_switch", time=t, expert_before=previous,
                    expert_after=nominee, nomination_time=pending_since, observed_direction=step["observed_direction"],
                    probability_buy=step["probability_buy"])
                selected, pending, pending_since = nominee, None, None
                outcome = "second_confirmation"
            else:
                pending, pending_since = nominee, t
                outcome = "first_challenge"
            require(step["expert"] == selected and step["pending_expert"] == pending
                    and step["pending_count"] == (1 if pending is not None else 0),
                    f"Two-confirmation trace differs at {key}, t={t}")
            nominations.append(dict(key, event_type="temporal_nomination", time=t, nominee=nominee,
                expert_before=previous, expert_after=selected, observed_direction=step["observed_direction"],
                probability_buy=step["probability_buy"], confirmation_state=outcome))

    transition_rows = []
    for index, reversal in enumerate(reversals):
        t = reversal["effective_strategic_event_time"]
        executed = reversal["actual_transition_executed"]
        target = TARGET[reversal["direction_after"]]
        row = dict(key, event_type="regime_transition", time=t,
                   requested_switch_time=reversal["requested_switch_time"], executed=executed,
                   direction_before=reversal["direction_before"], direction_after=reversal["direction_after"],
                   target_expert=target, censoring=reversal["censoring"])
        if not executed:
            transition_rows.append(row)
            continue
        next_t = next((r["effective_strategic_event_time"] for r in reversals[index + 1:]
                       if r["actual_transition_executed"]), None)
        pre = next(s for s in reversed(steps) if s["time_before"] <= t)
        post = [s for s in steps if s["time_before"] > t and (next_t is None or s["time_before"] <= next_t)]
        first_post = post[0] if post else None
        if first_post is not None:
            require(first_post["time_before"] == reversal["first_post_transition_decision_time"],
                    f"First causal post-reversal observation differs at {key}, t={t}")
        elif reversal["first_post_transition_decision_time"] is not None:
            require(reversal["superseded_before_next_decision"], f"Unaccounted post-reversal observation at {key}, t={t}")
        needs_change = pre["expert"] != target
        enough = len(post) >= 2 and needs_change
        nominee = next((s for s in post if policy == HYBRID and s["nominee"] == target), None)
        two_nominees = policy == HYBRID and any(a["nominee"] == b["nominee"] == target for a, b in zip(post, post[1:]))
        matched = next((switches[s["time_before"]] for s in post
                        if needs_change and s["time_before"] in switches and s["expert"] == target), None)
        if matched is not None:
            matched.update(match_class="matched_reversal", matched_effective_time=t,
                           used_pre_reversal_nomination=matched["nomination_time"] <= t)
        require(not (policy == HYBRID and enough and two_nominees and matched is None),
                f"Two target nominations without target assignment at {key}, t={t}")
        native = reversal["actual_strategic_event"]
        market, limit = native["strategic_orders"]
        market_side, limit_side = ("ask", "bid") if reversal["direction_after"] == "buy" else ("bid", "ask")
        require(market["type"] == "market" and limit["type"] == "limit" and
                market["side"] == market_side and limit["side"] == limit_side and native["applied_order_count"] == 2,
                f"Expected native market/limit reversal missing at {key}, t={t}")
        row.update(pre_time=pre["time_before"], pre_expert=pre["expert"],
            first_post_time=first_post["time_before"] if first_post else None,
            first_post_expert=first_post["expert"] if first_post else None,
            last_post_expert=post[-1]["expert"] if post else None,
            post_experts=[s["expert"] for s in post], post_observations=len(post),
            pre_already_correct=not needs_change, sufficient_opportunity=enough,
            target_nomination_time=nominee["time_before"] if nominee else None,
            target_nomination_delay_s=nominee["time_before"] - t if nominee else None,
            two_target_nominations=two_nominees, matched_confirmation_time=matched["time"] if matched else None,
            confirmed_delay_s=matched["time"] - t if matched else None,
            used_pre_reversal_nomination=matched["used_pre_reversal_nomination"] if matched else None,
            missed_with_sufficient_opportunity=policy == HYBRID and enough and matched is None,
            nomination_censoring=None if nominee else "no_observation" if not post else "target_not_nominated"
            if policy == HYBRID else None,
            confirmation_censoring=None if matched or policy != HYBRID else
            "already_correct" if not needs_change else "no_observation" if not post else
            "one_observation_without_matching_change" if len(post) == 1 else "no_matching_change_in_window",
            native_market_side=market["side"], native_limit_side=limit["side"],
            native_market_filled_volume=native["market_filled_volume"],
            resting_orders_preserved=len(set(native["resting_before"]) & set(native["resting_after"])),
            native_limit_order_id=native["new_limit_order"]["order_id"],
            queue_at_effective_time=reversal["queue_events_at_effective_time"])
        transition_rows.append(row)

    for switch in switches.values():
        if "match_class" in switch:
            continue
        assignment = assignment_status(switch["expert_after"], switch["observed_direction"])
        switch["match_class"] = "correct_without_matching_reversal" if assignment == "correct_specialist" else assignment
    return transition_rows + nominations + list(switches.values())


def metrics_for_policy(rows):
    return dict(reward=stats.distribution([r["reward"] for r in rows]),
                completion_time_s=stats.distribution([r["completion_time_s"] for r in rows]),
                passive_fill_share=stats.distribution([r["passive_fill_share"] for r in rows]))


def paired_cell(cell, groups):
    comparisons, performance = {}, {}
    for population in ("ALL", "BUY", "SELL"):
        eligible = [group for group in groups
                    if population == "ALL" or group[STATIC]["initial_direction"].upper() == population]
        rows = [{**identity(group[HYBRID]), "initial_direction": group[HYBRID]["initial_direction"],
                 "hybrid_reward": group[HYBRID]["reward"], "static_reward": group[STATIC]["reward"],
                 "delta": group[HYBRID]["reward"] - group[STATIC]["reward"],
                 "hybrid_completion_time_s": group[HYBRID]["completion_time_s"],
                 "static_completion_time_s": group[STATIC]["completion_time_s"],
                 "hybrid_passive_fill_share": group[HYBRID]["passive_fill_share"],
                 "static_passive_fill_share": group[STATIC]["passive_fill_share"],
                 "hybrid_expert_switches": group[HYBRID]["expert_switches"],
                 "hybrid_executed_reversals": group[HYBRID]["executed_switches"],
                 "static_executed_reversals": group[STATIC]["executed_switches"],
                 "hybrid_expert_path": group[HYBRID]["expert_path"], "static_expert_path": group[STATIC]["expert_path"]}
                for group in eligible]
        delta = np.asarray([row["delta"] for row in rows], dtype=np.float64)
        rng_seed = stats.derived_seed(BOOTSTRAP_SEED, f"dynamic_strategic_phase2a_pilot_v1|{cell}|{population}")
        draws = stats.bootstrap_means(delta[:, None], BOOTSTRAP_REPLICATES, rng_seed)[:, 0] if len(delta) >= 2 else []
        metrics = stats.paired_statistics(delta, draws, tolerance=TIE_TOLERANCE)
        # Preserve all matched episodes, including terminal censoring and ties.
        metrics.update(matched_seeds=len(rows), bootstrap_seed=rng_seed,
            delta_quantile_labels=[0., .01, .05, .25, .5, .75, .95, .99, 1.],
            worst_negative_cases=sorted((r for r in rows if r["delta"] < -TIE_TOLERANCE),
                                        key=lambda r: (r["delta"], r["seed"]))[:10])
        comparisons[population] = metrics
        performance[population] = {p: metrics_for_policy([g[p] for g in eligible]) for p in POLICIES}
    return comparisons, performance


def counts(values):
    return dict(sorted(Counter(values).items()))


def assignments(pairs):
    groups = {direction: [expert for expert, observed in pairs if observed == direction] for direction in TARGET}
    groups["ALL"] = [expert for expert, _ in pairs]
    result = {}
    for key, group in groups.items():
        included = pairs if key == "ALL" else [(expert, direction) for expert, direction in pairs if direction == key]
        labels = counts(assignment_status(expert, direction) for expert, direction in included)
        result[key] = dict(n=len(group), expert_counts=counts(group), outcome_counts=labels,
            correct_specialist_rate=labels.get("correct_specialist", 0) / len(group) if group else None,
            G_abstention_rate=labels.get("G_abstention", 0) / len(group) if group else None)
    return result


def adaptation_cell(episodes, steps, events):
    by_policy = {}
    for policy in POLICIES:
        eps = [r for r in episodes if r["policy"] == policy]
        transitions = [e for e in events if e["policy"] == policy and e["event_type"] == "regime_transition"]
        executed = [r for r in transitions if r["executed"]]
        switches = [e for e in events if e["policy"] == policy and e["event_type"] == "confirmed_expert_switch"]
        entered = sum(row["executed_switches"] > 0 for row in eps)
        active = sum(row["expert_switches"] > 0 for row in eps)
        by_policy[policy] = dict(episodes=len(eps), requested_switches=len(transitions), executed_switches=len(executed),
            censored_switches=len(transitions) - len(executed), episodes_reaching_at_least_one_reversal=entered,
            censoring_counts=counts(r["censoring"] for r in transitions if not r["executed"]),
            episodes_with_expert_switch=active, total_expert_switches=len(switches),
            episode_switch_rate=active / len(eps),
            expert_transition_matrix={a:{b:sum(r["expert_before"] == a and r["expert_after"] == b for r in switches)
                                          for b in EXPERTS} for a in EXPERTS},
            initial_expert_assignments=assignments([(r["initial_expert"], r["initial_direction"]) for r in eps]),
            pre_reversal=assignments([(r["pre_expert"], r["direction_before"]) for r in executed]),
            first_post_reversal=assignments([(r["first_post_expert"], r["direction_after"]) for r in executed if r["post_observations"]]),
            last_post_reversal=assignments([(r["last_post_expert"], r["direction_after"]) for r in executed if r["post_observations"]]),
            all_post_reversal=assignments([(expert, r["direction_after"]) for r in executed for expert in r["post_experts"]]),
            native_reversal_directions=counts(r["direction_before"] + "_to_" + r["direction_after"] for r in executed),
            native_reversal_market_fill_count=sum(r["native_market_filled_volume"] > 0 for r in executed),
            resting_order_survivals=sum(r["resting_orders_preserved"] for r in executed))

    h_episodes = [r for r in episodes if r["policy"] == HYBRID]
    h_reversals = [r for r in events if r["policy"] == HYBRID and r["event_type"] == "regime_transition" and r["executed"]]
    nominees = [r for r in events if r["event_type"] == "temporal_nomination"]
    confirmed = [r for r in events if r["event_type"] == "confirmed_expert_switch"]
    enough = [r for r in h_reversals if r["sufficient_opportunity"]]
    misses = [r for r in enough if r["missed_with_sufficient_opportunity"]]
    matched = [r for r in h_reversals if r["confirmed_delay_s"] is not None]
    h_steps = [s for s in steps if s["policy"] == HYBRID]
    first_reversals = {}
    for r in h_reversals:
        first_reversals.setdefault(r["episode_id"], r["time"])
    traces = defaultdict(list)
    for row in nominees:
        traces[row["episode_id"]].append(row["nominee"])
    histograms = {}
    for phase in ("all_temporal", "before_or_at_first_reversal", "after_first_reversal"):
        histograms[phase] = {}
        for direction in TARGET:
            selected = [r for r in nominees if r["observed_direction"] == direction and
                        (phase == "all_temporal" or (r["time"] > first_reversals.get(r["episode_id"], math.inf))
                         == (phase == "after_first_reversal"))]
            histograms[phase][direction] = dict(probability_buy=stats.distribution([r["probability_buy"] for r in selected]),
                                               nominations=counts(r["nominee"] for r in selected))
    by_policy[HYBRID]["adaptation"] = dict(
        executed_reversals=len(h_reversals), no_post_observation=sum(r["post_observations"] == 0 for r in h_reversals),
        exactly_one_post_observation=sum(r["post_observations"] == 1 for r in h_reversals),
        at_least_two_post_observations=sum(r["post_observations"] >= 2 for r in h_reversals),
        pre_already_correct=sum(r["pre_already_correct"] for r in h_reversals),
        sufficient_opportunities=len(enough), misses_with_sufficient_opportunity=len(misses),
        misses_without_target_nomination=sum(r["target_nomination_time"] is None for r in misses),
        misses_with_target_nomination_without_run=sum(r["target_nomination_time"] is not None and not r["two_target_nominations"]
                                                      for r in misses),
        target_nomination_delay_s=stats.distribution([r["target_nomination_delay_s"] for r in h_reversals
                                                    if r["target_nomination_delay_s"] is not None]),
        confirmed_expert_switch_delay_s=stats.distribution([r["confirmed_delay_s"] for r in matched]),
        matching_confirmations=len(matched), matching_confirmations_with_pre_reversal_nomination=sum(
            r["used_pre_reversal_nomination"] is True for r in matched),
        nomination_censoring_counts=counts(r["nomination_censoring"] for r in h_reversals if r["nomination_censoring"]),
        confirmation_censoring_counts=counts(r["confirmation_censoring"] for r in h_reversals if r["confirmation_censoring"]),
        confirmed_switch_match_classes=counts(r["match_class"] for r in confirmed),
        wrong_specialist_switches=sum(r["match_class"] == "wrong_specialist" for r in confirmed),
        unmatched_switches=sum(r["match_class"] != "matched_reversal" for r in confirmed),
        temporal_decisions=len(nominees), episodes_with_two_temporal_decisions=sum(len(traces[r["episode_id"]]) >= 2 for r in h_episodes),
        nomination_sequence_counts=counts("/".join(traces[r["episode_id"]]) or "(none)" for r in h_episodes),
        hysteresis_outcomes=counts(r["confirmation_state"] for r in nominees),
        initial_probability_buy=stats.distribution([r["probability_buy"] for r in h_steps if r["time_before"] == 0]),
        temporal_probabilities_by_observed_regime=histograms)
    return by_policy
