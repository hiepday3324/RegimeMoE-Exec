"""Trace and paired-result analysis for the isolated five-second pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import json
import math
import os
import tempfile

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze_pilot as legacy
import strategic_router_phase4b as c

POLICIES, EXPERTS = legacy.POLICIES, legacy.EXPERTS
HYBRID, STATIC, TARGET = legacy.HYBRID, legacy.STATIC, legacy.TARGET
stats = legacy.stats
REPLICATES, BOOTSTRAP_SEED, TIE = legacy.BOOTSTRAP_REPLICATES, legacy.BOOTSTRAP_SEED, legacy.TIE_TOLERANCE


def cell_of(row):
    return f"{row['lots']}/{row['scenario']}"


def reference_records(owner, plans):
    groups = {cell: {seed: {} for seed in schedules} for cell, schedules in plans.items()}
    hybrid_steps = {cell: {seed: [] for seed in schedules} for cell, schedules in plans.items()}
    with (owner / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cell, seed, policy = cell_of(row), int(row["seed"]), row["policy"]
            group = groups[cell][seed]
            c.require(policy in POLICIES and policy not in group and row["initial_direction"] in TARGET
                      and row["episode_id"] == f"{cell}/{seed}/{policy}", "Invalid historical episode identity.")
            c.require(row["schedule_sha256"] == plans[cell][seed].record()["sha256"]
                      and float(row["terminal_inventory"]) == 0., "Invalid historical schedule or terminal inventory.")
            for name in ("reward", "completion_time_s", "passive_fill_share"):
                row[name] = float(row[name])
                c.require(math.isfinite(row[name]), "Invalid historical terminal result.")
            row["decisions"], row["seed"] = int(row["decisions"]), seed
            group[policy] = row
    for cell, values in groups.items():
        for seed, group in values.items():
            c.require(set(group) == set(POLICIES)
                      and len({row["initial_direction"] for row in group.values()}) == 1
                      and len({row["initial_observation_sha256"] for row in group.values()}) == 1,
                      f"Historical seed coverage or matching differs at {cell}/{seed}.")
    with (owner / "steps.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] != HYBRID:
                continue
            cell, seed = cell_of(row), int(row["seed"])
            row.update(seed=seed, time_before=int(row["time_before"]), probability_buy=float(row["probability_buy"]))
            rows = hybrid_steps[cell][seed]
            c.require(row["time_before"] == 15 * len(rows)
                      and row["episode_id"] == groups[cell][seed][HYBRID]["episode_id"]
                      and row["observed_direction"] in TARGET
                      and c.choose_probability(row["probability_buy"]) == row["nominee"],
                      f"Invalid historical Hybrid decision at {cell}/{seed}.")
            rows.append(row)
    for cell, values in hybrid_steps.items():
        for seed, rows in values.items():
            episode = groups[cell][seed][HYBRID]
            c.require(0 < len(rows) == episode["decisions"] <= 10
                      and rows[0]["observation_sha256"] == episode["initial_observation_sha256"]
                      and rows[0]["observed_direction"] == episode["initial_direction"]
                      and rows[0]["probability_buy"] == float(episode["initial_probability_buy"]),
                      f"Invalid historical Hybrid decision coverage at {cell}/{seed}.")
    paired = c.read_sealed(owner / "paired_comparisons.json")["cells"]
    prior = c.read_sealed(owner / "adaptation_diagnostics.json")["cells"]
    c.require(set(paired) == set(prior) == set(plans), "Historical result cells differ.")
    return groups, hybrid_steps, {cell: dict(paired=paired[cell], adaptation=prior[cell]) for cell in plans}


def routing_events(episode, steps, reversals, interval):
    """The Phase 2A adaptation definitions, using the declared pre-action clock."""
    key = legacy.identity(episode)
    policy = episode["policy"]
    times = [row["time_before"] for row in steps]
    c.require(times and times == list(range(0, interval * len(times), interval)) and times[-1] < 150
              and all(row["expert"] in EXPERTS for row in steps), f"Invalid decision cadence at {key}.")
    executed = [row for row in reversals if row["actual_transition_executed"]]
    for step in steps:
        direction = episode["initial_direction"]
        for reversal in executed:
            if reversal["effective_strategic_event_time"] < step["time_before"]:
                direction = reversal["direction_after"]
        c.require(direction == step["observed_direction"], f"Observation exposed incorrect regime timing at {key}.")

    nominations, switches = [], {}
    first = steps[0]
    if policy in EXPERTS or policy == STATIC:
        selected = policy if policy in EXPERTS else c.choose_probability(first["probability_buy"])
        c.require(all(row["expert"] == selected for row in steps), f"Static or pure expert changed at {key}.")
    else:
        c.require(policy == HYBRID and first["expert"] == first["nominee"] == c.choose_probability(first["probability_buy"])
                  and first["pending_expert"] is None and first["pending_count"] == 0,
                  f"Unexpected Hybrid initialization at {key}.")
        selected, pending, pending_since = first["expert"], None, None
        for step in steps[1:]:
            t, nominee = step["time_before"], step["nominee"]
            c.require(step["classifier_source"] in ("Temporal20", "Temporal")
                      and nominee == c.choose_probability(step["probability_buy"]),
                      f"Temporal nomination differs from frozen thresholds at {key}, t={t}.")
            previous = selected
            if nominee == selected:
                pending, pending_since = None, None
                outcome = "active_expert_nominated"
            elif nominee == pending:
                switches[t] = dict(key, event_type="confirmed_expert_switch", time=t, expert_before=previous,
                    expert_after=nominee, nomination_time=pending_since, observed_direction=step["observed_direction"],
                    probability_buy=step["probability_buy"])
                selected, pending, pending_since = nominee, None, None
                outcome = "second_confirmation"
            else:
                pending, pending_since = nominee, t
                outcome = "first_challenge"
            c.require((step["expert"], step["pending_expert"], step["pending_count"]) ==
                      (selected, pending, int(pending is not None)),
                      f"Two-confirmation state differs at {key}, t={t}.")
            nominations.append(dict(key, event_type="temporal_nomination", time=t, nominee=nominee,
                expert_before=previous, expert_after=selected, observed_direction=step["observed_direction"],
                probability_buy=step["probability_buy"], confirmation_state=outcome))

    transition_rows = []
    for index, reversal in enumerate(reversals):
        t = reversal["effective_strategic_event_time"]
        target = TARGET[reversal["direction_after"]]
        row = dict(key, event_type="regime_transition", time=t,
                   requested_switch_time=reversal["requested_switch_time"],
                   executed=reversal["actual_transition_executed"], direction_before=reversal["direction_before"],
                   direction_after=reversal["direction_after"], target_expert=target, censoring=reversal["censoring"])
        transition_rows.append(row)
        if not row["executed"]:
            continue
        next_t = next((item["effective_strategic_event_time"] for item in reversals[index + 1:]
                       if item["actual_transition_executed"]), None)
        pre = next(step for step in reversed(steps) if step["time_before"] <= t)
        post = [step for step in steps if step["time_before"] > t
                and (next_t is None or step["time_before"] <= next_t)]
        first_post = post[0] if post else None
        recorded_post = reversal["first_post_transition_decision_time"]
        c.require((recorded_post is None or recorded_post == (t // interval + 1) * interval)
                  and (first_post is None and (recorded_post is None or reversal["superseded_before_next_decision"])
                       or first_post is not None and recorded_post == first_post["time_before"]),
                  f"First post-reversal observation differs at {key}, t={t}.")
        needs_change = pre["expert"] != target
        enough = needs_change and len(post) >= 2
        nominee = next((step for step in post if policy == HYBRID and step["nominee"] == target), None)
        two_nominees = policy == HYBRID and any(a["nominee"] == b["nominee"] == target for a, b in zip(post, post[1:]))
        matched = next((switches[step["time_before"]] for step in post
                        if needs_change and step["time_before"] in switches and step["expert"] == target), None)
        if matched is not None:
            matched.update(match_class="matched_reversal", matched_effective_time=t,
                           used_pre_reversal_nomination=matched["nomination_time"] <= t)
        c.require(not (policy == HYBRID and enough and two_nominees and matched is None),
                  f"Two target nominations without assignment at {key}, t={t}.")
        native = reversal["actual_strategic_event"]
        market, limit = native["strategic_orders"]
        sides = ("ask", "bid") if row["direction_after"] == "buy" else ("bid", "ask")
        c.require((market["side"], limit["side"]) == sides
                  and (market["type"], limit["type"], native["applied_order_count"]) == ("market", "limit", 2),
                  f"Scheduled reversal did not process both native order types at {key}, t={t}.")
        row.update(pre_time=pre["time_before"], pre_expert=pre["expert"],
                   first_post_time=first_post["time_before"] if first_post else None,
                   first_post_expert=first_post["expert"] if first_post else None,
                   last_post_expert=post[-1]["expert"] if post else None,
                   post_experts=[step["expert"] for step in post], post_observations=len(post),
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
    for switch in switches.values():
        if "match_class" not in switch:
            assignment = legacy.assignment_status(switch["expert_after"], switch["observed_direction"])
            switch["match_class"] = "correct_without_matching_reversal" if assignment == "correct_specialist" else assignment
    return transition_rows + nominations + list(switches.values())


def records(job, result, scenario, reversals, interval):
    base = dict(lots=job.lots, scenario=scenario, seed=job.plan.seed, policy=job.policy, episode_id=job.key)
    initial, terminal = result["initial"], result["terminal"]
    rows, before = [], initial
    for index, step in enumerate(result["steps"]):
        decision, after = step["decision"], step["after"]
        for order in after["snapshot"]["execution_order_log"]:
            if order["type"] in ("market", "limit"):
                c.require(order["side"] == ("bid" if order["type"] == "market" else "ask"),
                          f"Native execution stopped selling at {job.key}.")
        rows.append(dict(base, decision_index=index, time_before=step["time_before"],
            observed_direction=before["info"]["native_direction"], direction_after_step=after["info"]["native_direction"],
            inventory_before=step["inventory_before"], inventory_after=after["info"]["volume"],
            step_reward=step["reward"], cumulative_reward=after["info"]["reward"], terminal=step["done"],
            expert=decision["selected_expert"], nominee=decision["classifier_expert"],
            classifier_source=decision.get("classifier_source"), probability_buy=decision["probability_buy"],
            routing_probability_buy=decision["routing_probability_buy"], pending_expert=decision.get("pending_expert"),
            pending_count=decision.get("pending_count"), features=decision["features"], action=step["action"],
            observation_sha256=c.fingerprint(before["observation"]), rng_sha256_after=after["snapshot"]["rng_sha256"],
            native_queue_sha256_after=after["snapshot"]["queue_sha256"],
            processed_native_events=len(after["events"]),
            processed_native_events_sha256=c.fingerprint(after["events"])))
        before = after
    episode = dict(base, initial_direction=initial["info"]["native_direction"], terminal_direction=terminal["native_direction"],
        initial_observation_sha256=c.fingerprint(initial["observation"]), initial_frame_sha256=c.fingerprint(initial),
        schedule_sha256=job.plan.record()["sha256"], reward=terminal["reward"], completion_time_s=terminal["time"],
        passive_fill_share=terminal["passive_fill_rate"], terminal_inventory=terminal["volume"],
        native_terminal_liquidation=terminal["time"] == 150, decisions=len(rows), initial_expert=rows[0]["expert"],
        initial_probability_buy=rows[0]["probability_buy"], expert_path=[row["expert"] for row in rows],
        requested_switches=len(reversals), executed_switches=sum(row["actual_transition_executed"] for row in reversals),
        censored_switches=sum(not row["actual_transition_executed"] for row in reversals), trace_sha256=c.fingerprint(result))
    events = routing_events(episode, rows, reversals, interval)
    episode["expert_switches"] = sum(row["event_type"] == "confirmed_expert_switch" for row in events)
    return episode, rows, events


def paired_metrics(cell, population, contrast, rows):
    deltas = np.asarray([row["delta"] for row in rows], dtype=np.float64)
    c.require(len(deltas) >= 2 and np.isfinite(deltas).all()
              and len({row["seed"] for row in rows}) == len(rows), "Invalid paired bootstrap population.")
    seed = stats.derived_seed(BOOTSTRAP_SEED, f"dynamic_strategic_5s|{cell}|{population}|{contrast}")
    samples = stats.bootstrap_means(deltas[:, None], REPLICATES, seed)[:, 0]
    return dict(stats.paired_statistics(deltas, samples, TIE), bootstrap_seed=seed,
                worst_negative_cases=sorted((row for row in rows if row["delta"] < -TIE),
                                            key=lambda row: (row["delta"], row["seed"]))[:10])


def classifier_metrics(rows):
    """Give each eligible episode equal weight within the reported time slice."""
    if not rows:
        return dict(decisions=0, episodes=0)
    by_seed = Counter(row["seed"] for row in rows)
    weight = np.array([1. / by_seed[row["seed"]] for row in rows])
    y = np.array([row["observed_direction"] == "buy" for row in rows], dtype=bool)
    p = np.array([row["probability_buy"] for row in rows], dtype=float)
    nominee = np.array([row["nominee"] for row in rows])
    c.require(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
              and list(nominee) == [c.choose_probability(x) for x in p], "Invalid frozen classifier evidence.")

    def avg(values, mask):
        return float(np.average(values[mask], weights=weight[mask])) if mask.any() else None

    all_rows = np.ones(len(rows), dtype=bool)
    buy_recall, sell_recall = avg(p >= .5, y), avg(p < .5, ~y)
    outcome = np.where(nominee == "G", "G", np.where(np.where(y, "F", "A") == nominee, "correct", "wrong"))
    return dict(decisions=len(rows), episodes=len(by_seed), buy_decisions=int(y.sum()),
                sell_decisions=int((~y).sum()),
                roc_auc=float(roc_auc_score(y, p, sample_weight=weight)) if y.any() and (~y).any() else None,
                balanced_accuracy=(buy_recall + sell_recall) / 2 if buy_recall is not None and sell_recall is not None else None,
                brier=avg((p - y)**2, all_rows), buy_recall=buy_recall, sell_recall=sell_recall,
                buy_mean_probability=avg(p, y), sell_mean_probability=avg(p, ~y),
                correct_specialist_nomination_rate=avg(outcome == "correct", all_rows),
                wrong_specialist_nomination_rate=avg(outcome == "wrong", all_rows),
                abstention_nomination_rate=avg(outcome == "G", all_rows),
                a_on_buy_nomination_rate=avg(nominee == "A", y), f_on_sell_nomination_rate=avg(nominee == "F", ~y))


def analyze_cell(cell, episodes, steps, events, prior_groups, prior_steps, prior):
    current = {seed: {} for seed in prior_groups}
    for episode in episodes:
        seed, policy = episode["seed"], episode["policy"]
        c.require(policy in POLICIES and policy not in current[seed] and episode["terminal_inventory"] == 0
                  and episode["initial_direction"] == prior_groups[seed][policy]["initial_direction"]
                  and episode["schedule_sha256"] == prior_groups[seed][policy]["schedule_sha256"],
                  f"Invalid seed join for {cell}/{seed}/{policy}.")
        current[seed][policy] = episode
    c.require(all(set(group) == set(POLICIES) for group in current.values()), f"Missing matched policies in {cell}.")
    performance, paired = {}, {}
    for population in ("ALL", "BUY", "SELL"):
        seeds = [seed for seed, group in current.items() if population == "ALL"
                 or group["G"]["initial_direction"].upper() == population]
        performance[population] = {policy: legacy.metrics_for_policy([current[seed][policy] for seed in seeds])
                                   for policy in POLICIES}
        datasets = defaultdict(list)
        old_delta = []
        for seed in seeds:
            now, old = current[seed], prior_groups[seed]
            h5, s5, g5 = (now[policy]["reward"] for policy in (HYBRID, STATIC, "G"))
            h15, s15 = (old[policy]["reward"] for policy in (HYBRID, STATIC))
            old_delta.append(h15 - s15)
            base = dict(seed=seed, initial_direction=now[HYBRID]["initial_direction"],
                        hybrid_reward=h5, static_reward=s5, g_reward=g5, hybrid_15s_reward=h15, static_15s_reward=s15,
                        hybrid_executed_reversals=now[HYBRID]["executed_switches"],
                        hybrid_expert_path=now[HYBRID]["expert_path"])
            datasets["hybrid_minus_static_5s"].append(dict(base, delta=h5 - s5))
            datasets["hybrid_minus_g_5s"].append(dict(base, delta=h5 - g5))
            datasets["change_in_hybrid_minus_static_5s_vs_15s"].append(dict(base, delta=(h5 - s5) - (h15 - s15)))
        historical = prior["paired"][population]
        c.require(historical["matched_seeds"] == len(old_delta)
                  and math.isclose(float(np.mean(old_delta)), historical["mean"], rel_tol=0., abs_tol=1e-12),
                  f"Historical sealed paired result differs in {cell}/{population}.")
        paired[population] = dict(hybrid_minus_static_15s=historical,
                                  **{name: paired_metrics(cell, population, name, rows) for name, rows in datasets.items()})
    adapt5 = legacy.adaptation_cell(episodes, steps, events)
    diagnostics = dict(five_seconds=adapt5, fifteen_seconds=prior["adaptation"])
    h5 = [row for row in steps if row["policy"] == HYBRID]
    h15 = [row for rows in prior_steps.values() for row in rows]
    first5, first15 = ({row["seed"]: row for row in rows if row["time_before"] == 0} for rows in (h5, h15))
    c.require(set(first5) == set(first15) == set(current), f"Missing matched initial classifier evidence in {cell}.")
    classifier = dict(episode_weighted=True, matched_initial_seeds=len(first5),
        initial_observation_changes=sum(first5[seed]["observation_sha256"] != first15[seed]["observation_sha256"] for seed in first5),
        initial_nomination_changes=sum(first5[seed]["nominee"] != first15[seed]["nominee"] for seed in first5),
        five_seconds=dict(initial=classifier_metrics(list(first5.values())),
                          later=classifier_metrics([row for row in h5 if row["time_before"] > 0])),
        fifteen_seconds=dict(initial=classifier_metrics(list(first15.values())),
                             later=classifier_metrics([row for row in h15 if row["time_before"] > 0])))
    return performance, paired, diagnostics, classifier


def export_csvs(owner, plans, expected_episodes):
    """Verify every sealed batch and publish the consolidated files exclusively."""
    paths = sorted((owner / "batches").glob("*.json"))
    fields = {name: {} for name in ("episodes", "steps", "routing_events")}
    seen, seen_seeds = set(), {cell: set() for cell in plans}
    for path in paths:
        part = c.read_sealed(path)
        cell, seeds = part["cell"], part["matched_seeds"]
        c.require(seeds and len(seeds) == len(set(seeds)) and set(seeds) <= set(plans[cell])
                  and seen_seeds[cell].isdisjoint(seeds), f"Invalid batch seed set in {path.name}.")
        seen_seeds[cell].update(seeds)
        actual = {(row["seed"], row["policy"]) for row in part["episodes"]}
        c.require(len(part["episodes"]) == len(actual)
                  and actual == {(seed, policy) for seed in seeds for policy in POLICIES}
                  and all(cell_of(row) == cell for row in part["episodes"]), f"Incomplete batch {path.name}.")
        for row in part["episodes"]:
            seen.add((cell, row["seed"], row["policy"]))
        by_episode = Counter(row["episode_id"] for row in part["steps"])
        c.require(by_episode == {row["episode_id"]: row["decisions"] for row in part["episodes"]},
                  f"Step coverage differs in {path.name}.")
        for name in fields:
            for row in part[name]:
                fields[name].update(dict.fromkeys(row))
    c.require(len(seen) == expected_episodes and all(seen_seeds[cell] == set(plans[cell]) for cell in plans),
              "Consolidated episode population differs.")
    with ExitStack() as stack:
        temps, writers = {}, {}
        for name, columns in fields.items():
            path = owner / f"{name}.csv"
            c.require(not path.exists() and not path.is_symlink(), f"Output already exists: {path}.")
            handle = stack.enter_context(tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=owner, prefix=".publish-", delete=False))
            stack.callback(os.unlink, handle.name)
            temps[name] = handle
            writers[name] = csv.DictWriter(handle, fieldnames=list(columns))
            writers[name].writeheader()
        for path in paths:
            part = c.read_sealed(path)
            for name, writer in writers.items():
                writer.writerows({key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list)) else value
                                  for key, value in row.items()} for row in part[name])
        for name, handle in temps.items():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.link(handle.name, owner / f"{name}.csv")


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def ci(row):
    return "[" + ", ".join(fmt(x) for x in row["CI95"]) + "]"


def wlt(row):
    return "/".join(f"{100 * row[key]:.1f}%" for key in ("win_rate", "loss_rate", "tie_rate"))


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def render_report(config, summary, comparisons, adaptation, classifiers, science, git, smoke):
    def tag(cell):
        lots, scenario = cell.split("/")
        return f"Strategic{lots} {config['scenarios'][scenario]}"

    def h(cell, interval):
        return adaptation[cell][interval][HYBRID]

    cells = list(summary)
    return "\n\n".join([
        "# Dynamic Strategic Phase 2A exploratory 5-second pilot",
        f"The pilot completed {config['expected_native_episodes']:,} independent native episodes on CUDA and "
        f"{config['workers']} simulator workers. Each cell reused all {config['matched_seeds_per_cell']} seeds from its "
        "sealed 15-second pilot. Seeds were previously inspected. All estimands are exploratory.",
        "The native execution clock was 0–145 seconds in 5-second increments, with a 150-second horizon and at most "
        "30 policy decisions. The native three-second StrategicAgent clock and 15-second market warm-up were retained "
        "to preserve the requested reversal timestamps and the seeded reset market history. Both policies used the original "
        "lot-specific frozen models developed on 15-second data. The two consecutive confirmations now span five seconds "
        "between nominations. The rolling window still takes at most three observations, with a full first-to-last span of "
        "10 seconds versus 30 seconds at the reference interval.",
        "Native total MOF, limit-flow imbalance, cancellation imbalance and short drift use the native 5-second lookback "
        "from the same event logs, including own orders where native. Drift uses the first log row at or after the left "
        "boundary. Reset-to-current cumulative mid change and instantaneous OBI keep their original definitions. "
        "At an equal timestamp, the observation precedes the Strategic reversal. Actual reversal timing comes from "
        "processed market and limit orders. Earlier execution completion can censor scheduled reversals.",
        "## Five-policy reward and matched contrasts",
        "Policy entries show native mean ± sample standard deviation. All intervals are 20,000 whole-seed paired percentile "
        "bootstrap draws, unadjusted across cells and comparisons. Every matched seed is included, including early completion.",
        table(["Cell", "N", *POLICIES, "Hybrid−Static 5s [CI95%]", "Hybrid−G 5s [CI95%]"],
              ([tag(cell), summary[cell]["ALL"]["G"]["reward"]["n"],
                *[fmt(summary[cell]["ALL"][policy]["reward"]["mean"]) + " ± " +
                  fmt(summary[cell]["ALL"][policy]["reward"]["std"]) for policy in POLICIES],
                *[fmt(row["mean"]) + " " + ci(row) for row in (comparisons[cell]["ALL"]["hybrid_minus_static_5s"],
                                                             comparisons[cell]["ALL"]["hybrid_minus_g_5s"])]]
               for cell in cells)),
        table(["Cell", "Contrast", "Win/loss/tie", "Median Δ", "Worst 5% mean Δ", "Minimum Δ", "Worst seed"],
              ([tag(cell), name, wlt(row), fmt(row["median"]), fmt(row["worst5pct_mean"]), fmt(row["minimum"]),
                row["worst_negative_cases"][0]["seed"] if row["worst_negative_cases"] else "—"]
               for cell in cells for name, key in (("Hybrid−Static", "hybrid_minus_static_5s"),
                                                   ("Hybrid−G", "hybrid_minus_g_5s"))
               for row in [comparisons[cell]["ALL"][key]])),
        "## Completion, fills and native reversals",
        table(["Cell", "Policy", "Mean completion (s)", "Mean passive fills", "Requested / executed / censored reversals"],
              ([tag(cell), policy, fmt(summary[cell]["ALL"][policy]["completion_time_s"]["mean"], 2),
                f"{100 * summary[cell]['ALL'][policy]['passive_fill_share']['mean']:.1f}%",
                " / ".join(str(adaptation[cell]["five_seconds"][policy][key]) for key in
                           ("requested_switches", "executed_switches", "censored_switches"))]
               for cell in cells for policy in POLICIES)),
        "## Matched 15-second comparison",
        "The change column is the within-seed difference of the two Hybrid−Static contrasts. Decision frequency, native "
        "lookback length, elapsed history span, confirmation timing and policy-induced trajectories change together.",
        table(["Cell", "Hybrid−Static 15s [CI95%]", "Hybrid−Static 5s [CI95%]", "Change [CI95%]"],
              ([tag(cell), *[fmt(row["mean"]) + " " + ci(row) for row in
                (comparisons[cell]["ALL"][key] for key in ("hybrid_minus_static_15s", "hybrid_minus_static_5s",
                                                           "change_in_hybrid_minus_static_5s_vs_15s"))]]
               for cell in cells)),
        "## Adaptation on observed reversals",
        "A temporal nomination is distinct from a confirmed expert change. A match is a change to the new regime's "
        "specialist within that observed regime window when the pre-reversal expert differed. A sufficient opportunity "
        "requires at least two post-reversal observations and a need to change expert. Delay medians use only observed "
        "nominations or matched confirmations. Changes in exposure and censoring can change these medians.",
        table(["Cell", "Clock", "Hybrid reversals", "Temporal nominations", "Switches / episodes switching",
               "Matches", "Median nomination delay (s)", "Median confirmation delay (s)", "Missed / sufficient"],
              ([tag(cell), label, row["executed_switches"], detail["temporal_decisions"],
                f"{row['total_expert_switches']} / {row['episodes_with_expert_switch']}", detail["matching_confirmations"],
                fmt(detail["target_nomination_delay_s"]["median"], 1), fmt(detail["confirmed_expert_switch_delay_s"]["median"], 1),
                f"{detail['misses_with_sufficient_opportunity']} / {detail['sufficient_opportunities']}"]
               for cell in cells for key, label in (("fifteen_seconds", "15s"), ("five_seconds", "5s"))
               for row in [h(cell, key)] for detail in [row["adaptation"]])),
        "## Frozen classifier diagnostics",
        "Each eligible seed has equal weight within each diagnostic slice. The label is the observed-time regime "
        "and is used only in the analysis. Later observations come from the policies' own trajectories, with different "
        "decision counts, elapsed time coverage and post-reversal exposure.",
        table(["Cell", "Clock", "Initial AUC", "Initial Brier", "Later AUC", "Later Brier",
               "Later correct / wrong / G nominations"],
              ([tag(cell), label, fmt(row["initial"]["roc_auc"]), fmt(row["initial"]["brier"]),
                fmt(row["later"]["roc_auc"]), fmt(row["later"]["brier"]),
                " / ".join(fmt(row["later"].get(f"{name}_nomination_rate"), 3)
                           for name in ("correct_specialist", "wrong_specialist", "abstention"))]
               for cell in cells for key, label in (("fifteen_seconds", "15s"), ("five_seconds", "5s"))
               for row in [classifiers[cell][key]])),
        "The structured artifacts retain BUY/SELL subgroup rewards and contrasts, probability and transition breakdowns, "
        "miss reasons, exact paired tails and individual episode, decision and reversal records.",
        "## Validation and provenance",
        f"All {config['focused_unit_tests']['tests']} focused tests passed. The smoke used {smoke['native_5s_episodes']} "
        f"five-second episodes, including exact replay of {smoke['unique_jobs']} jobs using one and eight workers with "
        f"reversed slot order and {smoke['native_probe_neutrality_episodes']} instrumented/uninstrumented comparisons. "
        f"{smoke['metadata_mutation_verified_decisions']} decision/action pairs were "
        "checked by changing only diagnostic metadata. The hold cases exercised all 30 decisions and terminal "
        "liquidation. Immediate executions tested censoring. Reset-only probes matched the sealed 15-second reset "
        "observation and verified native event, RNG and non-lookback state equality. Frozen model state and identity "
        "checks passed. All scientific files were hashed before and after.",
        f"Preserved {science['files_compared']:,} pre-existing scientific and repository files by SHA-256. Git was "
        f"audited separately across {git['files_compared']} files with {git['reachable_commits']} reachable commits "
        f"and {git.get('verified_external_noop_reflog_entries', 0)} verified external no-op reflog entries. "
        "Global seed history remains unverified. The experiment used only the already sealed pilot population.",
    ]) + "\n"
