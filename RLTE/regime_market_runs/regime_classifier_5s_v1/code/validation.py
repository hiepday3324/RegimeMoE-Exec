"""Small native timing, causal isolation and one/eight-worker replay gates."""
from __future__ import annotations

import numpy as np

from classifiers import Hybrid5, nomination, reset_features
from integrity import fingerprint, require
from native5 import Job, Pool, simulate
from preflight import schedules
from regimemoe.routing.static import strategic60_selector_common as c60
import protocol as p


def timing_smoke(pool, frozen):
    jobs = []
    for lots in p.LOTS:
        first, second = list(schedules(lots, "SMOKE"))[:2]
        jobs.extend((Job(lots, *first, "hold"), Job(lots, *second, "sell_now")))
    episodes = simulate(pool, frozen, jobs, inspect=True)
    evidence = []
    for outcome in episodes:
        job, rows, terminal = (outcome[name] for name in ("job", "rows", "terminal"))
        reversals = terminal["transitions"]
        if job.source == "hold":
            times = [row["actual_observation_time"] for row in rows]
            require(times == list(range(0, p.HORIZON, p.INTERVAL)) and terminal["terminal_time"] == p.HORIZON
                    and [event["effective_strategic_event_time"] for event in reversals] == [15, 78, 105],
                    "Controlled native run failed to expose all intended timing cases.")
            before, after = (rows[t//p.INTERVAL] for t in (15, 20))
            require(before["current_true_regime_label"] == reversals[0]["direction_before"]
                    and after["current_true_regime_label"] == reversals[0]["direction_after"]
                    and rows[75//p.INTERVAL]["most_recent_executed_reversal_time"] == 15
                    and rows[80//p.INTERVAL]["most_recent_executed_reversal_time"] == 78
                    and rows[105//p.INTERVAL]["most_recent_executed_reversal_time"] == 78
                    and rows[110//p.INTERVAL]["most_recent_executed_reversal_time"] == 105,
                    "Equal-timestamp or off-grid schedule labeling changed.")
        else:
            require(len(rows) == 1 and terminal["terminal_time"] == 0 and not reversals,
                    "Early closure fabricated a later observation or reversal.")
        evidence.append(dict(lots=job.lots, seed=job.plan.seed, validation_action=job.source,
            observations=[(row["actual_observation_time"], row["current_true_regime_label"]) for row in rows], terminal=terminal))
    return dict(status="PASS", native_episodes=len(evidence), evidence=evidence)


def episode_proof(outcome):
    signed = []
    for row in outcome["rows"]:
        signed.append({key: value for key, value in row.items() if key != "observation"})
    return fingerprint(c60.plain(dict(rows=signed, terminal=outcome["terminal"])))


def verify_selected(route_rows, fitted, lots):
    static, temporal = fitted[lots]
    first = route_rows[0]
    reset = reset_features(first["observation"], lots)
    probability = float(static.probability(reset))
    require(first["route"]["classifier_source"] == "Static-5s" and first["route"]["probability_buy"] == probability
            and first["route"]["selected_expert"] == nomination(probability), "Hybrid-5s did not use Static-5s at reset.")
    selected, pending, streak = nomination(probability), None, 0
    for row in route_rows[1:]:
        decision = row["route"]
        proposal = nomination(decision["probability_buy"])
        require(decision["classifier_source"] == "Temporal-5s" and proposal == decision["classifier_expert"],
                "Hybrid-5s did not use Temporal-5s after reset.")
        if proposal == selected:
            pending, streak = None, 0
        else:
            streak = streak + 1 if proposal == pending else 1
            pending = proposal
            if streak == p.CONFIRMATIONS:
                selected, pending, streak = pending, None, 0
        require((selected, pending, streak) == (decision["selected_expert"], decision["pending_expert"], decision["pending_count"]),
                "Hybrid-5s changed the two-confirmation state machine.")


def metadata_isolation(frozen, lots, fitted, rows):
    left, right = Hybrid5(lots, *fitted[lots]), Hybrid5(lots, *fitted[lots])
    for row in rows:
        altered = dict(row, current_true_regime_label="sell" if row["current_true_regime_label"] == "buy" else "buy",
                       most_recent_executed_reversal_time=999, reward=1000000., future_label="buy")
        a, b = left.decide(row["observation"]), right.decide(altered["observation"])
        require(a == b, "Changing only private label, reward or future metadata changed inference.")
        x = frozen.expert_action(lots, a["selected_expert"], row["observation"])
        y = frozen.expert_action(lots, b["selected_expert"], altered["observation"])
        require(x.tobytes() == y.tobytes() and x.tobytes() == np.asarray(row["action"], dtype=np.float32).tobytes(),
                "Isolated router action differs from native integration.")
    return len(rows)


def hybrid_replay(frozen, fitted):
    jobs = [Job(lots, case, plan, source) for lots in p.LOTS for case, plan in schedules(lots, "SMOKE")
            for source in ("Hybrid-15s", "Hybrid-5s")]
    with Pool(1, inspect=True) as one:
        reference = simulate(one, frozen, jobs, fitted=fitted, inspect=True)
    with Pool(p.WORKERS, inspect=True) as eight:
        candidate = simulate(eight, frozen, list(reversed(jobs)), fitted=fitted, inspect=True)
    exact = {outcome["job"].key: episode_proof(outcome) for outcome in reference}
    repeated = {outcome["job"].key: episode_proof(outcome) for outcome in candidate}
    different = [key for key in exact if exact[key] != repeated[key]]
    require(exact.keys() == repeated.keys() and not different, f"One/eight worker native replay differs: {different}")
    checks = 0
    for episode in reference:
        job = episode["job"]
        if job.source == "Hybrid-5s":
            verify_selected(episode["rows"], fitted, job.lots)
            checks += metadata_isolation(frozen, job.lots, fitted, episode["rows"])
    return dict(status="PASS", matched_jobs=len(jobs), native_episodes=2*len(jobs),
                metadata_isolation_decision_action_pairs=checks, exact_native_fingerprints=exact,
                reversed_worker_slot_order=True, workers=[1, p.WORKERS])
