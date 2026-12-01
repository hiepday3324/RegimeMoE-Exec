"""Read back native tapes and analyze the single new Stationary policy."""
from collections import Counter
from itertools import groupby
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from st_io import (ANALYSIS, BASELINES, DUAL, LOTS, MAN, MATCHES, NATIVE, OWNER, POLICIES, PROTOCOL, SEEDS,
                   SOURCES, STATS, TOTAL, now, read, require, seal, sha)

from run_st import ROOT
from st_sources import baseline_episodes
from st_stats import evaluate
from st_store import HistoricalResets, atomic, entries, episode_arrays, load, table, ticks, writer

EPISODE_INDEX = OWNER / "episodes/native_episode_summary.csv"
FIELDS = ("inventory", "seed", "policy", "initial_regime", "native_reward", "completion_s", "terminal_liquidation_lots",
          "passive_fill_share", "native_decisions", "initial_expert", "final_expert", "first_probability_buy",
          "expert_switches", "initial_regime_assignment_correct", "any_later_correct", "any_later_wrong",
          "wrong_specialist_seconds", "archive", "archive_row")
TRACES = np.dtype([("y", "?"), ("p", "<f8"), ("expert", "i1"), ("time", "u1"),
                   ("seed", "<u4"), ("duration", "<f8"), ("remaining", "u1")])
BEHAVIOR = np.dtype([("y", "?"), ("reset_correct", "?"), ("last_correct", "?"), ("later_correct", "?"),
                     ("later_wrong", "?"), ("wrong_to_correct", "u1"), ("correct_to_wrong", "u1"),
                     ("duration_s", "<f8"), ("wrong_s", "<f8")])


def measure(h, path, data, sink):
    e, d, f = (data[k] for k in ("episodes", "decisions", "fills"))
    starts, size, ep, tick = episode_arrays(e)
    lot = h["inventory"]
    lot_qty = np.bincount(f["episode"], weights=f["lots"], minlength=len(e))
    cash = np.bincount(f["episode"], weights=f["lots"] * f["price"], minlength=len(e))
    native_reward = ticks(e["reward"], lot)
    require((lot_qty == lot).all() and np.array_equal(cash - data["reference_bid"] * lot_qty, native_reward),
            "Recorded native proceeds and benchmark reward differ.")
    terminal_lots = np.bincount(f["episode"], weights=f["lots"] * f["liquidation"], minlength=len(e)).astype(int)
    correct = d["expert"] == np.where(d["buy"], 1, 2)
    later = tick > 0
    previous = np.flatnonzero(later) - 1
    switched = d["expert"][later] != d["expert"][previous]
    require(np.array_equal(switched, correct[later] != correct[previous]),
            "A switch on a constant-regime tape is inconsistent with F/A correctness.")
    wrong_gain = np.bincount(ep[later][switched & correct[later]], minlength=len(e))
    wrong_loss = np.bincount(ep[later][switched & ~correct[later]], minlength=len(e))
    duration = d["next_time"] - d["time"]
    wrong_s = np.bincount(ep, weights=duration * ~correct, minlength=len(e))
    total_s = np.bincount(ep, weights=duration, minlength=len(e))
    require(np.allclose(total_s, e["completion_seconds"], atol=1e-12, rtol=0),
            "Decision intervals do not account for all observed execution time.")
    last = starts + size - 1
    behavior = np.empty(len(e), dtype=BEHAVIOR)
    behavior["y"], behavior["reset_correct"], behavior["last_correct"] = e["initial_buy"], correct[starts], correct[last]
    behavior["later_correct"] = np.bincount(ep[later & correct], minlength=len(e)) > 0
    behavior["later_wrong"] = np.bincount(ep[later & ~correct], minlength=len(e)) > 0
    behavior["wrong_to_correct"], behavior["correct_to_wrong"] = wrong_gain, wrong_loss
    behavior["duration_s"], behavior["wrong_s"] = total_s, wrong_s
    traces = np.empty(len(d), dtype=TRACES)
    traces["y"], traces["p"], traces["expert"] = d["buy"], d["probability_buy"], d["expert"]
    traces["seed"], traces["time"], traces["duration"], traces["remaining"] = e["seed"][ep], d["time"], duration, d["volume_before"]
    reset = d[starts]
    rel = path.relative_to(OWNER).as_posix()
    names = {1: "F", 2: "A"}
    rows = []
    for i, a in enumerate(e):
        s = behavior[i]
        values = (lot, int(a["seed"]), DUAL, "BUY" if a["initial_buy"] else "SELL", float(a["reward"]),
                  float(a["completion_seconds"]), int(terminal_lots[i]), float(a["passive_fill_share"]), int(size[i]),
                  names[reset["expert"][i]], names[d["expert"][last[i]]], float(reset["probability_buy"][i]),
                  int(wrong_gain[i] + wrong_loss[i]), bool(s["reset_correct"]), bool(s["later_correct"]), bool(s["later_wrong"]),
                  float(wrong_s[i]), rel, i)
        rows.append(dict(zip(FIELDS, values, strict=True)))
    sink.writerows(rows)
    return dict(reward_ticks=native_reward, completion_seconds=e["completion_seconds"], decisions=size,
                terminal_liquidation_lots=terminal_lots, passive_fill_share=e["passive_fill_share"],
                initial_buy=e["initial_buy"]), traces, behavior


def scoped_ratio(a, b):
    return float(a / b) if b else None


def routing_rows(lot, trace):
    for label, mask in (("Static reset only", trace["time"] == 0), ("Temporal later execution boundaries", trace["time"] > 0),
                         ("All active specialist decisions", trace["time"] >= 0)):
        t = trace[mask]
        y, p = t["y"], t["p"]
        guess = p >= .5
        correct = y == guess
        require(np.array_equal(t["expert"], np.where(guess, 1, 2)), "A specialist activation changed the scored nomination.")
        time = float(t["duration"].sum())
        yield dict(inventory=lot, policy=DUAL, scope=label, execution_boundaries=len(t), seed_episodes=len(np.unique(t["seed"])),
                   true_BUY=int(y.sum()), true_SELL=int((~y).sum()), accuracy=scoped_ratio(correct.sum(),len(t)),
                   auc=float(roc_auc_score(y, p)) if y.any() and (~y).any() else None,
                   brier=float(np.mean((p - y)**2)) if len(t) else None,
                   BUY_recall=scoped_ratio((guess & y).sum(), y.sum()), SELL_recall=scoped_ratio((~guess & ~y).sum(), (~y).sum()),
                   correct_specialist_activations=int(correct.sum()), wrong_specialist_activations=int((~correct).sum()),
                   correct_specialist_activation_rate=scoped_ratio(correct.sum(), len(t)),
                   wrong_specialist_activation_rate=scoped_ratio((~correct).sum(), len(t)),
                   total_active_seconds=time, wrong_specialist_seconds=float(t["duration"][~correct].sum()),
                   wrong_specialist_time_fraction=scoped_ratio(t["duration"][~correct].sum(), time))


def switching_rows(lot, behavior):
    for scope in ("ALL", "BUY", "SELL"):
        filt = np.ones(len(behavior), dtype=bool) if scope=="ALL" else behavior["y"]==(scope=="BUY")
        b = behavior[filt]
        n = len(b)
        right = b["reset_correct"]
        wrong = ~right
        any_switch = (b["wrong_to_correct"] + b["correct_to_wrong"]) > 0
        fixes = wrong & b["later_correct"]
        disruptions = right & b["later_wrong"]
        correct_at_final = wrong & b["last_correct"]
        wrong_at_final = right & ~b["last_correct"]
        require(np.array_equal(any_switch, fixes | disruptions), "Unreconciled unnecessary transitions."),
        yield dict(inventory=lot, policy=DUAL, initial_regime=scope, episodes=n,
                   native_regime_reversals=0, expert_switches=int(b["wrong_to_correct"].sum()+b["correct_to_wrong"].sum()),
                   mean_expert_switches_per_episode=scoped_ratio(b["wrong_to_correct"].sum() + b["correct_to_wrong"].sum(), n),
                   episodes_with_expert_switch_in_constant_regime=int(any_switch.sum()),
                   fraction_episodes_with_unnecessary_regime_switch=scoped_ratio(any_switch.sum(), n),
                   initially_wrong=int(wrong.sum()), initially_wrong_ever_corrected=int(fixes.sum()),
                   initially_wrong_ever_corrected_rate=scoped_ratio(fixes.sum(), wrong.sum()),
                   initially_wrong_correct_at_final_decision=int(correct_at_final.sum()),
                   initially_correct=int(right.sum()), initially_correct_ever_wrong=int(disruptions.sum()),
                   initially_correct_ever_wrong_rate=scoped_ratio(disruptions.sum(), right.sum()),
                   initially_correct_wrong_at_final_decision=int(wrong_at_final.sum()),
                   wrong_to_correct_expert_transitions=int(b["wrong_to_correct"].sum()),
                   correct_to_wrong_expert_transitions=int(b["correct_to_wrong"].sum()),
                   episodes_with_any_wrong_specialist_time=int((b["wrong_s"]>0).sum()),
                   mean_wrong_specialist_seconds=scoped_ratio(b["wrong_s"].sum(), n),
                   wrong_specialist_seconds=float(b["wrong_s"].sum()), total_active_seconds=float(b["duration_s"].sum()),
                   wrong_specialist_time_fraction=scoped_ratio(b["wrong_s"].sum(), b["duration_s"].sum()))


def join_archived(lot, numbers, seeds):
    baseline = baseline_episodes(lot)
    require(len(baseline) == len(BASELINES) * len(seeds), "Unexpected archived seed rows.")
    outcomes = {k: np.empty((MATCHES, len(POLICIES)),dtype=v.dtype) for k, v in numbers.items()
                if k in ("reward_ticks","completion_seconds","passive_fill_share","decisions")}
    y = numbers["initial_buy"]
    for j, policy in enumerate(BASELINES):
        raw = [baseline[int(s), policy] for s in seeds]
        d, reward, seconds, passive, decisions = zip(*raw, strict=True)
        require(np.array_equal(y, np.array(d) == "buy"), "A matched policy differs in native Stationary initial direction.")
        outcomes["reward_ticks"][:,j] = ticks(np.array(reward), lot)
        outcomes["completion_seconds"][:,j] = seconds
        outcomes["passive_fill_share"][:,j] = passive
        outcomes["decisions"][:,j] = decisions
        archived = read(SOURCES)["inventories"][str(lot)]["baseline_statistics"][policy]
        check = np.array(reward)
        require(abs(check.mean()-archived["mean"])<1e-12 and abs(check.std(ddof=1)-archived["sample_sd"])<1e-12,
                "Computed original reward does not reconcile to source verification.")
    for k, v in outcomes.items():
        v[:,-1] = numbers[k]
    return dict(outcomes, initial_buy=y, terminal_liquidation_lots=numbers["terminal_liquidation_lots"])


def main():
    native = read(NATIVE)
    require(sys.dont_write_bytecode and not ANALYSIS.exists() and native["status"]=="PASS" and native["episodes"]==TOTAL
            and native["protocol_sha256"]==sha(PROTOCOL), "Full verified native scope required.")
    historic = HistoricalResets()
    totals, checks, cohorts = Counter(), {}, {}
    routed, switches = [], []
    manifest = read(SEEDS)["cohorts"]
    with atomic(EPISODE_INDEX, text=True) as stream:
        sink = writer(stream, FIELDS)
        for lot, group in groupby(entries(), key=lambda k: k[0]["inventory"]):
            blocks, trace, behavior = [], [], []
            for h, path in group:
                rel = path.relative_to(OWNER).as_posix()
                digest = sha(path)
                require(digest == native["partitions_sha256"][rel] and rel not in checks, "Immutable native partition changed.")
                checks[rel] = digest
                d = load(path, h)
                historic.partition(h, d)
                e, t, a = measure(h, path, d, sink)
                blocks.append(e)
                trace.append(t)
                behavior.append(a)
                totals.update({k: len(d[k]) for k in ("episodes", "decisions", "router", "fills", "events", "execution_calls", "order_requests")})
            n = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
            require(all(x.shape == (MATCHES,) for x in n.values()), "The original matched inventory scope changed.")
            cohorts[lot] = join_archived(lot, n, manifest[str(lot)]["seeds"])
            routed.extend(routing_rows(lot, np.concatenate(trace)))
            switches.extend(switching_rows(lot, np.concatenate(behavior)))
            print(f"[analysis] Strategic{lot} | {MATCHES:,} native episodes matched to five archived policies", flush=True)
    require(totals["episodes"] == TOTAL and totals["events"] == 0 and checks == native["partitions_sha256"],
            "Offline Stationary coverage or stable regime validation incomplete.")
    comparisons = evaluate(cohorts)
    table(STATS / "routing_accuracy.csv", routed)
    table(STATS / "stationary_switching_analysis.csv", switches)
    schema = MAN / "archive_schema.json"
    seal(schema, dict(status="PASS", partition_format="compressed NPZ with sealed typed arrays and identities",
       key=["inventory", "seed", "policy"], policy_id={"0":DUAL}, expert_id={"1":"F","2":"A"},
       arrays=dict(episodes="one native termination and reward per matched seed",
         decisions="native pre-action 15s probability, specialist and actual settled interval",
         expert_observations="unchanged native float32 67D/147D inputs",
         router="causal 5s feature history; probabilities exist at execution boundaries",
         events="native reversal ledger; no records in the original Stationary market",
         fills="native priced execution legs including liquidation flag",
         order_requests="native placements, cancellations and sizes",
         execution_calls="native action timestamps and action-level digests",
         reference_bid="native reset reward reference price", static_features="original 15s Static-Old representation",
         reset_state="native event log, orders, book queue, RNG and execution account digests")))
    artifacts = {p.relative_to(OWNER).as_posix(): sha(p) for p in [*sorted(STATS.iterdir()), EPISODE_INDEX, schema]}
    seal(ANALYSIS, dict(status="PASS", native_complete_sha256=sha(NATIVE), counts=dict(totals),
                        paired_comparisons=comparisons, source_matched_policies=len(BASELINES), artifact_sha256=artifacts,
                        verified_at=now()))
    print(f"[analysis] replay-free verification of {totals['episodes']:,} native episodes, {comparisons} paired contrasts", flush=True)


if __name__ == "__main__":
    main()
