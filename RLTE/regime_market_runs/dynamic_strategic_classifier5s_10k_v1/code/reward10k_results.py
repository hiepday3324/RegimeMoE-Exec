
"""Read validated native episode shards and publish the registered scientific comparisons."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import io
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

import reward10k_protocol as spec
from reward10k_protocol import (ALPHA, BOOTSTRAPS, BOOTSTRAP_SEED, CELLS, CONTRASTS, MANIFESTS, OWNER, POLICIES,
                                SCHEDULES, SOURCE, TOTAL, atomic_file, read, require, seal, sha)
from reward10k_integrity import git_verify, historical_receipts, scientific_verify, utc
from reward10k_native import EXPERTS, EXPERT_ID, guard_models, policy_route
from reward10k_storage import load_batch
from run_reward10k import CONFIG, INPUTS, STARTED, frozen_models, registration, shard_entries
import evaluation as frozen_metrics


def tail(values):
    count = math.ceil(.05 * len(values))
    return float(np.partition(values, count - 1)[:count].mean())


def means(episodes):
    sample = episodes["reward"]
    return dict(N=len(sample), mean=float(sample.mean()), sample_sd=float(sample.std(ddof=1)), median=float(np.median(sample)),
                worst_5_percent_mean=tail(sample), minimum=float(sample.min()), maximum=float(sample.max()),
                average_completion_seconds=float(episodes["completion_seconds"].mean()),
                mean_passive_fill_share=float(episodes["passive_fill_share"].mean()),
                early_completion=int((episodes["completion_seconds"] < 150).sum()),
                native_terminal_liquidations=int(episodes["native_terminal_liquidation"].sum()))


def populations(initial_buy):
    return {"ALL": np.ones(len(initial_buy), dtype=bool), "BUY": initial_buy, "SELL": ~initial_buy}


def paired_bootstrap(sample, cell, population):
    """Resample every complete seed once per draw, shared by the four contrasts in a cell."""
    size, columns = sample.shape
    require(size >= 2 and columns == len(CONTRASTS), "Insufficient paired seed population.")
    rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, cell, population]))
    bootstrap = np.empty((BOOTSTRAPS, columns), dtype=float)
    for start in range(0, BOOTSTRAPS, 128):
        end = min(start + 128, BOOTSTRAPS)
        choices = rng.integers(0, size, size=(end - start, size), dtype=np.int32)
        bootstrap[start:end] = sample[choices].mean(axis=1)
    return bootstrap


def raw_pairs(episodes, cell):
    grouped = episodes.reshape(-1, len(POLICIES))
    masks = populations(grouped["initial_buy"][:, 0])
    values = grouped["reward"]
    sample = np.column_stack([values[:, POLICIES.index(left)] - values[:, POLICIES.index(right)]
                              for left, right in CONTRASTS])
    result = {}
    standardized = None
    for index, (name, mask) in enumerate(masks.items()):
        subset = sample[mask]
        seeds = grouped["seed"][:, 0][mask]
        draws = paired_bootstrap(subset, cell, index)
        estimates = subset.mean(axis=0)
        confidence = np.quantile(draws, (.025, .975), axis=0)
        se = subset.std(axis=0, ddof=1) / np.sqrt(len(subset))
        if name == "ALL":
            standardized = np.divide(draws - estimates, se, out=np.zeros_like(draws), where=se != 0)
        rows = {}
        for column, (left, right) in enumerate(CONTRASTS):
            difference = subset[:, column]
            worst = int(np.argmin(difference))
            rows[f"{left} minus {right}"] = dict(
                N=len(difference), mean=float(estimates[column]), median=float(np.median(difference)),
                se=float(se[column]), raw_ci95=confidence[:, column].tolist(),
                raw_p=float((1 + np.count_nonzero(np.abs(draws[:, column] - estimates[column]) >= abs(estimates[column])))
                            / (BOOTSTRAPS + 1)),
                win_share=float((difference > 0).mean()), loss_share=float((difference < 0).mean()),
                tie_share=float((difference == 0).mean()), worst_5_percent_mean=tail(difference),
                worst_seed=int(seeds[worst]), worst_difference=float(difference[worst]))
        result[name] = rows
    return result, standardized


def adjustment(comparisons, standardized):
    maxima = np.max(np.abs(np.concatenate(standardized, axis=1)), axis=1)
    require(maxima.shape == (BOOTSTRAPS,), "Unexpected registered bootstrap family.")
    critical = float(np.quantile(maxima, 1 - ALPHA))
    for cell in comparisons.values():
        for row in cell["ALL"].values():
            mean, se = row["mean"], row["se"]
            row["simultaneous_ci95"] = [mean - critical * se, mean + critical * se]
            z = abs(mean / se) if se else math.inf if mean else 0.
            row["adjusted_p"] = float((1 + np.count_nonzero(maxima >= z)) / (BOOTSTRAPS + 1))
            low, high = row["simultaneous_ci95"]
            row["simultaneous_conclusion"] = "positive" if low > 0 else "negative" if high < 0 else "inconclusive"
    return critical


def score_rows(chunks):
    result = {}
    for name, rows in chunks.items():
        if not rows:
            result[name] = dict(N=0)
            continue
        values = np.concatenate(rows)
        seeds, inverse = np.unique(values["seed"], return_inverse=True)
        episode, inv_ep = np.unique(values["episode"], return_inverse=True)
        episodes_per_seed = np.bincount(inverse[np.unique(inv_ep, return_index=True)[1]])
        weights = (1. / np.bincount(inv_ep)[inv_ep]) / episodes_per_seed[inverse]
        require(np.isclose(weights.sum(), len(seeds)) and len(episode) > 0, "Classification weights do not balance seed coverage.")
        result[name] = dict(N=len(values), distinct_seeds=len(seeds), contributing_policy_episodes=len(episode),
                            Old=frozen_metrics.classification(values["buy"], values["old"], weights),
                            New=frozen_metrics.classification(values["buy"], values["new"], weights))
    return result


SHADOW_DTYPE = np.dtype([("seed", "<u4"), ("episode", "<u8"), ("buy", "?"), ("old", "<f8"), ("new", "<f8")])


def score_trajectory(lots, record, observations, steps, models, fitted, chunks):
    policy = int(record["policy"])
    if policy >= 3:
        return
    old = policy_route(lots, "Hybrid-Old", models, fitted)
    new = policy_route(lots, "Hybrid-5s", models, fitted)
    result = np.empty(len(steps), dtype=SHADOW_DTYPE)
    result["seed"] = record["seed"]
    result["episode"] = int(record["seed"]) * len(POLICIES) + policy
    result["buy"] = steps["buy"]
    for index, observation in enumerate(observations):
        result["old"][index] = old(observation)["probability_buy"]
        result["new"][index] = new(observation)["probability_buy"]
    if policy == POLICIES.index("G"):
        chunks["reset"].append(result[:1])
    if len(steps) > 1:
        chunks["later"].append(result[1:])
    post = steps["recent_reversal"] >= 0
    if post.any():
        chunks["post_reversal"].append(result[post])


EVENT_FIELDS = ("inventory", "scenario", "seed", "policy", "event", "time_seconds", "executed", "true_regime",
                "expert_before", "expert_after", "opportunity", "post_decisions", "first_post_decision_seconds",
                "binary_delay", "nomination_delay", "confirmation_delay", "repeat_within_regime", "probability_buy")


def named(expert):
    return EXPERTS[int(expert)] if expert >= 0 else None


def first_delay(times, matches, reversal):
    where = np.flatnonzero(matches)
    return int(times[where[0]]) - reversal if where.size else None


class Adaptation:
    def __init__(self):
        self.counts = Counter()
        self.transitions = Counter()
        self.binary_delay, self.nomination_delay, self.confirmation_delay = [], [], []

    def record(self, key, episode, steps, schedule, events):
        times, buy, expert, probability = (steps[field] for field in ("time", "buy", "expert", "probability_buy"))
        target = np.where(buy, EXPERT_ID["F"], EXPERT_ID["A"])
        recent = steps["recent_reversal"]
        switched = np.r_[False, expert[1:] != expert[:-1]]
        hybrid = key["policy"].startswith("Hybrid-")
        self.counts.update(episodes=1, requested=len(schedule), executed=int(episode["executed_reversals"]),
                           censored=len(schedule)-int(episode["executed_reversals"]),
                           episodes_with_reversal=int(episode["executed_reversals"] > 0),
                           confirmed_switches=int(switched.sum()), episodes_with_switch=int(switched.any()),
                           active_wrong_specialist_decisions=int(((expert != target) & (expert != EXPERT_ID["G"])).sum()),
                           active_G_decisions=int((expert == EXPERT_ID["G"]).sum()))
        self.counts[f"initial_{named(expert[0])}"] += 1
        if hybrid:
            self.counts.update(initial_correct=int(expert[0] == target[0]),
                               initial_wrong=int(expert[0] not in (target[0], EXPERT_ID["G"])),
                               correct_regime_matched_switches=int((switched & (expert == target)).sum()),
                               wrong_specialist_switches=int((switched & (expert != target) & (expert != EXPERT_ID["G"])).sum()),
                               switches_to_G=int((switched & (expert == EXPERT_ID["G"])).sum()))
        else:
            require(not switched.any(), f"Static or pure expert unexpectedly switched: {key}")
        seen_regimes = set()
        for i in np.flatnonzero(switched):
            origin, destination = named(expert[i-1]), named(expert[i])
            replay = int(recent[i]) in seen_regimes
            seen_regimes.add(int(recent[i]))
            self.counts["repeat_switches_within_regime"] += int(replay)
            self.transitions[f"{origin}->{destination}"] += 1
            events.writerow(dict(key, event="confirmed_switch", time_seconds=int(times[i]),
                                 true_regime="buy" if buy[i] else "sell", expert_before=origin, expert_after=destination,
                                 repeat_within_regime=replay, probability_buy=float(probability[i])))
        visible_target = bool(episode["initial_buy"])
        for number, time_s in enumerate(schedule):
            executed = number < episode["executed_reversals"]
            visible_target = not visible_target
            indices = np.flatnonzero(recent == time_s)
            row = dict(key, event="requested_reversal", time_seconds=time_s, executed=bool(executed),
                       true_regime=("buy" if visible_target else "sell") if executed else None,
                       post_decisions=int(len(indices)))
            if indices.size:
                require(executed and (times[indices] > time_s).all(), "Noncausal observed reversal.")
                row["first_post_decision_seconds"] = int(times[indices[0]])
                if hybrid:
                    first = indices[0]
                    before, expected = expert[first - 1], target[first]
                    needed = before != expected
                    sufficient = bool(needed and len(indices) >= 2)
                    binary = first_delay(times[indices], (probability[indices] >= .5) == buy[indices], time_s)
                    nomination = first_delay(times[indices], steps["nomination"][indices] == expected, time_s)
                    confirmed = first_delay(times[indices], switched[indices] & (expert[indices] == expected), time_s)
                    row.update(expert_before=named(before), expert_after=named(expert[first]),
                               opportunity=sufficient, binary_delay=binary, nomination_delay=nomination,
                               confirmation_delay=confirmed if needed else None)
                    self.binary_delay.append(binary)
                    self.nomination_delay.append(nomination)
                    self.counts["already_correct_before_reversal"] += int(not needed)
                    self.counts["needed_but_fewer_than_two_observations"] += int(needed and not sufficient)
                    if sufficient:
                        self.confirmation_delay.append(confirmed)
            elif executed:
                self.counts["executed_without_post_observation"] += 1
            events.writerow(row)

    def summary(self):
        def delays(values):
            observed = [value for value in values if value is not None]
            return dict(N=len(values), matched=len(observed), missed=len(values)-len(observed),
                        median_seconds=float(np.median(observed)) if observed else None)
        return dict(self.counts, transition_counts=dict(self.transitions),
                    binary_detection=delays(self.binary_delay), nominations=delays(self.nomination_delay),
                    confirmations_on_sufficient_opportunities=delays(self.confirmation_delay))


def load_result_shards(manifest, models, fitted, directory):
    episode_fields = ("inventory", "scenario", "policy", *[name for name in
                      ("seed", "initial_buy", "final_buy", "reward", "completion_seconds", "passive_fill_share",
                       "terminal_inventory", "native_terminal_liquidation", "executed_reversals", "strategic_events",
                       "first_decision", "decisions", "reset_sha256", "schedule_sha256", "terminal_observation_sha256")],
                      "decision_archive")
    entries = shard_entries(manifest)
    grouped_entries = {cell: [(header, path) for header, path in entries if (header["lots"], header["scenario"]) == cell]
                       for cell in CELLS}
    comparison, scores, routing, reward, index = {}, {}, {}, {}, {}
    standardized = []
    decisions = total = 0
    with atomic_file(directory / "episodes.csv", text=True) as episode_stream, \
            atomic_file(directory / "routing_events.csv.gz") as event_stream, \
            gzip.GzipFile(fileobj=event_stream, mode="w", mtime=0) as zipped, \
            io.TextIOWrapper(zipped, encoding="utf-8", newline="", write_through=False) as event_text:
        episode_csv = csv.DictWriter(episode_stream, fieldnames=episode_fields, lineterminator="\n")
        event_csv = csv.DictWriter(event_text, fieldnames=EVENT_FIELDS, lineterminator="\n")
        episode_csv.writeheader()
        event_csv.writeheader()
        for cell_index, (lots, scenario) in enumerate(CELLS):
            name = f"{lots}/{scenario}"
            bundles = []
            adaptation = {policy: Adaptation() for policy in POLICIES}
            shadows = {population: [] for population in ("reset", "later", "post_reversal")}
            for header, path in grouped_entries[lots, scenario]:
                data = load_batch(path, header)
                episodes, steps, observations = (data[k] for k in ("episodes", "decisions", "observations"))
                bundles.append(episodes)
                total += len(episodes)
                decisions += len(steps)
                rel = path.relative_to(OWNER).as_posix()
                index[rel] = dict(sha256=sha(path), episodes=len(episodes), decisions=len(steps),
                                  first_seed=header["seeds"][0], last_seed=header["seeds"][-1], inventory=lots, scenario=scenario)
                for item in episodes:
                    policy = POLICIES[item["policy"]]
                    key = dict(inventory=lots, scenario=scenario, policy=policy, seed=int(item["seed"]))
                    row = {field: item[field].item() for field in episodes.dtype.names if field != "policy"}
                    episode_csv.writerow(dict(key, **{field: value.decode() if isinstance(value, bytes) else value
                                                     for field, value in row.items() if field != "seed"}, decision_archive=rel))
                    start = int(item["first_decision"])
                    span = slice(start, start + int(item["decisions"]))
                    adaptation[policy].record(key, item, steps[span], SCHEDULES[scenario], event_csv)
                    score_trajectory(lots, item, observations[span], steps[span], models, fitted, shadows)
            episodes = np.concatenate(bundles)
            require(len(episodes) == spec.PER_CELL * len(POLICIES), f"Missing episodes in {name}.")
            comparison[name], draws = raw_pairs(episodes, cell_index)
            standardized.append(draws)
            reward[name] = {}
            for policy_idx, policy in enumerate(POLICIES):
                selected = episodes[episodes["policy"] == policy_idx]
                reward[name][policy] = {p: means(selected[mask]) for p, mask in populations(selected["initial_buy"]).items()}
            scores[name] = score_rows(shadows)
            routing[name] = {policy: rows.summary() for policy, rows in adaptation.items()}
            print(f"[analysis] {name}, {len(episodes):,} validated episodes, three matched population summaries", flush=True)
    require(total == TOTAL, f"Found {total} native episodes, expected {TOTAL}.")
    critical = adjustment(comparison, standardized)
    return dict(episodes=total, decisions=decisions, family_size=len(CELLS)*len(CONTRASTS), critical_value=critical,
                comparisons=comparison, classification=scores, routing=routing, reward=reward, archive_index=index)


def ci(values):
    return f"[{values[0]:+.5f}, {values[1]:+.5f}]"


def report(data, identities, scientific, git):
    lines = ["# Dynamic Strategic reward evaluation with frozen 5-second classifiers", "",
             f"**{data['episodes']:,} new native episodes** across 60,000 independent, locally audited evaluation seeds and seven policies. "
             f"Each inventory/scenario has 10,000 matched seeds. The decision archive contains {data['decisions']:,} real pre-action observations.",
             "",
             "Both stacks used native 5-second execution, a 150-second horizon, the same 15-second warm-up, deterministic CUDA inference "
             "and eight native simulator workers. Both Hybrids used two confirmations and the original A/G/F probability thresholds. "
             "Frozen expert and classifier identities are recorded in the input manifest.", "",
             "## Execution reward", "",
             "| Inventory / scenario | Policy | Mean | Sample SD | BUY-start mean | SELL-start mean | Worst 5% | Completion (s) | Passive share |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def f(value):
        return f"{value:.4f}" if value is not None else "—"

    for cell, policies in data["reward"].items():
        for policy, groups in policies.items():
            row = groups["ALL"]
            lines.append(f"| {cell} | {policy} | {f(row['mean'])} | {f(row['sample_sd'])} | {f(groups['BUY']['mean'])} | "
                         f"{f(groups['SELL']['mean'])} | {f(row['worst_5_percent_mean'])} | {f(row['average_completion_seconds'])} | "
                         f"{f(row['mean_passive_fill_share'])} |")
    lines.extend(["", "## Primary paired comparisons", "",
          "All matched seeds contribute, including episodes that end before a reversal. Confidence intervals use 20,000 paired seed "
          "resamples. The simultaneous intervals control the two-sided 24-comparison family. BUY-start and SELL-start estimates "
          "and raw intervals are in the paired JSON. Wins, losses and ties use the exact recorded reward difference.", "",
          "| Inventory / scenario | Difference | Mean | Raw CI95% | Simultaneous CI95% | W / L / T | Worst difference (seed) |",
          "|---|---|---:|---|---|---|---|"])
    family = Counter()
    for cell, groups in data["comparisons"].items():
        for contrast, row in groups["ALL"].items():
            wlt = " / ".join(f"{row[key]:.1%}" for key in ("win_share", "loss_share", "tie_share"))
            lines.append(f"| {cell} | {contrast} | {row['mean']:+.5f} | {ci(row['raw_ci95'])} | "
                         f"{ci(row['simultaneous_ci95'])} | {wlt} | {row['worst_difference']:+.4f} ({row['worst_seed']}) |")
            family[contrast, row["simultaneous_conclusion"]] += 1
    lines.extend(["", "## Regime classification", "",
          "Both classifiers scored the same native observations. At reset there is one row per seed. Later, the native G/F/A "
          "trajectories supply common observations. Weighting gives each represented seed equal weight within a slice. "
          "The JSON records confusion matrices, abstention, wrong-specialist assignments and calibration.", "",
          "| Inventory / scenario | Reset AUC old → new | Reset Brier old → new | Later AUC old → new | Post-reversal AUC old → new | Post-reversal Brier old → new |",
          "|---|---|---|---|---|---|"])
    def values(row, metric):
        return " → ".join(f(row.get(version, {}).get(metric)) for version in ("Old", "New"))
    for cell, rows in data["classification"].items():
        lines.append(f"| {cell} | {values(rows['reset'], 'auc')} | {values(rows['reset'], 'brier')} | "
                     f"{values(rows['later'], 'auc')} | {values(rows['post_reversal'], 'auc')} | {values(rows['post_reversal'], 'brier')} |")
    lines.extend(["", "## Switching on native trajectories", "",
          "The two Hybrids can complete the same seed at different times and face different numbers of observed reversals. Delays "
          "are conditional on an observed match. A missed opportunity requires at least two later decisions before the next reversal "
          "and an active expert that differs from the new regime specialist.", "",
          "| Inventory / scenario | Policy | Requested / executed / censored | Confirmed / correct / wrong | Repeated | Nomination median (s) | Confirmation median (s) | Missed / sufficient |",
          "|---|---|---|---|---:|---:|---:|---|"])
    for cell, policies in data["routing"].items():
        for policy in ("Hybrid-Old", "Hybrid-5s"):
            row = policies[policy]
            delays = row["confirmations_on_sufficient_opportunities"]
            lines.append(f"| {cell} | {policy} | {row['requested']} / {row['executed']} / {row['censored']} | "
                         f"{row['confirmed_switches']} / {row['correct_regime_matched_switches']} / {row['wrong_specialist_switches']} | "
                         f"{row.get('repeat_switches_within_regime', 0)} | {f(row['nominations']['median_seconds'])} | "
                         f"{f(delays['median_seconds'])} | {delays['missed']} / {delays['N']} |")
    lines.extend(["", "## Research conclusions", ""])
    for left, right in CONTRASTS:
        contrast = f"{left} minus {right}"
        lines.append(f"- {contrast} had {family[contrast, 'positive']} positive, {family[contrast, 'negative']} negative and "
                     f"{family[contrast, 'inconclusive']} inconclusive simultaneous intervals across six conditions.")
    for lots in spec.LOTS:
        rows = [row for cell, row in data["classification"].items() if cell.startswith(f"{lots}/")]
        def auc_counts(population):
            pairs = [(row[population].get("Old", {}).get("auc"), row[population].get("New", {}).get("auc"))
                     for row in rows]
            available = [(old, new) for old, new in pairs if old is not None and new is not None]
            return sum(new > old for old, new in available), len(available)

        reset_gains, reset_count = auc_counts("reset")
        post_gains, post_count = auc_counts("post_reversal")
        switches = [row for cell, row in data["routing"].items() if cell.startswith(f"{lots}/")]
        repeat = [sum(item[version].get("repeat_switches_within_regime", 0) for item in switches)
                  for version in ("Hybrid-Old", "Hybrid-5s")]
        wrong = [sum(item[version]["wrong_specialist_switches"] for item in switches)
                 for version in ("Hybrid-Old", "Hybrid-5s")]
        lines.append(f"- Strategic{lots} point estimates favored the new classifier for reset AUC in {reset_gains}/{reset_count} "
                     f"estimable scenarios and post-reversal AUC in {post_gains}/{post_count}. "
                     f"Wrong-specialist switches were {wrong[0]:,} → {wrong[1]:,} "
                     f"and repeat switches were {repeat[0]:,} → {repeat[1]:,} across the three realized trajectory populations.")
    lines.extend(["",
          "Reset and post-reversal scores describe recognition of the native direction. The paired policy effects measure execution "
          "under the frozen specialists, including feedback from earlier routing choices. Pure-expert results quantify fixed-policy "
          "performance on matched seeds. They cannot identify the best expert at an individual Hybrid decision.",
          "", "## Integrity", "",
          f"All {scientific:,} pre-existing scientific files matched their SHA-256 baseline. Git provenance passed separately with "
          f"{len(git['snapshot_changes'])} verified scoped ref changes and {len(git['new_objects'])} verified new objects. "
          "The frozen checkpoint tensors, both classifier stacks and the original training receipt verified. Local seed auditing "
          "found no conflicts. Global seed history remains unverified.", ""])
    return "\n".join(lines)


def finalize():
    _, manifest = registration()
    require(STARTED.is_file(), "No execution receipt exists.")
    entries = shard_entries(manifest)
    missing = [path.name for _, path in entries if not path.is_file()]
    require(not missing, f"Incomplete native execution. {len(missing)} missing shards, first {missing[:5]}.")
    passing = [read(path) for path in (OWNER / "attempts").glob("execution_*.json")]
    require(any(record["status"] == "complete_rollouts" and record["exact_committed_episodes"] == TOTAL
                and record["configuration_sha256"] == sha(CONFIG) for record in passing),
            "No successful full native execution receipt or frozen after-state proof.")
    models, fitted, identity = frozen_models()
    require(spec.hash_value(identity) == spec.hash_value(read(INPUTS)), "Frozen inputs differ from preflight.")
    prepared = OWNER / "publication_ready.json"
    if prepared.is_file():
        complete = read(prepared)
        require(complete["native_episodes"] == TOTAL and complete["artifacts_sha256"]["protocol.json"] == sha(CONFIG),
                "Interrupted publication belongs to a different run.")
        require(all(sha(OWNER / path) == digest for path, digest in complete["artifacts_sha256"].items())
                and all(sha(OWNER / path) == digest for path, digest in complete["native_shards_sha256"].items()),
                "Interrupted publication has a modified artifact.")
        retry = uuid4().hex
        scientific_verify(MANIFESTS / f"scientific_publication_retry_{retry}.json")
        git_verify(MANIFESTS / f"git_provenance_publication_retry_{retry}.json")
        publish(complete)
        return
    directory = OWNER / "attempts" / f"analysis_{uuid4().hex}"
    directory.mkdir()
    implementation = sha(Path(__file__))
    seal(directory / "analysis_started.json", dict(created_at_utc=utc(), source_sha256=implementation,
                                                   protocol_sha256=sha(CONFIG)))
    data = load_result_shards(manifest, models, fitted, directory)
    require(identity["in_memory"] == guard_models(models, fitted), "Frozen models changed in analysis.")
    spec.source_receipt(full=True)
    require(historical_receipts() == read(MANIFESTS / "historical_receipts.json")["historical_receipts"],
            "Historical receipt identities changed.")
    scientific = scientific_verify(directory / "scientific_after.json")
    git = git_verify(MANIFESTS / f"git_provenance_publish_{directory.name}.json")
    require(sha(Path(__file__)) == implementation, "Analysis code changed during execution.")
    for name, value in (("paired_comparisons", data["comparisons"]), ("classification_diagnostics", data["classification"]),
                        ("switching_diagnostics", data["routing"]), ("reward_summary", data["reward"]),
                        ("decision_archive_index", data["archive_index"])):
        seal(directory / (name + ".json"), dict(results=value))
    with atomic_file(directory / "REPORT.md", text=True) as stream:
        stream.write(report(data, identity, scientific, git))
    artifacts = [*directory.iterdir(), *[path for path in MANIFESTS.iterdir() if path.is_file()], CONFIG, INPUTS,
                 STARTED, OWNER / "smoke_verification.json"]
    complete = dict(status="complete", schema=spec.SCHEMA, native_episodes=TOTAL,
         decision_rows=data["decisions"], unique_evaluation_seeds=spec.PER_CELL * len(CELLS),
         policies=list(POLICIES), protected_scientific_files=scientific, global_history="unverified", analyzed_at_utc=utc(),
         analysis_directory=directory.relative_to(OWNER).as_posix(), analysis_source_sha256=implementation,
         multiplicity_family=data["family_size"], max_statistic_critical_value=data["critical_value"],
         artifacts_sha256={path.relative_to(OWNER).as_posix(): sha(path) for path in artifacts},
         native_shards_sha256={path: row["sha256"] for path, row in data["archive_index"].items()})
    seal(prepared, complete)
    publish(complete)


def publish(complete):
    original = OWNER / complete["analysis_directory"] / "REPORT.md"
    destination = OWNER / "REPORT.md"
    if destination.exists():
        require(not destination.is_symlink() and sha(destination) == sha(original), "Different report already exists.")
    else:
        os.link(original, destination)
    complete = dict(complete, artifacts_sha256=dict(complete["artifacts_sha256"], **{"REPORT.md": sha(destination)}))
    seal(OWNER / "complete.json", complete)
    print(f"[complete] {TOTAL:,} new native episodes; report and verified completion published", flush=True)
