"""Render the completed classification experiment and its research decision."""
from __future__ import annotations

from integrity import read_sealed
import protocol as p


def cell(value, decimals=4):
    return "n/a" if value is None else f"{value:.{decimals}f}"


def pct(value):
    return "n/a" if value is None else f"{100*value:.2f}%"


def interval(bounds):
    return f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def rate_difference(row, field, kind):
    original, candidate = row["models"].values()
    delta = candidate[field] - original[field]
    ci = row["uncertainty"]["intervals"]["paired_5s_minus_15s"][field]
    if (ci[0] > 0 and kind == "increase") or (ci[1] < 0 and kind == "decrease"):
        outcome = "improved"
    elif (ci[1] < 0 and kind == "increase") or (ci[0] > 0 and kind == "decrease"):
        outcome = "worsened"
    else:
        outcome = "inconclusive"
    return delta, ci, outcome


def render(execution, snapshot, git):
    evaluation = p.OWNER / "evaluation"
    manifests = p.OWNER / "manifests"
    coverage = read_sealed(evaluation / "dataset_coverage.json")
    classification = read_sealed(evaluation / "classification_metrics.json")
    switches = read_sealed(evaluation / "switching_metrics.json")
    directions = read_sealed(manifests / "seed_manifest.json")
    choices = read_sealed(manifests / "models_locked.json")["selection"]
    replay = read_sealed(evaluation / "hybrid_replay.json")
    config = read_sealed(evaluation / "run_config.json")
    reflog = git["scoped_reflog_exception"]
    bootstrap = config["bootstrap"]["replicates"]
    lines = ["# Independent five-second regime classifiers", "",
             f"Four classifiers were fitted and frozen before evaluating {execution['held_out']:,} new held-out native trajectories. "
             f"The datasets contain {execution['datasets']:,} independently executed G/F/A trajectories. "
             "The six systems were scored on identical held-out observations within each inventory.", "",
             "## A. Dataset and method", ""]
    rows = []
    for lots in p.LOTS:
        for split in p.PARTITIONS:
            row = coverage[str(lots)][split]
            block = directions["seed_blocks"][f"{lots}/{split}"]
            labels, initial = row["current_labels"], row["initial_labels_by_seed"]
            still = row["scenario_episodes"]["stationary"]
            rows.append((lots, split, f"{block['seeds'][0]}–{block['seeds'][-1]}", row["seeds"], row["episodes"], row["decisions"],
                         f"{initial['buy']}/{initial['sell']}", f"{labels['buy']}/{labels['sell']}", f"{still}/{row['episodes']-still}",
                         f"{row['executed_events']}/{row['planned_events']}"))
    lines += table(("Lots", "Partition", "Seeds inclusive", "Seeds", "Episodes", "Decisions", "Initial BUY/SELL seeds",
                    "BUY/SELL rows", "Stationary/dynamic episodes", "Executed/planned reversals"), rows)
    lines += [f"Smoke used independent seeds {p.STARTS[20]['SMOKE']}–{p.STARTS[20]['SMOKE']+7} and "
              f"{p.STARTS[60]['SMOKE']}–{p.STARTS[60]['SMOKE']+7}. Every dataset seed ran once per frozen source G, F and A. "
              "Stationary, one/two/three fixed reversals and one/two/three seeded-random reversals had equal planned seed counts "
              "within each partition. Natural BUY/SELL directions were retained. The audit found no local collisions and left "
              f"`global_history=unverified` with {directions['history_gaps']} coverage gaps. Exact schedules, source coverage, "
              "elapsed-time slices and reversal censoring are in the manifests and dataset coverage files.", "",
              "The native SELL trajectory uses a 150-second horizon, 5-second pre-action observations, a 3-second StrategicAgent "
              "cadence and the published pilot’s 15-second market warm-up. The MOF and midpoint-drift features use native processed "
              "logs in the last five seconds. MOF is the signed requested market-volume imbalance and can include execution orders. "
              "Short drift uses the midpoint of the first available log at or after the left boundary. Instantaneous five-level "
              "order-book imbalance and reset-to-current midpoint change retain the original definitions. At equal timestamps the "
              "observation precedes Strategic orders. The label comes from the actual native regime when the environment pauses "
              "for the action. Data end at episode termination.", "",
              "### Frozen 15-second baselines", "",
              "- Static-Old20 used the reset triplet MOF, short midpoint drift and cumulative midpoint change, with MOF from 63, "
              "drift from 66 and cumulative change from 3. Both price changes were multiplied by ten in float32 before normalization "
              "using the frozen Phase 1 moments. Phase 4A used L2 logistic regression with `C=1`, stratified five-fold out-of-fold "
              "selection on seeds 430000000–430000255, and a secondary diagnostic on 440000000–440000511.",
              "- Static-Old60 used the same triplet at indices 143, 146 and 3. Native frozen-G episodes 3000000000–3000001023 "
              "provided independent calibration moments. Five stratified folds on 3010000000–3010000255 supplied development "
              "predictions for an L2 logistic fit, with 3020000000–3020000511 reserved for secondary diagnostics.",
              "- Both Temporal-15s classifiers used current MOF, short midpoint drift, five-level OBI, cumulative midpoint change, "
              "rolling MOF mean, MOF population standard deviation and drift population standard deviation. Each used a "
              "three-observation window including current time, spanning 30 seconds at a 15-second clock. New episodes started "
              "with empty history. Weighted TRAIN moments, L2 logistic regression with `C=1` and five stratified seed-level folds "
              "used frozen G/F/A and Static-Old source trajectories. Strategic20 used 3310000000–3310000511 for fitting and "
              "3320000000–3320000127 for development. Strategic60 used 3180000000–3180000511 and 3190000000–3190000127. "
              "Both Hybrid stacks used the static classifier at reset and two consecutive nominations to change the selected expert.",
              "- The frozen baselines here receive the same native 5-second observations as the new models. Their historical "
              "moments, weights and thresholds stay fixed. The original three-observation Temporal baseline spans 10 seconds on this clock.", "",
              "### New models", "",
              "All new models estimate P(BUY). They use L2 logistic regression with TRAIN-only population moments and a standard "
              "deviation floor of 1e-6. For Static there is one matched reset per seed. Temporal gives equal weight to each regime/source "
              "cell, then to episodes within each cell, then to the cell’s valid timesteps within each episode. Model selection minimized "
              "seed-weighted DEVELOPMENT Brier over three C values and, for Temporal, two elapsed histories. Ties favored the shorter "
              "history and smaller C. Standard inference thresholds remain A at or below 0.20, F at or above 0.60 and G between the two. "
              "The predictor takes only causal observation features. The true label and exposure metadata enter the offline analysis.", ""]
    rows = []
    for lots, inventory in choices.items():
        for kind, decision in inventory.items():
            selected = decision["selected"]
            w = selected["window"]
            rows.append((lots, kind, selected["C"], f"{w} / {(w-1)*p.INTERVAL} s" if w else "reset only",
                         cell(selected["development_brier"]), cell(selected["development_auc"])))
    lines += table(("Lots", "Model", "C", "History / full span", "Dev Brier", "Dev AUC"), rows)
    lines += ["## B. Static results on matched TEST resets", ""]
    rows = []
    for lots, inventory in classification.items():
        static = inventory["static"]["all"]
        for model, metrics in static["models"].items():
            nomination = metrics["nominations"]
            rows.append((lots, model, cell(metrics["auc"]), cell(metrics["brier"]), pct(metrics["accuracy"]),
                         pct(metrics["buy_precision"]), pct(metrics["buy_recall"]), pct(metrics["sell_precision"]),
                         pct(metrics["sell_recall"]), nomination["wrong_specialist_count"], pct(nomination["G_rate"]),
                         cell(metrics["calibration"]["expected_calibration_error"])))
    lines += table(("Lots", "Model", "AUC", "Brier", "Accuracy", "BUY precision", "BUY recall", "SELL precision",
                    "SELL recall", "Wrong specialist", "G", "Calibration ECE"), rows)
    lines += ["## C. Temporal results on matched TEST decisions", ""]
    rows = []
    for lots, inventory in classification.items():
        for model in inventory["temporal"]["all"]["models"]:
            metrics = inventory["temporal"]
            adaptation = switches[lots][model]
            binary, nomination = adaptation["binary_detection"], adaptation["specialist_nomination"]
            pairs = [f"{cell(metrics[key]['models'][model]['auc'])} / {cell(metrics[key]['models'][model]['brier'])}"
                     for key in ("all", "stationary", "dynamic", "pre_first_dynamic_reversal", "post_reversal")]
            rows.append((lots, model, *pairs, pct(metrics["post_reversal"]["models"][model]["accuracy"]),
                         cell(binary["median_seconds"], 1), f"{binary['missed']}/{adaptation['visible_reversals']}",
                         cell(nomination["median_seconds"], 1), adaptation["binary_false_regime_changes"]))
    lines += table(("Lots", "Model", "Overall AUC / Brier", "Stationary", "Dynamic", "Pre-first reversal", "Post-reversal",
                    "Post-reversal accuracy", "Binary median delay (s)", "Binary misses / observed reversals",
                    "Nomination median delay (s)", "Wrong binary flips"), rows)
    rows = []
    for lots, inventory in classification.items():
        for kind, split in (("static", "all"), ("temporal", "all"), ("temporal", "post_reversal")):
            row = inventory[kind][split]
            auc, auc_ci, _ = rate_difference(row, "auc", "increase")
            brier, brier_ci, _ = rate_difference(row, "brier", "decrease")
            rows.append((lots, kind, split, f"{auc:+.4f} {interval(auc_ci)}", f"{brier:+.4f} {interval(brier_ci)}"))
    lines += [f"Paired 5s minus 15s differences use {bootstrap:,} whole-seed bootstrap draws with all trajectories from each "
              "sampled seed. Metrics give equal weight to each represented seed, then to its represented source policies and "
              "valid decisions within the evaluated slice. The percentile intervals condition on the fitted models.", ""]
    lines += table(("Lots", "Model family", "Slice", "ΔAUC [95% CI]", "ΔBrier [95% CI]"), rows)
    lines += ["## D. Hybrid switching on matched TEST trajectories", ""]
    rows = []
    for lots, result in switches.items():
        for model in ("Hybrid-15s", "Hybrid-5s"):
            row = result[model]
            initial = sum(row[name] for name in ("initial_correct_specialist", "initial_wrong_specialist", "initial_G"))
            rows.append((lots, model, f"{row['initial_correct_specialist']}/{initial}", row["initial_wrong_specialist"], row["initial_G"],
                f"{row['executed_reversals']}/{row['visible_reversals']}", row["confirmed_switches"],
                row["correct_regime_matched_switches"], row["false_wrong_specialist_switches"], row["switches_to_G"],
                f"{row['missed_switching_opportunities']}/{row['sufficient_switching_opportunities']}",
                cell(row["confirmations_after_reversal"]["median_seconds"], 1), row["repeat_switches_within_regime"]))
    lines += table(("Lots", "Stack", "Initial correct / episodes", "Wrong initial", "Initial G", "Executed / observable reversals",
                    "Confirmed switches", "Correct specialist changes", "Wrong specialist changes", "Changes to G",
                    "Missed / sufficient", "Median matched delay (s)", "Repeat switches within same regime"), rows)
    lines += ["Nomination delay measures the first decision naming the updated specialist. Binary delay uses the first P(BUY) "
              "classification at 0.5 that matches the updated regime. A switching opportunity is sufficient when the previous expert "
              "differs from the new regime’s specialist and there are at least two later observations before the next reversal. "
              "Delays summarize matches only. Unobservable reversals, missed matches, one-observation exposures and cases already "
              "on the target expert are retained in the evidence. A switch into G is abstention. Switching counts describe "
              "classifier replay on common G/F/A-generated test states.", "",
              "## E. Research conclusions", ""]
    limitations = []
    for lots, inventory in classification.items():
        static, post = inventory["static"]["all"], inventory["temporal"]["post_reversal"]
        sa, sa_ci, sa_result = rate_difference(static, "auc", "increase")
        sb, sb_ci, sb_result = rate_difference(static, "brier", "decrease")
        ta, ta_ci, ta_result = rate_difference(post, "auc", "increase")
        tb, tb_ci, tb_result = rate_difference(post, "brier", "decrease")
        old, new = (switches[lots][name] for name in ("Hybrid-15s", "Hybrid-5s"))
        false_difference = new["false_wrong_specialist_switches"] - old["false_wrong_specialist_switches"]
        repeats = new["repeat_switches_within_regime"] - old["repeat_switches_within_regime"]
        if tb >= 0 or sb >= 0 or false_difference > 0 or repeats > 0:
            limitations.append(lots)
        lines.append(f"- **Strategic{lots}.** Initial AUC {sa_result} ({sa:+.4f}, CI {interval(sa_ci)}) and Brier "
                     f"{sb_result} ({sb:+.4f}, CI {interval(sb_ci)}). Post-reversal temporal AUC {ta_result} "
                     f"({ta:+.4f}, CI {interval(ta_ci)}) and Brier {tb_result} ({tb:+.4f}, CI {interval(tb_ci)}). "
                     f"Hybrid changed wrong-specialist switches by {false_difference:+d} and repeated switches by {repeats:+d}. "
                     f"Matched reversal confirmation delay was {cell(old['confirmations_after_reversal']['median_seconds'],1)} s "
                     f"with the frozen stack and {cell(new['confirmations_after_reversal']['median_seconds'],1)} s with the new stack.")
    disposition = "HOLD" if limitations else "GO"
    lines += ["", f"**Technical readiness · GO. Research disposition for a separate Dynamic reward evaluation · {disposition}.**",
              "The technical verdict is based on successful data, model, causal timing, replay and integrity checks. The research "
              "disposition considers calibration and switching together without an absolute AUC target.", ""]
    if limitations:
        affected = ", ".join(limits for limits in limitations)
        lines += [f"Strategic{affected} showed a point-estimate regression in reset or post-reversal Brier, wrong switches or "
                  "repeat switches. The table and paired intervals identify which changes are supported and which remain uncertain.", ""]
    lines += ["Remaining distribution shifts include the observation feedback induced by a Hybrid policy’s own trades, reversal "
              "schedules beyond the tested dwell times and order-book regimes, and market data that may omit native requested MOF. "
              "Censoring depends on early native inventory completion. Conditional delay medians measure the matched subset. "
              "Execution reward remains outside this experiment’s estimand.", "",
              "## Validation and reproducibility", "",
              f"{execution['tests']['tests']} focused tests passed. Four timing probes verified the observation grid, native order "
              f"cadence, same-time and off-grid reversal labels, horizon close and early termination. {replay['matched_jobs']} "
              "matched native jobs replayed exactly with one and eight workers while reversing slot order. "
              f"{replay['metadata_isolation_decision_action_pairs']} decision/action pairs matched under changes to diagnostic labels, "
              "future metadata and reward. Refit, serialization, reload and baseline tensor identity checks passed.", "",
              f"The integrity audit matched SHA-256 for {snapshot['files_compared']:,} pre-existing repository files. "
              f"HEAD was `{config['git']['head']}` on `{config['git']['branch']}`. "
              f"The scoped origin/HEAD reflog exception covered {len(reflog['entries'])} independently verified no-op remote set-head "
              f"entries. The original reflog bytes and the approved 147-byte append matched the saved audit. "
              f"The separate Git audit verified {len(git['snapshot_changes'])} Codex ref or reflog changes and "
              f"{len(git['new_objects'])} new objects, with exact hashes, tree membership and strict Git object validation. "
              "The seed manifest retains exact populations, schedules and trace boundaries. Model artifacts bind TRAIN/DEVELOPMENT "
              "receipts, fitting and bootstrap seeds, normalizers and coefficients. The TEST predictions and metrics are stored "
              "together with their cohort and frozen-model hashes.", "",
              "[Seed manifest](manifests/seed_manifest.json) · [Dataset strata](evaluation/dataset_coverage.json) · "
              "[Classification and calibration](evaluation/classification_metrics.json) · "
              "[Switching](evaluation/switching_metrics.json) · [Individual reversal opportunities](evaluation/reversal_events.json) · "
              "[Model identities](manifests/models_locked.json) · [Native replay proof](evaluation/hybrid_replay.json) · "
              "[Git provenance](manifests/git_provenance_publish.json)", ""]
    return "\n".join(lines), disposition
