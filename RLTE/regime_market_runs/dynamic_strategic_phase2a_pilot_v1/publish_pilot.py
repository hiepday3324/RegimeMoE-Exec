
"""Render and seal a completed Phase 2A pilot after independent integrity checks."""
import csv

from run_pilot import OWNER, PILOT_CELLS, MATCHED_PER_CELL, MATCHED_PER_BATCH, TOTAL, SCHEMA, analysis, c, phase1, require

LABEL = {"one": "[75]", "two": "[45, 90]", "three": "[30, 66, 102]"}
CELLS = [(f"{lots}/{scenario}", f"Strategic{lots} {LABEL[scenario]}") for lots, scenario in PILOT_CELLS]


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def interval(row):
    return "—" if row["CI95"] is None else "[" + ", ".join(fmt(x) for x in row["CI95"]) + "]"


def mean_std(row):
    return f"{fmt(row['mean'])} ± {fmt(row['std'])}"


def delay(row):
    return "—" if not row["n"] else f"{fmt(row['median'], 1)} / {fmt(row['mean'], 1)} s (n={row['n']})"


def table(headers, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"
    return ["", line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def assignment(row):
    counts = row["expert_counts"]
    return ("/".join(str(counts.get(expert, 0)) for expert in analysis.EXPERTS) +
            f" ({pct(row['correct_specialist_rate'])} correct, {pct(row['G_abstention_rate'])} G)")


def recommendation(paired, adaptation):
    positive = [k for k, _ in CELLS if paired[k]["ALL"]["CI95"][0] > 0]
    negative = [k for k, _ in CELLS if paired[k]["ALL"]["CI95"][1] < 0]
    diagnostics = [adaptation[k][analysis.HYBRID]["adaptation"] for k, _ in CELLS]
    matched = sum(x["matching_confirmations"] for x in diagnostics)
    both = {k.split("/")[0] for k in positive} == {"20", "60"}
    ready = both and not negative and matched > 0
    return dict(decision="READY_FOR_SEPARATELY_AUTHORIZED_CONFIRMATION" if ready else "HOLD",
        message=("The frozen protocol is suitable for a separately authorized confirmatory evaluation."
                 if ready else "Defer Phase 2B for the frozen adaptive-reward claim."),
        cells_CI_above_zero=positive, cells_CI_below_zero=negative, matched_reversal_confirmations=matched,
        sufficient_opportunities=sum(x["sufficient_opportunities"] for x in diagnostics),
        missed_opportunities=sum(x["misses_with_sufficient_opportunity"] for x in diagnostics),
        final_evaluation_run=False)


def render(performance, paired, adaptation, manifest, science, git, decision):
    lines = ["# Dynamic Strategic Phase 2A pilot", "",
        "The exploratory pilot completed 7,680 native episodes. Each of six cells used 256 precommitted seeds shared by five policies.",
        "The pilot used deterministic frozen CUDA inference and eight native workers. Paired percentile intervals use 20,000 whole-seed resamples.",
        "The primary comparison includes every matched seed, including episodes ending before reversal. The six intervals are exploratory and unadjusted for multiplicity.",
        "", "## Five-policy native reward", "",
        "Individual policies are reported as mean ± sample standard deviation."]
    lines += table(["Cell", "Matched", *analysis.POLICIES, "Hybrid−Static", "CI95%"], (
        [label, paired[k]["ALL"]["matched_seeds"],
         *(mean_std(performance[k]["ALL"][p]["reward"]) for p in analysis.POLICIES),
         fmt(paired[k]["ALL"]["mean"]), interval(paired[k]["ALL"])] for k, label in CELLS))
    lines += ["## Paired differences and negative tail"]
    lines += table(["Cell", "Win / loss / tie", "Median Δ", "Sample SD Δ", "Worst 5% mean Δ", "Minimum Δ"], (
        [label, " / ".join(pct(p[k]["ALL"][q]) for q in ("win_rate", "loss_rate", "tie_rate")),
         *(fmt(p[k]["ALL"][q]) for q in ("median", "std", "worst5pct_mean", "minimum"))]
        for k, label in CELLS for p in (paired,)))
    worst = sorted(((row, label) for k, label in CELLS for row in paired[k]["ALL"]["worst_negative_cases"]),
                   key=lambda x: (x[0]["delta"], x[0]["seed"]))[:6]
    lines += table(["Worst cell", "Seed", "Initial", "Hybrid reward", "Static reward", "Δ", "H/S completion (s)", "H/S passive share", "H expert path"], (
        [label, row["seed"], row["initial_direction"], fmt(row["hybrid_reward"]), fmt(row["static_reward"]), fmt(row["delta"]),
         f"{row['hybrid_completion_time_s']}/{row['static_completion_time_s']}",
         f"{pct(row['hybrid_passive_fill_share'])}/{pct(row['static_passive_fill_share'])}", "→".join(row["hybrid_expert_path"])]
        for row, label in worst))
    lines += ["## Initial direction"]
    lines += table(["Cell", "Initial", "Matched", *analysis.POLICIES, "Hybrid−Static", "CI95%"], (
        [label, pop, paired[k][pop]["matched_seeds"], *(fmt(performance[k][pop][p]["reward"]["mean"]) for p in analysis.POLICIES),
         fmt(paired[k][pop]["mean"]), interval(paired[k][pop])] for k, label in CELLS for pop in ("BUY", "SELL")))
    lines += ["## Native reversal exposure and completion"]
    lines += table(["Cell", "Policy", "Mean completion (s)", "Mean passive share", "Requested / executed / censored", "Episodes reaching reversal"], (
        [label, p, fmt(performance[k]["ALL"][p]["completion_time_s"]["mean"], 2), pct(performance[k]["ALL"][p]["passive_fill_share"]["mean"]),
         " / ".join(str(row[q]) for q in ("requested_switches", "executed_switches", "censored_switches")), row["episodes_reaching_at_least_one_reversal"]]
         for k, label in CELLS for p in analysis.POLICIES for row in (adaptation[k][p],)))
    lines += ["## Hybrid switching and observation opportunity", "",
        "At a reversal timestamp, the observation still belongs to the previous regime. A sufficient opportunity requires two observations in the new regime and a pre-reversal expert different from its specialist.",
        "Matching changes that carried a pending nomination from before the reversal are tracked separately."]
    lines += table(["Cell", "Episodes switching (rate)", "Confirmed changes", "Post observations 0 / 1 / ≥2", "Sufficient opportunities",
                    "Misses (no target / no consecutive target)", "Wrong specialist / unmatched"], (
        [label, f"{row['episodes_with_expert_switch']} ({pct(row['episode_switch_rate'])})", row["total_expert_switches"],
         f"{a['no_post_observation']} / {a['exactly_one_post_observation']} / {a['at_least_two_post_observations']}",
         a["sufficient_opportunities"], f"{a['misses_with_sufficient_opportunity']} ({a['misses_without_target_nomination']} / "
         f"{a['misses_with_target_nomination_without_run']})", f"{a['wrong_specialist_switches']} / {a['unmatched_switches']}"]
         for k, label in CELLS for row in (adaptation[k][analysis.HYBRID],) for a in (row["adaptation"],)))
    lines += ["### Observed delays and expert transitions"]
    lines += table(["Cell", "Target nomination median / mean", "Matching change median / mean", "Matched using prior nomination", "Expert transitions"], (
        [label, delay(a["target_nomination_delay_s"]), delay(a["confirmed_expert_switch_delay_s"]),
         a["matching_confirmations_with_pre_reversal_nomination"],
         ", ".join(f"{x}→{y} {n}" for x, cols in row["expert_transition_matrix"].items() for y, n in cols.items() if n) or "—"]
         for k, label in CELLS for row in (adaptation[k][analysis.HYBRID],) for a in (row["adaptation"],)))
    lines += ["Missing delays remain censored. Temporal alignment of a change does not establish detection or its causal effect on reward.",
        "", "### Expert assignment", "", "Counts are G/F/A. The correct specialist is F in BUY and A in SELL. G is abstention."]
    lines += table(["Cell", "Policy", "Initial", "Last pre-reversal", "First post-reversal", "Last post-reversal"], (
        [label, p, *(assignment(adaptation[k][p][key]["ALL"])
                     for key in ("initial_expert_assignments", "pre_reversal", "first_post_reversal", "last_post_reversal"))]
        for k, label in CELLS for p in (analysis.STATIC, analysis.HYBRID)))
    lines += ["### Temporal response after first reversal"]
    lines += table(["Cell", "Observed regime", "Temporal decisions", "P(BUY) median [min, max]", "G/F/A nominations"], (
        [label, direction, r["n"], f"{fmt(r['median'], 3)} [{fmt(r['minimum'], 3)}, {fmt(r['maximum'], 3)}]",
         "/".join(str(row["nominations"].get(p, 0)) for p in analysis.EXPERTS)]
        for k, label in CELLS for direction, row in
        adaptation[k][analysis.HYBRID]["adaptation"]["temporal_probabilities_by_observed_regime"]["after_first_reversal"].items()
        for r in (row["probability_buy"],)))
    lines += ["Full probability distributions, nomination sequences, hysteresis counts and censoring reasons are recorded in adaptation_diagnostics.json.",
        "", "## Integrity and next decision", "",
        f"- SHA-256 matched for all {science['scientific_files_compared']:,} pre-existing non-Git files. Frozen state hashes matched before and after.",
        f"- The read-only Git audit checked {git['reachability']['reachable_commits']} reachable commits and recorded metadata separately.",
        f"- Seed audit covered {manifest['audited_files']:,} local files with {manifest['coverage_gap_count']} recorded coverage gaps. Global history remains unverified.",
        "- Observational adaptation diagnostics are conditional on policy-dependent completion and reversal exposure.",
        f"- {decision['message']} {len(decision['cells_CI_above_zero'])} primary intervals were above zero and "
        f"{len(decision['cells_CI_below_zero'])} below zero. Hybrid had {decision['matched_reversal_confirmations']} matching confirmations "
        f"and missed {decision['missed_opportunities']} of {decision['sufficient_opportunities']} sufficient opportunities.", ""]
    return "\n".join(lines)


def load(name):
    return c.read_sealed(OWNER / (name + ".json"))


def main():
    require(not (OWNER / "complete.json").exists() and not (OWNER / "native_pilot_failure.json").exists(),
            "Pilot is already sealed or has a native failure")
    config, manifest, schedule = load("config"), load("seed_manifest"), load("schedule_manifest")
    summary, paired, adaptation, frozen, matched = (load(n) for n in (
        "summary_metrics", "paired_comparisons", "adaptation_diagnostics", "frozen_model_verification",
        "matched_action_verification"))
    science, git = (c.read_json(OWNER / f"{n}.json") for n in ("scientific_integrity", "git_metadata_integrity"))
    require(all(r["status"] == "PASS" for r in (summary, frozen, matched, science, git))
            and matched["verified_matched_seeds"] == 1536 and frozen["before"] == frozen["after"],
            "A mandatory Phase 2A gate failed")
    require(config["schema"] == SCHEMA and config["expected_native_episodes"] == summary["native_episodes"] == TOTAL
            and config["policy_order"] == list(analysis.POLICIES) and config["simulator_workers"] == 8
            and paired["bootstrap_replicates"] == 20000 and not config["final_evaluation_seed_roles"]
            and not manifest["final_evaluation_seed_roles"] and not summary["final_evaluation_seed_roles"],
            "Pilot workload or bootstrap scope differs")
    require(science["scientific_inventory_before_sha256"] == config["scientific_inventory_before_sha256"]
            == phase1.stable_sha(OWNER / "scientific_inventory_before.json")
            and all(not changes for changes in science["comparison"].values())
            and git["git_metadata_preflight_sha256"] == config["git_metadata_preflight_sha256"]
            == phase1.stable_sha(OWNER / "git_metadata_preflight.json"),
            "Independent integrity evidence differs")
    require(phase1.stable_sha(phase1.REPO / git["reflog"]["path"]) == git["reflog"]["current_sha256"],
            "Git reflog advanced after final audit")
    for name, digest in config["pilot_runner_sha256"].items():
        require(phase1.stable_sha(OWNER / name) == digest, f"Pilot source changed {name}")
    for key, filename in (("seed_manifest_sha256", "seed_manifest.json"), ("schedule_manifest_sha256", "schedule_manifest.json"),
                          ("input_identity_sha256", "input_identity.json")):
        require(config[key] == phase1.stable_sha(OWNER / filename), f"Pilot precommit changed {filename}")
    required = set()
    batch_rows = 0
    for lots, scenario in PILOT_CELLS:
        cell = f"{lots}/{scenario}"
        seeds = manifest["seed_blocks"][cell]["seeds"]
        require(len(seeds) == MATCHED_PER_CELL and len(set(seeds)) == MATCHED_PER_CELL
                and [plan["seed"] for plan in schedule["cells"][cell]] == seeds
                and paired["cells"][cell]["ALL"]["matched_seeds"] == MATCHED_PER_CELL,
                f"Cell {cell} lost matched pairs")
        required.update((lots, scenario, seed, policy) for seed in seeds for policy in analysis.POLICIES)
        for i in range(0, MATCHED_PER_CELL, MATCHED_PER_BATCH):
            part = load(f"batches/{lots}_{scenario}_{i:03d}")
            require(part["cell"] == cell and part["matched_seeds"] == seeds[i:i+MATCHED_PER_BATCH]
                    and len(part["episodes"]) == part["native_episodes"] == MATCHED_PER_BATCH * 5,
                    f"Unexpected batch receipt {cell}/{i}")
            batch_rows += part["native_episodes"]
    require(len(required) == batch_rows == TOTAL and len(list((OWNER / "batches").glob("*.json"))) == 96,
            "Pilot batch scope differs")
    with (OWNER / "episodes.csv").open(newline="", encoding="utf8") as stream:
        rows = [(int(row["lots"]), row["scenario"], int(row["seed"]), row["policy"]) for row in csv.DictReader(stream)]
    require(len(rows) == TOTAL and set(rows) == required, "Episode CSV is incomplete or duplicated")
    for filename, key in (("steps.csv", "steps"), ("routing_events.csv", "routing_events")):
        with (OWNER / filename).open(newline="", encoding="utf8") as stream:
            require(sum(1 for _ in csv.DictReader(stream)) == summary[key], f"Row count differs in {filename}")
    integrity = dict(status="PASS", includes_git_metadata=True, verified_independently=True,
        scientific_files_compared=science["scientific_files_compared"], git_metadata_files_compared=git["git_metadata_files_compared"],
        scientific_integrity_sha256=phase1.stable_sha(OWNER / "scientific_integrity.json"),
        git_metadata_integrity_sha256=phase1.stable_sha(OWNER / "git_metadata_integrity.json"),
        frozen_identity_sha256=phase1.stable_sha(OWNER / "frozen_model_verification.json"))
    decision = recommendation(paired["cells"], adaptation["cells"])
    c.write_json(OWNER / "integrity_verification.json", integrity, sealed=True)
    c.write_json(OWNER / "recommendation.json", decision, sealed=True)
    text = render(summary["cells"], paired["cells"], adaptation["cells"], manifest, science, git, decision)
    c.write_new(OWNER / "REPORT.md", (text + "\n").encode())
    files = {p.relative_to(OWNER).as_posix(): phase1.stable_sha(p) for p in sorted(OWNER.rglob("*")) if p.is_file()}
    done = dict(schema=SCHEMA, status="PASS", exploratory_pilot=True, native_episodes=TOTAL, matched_seeds_per_cell=MATCHED_PER_CELL,
        cells=len(PILOT_CELLS), config_sha256=c.fingerprint(config), artifact_sha256=files,
        phase2b_recommendation=decision["decision"], phase2b_run=False,
        final_evaluation_seed_roles=[], completed_at_utc=phase1.utc_now())
    c.write_json(OWNER / "complete.json", done, sealed=True)
    require(c.read_sealed(OWNER / "complete.json") == c.plain(done), "Sealed pilot receipt differs")
    print(f"[pilot] Sealed {TOTAL} native episodes and {len(files)} artifacts", flush=True)


if __name__ == "__main__":
    main()
