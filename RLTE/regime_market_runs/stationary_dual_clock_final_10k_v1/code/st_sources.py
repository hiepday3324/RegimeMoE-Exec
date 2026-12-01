"""Verify authoritative Stationary cohorts and join-read sealed baseline outcomes."""
from collections import Counter
import csv
import math
import re
import statistics
import sys

from st_io import (BASELINES, BOOT_SEED, BOOTSTRAPS, DIAG, DUAL, FINAL, LOTS, MATCHES, PILOT, REGISTRY,
                   ROOT, RUNS, SEEDS, SMOKE_N, SOURCES, now, read, require, seal, sha, verified)

REPRO = {l: RUNS / f"strategic{l}_10k_reproduction_postmigration_v1" for l in LOTS}
ORIGINAL = {20: ("strategic20_five_policy_10k_v1",),
            60: ("strategic60_gfa_10k_v1", "strategic60_hybrid_vs_static_10k_v1")}
PINS = {
    FINAL.name: "f5936d34bc0492407c4c0f03127d0a298025f18ac7ac73ff571fac1ddf48c4a1",
    PILOT.name: "9f3225592ba7187cb6d64661773c995f0323086ac6424ed065dee363a03c9702",
    REPRO[20].name: "c863ae12ebbda9ffae07a6f215546300976a5f4989eba002cce9457d7ef512d2",
    REPRO[60].name: "c62cad0f158443ee742c622dddfcca91997958f863cc7043ea397ac22ec4fcfd",
    ORIGINAL[20][0]: "d50f414f628d34d42870194f193ccc90cfe928c7392b505444aba26ef7f75543",
    ORIGINAL[60][0]: "0cab10e3b9e3b28f180b3fb6f405500e2550eeb7b9f25d0dd8a8a7c72603edf3",
    ORIGINAL[60][1]: "b0a2318b8f1d79bdee9524a9c3b39f4f2931ed8a3409d3e9c93f64d81ab429a3",
}
EXPECTED = {20: (3330000000, "1.110340", "0.748815", "-0.112125", "1.196515", "1.206060"),
            60: (3260000000, "0.265262", "0.118622", "-1.563713", "0.346328", "0.346505")}
RESET_INDEX = DIAG / "historical_reset_index.json"


def receipt(root):
    r = read(verified(root, "complete.json", PINS[root.name]))
    require(r["status"] == "complete", f"Incomplete input owner: {root.name}.")
    return r


def verified_artifacts(root, names):
    r = receipt(root)
    for name in names:
        verified(root, name, r["artifact_sha256"][name])
    return {name: r["artifact_sha256"][name] for name in names}


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def archived_episodes(path, lot):
    result = {}
    for row in csv_rows(path):
        seed = int(row["seed"])
        full_name = row["policy"]
        p = full_name.removesuffix(str(lot))
        duration = float(row["completion_time"])
        direction = row["native_direction"]
        reward = float(row["reward"])
        passive = float(row["passive_fill_share"])
        flags = row["completed_before_horizon"]
        require(full_name == f"{p}{lot}" and p in BASELINES and row["episode_id"] == f"{full_name}:{seed}"
                and (seed, p) not in result and direction in ("buy", "sell")
                and math.isfinite(reward) and abs(lot * reward - round(lot * reward)) < 1e-8
                and 0 <= duration <= 150 and float(row["remaining_inventory"]) == 0 and 0 <= passive <= 1
                and flags == str(duration < 150) and 1 <= int(row["decisions"]) <= 10,
                "A sealed historical episode has inconsistent identity or native accounting.")
        result[seed, p] = (direction, reward, duration, passive, int(row["decisions"]))
    return result


def baseline_episodes(lot):
    doc = read(SOURCES)
    path = verified(REPRO[lot], "episodes.csv", doc["inventories"][str(lot)]["reproduction_artifacts"]["episodes.csv"])
    return archived_episodes(path, lot)


def collect_resets(path, lot, archive, seeds):
    seen = {}
    for row in csv_rows(path):
        if int(row["timestep"]) != 0:
            continue
        seed = int(row["seed"])
        full = row["policy"]
        p = full.removesuffix(str(lot))
        k = seed, p
        direction = row["native_direction"]
        obs = row["observation_before_sha256"]
        require(k in archive and k not in seen and archive[k][0] == direction and float(row["time_before"]) == 0
                and float(row["inventory_before"]) == lot and re.fullmatch(r"[0-9a-f]{64}", obs),
                "Invalid archived first native Stationary observation.")
        seen[k] = direction, obs
    require(seen.keys() == archive.keys(), "Historical reset index has missing seeds or policies.")
    y, digests = [], []
    for seed in seeds:
        matched = {seen[seed, p] for p in BASELINES}
        require(len(matched) == 1, "Historical reset state differs across matched policies.")
        direction, obs = matched.pop()
        y.append(direction == "buy")
        digests.append(obs)
    return dict(initial_buy=y, observation_sha256=digests)


def check_dynamic():
    r = receipt(FINAL)
    require(r["main_episodes"] == 300_000 and r["primary_simultaneous_comparisons"] == 30,
            "The completed Dynamic benchmark has unexpected scope.")
    final_names = ["protocol.json", "REPORT.md", "manifests/frozen_model_identity.json",
                   "manifests/configuration_manifest.json", "manifests/preflight_results.json",
                   "diagnostics/boundary_only_parity.json", "statistics/primary_paired_comparisons.csv",
                   "manifests/source_archives.json", "statistics/paper_results_table.csv",
                   "tests/test_final.py"]
    final_names += [f"code/{p}" for p in ("df_io.py", "df_native.py", "df_store.py", "run_final.py")]
    pinned = verified_artifacts(FINAL, final_names)
    pilot_pinned = verified_artifacts(PILOT, ("protocol.json", "code/dc_native.py", "code/dc_features.py",
                      "code/dc_models.py", "diagnostics/observation_side_effect_parity.json",
                      "diagnostics/inference_frequency_equivalence.json", "diagnostics/market_configuration.json",
                      "diagnostics/frozen_model_identity.json"))
    spec = read(FINAL / "protocol.json")
    check = read(FINAL / "manifests/preflight_results.json")
    timing = read(FINAL / "diagnostics/boundary_only_parity.json")
    require(spec["execution_interval_s"] == spec["probability_inference_interval_s"] == 15
            and spec["history_interval_s"] == 5 and spec["threshold"] == .5 and DUAL in spec["policies"]
            and check["status"] == timing["status"] == "PASS" and check["probed_control_pairs"] == 48
            and timing["boundary_only_bitwise_identical"] and timing["zero_intermediate_order_requests_and_mutations"]
            and check["boundary_parity_sha256"] == pinned["diagnostics/boundary_only_parity.json"],
            "Finalized routing or archived G15/Oracle15 observation parity failed verification.")
    source = read(FINAL / "manifests/source_archives.json")
    for name, h in source["original_native_and_venue_sha256"].items():
        verified(ROOT, name, h)
    gains = [r for r in csv_rows(FINAL / "statistics/primary_paired_comparisons.csv")
             if r["candidate"] == DUAL and r["comparator"] == "G15"]
    require(len(gains) == 6 and all(int(r["seeds"]) == MATCHES and float(r["simultaneous_ci95_low"]) > 0 for r in gains),
            "The Dynamic reference conclusion does not match its sealed contrasts.")
    return dict(final_receipt_sha256=PINS[FINAL.name], final_artifacts=pinned, pilot_receipt_sha256=PINS[PILOT.name],
                pilot_artifacts=pilot_pinned, dynamic_dualclock_g15=gains,
                archived_g15_oracle15_probe_pairs=check["probed_control_pairs"],
                final_boundary_action_parity=timing["checked_later_probabilities_nominations_actions"])


def check_stationary(lot):
    root = REPRO[lot]
    verify = receipt(root)
    repro_paths = ("seed_manifest.json", "config.json", "episodes.csv", "steps.csv", "comparison.json")
    digests = verified_artifacts(root, repro_paths)
    check = read(root / "seed_manifest.json")
    config = read(root / "config.json")
    run = verify["verdict"]
    seeds = check["seeds"]
    market = config["market"]
    first, *quoted = EXPECTED[lot]
    require(run == "EXACT PASS" and verify["matched_seeds"] == MATCHES and verify["native_episodes"] == MATCHES * 5
            and config["policies"] == [f"{p}{lot}" for p in BASELINES]
            and market["market"] == "strategic" and market["execution_direction"] == "sell" and market["num_lots"] == lot
            and market["terminal_time"] == 150 and market["time_delta"] == 15 and market["drop_feature"] is None
            and market["forced_direction"] is None and market["observation_dim"] == 27 + 2 * lot
            and market["action_dim"] == 7 and config["inventory"] == lot and config["workers"] == 8
            and seeds == list(range(first, first + MATCHES)) and len(seeds) == len(set(seeds)),
            "Stationary exact reproduction, market or seed roster mismatch.")
    archive = archived_episodes(root / "episodes.csv", lot)
    require(set(archive) == {(s, p) for s in seeds for p in BASELINES}, "Historical policy pairs are incomplete.")
    controls = {}
    paper_paths = {}
    smoke_pool = None
    for name in ORIGINAL[lot]:
        source = RUNS / name
        pinned = verified_artifacts(source, ("seed_manifest.json", "config.json", "episodes.csv"))
        roster = read(source / "seed_manifest.json")["seed_blocks"]
        for role, block in roster.items():
            if role not in ("evaluation", "smoke"):
                continue
            expected = seeds if role == "evaluation" else list(range(block["start"], block["start"] + block["count"]))
            require(block["start"] == expected[0] and block["count"] == len(expected)
                    and block["seed_end"] >= expected[-1] and block["capacity"] >= block["count"],
                    "Sealed original Stationary seed manifest differs.")
            if role == "smoke":
                require(smoke_pool is None or expected == smoke_pool, "Original archived smoke ranges disagree.")
                smoke_pool = expected
        values = archived_episodes(source / "episodes.csv", lot)
        require(controls.keys().isdisjoint(values), "Historical controls are duplicated.")
        controls.update(values)
        paper_paths[name] = dict(receipt_sha256=PINS[name], artifacts=pinned)
    require(smoke_pool is not None and len(smoke_pool) >= SMOKE_N and set(smoke_pool).isdisjoint(seeds)
            and controls.keys() == archive.keys(), "Unable to verify original matched cohorts or bounded smoke roster.")
    for k, v in archive.items():
        ref = controls[k]
        require(v[0] == ref[0] and v[4] == ref[4] and all(abs(a - b) < 1e-12 for a, b in zip(v[1:4], ref[1:4])),
                "Archived exact reproduction differs from original rewards, completion, direction or fills.")
    baselines = {}
    for p, nominal in zip(BASELINES, quoted, strict=True):
        rewards = [archive[s, p][1] for s in seeds]
        mean, sd = statistics.mean(rewards), statistics.stdev(rewards)
        require(f"{mean:.6f}" == nominal, f"The quoted historical mean does not match the sealed {p}{lot} archive.")
        baselines[p] = dict(mean=mean, sample_sd=sd, seeds=len(seeds))
    idx = collect_resets(root / "steps.csv", lot, archive, seeds)
    registration = dict(seeds=seeds, start=seeds[0], end=seeds[-1], smoke=smoke_pool[:SMOKE_N],
            reset_checks=seeds[:SMOKE_N], reproduction_seed_sha256=digests["seed_manifest.json"],
            reproduction_owner=root.name, original_rosters={p: d["artifacts"]["seed_manifest.json"] for p, d in paper_paths.items()})
    inputs = dict(reproduction_receipt_sha256=PINS[root.name], reproduction_artifacts=digests,
                  original_paper_archives=paper_paths, baseline_statistics=baselines,
                  historical_reset_rows=len(seeds)*len(BASELINES), market=market)
    return registration, inputs, idx


def main():
    require(sys.dont_write_bytecode and not SOURCES.exists(), "Use Python -B against the new Stationary owner.")
    dynamic = check_dynamic()
    seeds, inputs, idx = {}, {}, {}
    for lot in LOTS:
        k = str(lot)
        seeds[k], inputs[k], idx[k] = check_stationary(lot)
        print(f"[inputs] Strategic{lot} | five exact archived baselines and {MATCHES:,} authoritative paired seeds", flush=True)
    require(set(seeds["20"]["seeds"]).isdisjoint(seeds["60"]["seeds"]), "Stationary inventories do not use disjoint original rosters.")
    seal(RESET_INDEX, dict(inventories=idx, archive_type="exact stored t=0 native observation SHA-256 and label shared by each archived policy"))
    seal(SOURCES, dict(status="PASS", dynamic=dynamic, inventories=inputs, archived_episode_count=100_000,
                       reset_index_sha256=sha(RESET_INDEX), verified_at=now()))
    seal(SEEDS, dict(status="PASS", cohorts=seeds, historical_reuse=True,
                     inference_scope="matched extension of the historical Stationary evaluation, no newly enrolled seeds",
                     smoke_scope="first four already registered original Stationary smoke identities per inventory",
                     reset_probe_scope="four historical main seed resets per inventory without execution",
                     no_new_seed_allocation=True, verified_sources_sha256=sha(SOURCES), registered_at=now()))
    seal(REGISTRY, dict(status="LOCKED", contrasts=[dict(id=i+1, inventory=l, candidate=DUAL, comparator=p)
         for i, (l, p) in enumerate((l, p) for l in LOTS for p in BASELINES)], family_size=10,
         statistic="paired native reward per initial lot", bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
         resampling="within each inventory, one shared draw for all policies and contrasts; independent draws across disjoint historical inventories",
         simultaneous_interval="two-sided max absolute centered bootstrap deviation standardized by observed paired standard errors",
         superiority="strictly positive simultaneous 95% lower endpoint", locked_at=now()))
    print("[inputs] exact cohorts and all ten primary comparisons sealed", flush=True)


if __name__ == "__main__":
    main()
