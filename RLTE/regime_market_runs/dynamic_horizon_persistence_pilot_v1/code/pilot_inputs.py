"""Verify archived lineage and reserve two locally disjoint seed populations."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from pilot_io import (BLOCKS, CELLS, FIXED, MANIFESTS, OWNER, ROOT, RUNS, SEED_AUDIT, SEEDS,
                      SOURCES, now, read, require, seal, sha, verified)

STATIONARY = (
    "strategic20_five_policy_10k_v1", "strategic60_hybrid_vs_static_10k_v1", "strategic60_gfa_10k_v1",
)
REPRODUCTIONS = ("strategic20_10k_reproduction_postmigration_v1", "strategic60_10k_reproduction_postmigration_v1")
DYNAMIC = "dynamic_strategic_classifier5s_10k_v1"
ORACLE_RUN = "dynamic_5s_oracle_regime_10k_v1"
PINS = dict(zip((*STATIONARY, *REPRODUCTIONS, DYNAMIC, ORACLE_RUN, FIXED.name, "reset_15s_vs_5s_root_cause_audit_v1"), (
    "d50f414f628d34d42870194f193ccc90cfe928c7392b505444aba26ef7f75543",
    "b0a2318b8f1d79bdee9524a9c3b39f4f2931ed8a3409d3e9c93f64d81ab429a3",
    "0cab10e3b9e3b28f180b3fb6f405500e2550eeb7b9f25d0dd8a8a7c72603edf3",
    "c863ae12ebbda9ffae07a6f215546300976a5f4989eba002cce9457d7ef512d2",
    "c62cad0f158443ee742c622dddfcca91997958f863cc7043ea397ac22ec4fcfd",
    "fd348b6c340820ee138237cb49ee4afba4776b66aac60c861a6df44378010dbe",
    "73b23010293366ce6b01e3329e6b01bd14d891b753beae268579887a2ae4100c",
    "18c0344fc93f44a083e89e5d302fd26dc2062f3d6d843b5b77f331900a6c81d1",
    "36cae76ab8263734f7e4ae90ec5070f42136d7b0f8f801fbb5fd63fdfa586e82",
), strict=True))
MARKET_SOURCE = ("config/config.py", "initial_shape/noise_flow_65.npz", "simulation/agents.py",
                 "simulation/market_gym.py", "limit_order_book/limit_order_book.py", "rl_files/MOE.py",
                 "rl_files/actor_critic.py", "regimemoe/environments/dynamic/dynamic_strategic.py")
PRESSURE_SOURCE = ("config/config.py", "initial_shape/noise_flow_65.npz", "simulation/agents.py",
                   "simulation/market_gym.py", "limit_order_book/limit_order_book.py")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sources():
    historical = {}
    catalogs = {}
    evidence = {}
    for name, expected in PINS.items():
        owner = RUNS / name
        receipt = json_file(verified(owner, "complete.json", expected))
        require(receipt["status"] == "complete", f"Unfinished source study {name}.")
        paths = receipt.get("artifact_sha256", receipt.get("artifacts_sha256"))
        require(bool(paths), f"Missing source archive inventory for {name}.")
        catalogs[name] = dict(paths, **receipt.get("native_shards_sha256", {}))
        historical[name] = receipt
        evidence[name] = dict(complete_sha256=expected, hashes_verified=len(catalogs[name]))
    items = [(RUNS / name, rel, h) for name, paths in catalogs.items() for rel, h in paths.items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda item: verified(*item), items):
            pass

    configs = {name: json_file(RUNS / name / "config.json") for name in (*STATIONARY, *REPRODUCTIONS)}
    markets = {}
    exact_results = {}
    for lots, reproduction, references in ((20, REPRODUCTIONS[0], STATIONARY[:1]),
                                             (60, REPRODUCTIONS[1], STATIONARY[1:])):
        expected = dict(market="strategic", execution_direction="sell", num_lots=lots, terminal_time=150,
                        time_delta=15, drop_feature=None, forced_direction=None,
                        observation_dim=27 + 2 * lots, action_dim=7, hidden_dim=128)
        require(all(configs[name]["market"] == expected for name in (*references, reproduction)),
                f"Sealed stationary market inputs differ at lot{lots}.")
        markets[str(lots)] = expected
        verify = json_file(RUNS / reproduction / "comparison.json")
        require(verify["verdict"] == historical[reproduction]["verdict"] == "EXACT PASS"
                and verify["matched_seeds"] == 10000 and verify["native_episodes"] == 50000
                and verify["paired_aggregates"]["mismatched_fields"] == 0,
                "Stationary reproduction did not establish exact parity.")
        approved = configs[reproduction]["approved_sha256"]
        for ref in references:
            require(all(approved.get(f"regime_market_runs/{ref}/{file}") == digest
                        for file, digest in catalogs[ref].items()), f"Reproduction producer identity differs for {ref}.")
        exact_results[str(lots)] = dict(result=verify["verdict"], matched_seeds=verify["matched_seeds"],
                                       reproduced_native_episodes=verify["native_episodes"], references=references,
                                       reproduction=reproduction)
    require(historical[STATIONARY[2]]["source_complete_sha256"] == PINS[STATIONARY[1]],
            "The Stationary60 expert and Hybrid source cohorts do not share sealed lineage.")
    dynamic = json_file(RUNS / DYNAMIC / "protocol.json")["protocol"]
    fixed = read(FIXED / "protocol.json")["protocol"]
    native_oracle = read(RUNS / ORACLE_RUN / "oracle_protocol.json")["protocol"]["native"]
    require((dynamic["horizon_seconds"], dynamic["decision_seconds"], dynamic["warmup_seconds"]) == (150, 5, 15)
            and (native_oracle["horizon_seconds"], native_oracle["interval_seconds"], native_oracle["warmup_seconds"]) == (150, 5, 15)
            and native_oracle["schedules"] == dynamic["schedules"]
            and historical[FIXED.name]["new_native_episodes"] == historical[ORACLE_RUN]["new_native_episodes"] == 120000,
            "Sealed Dynamic 5s clocks or completeness differ.")
    require(historical[ORACLE_RUN]["source_benchmark_sha256"] == PINS[DYNAMIC],
            "The Oracle does not use the sealed Dynamic baseline.")
    fixed_models = read(FIXED / "manifests/frozen_model_identity_manifest.json") if (
        FIXED / "manifests/frozen_model_identity_manifest.json").exists() else read(FIXED / "manifests/model_identity_manifest.json")
    require(fixed_models["identity"] == read(RUNS / ORACLE_RUN / "manifests/model_identity_manifest.json")["identity"]
            == read(RUNS / DYNAMIC / "input_identity.json"), "Dynamic and FixedReset frozen systems differ.")
    static_parity = read(FIXED / "reset_validation/reset_feature_parity.json")
    require(static_parity["status"] == "PASS" and sum(static_parity["score_equals_archived_bits"].values()) == 512,
            "No sealed evidence for the FixedReset reconstruction.")
    live = {rel: sha(ROOT / rel) for rel in MARKET_SOURCE}
    # Compare the simulator and its initialization parameters to the actual Git object
    # named in both sealed reproduction configs, without checking out that version.
    commits = {configs[name]["producer_commit"] for name in REPRODUCTIONS}
    require(len(commits) == 1, "Stationary reproduction producer commits differ.")
    paper = verify_paper(next(iter(commits)), live)
    seal(SOURCES, dict(status="PASS", sealed_sources=evidence, checked_source_artifacts=len(items),
         stationary_markets=markets, stationary_exact_reproductions=exact_results,
         original_dynamic_protocol=dynamic, fixed_reset_protocol=fixed,
         current_source_sha256=live, paper_comparison=paper,
         fixed_reset_identity_path="manifests/model_identity_manifest.json", verified_at=now()))
    print(f"[sources] {len(items):,} archived checksums and both exact stationary reproductions verified", flush=True)


def verify_paper(commit, live):
    from hashlib import sha256
    import subprocess

    results = {}
    for rel in PRESSURE_SOURCE:
        data = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT.parent), "show",
                               f"{commit}:RLTE/{rel}"], check=True, capture_output=True).stdout
        source = ROOT / rel
        local = source.read_bytes()
        exact = sha256(data).hexdigest() == live[rel]
        same_text = rel.endswith(".py") and local.replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n")
        require(exact or same_text, f"Native pressure, scheduling or accounting source differs from Paper: {rel}")
        results[rel] = dict(paper_sha256=sha256(data).hexdigest(), current_sha256=live[rel],
                            exact_bytes=exact, line_ending_only=bool(not exact and same_text))
    return dict(producer_commit=commit, files=results)


def register_seeds():
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit

    before = read(MANIFESTS / "scientific_before.json")
    excluded_names = {".git", "__pycache__", ".venv", "node_modules"}
    with native.allocation_locks():
        print("[seeds] scanning the local reservation, training, diagnostic and benchmark history", flush=True)
        audit = audit_seed_history([ROOT.parent], BLOCKS, exclude=[OWNER])
        seal(SEED_AUDIT, audit)
        require_clean_audit(audit)
        found = {Path(item["path"]).relative_to(ROOT.parent).as_posix(): item["sha256"] for item in audit["inventory"]}
        expected = {rel: digest for rel, digest in before["files"].items() if not set(Path(rel).parts) & excluded_names}
        diff = sorted(k for k in set(found) | set(expected) if found.get(k) != expected.get(k))
        require(not diff and len(found) == len(audit["inventory"]) and not audit["source_references"]
                and audit["global_history"] == "unverified", f"Seed scope changed from the baseline: {diff[:12]}")
        registered = {}
        all_seeds = set()
        for role, block in BLOCKS.items():
            start, count = block["start"], block["capacity"]
            seeds = list(range(start, start + count))
            require(audit["candidates"][role] == dict(seed_start=start, seed_end=seeds[-1], capacity=count,
                    overlaps=[], local_status="no_local_collision_found") and not all_seeds.intersection(seeds),
                    f"Seed audit or new disjointness failed for {role}.")
            registered[role] = dict(block, count=count, seeds=seeds)
            all_seeds.update(seeds)
        seal(SEEDS, dict(status="PASS", role="fresh diagnostic matched pilot with separate deterministic smoke",
             global_history="unverified", local_status="no_local_collision_found", seed_blocks=registered,
             pilot_shared_by=[f"{lots}/{sc}" for lots, sc in CELLS],
             within_pilot_reuse="same new 256 identities across inventory, scenario and all six policies",
             scanned_protected_files=len(found), coverage_gaps=len(audit["coverage_gaps"]),
             seed_audit_sha256=sha(SEED_AUDIT), scientific_baseline_sha256=sha(MANIFESTS / "scientific_before.json"),
             registered_at=now()))
    print("[seeds] registered 256 new pilot seeds and four disjoint replay seeds", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Specify sources or seeds with Python -B.")
    {"sources": verify_sources, "seeds": register_seeds}[sys.argv[1]]()

