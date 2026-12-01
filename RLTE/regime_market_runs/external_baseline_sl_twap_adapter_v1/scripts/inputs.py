
"""Verify the sealed reference experiment and reserve the diagnostic cohort."""
from pathlib import Path
import sys

from preservation import DIAG, MAN, OWNER, REPO, ROOT, RUNS, bind, now, read, require, seal, sha, verified

REFERENCE = RUNS / "external_baseline_feasibility_audit_v1"
DYNAMIC = RUNS / "dynamic_dual_clock_final_10k_v1"
DYNAMIC_PILOT = RUNS / "dynamic_dual_clock_pilot_v1"
STATIONARY = {lots: RUNS / f"strategic{lots}_10k_reproduction_postmigration_v1" for lots in (20, 60)}
BLOCK = {"start": 4255800000, "capacity": 8}
SCENARIOS = {"Stationary": [], "S1": [75], "S4": [36, 111], "S5": [36, 75, 114]}
UPSTREAM = "1d0f5d3a096ca4616d6114c5855156a862a51fbf"
FEASIBILITY_REPORT_SHA = "3fc89d72fe8e29fd07e9df6b72bfbf99b08c22079ab8c812f89d4de6c3b32ea7"


def sources():
    before = MAN / "scientific_before.json"
    entries = read(before)["files"]

    def pinned(path):
        digest = sha(path)
        require(entries[path.relative_to(REPO).as_posix()] == digest, f"File differs from the entry snapshot: {path}")
        return digest

    require(pinned(REFERENCE / "REPORT.md") == FEASIBILITY_REPORT_SHA, "Feasibility report identity changed.")
    prior = pinned(REFERENCE / "evidence/integrity.json")
    require(read(REFERENCE / "evidence/integrity.json")["status"] == "PASS", "Feasibility integrity evidence failed.")
    for path in (REFERENCE / "evidence").glob("*.json"):
        pinned(path)
    evidence = read(REFERENCE / "evidence/reference_protocol.json")
    native_files = {}
    lineage_names = (
        "upstream_agents.json", "upstream_agents_implementation.json", "upstream_market_gym.json",
        "upstream_market_gym_implementation.json", "upstream_limit_order_book_implementation.json",
    )
    lineage = {}
    for name in lineage_names:
        path = REFERENCE / "evidence" / name
        item = read(path)
        lineage[name] = pinned(path)
        if "local_file_sha256" in item:
            require(item["pinned_upstream_commit"] == UPSTREAM, "Upstream pin changed.")
            native_files[item["path"]] = pinned(ROOT / item["path"])
            require(native_files[item["path"]] == item["local_file_sha256"], "Audited upstream derivative changed.")
    ag = read(REFERENCE / "evidence/upstream_agents.json")["definitions"]
    require(all(ag[key]["matches_python_ast"] for key in ("SubmitAndLeaveAgent", "LinearSubmitLeaveAgent",
                    "ExecutionAgent.get_reward", "ExecutionAgent.sell_remaining_position")), "Native strategy ancestry unverified.")
    for path in ("config/config.py", "initial_shape/noise_flow_65.npz", "rl_files/MOE.py",
                 "regimemoe/environments/dynamic/dynamic_strategic.py"):
        native_files[path] = pinned(ROOT / path)

    controls = {}
    for key, owner, expected, count in (
        ("Strategic20 Stationary", STATIONARY[20], "c863ae12ebbda9ffae07a6f215546300976a5f4989eba002cce9457d7ef512d2", 50000),
        ("Strategic60 Stationary", STATIONARY[60], "c62cad0f158443ee742c622dddfcca91997958f863cc7043ea397ac22ec4fcfd", 50000),
        ("Dynamic final", DYNAMIC, evidence["dynamic_300k"]["receipt_sha256"], 300000),
    ):
        path = owner / "complete.json"
        require(pinned(path) == expected, f"Reference completion identity differs: {owner.name}")
        receipt = read(path)
        count_saved = receipt.get("native_episodes", receipt.get("main_episodes"))
        require(receipt["status"] == "complete" and count_saved == count, f"Reference cohort is incomplete: {owner.name}")
        archived = receipt["artifact_sha256"]
        wanted = ("config.json", "seed_manifest.json", "integrity_verification.json", "episodes.csv", "steps.csv", "rollouts.sqlite3") \
            if owner in STATIONARY.values() else (
                "manifests/configuration_manifest.json", "manifests/seed_manifest.json", "manifests/archive_schema.json",
                "manifests/frozen_model_identity.json", "manifests/integrity_audit.json", "episodes/native_episode_summary.csv",
                "diagnostics/boundary_only_parity.json", "code/df_native.py", "protocol.json",
            )
        for name in wanted:
            require(pinned(owner / name) == archived[name], f"Archived reference artifact changed: {owner.name}/{name}")
        controls[key] = dict(owner=owner.name, receipt_sha256=expected, archived_episodes=count,
                             verified_artifacts={name: archived[name] for name in wanted})
    for lots, first in ((20, 3330000000), (60, 3260000000)):
        owner = STATIONARY[lots]
        cfg = read(owner / "config.json")["market"]
        require((cfg["market"], cfg["execution_direction"], cfg["num_lots"], cfg["terminal_time"], cfg["time_delta"],
                 cfg["drop_feature"], cfg["forced_direction"], cfg["observation_dim"], cfg["action_dim"]) ==
                ("strategic", "sell", lots, 150, 15, None, None, 27 + 2 * lots, 7), "Stationary configuration differs.")
        require(read(owner / "seed_manifest.json")["seeds"] == list(range(first, first + 10000)),
                "The sealed Stationary matched roster differs.")
    config = read(DYNAMIC / "manifests/configuration_manifest.json")
    d = read(DYNAMIC / "manifests/seed_manifest.json")["seed_blocks"]["evaluation"]
    require(d["seeds"] == list(range(4255700000, 4255710000)) and
            evidence["dynamic_300k"]["scenarios"] == {k: v for k, v in SCENARIOS.items() if v} and
            config["native_pressure"] == evidence["pressure"] and
            (evidence["warmup_s"], evidence["horizon_s"], evidence["evaluation_clock_s"], evidence["execution"]) ==
            (15, 150, 15, "SELL"), "Dynamic configuration, sealed pressure or seed roster differs.")
    models = read(DYNAMIC / "manifests/frozen_model_identity.json")
    candidates = {}

    def model_identity(category, digest, exact_path=None):
        if exact_path is not None:
            rel = exact_path.relative_to(REPO).as_posix()
            require(pinned(exact_path) == digest, f"Frozen identity differs: {rel}")
            paths = [rel]
        else:
            paths = sorted(name for name, value in entries.items() if value == digest)
            require(bool(paths), f"Frozen identity not present in workspace: {category}")
            for rel in paths:
                pinned(REPO / rel)
        candidates[category] = dict(sha256=digest, paths=paths)

    for lot in ("20", "60"):
        old = models["frozen_source_identity"]["original"][f"strategic{lot}"]
        for key, identity in old["experts"].items():
            model_identity(f"{lot}/expert/{key}", identity["file_sha256"], ROOT / identity["path"])
        for field in ("classifier_sha256", "normalizer_sha256"):
            model_identity(f"{lot}/Static-Old/{field}", models["static_old"][lot][field])
        for name, digest in models["temporal5"][lot]["model_and_normalizer_sha256"].items():
            model_identity(f"{lot}/Temporal-5s/{name}", digest, RUNS / "regime_classifier_5s_v1" / "models" /
                           f"temporal{lot}" / name)
    seal(MAN / "source_identity.json", dict(status="PASS", upstream_commit=UPSTREAM, checked_at=now(),
         feasibility_report_sha256=FEASIBILITY_REPORT_SHA, feasibility_integrity_sha256=prior,
         feasibility_evidence_sha256={p.name: pinned(p) for p in (REFERENCE / "evidence").glob("*.json")},
         upstream_ast_evidence=lineage, original_native_files=native_files, archived_controls=controls,
         frozen_inputs=candidates, frozen_manifest_sha256=controls["Dynamic final"]["verified_artifacts"]
             ["manifests/frozen_model_identity.json"],
         preexisting_receipts={p: h for p, h in entries.items() if p.startswith("RLTE/regime_market_runs/")
                               and p.rsplit("/", 1)[-1] == "complete.json"},
         preexisting_run_owners=sorted({p.split("/")[2] for p in entries if p.startswith("RLTE/regime_market_runs/")})))
    seal(MAN / "configuration_manifest.json", dict(status="LOCKED", warmup_s=15, horizon_s=150, execution_grid_s=15,
         observation_grid_s=15, lots=[20,60], direction="SELL", native_pressure=evidence["pressure"], scenarios=SCENARIOS,
         fixed_seed_cells=16, validation_cap=512, primary_episodes=128, replay_episodes=128,
         held_order_reference_episodes=32, negative_prefix_starts=8, g15_probe_episodes=32, planned_starts=328,
         workers=[1,8], strategy_classes=["SubmitAndLeaveAgent","LinearSubmitLeaveAgent"], benchmark_evaluation=False))
    print(f"[input] {len(candidates)} frozen artifact identities and three sealed benchmark cohorts verified")


def seeds():
    # Lock handling, safe loads, and supplemental range handling are inherited from the sealed Dynamic protocol.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(1, str(RUNS / "stationary_dynamic_reward_root_cause_audit_v1" / "code"))
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit
    import seed_coverage

    blocks = {"validation": BLOCK}
    baseline = MAN / "scientific_before.json"
    baseline_files = read(baseline)["files"]
    excluded = {".git", "__pycache__", ".venv", "node_modules"}
    expected = {p: h for p, h in baseline_files.items() if not set(Path(p).parts) & excluded}
    scan_path = MAN / "validation_seed_provenance.json"
    nested = MAN / "validation_seed_nested_coverage.json"
    with native.allocation_locks():
        print("[seed] Reading historical seeds and reserved ranges", flush=True)
        audit = audit_seed_history([REPO], blocks, exclude=[OWNER])
        seal(scan_path, audit)
        require_clean_audit(audit)
        actual = {Path(row["path"]).relative_to(REPO).as_posix(): row["sha256"] for row in audit["inventory"]}
        require(expected == actual and not audit["source_references"] and len(actual) == len(audit["inventory"]),
                "Seed scan does not match the preserved workspace or found source-only seed references.")
        verify_nested = bind(seed_coverage.inspect, dict(seed_coverage.inspect.__globals__,
                BLOCKS=blocks, MANIFESTS=MAN, ROOT=ROOT, RUNS=RUNS, OWNER=OWNER, OUT=nested, seal=seal))
        verify_nested()
        selected = list(range(BLOCK["start"], BLOCK["start"] + BLOCK["capacity"]))
        require(audit["global_history"] == "unverified" and
                audit["candidates"]["validation"]["local_status"] == "no_local_collision_found", "Seed audit failed.")
        seal(MAN / "validation_seed_manifest.json", dict(status="PASS", seeds=selected, known_local_overlap=0,
             shared_across_cells=True, role="bounded_validation_only", global_history="unverified",
             scanned_files=len(actual), local_coverage_gaps=len(audit["coverage_gaps"]),
             nested_manifests=read(nested)["files_checked"], entry_inventory_sha256=sha(baseline),
             local_evidence_sha256=sha(scan_path), nested_evidence_sha256=sha(nested), sealed_at=now()))
    print("[seed] Eight fresh diagnostic identities sealed for use in all validation cells")


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and select sources or seeds.")
    {"sources": sources, "seeds": seeds}[sys.argv[1]]()
