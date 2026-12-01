
"""Authenticate the prior work, lock the experiment and allocate disjoint seeds."""
from pathlib import Path
import sys

from pov_integrity import MAN, OWNER, REPO, ROOT, RUNS, SEALED, bind, now, read, require, seal, sha

SL_TWAP_SHA = "04937bea7989ec676fa78854b1b951ed4cdf99ee5f6da2cdd43a0065fd5348f4"
BLOCKS = {"validation": {"start": 4255900000, "capacity": 8},
          "development": {"start": 4256000000, "capacity": 128}}
RATES = (5,10,15,20,30,40)
SCENARIOS = {"Stationary": [], "S1":[75], "S4":[36,111], "S5":[36,75,114]}
SCORE = "Maximize the equally weighted mean of the four native mean rewards for each inventory."
TIE = "Select the lower total-volume participation rate if scores tie exactly."
BEFORE = MAN / "scientific_before.json"


def sources():
    entry = read(BEFORE)["files"]

    def pinned(path, digest):
        relative = path.relative_to(REPO).as_posix()
        require(entry.get(relative)==digest, f"Entry SHA-256 does not match the sealed source: {relative}")
        return digest

    pinned(SEALED/"complete.json",SL_TWAP_SHA)
    require(sha(SEALED/"complete.json")==SL_TWAP_SHA, "The SL/TWAP completion receipt changed.")
    receipt = read(SEALED/"complete.json")
    require(receipt["status"]=="complete" and receipt["integrity"]=="PASS"
            and receipt["independent_readback"]=="PASS" and receipt["sealed_stationary_dynamic_controls_reusable"]
            and all(text=="READY FOR MATCHED-SEED EVALUATION" for text in receipt["readiness"].values()),
            "The sealed adapter's readiness or integrity record is incomplete.")
    for relative,digest in receipt["artifacts_sha256"].items():
        path = SEALED/relative
        require(path.resolve().is_relative_to(SEALED), "Out-of-owner artifact in the adapter receipt.")
        pinned(path,digest)
    evidence = read(SEALED/"manifests/source_identity.json")
    feasibility = RUNS/"external_baseline_feasibility_audit_v1"
    pinned(feasibility/"REPORT.md",evidence["feasibility_report_sha256"])
    for relative,digest in evidence["feasibility_evidence_sha256"].items():
        pinned(feasibility/"evidence"/relative,digest)
    for relative,digest in evidence["original_native_files"].items():
        pinned(ROOT/relative,digest)
    for group in evidence["frozen_inputs"].values():
        for relative in group["paths"]:
            pinned(REPO/relative,group["sha256"])

    for kind,control in evidence["archived_controls"].items():
        owner = RUNS/control["owner"]
        pinned(owner/"complete.json",control["receipt_sha256"])
        for relative,digest in control["verified_artifacts"].items():
            pinned(owner/relative,digest)
        closed = read(owner/"complete.json")
        require(closed["status"]=="complete" and closed.get("main_episodes",closed.get("native_episodes"))
                ==control["archived_episodes"], f"Invalid sealed cohort: {kind}")
        if kind != "Dynamic final":
            market = read(owner/"config.json")["market"]
            require((market["market"],market["execution_direction"],market["terminal_time"],
                     market["time_delta"],market["forced_direction"])==("strategic","sell",150,15,None),
                    "Original Stationary market differs.")

    previous = read(SEALED/"manifests/configuration_manifest.json")
    final = read(RUNS/"dynamic_dual_clock_final_10k_v1"/"manifests/configuration_manifest.json")
    require(previous["scenarios"]==SCENARIOS and previous["native_pressure"]==final["native_pressure"]
            and (previous["warmup_s"],previous["horizon_s"],previous["execution_grid_s"],
                 previous["observation_grid_s"],previous["lots"],previous["direction"])==(15,150,15,15,[20,60],"SELL"),
            "The live benchmark clocks or sealed market scenarios differ.")
    pressure = previous["native_pressure"]
    require((pressure["strategic_market_lots"],pressure["strategic_limit_lots"],pressure["strategic_cadence_s"],
             pressure["strategic_forced_direction"])==(1,2,3,None),"The sealed StrategicAgent settings differ.")
    seal(MAN/"source_identity.json",dict(status="PASS",sl_twap_receipt_sha256=SL_TWAP_SHA,
         authenticated_adapter_artifacts=receipt["artifacts_sha256"],reference=evidence,
         preexisting_complete_receipts={p:h for p,h in entry.items()
                 if p.startswith("RLTE/regime_market_runs/") and p.rsplit("/",1)[-1]=="complete.json"},
         preexisting_run_owners=sorted({p.split("/")[2] for p in entry if p.startswith("RLTE/regime_market_runs/")}),
         checked_at=now()))
    seal(MAN/"configuration_manifest.json",dict(status="LOCKED",direction="SELL",lots=[20,60],scenarios=SCENARIOS,
         horizon_s=150,warmup_s=15,decision_grid_s=15,observation_grid_s=15,native_pressure=pressure,
         calibration_total_volume_percent=list(RATES),selection=SCORE,tie_break=TIE,native_reward=True,
         development_seeds_per_cell=128,development_episodes=6144,validation_cap=512,validation_planned_starts=320,
         validation_total_volume_percent=[5,40],validation_seeds_per_cell=8,calibration_workers=8,
         ledger="Cumulative realized lots since t=0 with neither leg owned by POV. At each decision use only already processed fills.",
         rounding="Floor the exact rational cumulative target once, then subtract realized parent fills.",
         initialization="Unforced seeded regime. Warmup fills excluded. Native reference bid set at t=0 with no order.",
         child_order="Native SELL market order for a positive deficit. No passive orders.",
         liquidation="Native residual SELL market order at t=150 if any inventory remains.",locked_at=now()))
    print(f"[input] Verified {len(receipt['artifacts_sha256'])} sealed adapter artifacts, "
          f"{len(evidence['frozen_inputs'])} frozen identities and the Stationary/Dynamic control manifests",flush=True)


def seeds():
    sys.path.insert(0,str(ROOT))
    sys.path.insert(1,str(RUNS/"stationary_dynamic_reward_root_cause_audit_v1"/"code"))
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit
    import seed_coverage

    entry = read(BEFORE)["files"]
    skipped = {".git","__pycache__",".venv","node_modules"}
    expected = {p:h for p,h in entry.items() if not set(Path(p).parts)&skipped}
    scan = MAN/"seed_provenance.json"
    nested = MAN/"nested_seed_coverage.json"
    with native.allocation_locks():
        print("[seeds] Checking both proposed cohorts against the full protected local history",flush=True)
        audit = audit_seed_history([REPO],BLOCKS,exclude=[OWNER])
        seal(scan,audit)
        require_clean_audit(audit)
        actual = {Path(row["path"]).relative_to(REPO).as_posix():row["sha256"] for row in audit["inventory"]}
        require(actual==expected and len(actual)==len(audit["inventory"]) and not audit["source_references"]
                and audit["global_history"]=="unverified", "Seed audit did not cover the same protected inventory.")
        supplemental = bind(seed_coverage.inspect,dict(seed_coverage.inspect.__globals__,
               BLOCKS=BLOCKS,MANIFESTS=MAN,ROOT=ROOT,RUNS=RUNS,OWNER=OWNER,OUT=nested,seal=seal))
        supplemental()
        allocated = set()
        for role,block in BLOCKS.items():
            selected = list(range(block["start"],block["start"]+block["capacity"]))
            require(not allocated.intersection(selected) and
                    audit["candidates"][role]["local_status"]=="no_local_collision_found", "Seed cohorts overlap.")
            allocated.update(selected)
            seal(MAN/f"{role}_seed_manifest.json",dict(status="PASS", role=role,seeds=selected,known_local_overlap=0,
                shared_across_inventories_scenarios_and_rates=True,global_history="unverified",checked_at=now(),
                scanned_files=len(actual),coverage_gaps=len(audit["coverage_gaps"]),
                nested_historical_manifests=read(nested)["files_checked"],scientific_entry_sha256=sha(BEFORE),
                reservation_scan_sha256=sha(scan),nested_manifest_scan_sha256=sha(nested)))
    print("[seeds] Sealed eight validation seeds and 128 separate development seeds",flush=True)


def guard_runtime_sources():
    identity = read(MAN/"source_identity.json")
    require(sha(SEALED/"complete.json")==SL_TWAP_SHA, "The sealed compatibility receipt changed.")
    for relative,digest in identity["authenticated_adapter_artifacts"].items():
        if relative.startswith("src/"):
            require(sha(SEALED/relative)==digest, f"The sealed adapter runtime changed: {relative}")
    for relative,digest in identity["reference"]["original_native_files"].items():
        require(sha(ROOT/relative)==digest, f"The native execution environment changed: {relative}")


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and select sources or seeds.")
    {"sources":sources,"seeds":seeds}[sys.argv[1]]()
