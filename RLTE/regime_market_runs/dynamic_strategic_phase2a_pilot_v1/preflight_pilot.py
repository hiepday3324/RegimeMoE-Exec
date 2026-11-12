
"""Read-only Phase 1 dependency verification and pilot seed allocation."""
from pathlib import Path
import os
import sys
import traceback

OWNER = Path(__file__).resolve().parent
ROOT = OWNER.parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_dynamic_strategic as phase1
import evaluate_regime_moe_specialists_v2 as seed_auditor

c = phase1.c
require = phase1.require
PARENT = phase1.RUNS / "dynamic_strategic_phase1_validation_retry_v3"
PARENT_SHA256 = "33a2be97f30864b2c2dac28fafc97cd1e9292f373afa5e275464e092be2135c8"
PILOT_CELLS = tuple((lots, scenario) for lots in (20, 60) for scenario in ("one", "two", "three"))
MATCHED_PER_CELL = 256


def verify_parent():
    path = PARENT / "complete.json"
    require(phase1.stable_sha(path) == PARENT_SHA256, "Phase 1 completion receipt differs")
    done = c.read_sealed(path)
    require(done["status"] == "PASS" and done["phase2_technical_go"] is True
            and done["phase2_run"] is False and done["native_episodes"] == 200,
            "Phase 1 receipt does not approve this pilot")
    for name, digest in done["artifact_sha256"].items():
        require(phase1.stable_sha(c.inside(PARENT, name)) == digest, f"Phase 1 artifact changed: {name}")
    for name in ("native_validation", "stationary_parity", "dynamic_smoke_results", "replay_verification",
                 "frozen_model_verification", "integrity_verification"):
        require(c.read_sealed(PARENT / (name + ".json"))["status"] == "PASS", f"Phase 1 gate failed: {name}")
    source = phase1.source_identity()
    phase1.exact(c.read_sealed(PARENT / "source_identity.json"), source, "Phase 1 source identity changed")
    refs = phase1.verify_references()
    identity = c.read_sealed(PARENT / "frozen_model_identity.json")
    phase1.exact(identity["reference_receipts"], refs, "Historical benchmark references differ")
    return dict(phase1_owner=str(PARENT), phase1_complete_sha256=PARENT_SHA256,
                phase1_artifact_sha256=done["artifact_sha256"], source=source, reference_receipts=refs,
                frozen_policy_identity=identity,
                frozen_state_sha256=c.read_sealed(PARENT / "frozen_model_verification.json")["after"])


def main():
    stage = "phase1_dependency"
    try:
        require(OWNER == phase1.RUNS / "dynamic_strategic_phase2a_pilot_v1", "Unexpected pilot owner")
        require(sys.dont_write_bytecode and Path(os.environ["TMPDIR"]).resolve() == OWNER,
                "Use -B and TMPDIR inside the pilot owner")
        with phase1.allocation_locks():
            dependency = verify_parent()
            c.write_json(OWNER / "input_identity.json", dependency, sealed=True)
            print("[preflight] Phase 1 completion, sources, and historical receipts verified", flush=True)
            stage = "seed_preflight"
            # Only these six 256-seed pilot blocks are proposed or reserved.
            blocks = {f"{lots}/{scenario}": dict(start=3701200000 + i * 10000, capacity=MATCHED_PER_CELL)
                      for i, (lots, scenario) in enumerate(PILOT_CELLS)}
            print(f"[preflight] Auditing six pilot-only blocks against repository seed history", flush=True)
            audit = seed_auditor.audit_seed_history([phase1.REPO], blocks, exclude=[OWNER])
            c.write_json(OWNER / "seed_provenance.json", audit, sealed=True)
            seed_auditor.require_clean_audit(audit)
            baseline = c.read_json(OWNER / "scientific_inventory_before.json")
            expected = {name for name in baseline["files"] if not
                        set(Path(name).parts).intersection((".git", "__pycache__", ".venv", "node_modules"))}
            scanned = {}
            for item in audit["inventory"]:
                name = Path(item["path"]).relative_to(phase1.REPO).as_posix()
                require(name not in scanned and baseline["files"].get(name) == item["sha256"],
                        f"Historical file changed during seed preflight: {name}")
                scanned[name] = item["sha256"]
            require(set(scanned) == expected, "Seed audit missed or added protected repository paths")
            require(audit["global_history"] == "unverified" and not audit["machine_certifies_globally_unseen"],
                    "Unexpected seed-history scope")
            require(not audit["source_references"], "Proposed pilot seed referenced by a historical source")
            allocation = {}
            for name, block in blocks.items():
                expected_candidate = dict(seed_start=block["start"], seed_end=block["start"] + MATCHED_PER_CELL - 1,
                    capacity=MATCHED_PER_CELL, overlaps=[], local_status="no_local_collision_found")
                require(audit["candidates"][name] == expected_candidate, f"Unverified pilot cell {name}")
                allocation[name] = dict(**block, count=MATCHED_PER_CELL,
                    seeds=list(range(block["start"], block["start"] + MATCHED_PER_CELL)))
            seeds = [seed for row in allocation.values() for seed in row["seeds"]]
            require(len(seeds) == len(set(seeds)) == 1536, "Pilot cells share seeds")
            manifest = dict(schema="dynamic_strategic_phase2a_pilot_seeds_v1", owner=OWNER.name,
                purpose="phase2a_pilot_only", seed_blocks=allocation, global_history="unverified",
                local_status="no_local_collision_found", audited_files=len(scanned),
                coverage_gap_count=len(audit["coverage_gaps"]), final_evaluation_seed_roles=[],
                provenance_sha256=phase1.stable_sha(OWNER / "seed_provenance.json"))
            c.write_json(OWNER / "seed_manifest.json", manifest, sealed=True)
            print(f"[preflight] Reserved {len(seeds)} pilot seeds only; {len(scanned)} files and "
                  f"{len(audit['coverage_gaps'])} coverage gaps audited", flush=True)
    except BaseException as exc:
        c.write_json(OWNER / "preflight_failure.json", dict(status="NO-GO", stage=stage, error=str(exc),
            traceback=traceback.format_exc(), native_episodes=0), sealed=True)
        raise


if __name__ == "__main__":
    main()
