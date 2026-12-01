"""Read-only evidence collection and inherited scientific/Git preservation checks."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
EVIDENCE = OWNER / "evidence"
RUNS = OWNER.parent
RLTE = RUNS.parent
REPO = RLTE.parent
STATIONARY = RUNS / "stationary_dual_clock_final_10k_v1"
sys.path.insert(1, str(STATIONARY / "code"))

import st_io as earlier

read, sha, bind, require, now, verified = (earlier.read, earlier.sha, earlier.bind, earlier.require, earlier.now, earlier.verified)
seal = bind(earlier.seal, dict(earlier.seal.__globals__, OWNER=OWNER))
inventory = bind(earlier.inventory, dict(earlier.inventory.__globals__, OWNER=OWNER))
scope = dict(earlier.scoped, OWNER=OWNER, MANIFESTS=EVIDENCE, inventory=inventory, seal=seal)
for name in ("git_state", "git_evidence", "audit_git"):
    scope[name] = bind(earlier.scoped[name], scope)
scientific = bind(earlier.scientific, dict(earlier.scientific.__globals__, MANIFESTS=EVIDENCE, inventory=inventory, seal=seal))
provenance = bind(earlier.provenance, dict(earlier.provenance.__globals__, MANIFESTS=EVIDENCE, inventory=inventory, seal=seal,
                                         audit_git=scope["audit_git"]))


def summarize():
    before = EVIDENCE / "scientific_before.json"
    source = EVIDENCE / "git_before.json"
    after = EVIDENCE / "scientific_after.json"
    git_after = EVIDENCE / "git_provenance_after.json"
    b, a, p, g = (read(x) for x in (before, after, EVIDENCE / "git_provenance_start.json", git_after))
    require(a["status"] == g["status"] == "PASS" and g["strict_git_fsck"] == "PASS"
            and a["baseline_sha256"] == sha(before) and g["baseline_sha256"] == sha(source)
            and len(b["files"]) == a["files"]
            and not any(changed for group in a["changes"].values() for changed in group.values())
            and p["state"] == g["state"], "The audit did not preserve scientific or Git state.")
    state = g["state"]
    seal(EVIDENCE / "integrity.json", dict(status="PASS", protected_scientific_files=a["files"],
        head=state["head"], branch=state["branch"], index_sha256=state["index_sha256"],
        protected_worktree_status=state["status"], git_paths_compared=g["files_compared"],
        snapshot_ref_exceptions=g["snapshot_ref_audit"], new_git_objects=g["new_objects"],
        scientific_baseline_sha256=sha(before), scientific_result_sha256=sha(after),
        git_baseline_sha256=sha(source), git_result_sha256=sha(git_after), checked_at=now(),
        activity=dict(simulator_episodes=0, training_runs=0, new_baseline_implementations=0)))
    print(f"[integrity] {a['files']:,} protected scientific files and {g['files_compared']:,} Git paths verified", flush=True)


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and specify one audit stage.")
    if sys.argv[1] == "summarize":
        summarize()
    else:
        group, stage = sys.argv[1].split("-", 1)
        {"scientific": scientific, "git": provenance}[group](stage)
