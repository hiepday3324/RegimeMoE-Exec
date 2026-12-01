
"""Paths, immutable artifact helpers, and the established scoped Git provenance checks."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
MANIFESTS = OWNER / "manifests"
TABLES = OWNER / "tables"
DIAG = OWNER / "diagnostics"
sys.path.insert(1, str(RUNS / "strategic60_binary_immediate_failure_audit_v1" / "code"))
import audit60_io as prior

read, now, sha, require, verified, bind = prior.read, prior.now, prior.sha, prior.require, prior.verified, prior.bind
BENCHMARK, TRAINING, BINARY = prior.BENCHMARK, prior.TRAINING, prior.BINARY
PILOT15 = RUNS / "dynamic_strategic_phase2a_pilot_v1"
PILOT5 = RUNS / "dynamic_strategic_phase2a_5s_pilot_v1"
PHASE4A = RUNS / "strategic20_phase4a_causal_feasibility_v1"
CLASS60 = RUNS / "strategic60_causal_selector_classifier_v1"
AUDIT60 = RUNS / "strategic60_binary_immediate_failure_audit_v1"
seal = bind(prior.seal, dict(prior.seal.__globals__, OWNER=OWNER))
inventory = bind(prior.inventory, dict(prior.inventory.__globals__, OWNER=OWNER))
scoped = dict(prior.ns, OWNER=OWNER, MANIFESTS=MANIFESTS, inventory=inventory, seal=seal)
for name in ("git_state", "audit_git"):
    scoped[name] = bind(prior.ns[name], scoped)
scoped["git_evidence"] = bind(prior._evidence, scoped)
scientific = bind(prior._science, dict(prior._science.__globals__, MANIFESTS=MANIFESTS, inventory=inventory, seal=seal))
provenance = bind(prior._provenance, dict(prior._provenance.__globals__, MANIFESTS=MANIFESTS, inventory=inventory,
                                       seal=seal, audit_git=scoped["audit_git"]))

if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B with an explicit stage.")
    family, stage = sys.argv[1].split("-", 1)
    if family == "scientific":
        scientific(stage)
    elif family == "git":
        provenance(stage)
    else:
        raise ValueError(f"Unknown integrity stage {family}")
