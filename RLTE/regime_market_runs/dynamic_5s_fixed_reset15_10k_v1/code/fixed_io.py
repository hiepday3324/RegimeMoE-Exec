
"""Experiment-only paths and the established scientific and Git provenance policies."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
MANIFESTS = OWNER/"manifests"
DIAG = OWNER/"diagnostics"
AUDIT = RUNS/"reset_15s_vs_5s_root_cause_audit_v1"
sys.path.insert(1, str(AUDIT/"code"))
import audit_reset_io as old
import binary_io as binary

read, sha, require, bind, now, verified = old.read, old.sha, old.require, old.bind, old.now, old.verified
BENCHMARK, TRAINING, ORACLES = binary.BENCHMARK, binary.TRAINING, binary.ORACLES
BINARY, FAILURE = old.BINARY, old.AUDIT60
CELLS, SCHEDULES, BATCH = binary.CELLS, binary.SCHEDULES, binary.BATCH
NEW=("Hybrid-FixedReset","Binary-Immediate-FixedReset")
CONTROLS=("G","Hybrid-5s","Binary-Immediate","Oracle-Hysteresis","Oracle-Immediate")
POLICIES=(*CONTROLS,*NEW)
CONTRASTS=((5,1),(6,2),(5,0),(6,0),(4,6),(3,5))
BOOTSTRAPS=20000
BOOT_SEED=85121157
TOTAL=120000
PER_CELL=10000
WORKERS=8
PROTOCOL=OWNER/"protocol.json"
SEEDS=MANIFESTS/"seed_manifest.json"
MODELS=MANIFESTS/"model_identity_manifest.json"
PREFLIGHT=MANIFESTS/"preflight.json"
CODE_ID=MANIFESTS/"implementation_identity.json"

seal = bind(old.seal, dict(old.seal.__globals__, OWNER=OWNER))
inventory = bind(old.inventory, dict(old.inventory.__globals__, OWNER=OWNER))
scoped = dict(old.scoped, OWNER=OWNER, MANIFESTS=MANIFESTS, inventory=inventory, seal=seal)
for name in ("git_state","git_evidence","audit_git"):
    scoped[name] = bind(old.scoped[name], scoped)
scientific = bind(old.scientific, dict(old.scientific.__globals__, MANIFESTS=MANIFESTS, inventory=inventory, seal=seal))
provenance = bind(old.provenance, dict(old.provenance.__globals__, MANIFESTS=MANIFESTS, inventory=inventory,
                                      seal=seal, audit_git=scoped["audit_git"]))

if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use python -B fixed_io.py with one stage.")
    family, stage = sys.argv[1].split("-", 1)
    {"scientific":scientific,"git":provenance}[family](stage)
