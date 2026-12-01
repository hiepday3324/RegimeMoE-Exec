"""Stationary benchmark scope and the inherited strict preservation gates."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
FINAL = RUNS / "dynamic_dual_clock_final_10k_v1"
PILOT = RUNS / "dynamic_dual_clock_pilot_v1"
MAN = OWNER / "manifests"
DIAG = OWNER / "diagnostics"
STATS = OWNER / "statistics"
FIG = OWNER / "figures"

sys.path.insert(1, str(FINAL / "code"))
import df_io as previous

read, sha, require, bind, now, verified = (previous.read, previous.sha, previous.require,
                                          previous.bind, previous.now, previous.verified)
seal = bind(previous.seal, dict(previous.seal.__globals__, OWNER=OWNER))
inventory = bind(previous.inventory, dict(previous.inventory.__globals__, OWNER=OWNER))
scoped = dict(previous.scoped, OWNER=OWNER, MANIFESTS=MAN, inventory=inventory, seal=seal)
for name in ("git_state", "git_evidence", "audit_git"):
    scoped[name] = bind(previous.scoped[name], scoped)
scientific = bind(previous.scientific, dict(previous.scientific.__globals__, MANIFESTS=MAN,
                                            inventory=inventory, seal=seal))
provenance = bind(previous.provenance, dict(previous.provenance.__globals__, MANIFESTS=MAN,
                                            inventory=inventory, seal=seal, audit_git=scoped["audit_git"]))

LOTS = (20, 60)
DUAL = previous.DUAL
BASELINES = ("G", "F", "A", "Static-Old", "Hybrid-Temporal")
POLICIES = (*BASELINES, DUAL)
SCENARIO = "stationary"
MATCHES = 10_000
BATCH = 100
TOTAL = 20_000
BOOTSTRAPS = 20_000
BOOT_SEED = 291408503
SMOKE_N = 4
CLOCK, HORIZON, WORKERS = previous.CLOCK, previous.HORIZON, previous.WORKERS
SOURCES = MAN / "verified_sources.json"
SEEDS = MAN / "seed_manifest.json"
REGISTRY = MAN / "statistical_registration.json"
CONFIG = MAN / "configuration_manifest.json"
MODELS = MAN / "frozen_model_identity.json"
PREFLIGHT = MAN / "preflight_results.json"
PROTOCOL = OWNER / "protocol.json"
NATIVE = MAN / "native_complete.json"
ANALYSIS = MAN / "analysis_complete.json"
INTEGRITY = MAN / "integrity_audit.json"
COMPLETE = OWNER / "complete.json"


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and select an integrity stage.")
    family, stage = sys.argv[1].split("-", 1)
    {"scientific": scientific, "git": provenance}[family](stage)
