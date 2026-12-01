"""Paths and the sealed workspace integrity policy for the isolated pilot."""
from pathlib import Path
import sys

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
MANIFESTS = OWNER / "manifests"
DIAG = OWNER / "diagnostics"
STATS = OWNER / "statistics"
FIXED = RUNS / "dynamic_5s_fixed_reset15_10k_v1"
sys.path.insert(1, str(FIXED / "code"))
import fixed_io as baseline

read, sha, require, bind, now, verified = (baseline.read, baseline.sha, baseline.require,
                                           baseline.bind, baseline.now, baseline.verified)
seal = bind(baseline.seal, dict(baseline.seal.__globals__, OWNER=OWNER))
inventory = bind(baseline.inventory, dict(baseline.inventory.__globals__, OWNER=OWNER))
scoped = dict(baseline.scoped, OWNER=OWNER, MANIFESTS=MANIFESTS, inventory=inventory, seal=seal)
for name in ("git_state", "git_evidence", "audit_git"):
    scoped[name] = bind(baseline.scoped[name], scoped)
scientific = bind(baseline.scientific, dict(baseline.scientific.__globals__,
                 MANIFESTS=MANIFESTS, inventory=inventory, seal=seal))
provenance = bind(baseline.provenance, dict(baseline.provenance.__globals__,
                 MANIFESTS=MANIFESTS, inventory=inventory, seal=seal, audit_git=scoped["audit_git"]))

SCENARIOS = {
    "S1": (150, (75,)), "S2": (150, (45, 90)), "S3": (150, (30, 66, 102)),
    "S4": (150, (36, 111)), "S5": (150, (36, 75, 114)),
    "S6": (225, (111,)), "S7": (225, (54, 111, 168)),
    "S8": (300, (150,)), "S9": (300, (75, 150, 225)),
}
LOTS = (20, 60)
CELLS = tuple((lots, scenario) for lots in LOTS for scenario in SCENARIOS)
HYBRID, BINARY = baseline.NEW
ORACLE = "Oracle-Immediate"
POLICIES = ("G", "F", "A", HYBRID, BINARY, ORACLE)
CONTRASTS = ((5, 0), (4, 0), (3, 0), (5, 4), (4, 1), (4, 2), (5, 1), (5, 2))
PERSISTENCE_PAIRS = (("S4", "S2"), ("S5", "S3"), ("S5", "S4"), ("S6", "S1"), ("S8", "S6"),
                     ("S8", "S1"), ("S7", "S5"), ("S9", "S7"), ("S9", "S5"))
INTERVAL = 5
WARMUP = 15
STRATEGIC_INTERVAL = 3
WORKERS = 8
MATCHES = 256
BATCH = 64
BOOTSTRAPS = 20000
BOOT_SEED = 24711351
TOTAL = len(CELLS) * MATCHES * len(POLICIES)
BLOCKS = {"pilot_common": {"start": 4255400000, "capacity": MATCHES},
          "smoke_common": {"start": 4255410000, "capacity": 4}}
SEED_AUDIT = MANIFESTS / "seed_provenance.json"
SEEDS = MANIFESTS / "pilot_seed_manifest.json"
SOURCES = MANIFESTS / "verified_sources.json"
MODELS = MANIFESTS / "frozen_model_identity_manifest.json"
CONFIG = MANIFESTS / "stationary_dynamic_config_comparison.json"
HORIZON = MANIFESTS / "horizon_compatibility_audit.json"
MATRIX = MANIFESTS / "scenario_matrix.json"
PREFLIGHT = MANIFESTS / "preflight.json"
PROTOCOL = OWNER / "protocol.json"

if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv) == 2, "Use Python -B and specify an integrity stage.")
    family, stage = sys.argv[1].split("-", 1)
    {"scientific": scientific, "git": provenance}[family](stage)

