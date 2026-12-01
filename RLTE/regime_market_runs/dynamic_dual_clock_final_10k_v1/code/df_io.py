"""Study scope, isolated ownership and the inherited exact preservation gates."""
from pathlib import Path
import sys

OWNER=Path(__file__).resolve().parents[1]
RUNS=OWNER.parent
ROOT=RUNS.parent
PILOT=RUNS/"dynamic_dual_clock_pilot_v1"
MAN=OWNER/"manifests"
DIAG=OWNER/"diagnostics"
STATS=OWNER/"statistics"
FIG=OWNER/"figures"
sys.path.insert(1,str(PILOT/"code"))
import dc_io as pilot

read,sha,require,bind,now,verified=(pilot.read,pilot.sha,pilot.require,pilot.bind,pilot.now,pilot.verified)
seal=bind(pilot.seal,dict(pilot.seal.__globals__,OWNER=OWNER))
inventory=bind(pilot.inventory,dict(pilot.inventory.__globals__,OWNER=OWNER))
scoped=dict(pilot.scoped,OWNER=OWNER,MANIFESTS=MAN,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git"):
    scoped[name]=bind(pilot.scoped[name],scoped)
scientific=bind(pilot.scientific,dict(pilot.scientific.__globals__,MANIFESTS=MAN,inventory=inventory,seal=seal))
provenance=bind(pilot.provenance,dict(pilot.provenance.__globals__,MANIFESTS=MAN,inventory=inventory,seal=seal,
                                       audit_git=scoped["audit_git"]))
LOTS=pilot.LOTS
SCENARIOS=pilot.SCENARIOS
HORIZON,WARMUP,CADENCE,WORKERS=pilot.HORIZON,pilot.WARMUP,pilot.CADENCE,pilot.WORKERS
CLOCK=15
TEMPORAL_INPUT=5
P=G,F,A,DUAL,O=("G15","F15","A15","DualClock MoE","Oracle15")
PRACTICAL=(DUAL,)
COMPARE=((DUAL,G),(DUAL,F),(DUAL,A),(O,DUAL),(O,G))
MATCHES=10000
BATCH=100
BOOTSTRAPS=20000
BOOT_SEED=39488115
SMOKE_N=4
BLOCKS={"evaluation":{"start":4255700000,"capacity":MATCHES},
        "smoke":{"start":4255710000,"capacity":SMOKE_N}}
CELLS=tuple((lot,sc) for lot in LOTS for sc in SCENARIOS)
TOTAL=len(CELLS)*len(P)*MATCHES
SEEDS=MAN/"seed_manifest.json"
SEED_AUDIT=MAN/"seed_provenance.json"
NESTED=MAN/"nested_seed_manifest_check.json"
SOURCE=MAN/"source_archives.json"
REGISTRY=MAN/"statistical_registration.json"
MODELS=MAN/"frozen_model_identity.json"
CONFIG=MAN/"configuration_manifest.json"
PREFLIGHT=MAN/"preflight_results.json"
PROTOCOL=OWNER/"protocol.json"
NATIVE=MAN/"native_complete.json"
ANALYSIS=MAN/"analysis_complete.json"
INTEGRITY=MAN/"integrity_audit.json"

if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B with an integrity stage.")
    family,stage=sys.argv[1].split("-",1)
    {"scientific":scientific,"git":provenance}[family](stage)

