"""Owned paths and the established scientific and scoped Git integrity checks."""
from pathlib import Path
import sys

OWNER=Path(__file__).resolve().parents[1]
RUNS=OWNER.parent
ROOT=RUNS.parent
MANIFESTS=OWNER/"manifests"
DIAG=OWNER/"diagnostics"
STATS=OWNER/"statistics"
PILOT=RUNS/"dynamic_horizon_persistence_pilot_v1"
sys.path.insert(1,str(PILOT/"code"))
import pilot_io as earlier

read,sha,require,bind,now,verified=earlier.read,earlier.sha,earlier.require,earlier.bind,earlier.now,earlier.verified
seal=bind(earlier.seal,dict(earlier.seal.__globals__,OWNER=OWNER))
inventory=bind(earlier.inventory,dict(earlier.inventory.__globals__,OWNER=OWNER))
scope=dict(earlier.scoped,OWNER=OWNER,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git"):
    scope[name]=bind(earlier.scoped[name],scope)
scientific=bind(earlier.scientific,dict(earlier.scientific.__globals__,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal))
provenance=bind(earlier.provenance,dict(earlier.provenance.__globals__,MANIFESTS=MANIFESTS,inventory=inventory,
                                      seal=seal,audit_git=scope["audit_git"]))

LOTS=(20,60)
ORACLE="Oracle-Immediate"
POLICIES=("G","F","A",ORACLE)
CONDITIONS={
    "E1": (15,False,15), "E2": (5,False,5),
    "E3": (15,True,15), "E4": (5,True,5),
    "E5": (5,False,15), "E6": (5,True,15),
}
PARITY_CONDITIONS={"P15":(15,False,15),"P5":(5,False,5)}
HORIZON=150
WARMUP=15
REVERSAL=75
STRATEGIC=3
WORKERS=8
MARKET_END=135
MATCHES=512
BATCH=64
BOOTSTRAPS=20000
BOOT_SEED=178630503
BLOCKS={"evaluation":{"start":4255500000,"capacity":MATCHES},
        "smoke":{"start":4255510000,"capacity":4},
        "market_only":{"start":4255520000,"capacity":64}}
EFFECTS={
    "E2−E1":(-1,1,0,0,0,0),
    "E3−E1":(-1,0,1,0,0,0),
    "E4−E3":(0,0,-1,1,0,0),
    "E4−E2":(0,-1,0,1,0,0),
    "E4−E1":(-1,0,0,1,0,0),
    "interaction":(1,-1,-1,1,0,0),
    "E5−E2":(0,-1,0,0,1,0),
    "E6−E4":(0,0,0,-1,0,1),
    "E5−E1":(-1,0,0,0,1,0),
    "E6−E3":(0,0,-1,0,0,1),
}
SEEDS=MANIFESTS/"seed_manifest.json"
SOURCES=MANIFESTS/"verified_archives.json"
CONFIG=MANIFESTS/"configuration_difference_audit.json"
REWARD=MANIFESTS/"native_reward_formula_audit.json"
MODELS=MANIFESTS/"frozen_model_identity_manifest.json"
PARITY=MANIFESTS/"stationary_dynamic_parity.json"
PREFLIGHT=MANIFESTS/"preflight.json"
PROTOCOL=OWNER/"protocol.json"
ANALYSIS=MANIFESTS/"analysis_complete.json"
TOTAL=2*len(CONDITIONS)*len(POLICIES)*MATCHES

if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B with one integrity stage.")
    family,stage=sys.argv[1].split("-",1)
    {"scientific":scientific,"git":provenance}[family](stage)

