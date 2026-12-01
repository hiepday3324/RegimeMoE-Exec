"""Isolated paths, fixed trial design and inherited preservation rules."""
from pathlib import Path
import sys

OWNER=Path(__file__).resolve().parents[1]
RUNS=OWNER.parent
ROOT=RUNS.parent
MANIFESTS=OWNER/"manifests"
DIAG=OWNER/"diagnostics"
STATS=OWNER/"statistics"
ROOT_CAUSE=RUNS/"stationary_dynamic_reward_root_cause_audit_v1"
HORIZON_PILOT=RUNS/"dynamic_horizon_persistence_pilot_v1"
FIXED=RUNS/"dynamic_5s_fixed_reset15_10k_v1"
TRAINING=RUNS/"regime_classifier_5s_v1"
sys.path.insert(1,str(ROOT_CAUSE/"code"))
import audit_io as previous

read,sha,require,bind,now,verified=(previous.read,previous.sha,previous.require,previous.bind,previous.now,previous.verified)
seal=bind(previous.seal,dict(previous.seal.__globals__,OWNER=OWNER))
inventory=bind(previous.inventory,dict(previous.inventory.__globals__,OWNER=OWNER))
scoped=dict(previous.scope,OWNER=OWNER,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git"):
    scoped[name]=bind(previous.scope[name],scoped)
scientific=bind(previous.scientific,dict(previous.scientific.__globals__,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal))
provenance=bind(previous.provenance,dict(previous.provenance.__globals__,MANIFESTS=MANIFESTS,inventory=inventory,
                                        seal=seal,audit_git=scoped["audit_git"]))

LOTS=(20,60)
SCENARIOS={"S1":(75,),"S4":(36,111),"S5":(36,75,114)}
POLICIES=("G15","Oracle15","Binary15","G5","Oracle5","Binary5-FixedReset","Binary-DualClock")
G15,O15,B15,G5,O5,B5,DUAL=POLICIES
PRACTICAL=(B15,B5,DUAL)
ORACLES=(O15,O5)
CLOCK={G15:15,O15:15,B15:15,G5:5,O5:5,B5:5,DUAL:15}
RECOGNITION={B15:15,B5:5,DUAL:5}
COMPARE=((B15,G15),(B5,G5),(DUAL,G15),(DUAL,B15),(DUAL,B5),(O15,G15),(O5,G5),(O15,DUAL),(O15,B15))
HORIZON=150
WARMUP=15
CADENCE=3
WORKERS=8
MATCHES=256
BATCH=32
BOOTSTRAPS=20000
BOOT_SEED=184308797
TOTAL=len(LOTS)*len(SCENARIOS)*len(POLICIES)*MATCHES
BLOCKS={"evaluation":{"start":4255600000,"capacity":MATCHES},"smoke":{"start":4255610000,"capacity":4}}
SEEDS=MANIFESTS/"seed_manifest.json"
SEED_AUDIT=MANIFESTS/"seed_provenance.json"
NESTED=MANIFESTS/"nested_seed_manifest_check.json"
SOURCE=MANIFESTS/"source_archives.json"
REGISTRY=MANIFESTS/"statistical_registration.json"
MODELS=DIAG/"frozen_model_identity.json"
TIMING=DIAG/"dual_clock_timing.json"
PARITY=DIAG/"observation_side_effect_parity.json"
CONFIG=DIAG/"market_configuration.json"
PREFLIGHT=MANIFESTS/"preflight.json"
PROTOCOL=OWNER/"protocol.json"
NATIVE_COMPLETE=MANIFESTS/"native_rollouts_complete.json"
ANALYSIS=MANIFESTS/"analysis_complete.json"

if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and specify integrity stage.")
    family,stage=sys.argv[1].split("-",1)
    {"scientific":scientific,"git":provenance}[family](stage)

