
"""Isolated study paths and the previously verified scientific and Git integrity mechanisms."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

OWNER=Path(__file__).resolve().parents[1]
RUNS=OWNER.parent
ROOT=RUNS.parent
MANIFESTS=OWNER/"manifests"
ORACLES=RUNS/"dynamic_5s_oracle_regime_10k_v1"
sys.path.insert(1,str(ORACLES/"code"))
import oracle_io as parent

BENCHMARK,TRAINING,FIDELITY=parent.BENCHMARK,parent.TRAINING,parent.FIDELITY
SCHEDULES,CELLS=parent.SCHEDULES,parent.CELLS
bind,read,sha,require,now,verified_path=(parent.bind,parent.read,parent.sha,parent.require,parent.now,parent.verified_path)
seal=bind(parent.earlier.old_integrity.write_sealed,
          dict(parent.earlier.old_integrity.write_sealed.__globals__,OWNER=OWNER))
inventory=bind(parent.earlier.old_integrity.inventory,
               dict(parent.earlier.old_integrity.inventory.__globals__,OWNER=OWNER))
namespace=dict(parent.scope,OWNER=OWNER,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal)
for name in ("git_state","git_evidence","audit_git","verify_benchmark"):
    namespace[name]=bind(getattr(parent.earlier,name),namespace)
_git_evidence=namespace["git_evidence"]
namespace["git_evidence"]=lambda stage:_git_evidence("start" if stage=="start" else "after")
audit_git=namespace["audit_git"]
_provenance=bind(parent.provenance,dict(parent.__dict__,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal,audit_git=audit_git))
scientific=bind(parent.scientific,dict(parent.__dict__,MANIFESTS=MANIFESTS,inventory=inventory,seal=seal))

NEW=("Binary-Hysteresis","Binary-Immediate")
CONTROLS=("G","Hybrid-5s")
OLD_ORACLES=parent.NEW
POLICIES=CONTROLS+NEW+OLD_ORACLES
CONTRASTS=((2,1),(3,2),(5,3),(4,2),(3,0),(2,0))
BOOTSTRAPS,BOOT_SEED=20000,92187632
PER_CELL,TOTAL,WORKERS,BATCH=10000,120000,8,128
SEEDS=MANIFESTS/"seed_manifest.json"
PROTOCOL=OWNER/"protocol.json"
PREFLIGHT=MANIFESTS/"binary_preflight.json"
MODELS=MANIFESTS/"model_identity_manifest.json"
ANALYSIS=MANIFESTS/"binary_analysis_complete.json"
ORACLE_SHA="73b23010293366ce6b01e3329e6b01bd14d891b753beae268579887a2ae4100c"


def register_seeds(protocol):
    register=bind(parent.register_seeds,dict(parent.__dict__,SEEDS=SEEDS,seal=seal))
    register(protocol)


def inputs():
    receipt_path=verified_path(ORACLES,"complete.json",ORACLE_SHA)
    old=read(receipt_path)
    require(old["status"]=="complete" and old["new_native_episodes"]==TOTAL and old["new_bootstrap_family"]==30
            and old["source_benchmark_sha256"]==parent.SOURCE_PINS[BENCHMARK],"Oracle source completion is incompatible.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda item:verified_path(ORACLES,*item),old["artifacts_sha256"].items()):
            pass
    # Verify the other four sealed studies with their established implementation and receipt digests.
    api=dict(parent.__dict__,OWNER=OWNER,MANIFESTS=MANIFESTS,scope=namespace,seal=seal,register_seeds=register_seeds)
    bind(parent.source_inputs,api)()
    oracle_seeds=read(ORACLES/"manifests/oracle_seed_manifest.json")
    new_seeds=read(SEEDS)
    require(all(oracle_seeds[key]==new_seeds[key] for key in ("evaluation","smoke","source_seed_manifest_sha256","global_seed_history"))
            and new_seeds["new_seed_registrations"]==0,"Same-cohort Oracle pairing is not sealed.")
    seal(MANIFESTS/"binary_input_verification.json",dict(status="PASS",oracle_receipt_sha256=ORACLE_SHA,
         native_oracle_partitions=sum(name.startswith("decisions/") and name.endswith(".npz") for name in old["artifacts_sha256"]),
         verified_oracle_artifacts=len(old["artifacts_sha256"]),historical_input_verification_sha256=sha(MANIFESTS/"oracle_input_verification.json"),
         seed_manifest_sha256=sha(SEEDS),prior_oracle_analysis_sha256=sha(ORACLES/"manifests/oracle_analysis_complete.json"),verified_at=now()))
    print("[inputs] all five histories, both control cohorts and the four frozen classifier lineages verified",flush=True)


def code_pins():
    return {p.relative_to(OWNER).as_posix():sha(p)
            for sr in ("code","tests") for p in sorted((OWNER/sr).glob("*.py"))}


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use python -B binary_io.py with a stage.")
    stage=sys.argv[1]
    if stage=="inputs":
        inputs()
    elif stage.startswith("scientific-"):
        scientific(stage.removeprefix("scientific-"))
    elif stage.startswith("git-"):
        _provenance(stage.removeprefix("git-"))
    else:
        raise RuntimeError(f"Unknown stage: {stage}")
