
"""Verify source seals and register only the exact reused benchmark and disjoint diagnostic seeds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from fixed_io import (AUDIT, BENCHMARK, BINARY, CELLS, FAILURE, MANIFESTS, ORACLES, OWNER, ROOT, SEEDS, TRAINING,
                      binary, now, read, require, seal, sha, verified)

PINS={
    AUDIT:"36cae76ab8263734f7e4ae90ec5070f42136d7b0f8f801fbb5fd63fdfa586e82",
    FAILURE:"e2907f64f4a8995f456dcb7f74f0040c83cc17582b1b08fa5c05382bf74858b4",
    BENCHMARK:binary.parent.SOURCE_PINS[BENCHMARK],
    TRAINING:binary.parent.SOURCE_PINS[TRAINING],
    BINARY:"6900ed4b543cffabe647fee65a3d4fecee39e195deb1ed52e960d9fadd051d91",
    ORACLES:binary.ORACLE_SHA,
}
SOURCE_SEEDS=BENCHMARK/"manifests/seed_manifest.json"
SRC=MANIFESTS/"verified_inputs.json"
SEED_AUDIT=MANIFESTS/"diagnostic_seed_audit.json"
BLOCKS={
    "20/reset":dict(start=4255100000,capacity=1000),
    "60/reset":dict(start=4255200000,capacity=1000),
    **{f"{lot}/{scenario}/smoke":dict(start=4255300000+16*i,capacity=4) for i,(lot,scenario) in enumerate(CELLS)},
}


def verify_inputs():
    owners={}
    paths=[]
    for owner,digest in PINS.items():
        rec=read(verified(owner,"complete.json",digest))
        require(rec["status"]=="complete",f"Incomplete historical input: {owner.name}.")
        hashes=rec.get("artifact_sha256",rec.get("artifacts_sha256"))
        require(bool(hashes),f"No historical artifact inventory: {owner.name}.")
        hashes=dict(hashes,**rec.get("native_shards_sha256",{}))
        require(hashes,"Missing frozen artifact inventory.")
        owners[owner]=dict(path=owner.name,receipt_sha256=digest,hashes_verified=len(hashes))
        paths.extend((owner,name,h) for name,h in hashes.items())
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda p:verified(*p),paths):
            pass
    a=read(AUDIT/"complete.json")
    e=read(AUDIT/"diagnostics/root_cause_evidence.json")
    require(a["decision"]==e["primary_controlled_diagnosis"]=="FEATURE LOOKBACK MISMATCH"
        and a["native_resets"]==2048 and all(x["market_states_equal"]==256 for x in e["matched_state_pairs"].values()),
        "Restoration case is missing same-state evidence.")
    expected=read(BENCHMARK/"protocol.json")["protocol"]
    require(expected["decision_seconds"]==5 and expected["warmup_seconds"]==15 and expected["horizon_seconds"]==150
            and expected["schedules"]=={k:list(v) for k,v in binary.SCHEDULES.items()},
            "The sealed dynamic environment configuration changed.")
    require(read(ORACLES/"manifests/model_identity_manifest.json")["identity"]
            ==read(BINARY/"manifests/model_identity_manifest.json")["identity"]==read(BENCHMARK/"input_identity.json"),
            "Archived frozen model/expert loading contracts differ.")
    from reset_static_models import load_models
    models={f"{lot}/{name}":m.identity for (lot,name),m in load_models().items()}
    audited=read(AUDIT/"manifests/original_auc_provenance.json")
    require(models==audited["frozen_identities"],"Frozen old/new static identities differ from the audit.")
    result=dict(status="PASS",owners={k.name:v for k,v in owners.items()},matched_benchmark_seed_manifest_sha256=sha(SOURCE_SEEDS),
                experiments_kept_frozen=True,artifact_files_verified=len(paths),checked_at=now())
    seal(SRC,result)
    print(f"[inputs] {len(paths):,} sealed artifacts across {len(owners)} source studies verified",flush=True)


def register_seeds():
    require(read(SRC)["status"]=="PASS" and not SEEDS.exists(),"Verify source owners before registering a new diagnostic role.")
    sys.path.insert(0,str(ROOT))
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit
    p=read(SOURCE_SEEDS)
    digest=sha(SOURCE_SEEDS)
    require(digest==read(SRC)["matched_benchmark_seed_manifest_sha256"],"Original seed manifest identity differs.")
    evaluation={f"{lot}/{sc}":p["seed_blocks"][f"{lot}/{sc}/evaluation"]["seeds"] for lot,sc in CELLS}
    all_eval=[seed for seeds in evaluation.values() for seed in seeds]
    require(len(set(all_eval))==len(all_eval)==60000 and all(len(x)==10000 for x in evaluation.values()),
            "Original matched evaluation coverage changed.")
    for owner,manifest in ((BINARY,"manifests/seed_manifest.json"),(ORACLES,"manifests/oracle_seed_manifest.json")):
        other=read(owner/manifest)
        require(other["evaluation"]==evaluation and other["source_seed_manifest_sha256"]==digest,
                "Historical Binary/Oracle manifest is not the same sealed cohort.")
    before=read(MANIFESTS/"scientific_before.json")
    exclude={".git","__pycache__",".venv","node_modules"}
    with native.allocation_locks():
        print("[seeds] scanning historical training, reservation, smoke, and benchmark files",flush=True)
        audit=audit_seed_history([ROOT.parent],BLOCKS,exclude=[OWNER])
        seal(SEED_AUDIT,audit)
        require_clean_audit(audit)
        scoped={Path(item["path"]).relative_to(ROOT.parent).as_posix():item["sha256"] for item in audit["inventory"]}
        expected={path:digest for path,digest in before["files"].items() if not set(Path(path).parts)&exclude}
        diff=sorted(k for k in set(expected)|set(scoped) if expected.get(k)!=scoped.get(k))
        require(not diff and len(scoped)==len(audit["inventory"]) and not audit["source_references"]
                and audit["global_history"]=="unverified",f"Unverified change in seed-audit coverage: {diff[:20]}.")
        registered={}
        seen=set(all_eval)
        for role,block in BLOCKS.items():
            start=block["start"]
            last=start+block["capacity"]
            seeds=list(range(start,last))
            require(not seen.intersection(seeds) and last<=2**32,"Diagnostic seed reuse or invalid native seed.")
            require(audit["candidates"][role]==dict(seed_start=start,seed_end=last-1,capacity=len(seeds),
                  overlaps=[],local_status="no_local_collision_found"),f"Seed scan failed for {role}.")
            registered[role]=dict(block,count=len(seeds),seeds=seeds)
            seen.update(seeds)
        seal(SEEDS,dict(status="PASS",role="sealed matched reward cohort plus disjoint diagnostic reset and smoke",
            diagnostic_seed_blocks=registered,evaluation=evaluation,source_seed_manifest_sha256=digest,
            local_status="no_local_collision_found",global_history="unverified",coverage_gaps=len(audit["coverage_gaps"]),
            reused_reward_seeds=60000,registered_reset_seeds=2000,registered_smoke_seeds=24,
            seed_audit_sha256=sha(SEED_AUDIT),scientific_baseline_sha256=sha(MANIFESTS/"scientific_before.json"),registered_at=now()))
    print(f"[seeds] 60,000 exact reused reward seeds and 2,024 new disjoint diagnostic seeds registered",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Use -B to protect repository files.")
    if not SRC.exists():
        verify_inputs()
    register_seeds()
