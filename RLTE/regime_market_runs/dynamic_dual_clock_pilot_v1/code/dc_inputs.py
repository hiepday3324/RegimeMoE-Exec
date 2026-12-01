"""Bind the sealed existing experiments, compare headline numbers, and reserve fresh matched seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys

from dc_io import (BLOCKS, BOOTSTRAPS, BOOT_SEED, COMPARE, FIXED, HORIZON_PILOT, LOTS, MANIFESTS, MATCHES, NESTED,
    OWNER, REGISTRY, ROOT, ROOT_CAUSE, RUNS, SCENARIOS, SEEDS, SEED_AUDIT, SOURCE, TRAINING, bind, now, read,
    require, seal, sha, verified)
import seed_coverage as nested

PREVIOUS=PINS={
    ROOT_CAUSE.name:"5d86b58f3c606b26ead840628b4993c7aa6e57d47cf070a0526bfffea00eba2a",
    HORIZON_PILOT.name:"a7a4da48e5b3d49b22f2cef27f0b627a8cbc10f29baf3dffe4d5bc578f8ff650",
    FIXED.name:"18c0344fc93f44a083e89e5d302fd26dc2062f3d6d843b5b77f331900a6c81d1",
    TRAINING.name:"d7c5f00344252f7f62d4d4f6206ac41a9c47f6e3a792695a7bab6868fef68654",
    "dynamic_strategic_classifier5s_10k_v1":"fd348b6c340820ee138237cb49ee4afba4776b66aac60c861a6df44378010dbe",
}


def archive_checks():
    ancestors=read(ROOT_CAUSE/"manifests/verified_archives.json")
    for name,row in ancestors["archived_experiments"].items():
        if name.startswith("strategic") or name=="reset_15s_vs_5s_root_cause_audit_v1":
            require(PREVIOUS.get(name,row["receipt_sha256"])==row["receipt_sha256"],"Sealed ancestor checksum disagrees.")
            PINS[name]=row["receipt_sha256"]
    rows={}
    requested=[]
    for owner,digest in PINS.items():
        path=verified(RUNS/owner,"complete.json",digest)
        r=json.loads(path.read_text(encoding="utf-8"))
        catalog=dict(r.get("artifact_sha256",r.get("artifacts_sha256")),**r.get("native_shards_sha256",{}))
        require(r["status"] in ("PASS","complete") and catalog,f"Incomplete sealed input {owner}.")
        rows[owner]=dict(sha256=digest,artifacts=len(catalog))
        requested.extend((RUNS/owner,name,checksum) for name,checksum in catalog.items())
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda x:verified(*x),requested):
            pass
    for path,checksum in ancestors["live_native_sources"].items():
        require(sha(ROOT/path)==checksum,f"Protected native source drifted from the verified experiments: {path}.")
    old=ROOT_CAUSE/"statistics/oracle_advantage_analysis.csv"
    with old.open(encoding="utf-8",newline="") as f:
        selected={(int(r["inventory"]),r["conditions"]):float(r["mean"]) for r in csv.DictReader(f)
                  if r["group"]=="oracle_advantage" and r["contrast"]=="Oracle−G" and r["initial_regime"]=="ALL"}
    headline={(20,"E3"):.8181,(20,"E4"):.6800,(60,"E3"):.5034,(60,"E4"):.1108}
    require(all(round(selected[k],4)==v for k,v in headline.items()),"Prior Dynamic Oracle−G claims do not match the sealed table.")
    seal(SOURCE,dict(status="PASS",anchors=rows,verified_artifacts=len(requested),
                    live_native_sources=ancestors["live_native_sources"],sealed_stationary_provenance=ancestors["exact_stationary_reproductions"],
                    historical_oracle_minus_G={f"{lot}/{sc}":selected[lot,sc] for lot,sc in headline},
                    prior_native_science_receipt_sha256=sha(ROOT_CAUSE/"manifests/integrity_audit.json"),at=now()))
    print(f"[sources] verified {len(rows)} sealed experiment receipts and {len(requested):,} artifact checksums",flush=True)


def reserve():
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history,require_clean_audit

    baseline=MANIFESTS/"scientific_before.json"
    old=read(baseline)
    with native.allocation_locks():
        print("[seed audit] checking protected local reservation inventory",flush=True)
        audit=audit_seed_history([ROOT.parent],BLOCKS,exclude=[OWNER])
        seal(SEED_AUDIT,audit)
        require_clean_audit(audit)
        relevant={".git","__pycache__",".venv","node_modules"}
        expected={p:h for p,h in old["files"].items() if not set(Path(p).parts)&relevant}
        actual={Path(x["path"]).relative_to(ROOT.parent).as_posix():x["sha256"] for x in audit["inventory"]}
        require(actual==expected and len(actual)==len(audit["inventory"]) and not audit["source_references"]
                and audit["global_history"]=="unverified","Seed audit does not cover the protected baseline.")
        check_nested=bind(nested.inspect,dict(nested.inspect.__globals__,BLOCKS=BLOCKS,MANIFESTS=MANIFESTS,
                    OWNER=OWNER,RUNS=RUNS,ROOT=ROOT,OUT=NESTED,seal=seal))
        check_nested()
        used=set()
        blocks={}
        for label,b in BLOCKS.items():
            first,count=b["start"],b["capacity"]
            ids=list(range(first,first+count))
            require(audit["candidates"][label]==dict(seed_start=first,seed_end=ids[-1],capacity=count,overlaps=[],
                local_status="no_local_collision_found") and not used.intersection(ids),"New reservation overlaps recorded local uses.")
            blocks[label]=dict(b,seeds=ids,count=count)
            used.update(ids)
        seal(SEEDS,dict(status="PASS",seed_blocks=blocks,global_history="unverified",local_status="no_local_collision_found",
             seed_provenance_sha256=sha(SEED_AUDIT),nested_history_sha256=sha(NESTED),
             shared="all policies, scenarios, and inventories use the same within-role seed identities",audited_files=len(actual),
             covered_nested_manifests=read(NESTED)["files_checked"],coverage_gaps=len(audit["coverage_gaps"]),
             scientific_baseline_sha256=sha(baseline),registered_at=now()))
    print(f"[seed audit] {MATCHES} evaluation and {BLOCKS['smoke']['capacity']} disjoint native smoke seeds registered",flush=True)


def registration():
    records=[dict(id=i+1,inventory=lot,scenario=sc,candidate=a,comparator=b)
             for i,(lot,sc,a,b) in enumerate((l,s,x,y) for l in LOTS for s in SCENARIOS for x,y in COMPARE)]
    seal(REGISTRY,dict(status="LOCKED",primary=records,family_size=len(records),
         statistic="paired mean native reward difference",bootstrap_replicates=BOOTSTRAPS,bootstrap_seed=BOOT_SEED,
         independent_unit="one matched initialization seed, shared replicate vectors across every cell and contrast",
         intervals="two-sided simultaneous 95% of centered maximum absolute standardized bootstrap means across all 54 comparisons",
         raw_interval="marginal percentile intervals shown alongside the simultaneous family",
         decision_diagnostics="exploratory only, whole-seed inference when estimating reward or matched accuracy differences",
         froze_before_native_outcomes=True,registered_at=now()))
    print("[statistics] 54 primary paired comparisons preregistered",flush=True)


if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Run Python -B and specify a verification stage.")
    {"archives":archive_checks,"seeds":reserve,"register":registration}[sys.argv[1]]()

