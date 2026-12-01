"""Verify archive lineage and register fresh matched audit seeds."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import math
from pathlib import Path
import sys

from audit_io import BLOCKS, MANIFESTS, OWNER, PILOT, ROOT, RUNS, SEEDS, SOURCES, now, read, require, seal, sha, verified
from pilot_inputs import PINS as PRIOR, STATIONARY, REPRODUCTIONS

ARCH15="dynamic_strategic_phase2a_pilot_v1"
ARCH5="dynamic_strategic_phase2a_5s_pilot_v1"
PINS={
    **PRIOR,
    ARCH15:"73d4151ebe53476c16ea55c522329879e2f674e79b7424c2b9ae93e421a47668",
    ARCH5:"b2a7fb1db5f14b2d09d94ae92c206fa536f318b7db1cb85841346468ad1fec22",
    "dynamic_5s_reward_loss_attribution_v1":"bab8329a164db3ebd2296a8f402e1eff2ef65bd7f9a774e4c5fa76bca845c110",
    "dynamic_5s_routing_fidelity_audit_v1":"d2b956aaaa9a58cc5ecc79ebe5e1e83fec23c1d88eb26d670d19dd3e053e1f1d",
    "dynamic_5s_binary_router_ablation_10k_v1":"6900ed4b543cffabe647fee65a3d4fecee39e195deb1ed52e960d9fadd051d91",
    PILOT.name:"a7a4da48e5b3d49b22f2cef27f0b627a8cbc10f29baf3dffe4d5bc578f8ff650",
}
SEED_AUDIT=MANIFESTS/"seed_provenance.json"


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_input(path):
    opener=gzip.open if path.suffix==".gz" else Path.open
    with opener(path,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def previous_rewards():
    digest_inputs={}
    out=[]
    for lot,owner in ((20,STATIONARY[0]),(60,STATIONARY[2])):
        src=RUNS/owner/"episodes.csv"
        digest_inputs[src.relative_to(RUNS).as_posix()]=sha(src)
        stat=defaultdict(dict)
        for row in csv_input(src):
            p=row["policy"]
            if p in {s+str(lot) for s in "GFA"}:
                seed=int(row["seed"])
                require(seed not in stat[p[0]], "Duplicated archived stationary seed-policy.")
                stat[p[0]][seed]=(float(row["reward"]),row["native_direction"].upper())
        require(len(stat)==3 and all(len(v)==10000 and set(v)==set(stat["G"]) for v in stat.values()), "Stationary population incomplete.")
        for key,v in stat.items():
            for group in ("ALL","BUY","SELL"):
                values=[r for r,label in v.values() if group=="ALL" or label==group]
                out.append(dict(inventory=lot,dataset="sealed stationary 10K",scenario="none",policy=key,
                                initial_regime=group,episodes=len(values),mean=math.fsum(values)/len(values),archive=owner+"/episodes.csv"))
    src=PILOT/"episodes/native_pilot_episodes.csv.gz"
    digest_inputs[src.relative_to(RUNS).as_posix()]=sha(src)
    stats=defaultdict(dict)
    for row in csv_input(src):
        if row["scenario"]=="S1" and row["policy"] in (*"GFA","Oracle-Immediate"):
            k=int(row["inventory"]),row["policy"]
            seed=int(row["seed"])
            require(seed not in stats[k],"Duplicated archived S1 seed-policy.")
            stats[k][seed]=(float(row["episode_reward"]),row["initial_regime"])
    cohort=set(read(PILOT/"manifests/pilot_seed_manifest.json")["seed_blocks"]["pilot_common"]["seeds"])
    target={(int(r["inventory"]),r["policy"],r["initial_regime"]):float(r["mean_reward"])
            for r in csv_input(PILOT/"statistics/absolute_reward_results.csv") if r["scenario"]=="S1"}
    require(len(stats)==8 and len(cohort)==256 and all(set(x)==cohort for x in stats.values()),"Horizon pilot S1 raw records are incomplete.")
    for (lot,key),v in stats.items():
        for group in ("ALL","BUY","SELL"):
            values=[r for r,label in v.values() if group=="ALL" or label==group]
            mean=math.fsum(values)/len(values)
            require(abs(mean-target[lot,key,group])<2e-14,"S1 reconstruction differs from its sealed table.")
            out.append(dict(inventory=lot,dataset="sealed Dynamic 5s horizon pilot",scenario="S1 [75]",policy=key,
                    initial_regime=group,episodes=len(values),mean=mean,archive=src.relative_to(RUNS).as_posix()))
    references={(r["inventory"],r["dataset"],r["policy"]):r["mean"] for r in out if r["initial_regime"]=="ALL"}
    stated={20:((1.110,.749,-.112),(-.492,-1.213,-.426)),60:((.265,.119,-1.564),(-.838,-1.185,-1.546))}
    discrepancies=[]
    for lot,groups in stated.items():
        for group,d in enumerate(("sealed stationary 10K","sealed Dynamic 5s horizon pilot")):
            discrepancies.extend(dict(inventory=lot,dataset=d,policy=p,reported=v,archived=references[lot,d,p])
                for p,v in zip("GFA",groups[group],strict=True) if round(references[lot,d,p],3)!=v)
    seal(MANIFESTS/"archived_reward_reconstruction.json",dict(status="PASS",raw_input_sha256=digest_inputs,rows=out,
         reported_values_match_to_three_decimals=not discrepancies,headline_rounding_discrepancies=discrepancies,
         joint_inference="Legacy stationary and S1 means use different seed populations. Use this audit for matched causal contrasts."))
    return len(out)


def verify_sources():
    archives={}
    requests=[]
    for name,digest in PINS.items():
        owner=RUNS/name
        r=js(verified(owner,"complete.json",digest))
        require(r["status"] in ("complete","PASS"),f"Incomplete source {name}.")
        catalog=dict(r.get("artifact_sha256",r.get("artifacts_sha256")),**r.get("native_shards_sha256",{}))
        require(catalog,f"Missing checksum inventory for {name}.")
        archives[name]=dict(receipt_sha256=digest,verified_artifacts=len(catalog),status=r["status"])
        requests.extend((owner,fn,h) for fn,h in catalog.items())
    with ThreadPoolExecutor(max_workers=8) as workers:
        for _ in workers.map(lambda x: verified(*x),requests):
            pass
    prior=read(PILOT/"manifests/verified_sources.json")
    for rel,digest in prior["current_source_sha256"].items():
        require(sha(ROOT/rel)==digest,f"Live protected source differs from the Stationary/Pilot comparison: {rel}")
    for name in REPRODUCTIONS:
        p=RUNS/name
        r=js(p/"comparison.json")
        require(r["verdict"]=="EXACT PASS" and r["native_episodes"]==50000
                and r["paired_aggregates"]["mismatched_fields"]==0,"Archived exact Stationary reproduction is not verified.")
    p15=read(RUNS/ARCH15/"config.json")
    chosen=js(RUNS/ARCH5/"complete.json")["config_artifact"]
    p5=read(RUNS/ARCH5/chosen)
    require((p15["horizon"],p15["decision_interval"],p15["strategic_interval"],p15["scenario_times"]["one"])==(150,15,3,[75])
            and (p5["horizon_s"],p5["decision_interval_s"],p5["strategic_interval_s"],p5["warmup_s"],p5["scenarios"]["one"])==(150,5,3,15,[75]),
            "Original Dynamic clock, warmup or reversal configuration differs.")
    rows=previous_rewards()
    seal(SOURCES,dict(status="PASS",archived_experiments=archives,verified_artifacts=len(requests),
        reward_reconstruction_rows=rows,paper_source_audit=prior["paper_comparison"],
        live_native_sources=prior["current_source_sha256"],exact_stationary_reproductions=prior["stationary_exact_reproductions"],
        verified_at=now()))
    print(f"[archives] {len(requests):,} archived artifacts and all 12 headline means verified",flush=True)


def reserve():
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history,require_clean_audit

    base=read(MANIFESTS/"scientific_before.json")
    excluded={".git","__pycache__",".venv","node_modules"}
    with native.allocation_locks():
        print("[seeds] scanning the full local seed history for all three prespecified roles",flush=True)
        audit=audit_seed_history([ROOT.parent],BLOCKS,exclude=[OWNER])
        seal(SEED_AUDIT,audit)
        require_clean_audit(audit)
        entries={Path(x["path"]).relative_to(ROOT.parent).as_posix():x["sha256"] for x in audit["inventory"]}
        expected={p:h for p,h in base["files"].items() if not set(Path(p).parts)&excluded}
        require(entries==expected and len(entries)==len(audit["inventory"]) and not audit["source_references"]
                and audit["global_history"]=="unverified","Seed audit did not cover the protected baseline.")
        allocated={}
        used=set()
        for role,block in BLOCKS.items():
            a,n=block["start"],block["capacity"]
            seeds=list(range(a,a+n))
            require(audit["candidates"][role]==dict(seed_start=a,seed_end=a+n-1,capacity=n,overlaps=[],
                    local_status="no_local_collision_found") and not used.intersection(seeds),"Known local overlap or role collision.")
            allocated[role]=dict(block,count=n,seeds=seeds)
            used.update(seeds)
        seal(SEEDS,dict(status="PASS",seed_blocks=allocated,global_history="unverified",local_status="no_local_collision_found",
             shared="same 512 initialization seeds across both inventories and all E1–E6 policy cells",
             seed_provenance_sha256=sha(SEED_AUDIT),scientific_baseline_sha256=sha(MANIFESTS/"scientific_before.json"),
             audited_files=len(entries),coverage_gaps=len(audit["coverage_gaps"]),registered_at=now()))
    print("[seeds] 512 pilot, 4 replay and 64 separate market-only seeds registered",flush=True)


if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and a verification stage.")
    {"archives":verify_sources,"seeds":reserve}[sys.argv[1]]()

