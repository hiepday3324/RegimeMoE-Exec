"""Verify the closed pilot, predefine the simultaneous family and enroll fresh seeds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import sys

from df_io import (BLOCKS, BOOTSTRAPS, BOOT_SEED, CELLS, COMPARE, MATCHES, NESTED, OWNER, P, PILOT,
                   MAN, REGISTRY, ROOT, SCENARIOS, SEEDS, SEED_AUDIT, SOURCE, bind, now, read, require, seal, sha, verified)
import seed_coverage as nested

PILOT_SHA="9f3225592ba7187cb6d64661773c995f0323086ac6424ed065dee363a03c9702"


def sources():
    old=read(verified(PILOT,"complete.json",PILOT_SHA))
    require(old["status"]=="complete" and old["native_episodes"]==10752 and old["failed_main_jobs"]==0,
            "The referenced pilot is incomplete.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(lambda key:verified(PILOT,*key),old["artifact_sha256"].items()):
            pass
    spec=read(PILOT/"protocol.json")
    archived=read(PILOT/"manifests/source_archives.json")
    config=read(PILOT/"diagnostics/market_configuration.json")
    require(spec["status"]=="LOCKED" and spec["execution_intervals"]["Binary-DualClock"]==15
            and spec["recognition_intervals"]["Binary-DualClock"]==5 and spec["threshold"]==.5
            and (spec["horizon"],spec["warmup"],spec["strategic_cadence"],spec["workers"])==(150,15,3,8)
            and spec["scenarios"]=={key:list(value) for key,value in SCENARIOS.items()}
            and (config["market"]["strategic_market_lots"],config["market"]["strategic_limit_lots"],config["market"]["strategic_cadence_s"])
                    ==(1,2,3),"The sealed pilot market or execution specification differs.")
    for rel,digest in archived["live_native_sources"].items():
        require(sha(ROOT/rel)==digest,"An original live simulator, source or initialization artifact has changed: "+rel)
    eq=read(PILOT/"diagnostics/inference_frequency_equivalence.json")
    require(eq["status"]=="PASS" and eq["boundary_only_temporal_scores"]==5899
            and eq["saved_intermediate_inference_calls"]==12637 and eq["same_deterministic_expert_action"]
            and eq["same_boundary_predictions"] and eq["same_binary_nomination"],
            "Archived boundary-only optimization lacks its bitwise equivalence proof.")
    with (PILOT/"statistics/paired_comparisons.csv").open(encoding="utf-8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["candidate"]=="Binary-DualClock" and r["comparator"]=="G15"]
    require(len(rows)==6 and {(int(r["inventory"]),r["scenario"]) for r in rows}==set(CELLS)
         and all(int(r["seeds"])==256 for r in rows),"Pilot contrast lineage is incomplete.")
    seal(SOURCE,dict(status="PASS",pilot_owner=PILOT.name,pilot_receipt_sha256=PILOT_SHA,
        verified_pilot_artifacts=len(old["artifact_sha256"]),original_native_and_venue_sha256=archived["live_native_sources"],
        stationary_reproduction=archived["sealed_stationary_provenance"],
        original_pressure=config["market"],pilot_contrasts=rows,
        pilot_config_sha256=sha(PILOT/"diagnostics/market_configuration.json"),
        pilot_report_sha256=sha(PILOT/"REPORT.md"),archived_exact_boundary_replays=eq["boundary_only_temporal_scores"],
        archived_intermediate_inference_eliminated=eq["saved_intermediate_inference_calls"],verified_at=now()))
    print(f"[source] {len(old['artifact_sha256'])} sealed pilot artifacts verified, including the six matched pilot contrasts",flush=True)


def reserve():
    from experiments.dynamic import evaluate_dynamic_strategic as native
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history,require_clean_audit
    baseline=MAN/"scientific_before.json"
    entries=read(baseline)["files"]
    excluded={".git","__pycache__",".venv","node_modules"}
    with native.allocation_locks():
        print("[seeds] scanning the complete local protected reservation inventory",flush=True)
        a=audit_seed_history([ROOT.parent],BLOCKS,exclude=[OWNER])
        seal(SEED_AUDIT,a)
        require_clean_audit(a)
        expected={p:h for p,h in entries.items() if not set(Path(p).parts)&excluded}
        actual={Path(v["path"]).relative_to(ROOT.parent).as_posix():v["sha256"] for v in a["inventory"]}
        require(actual==expected and len(actual)==len(a["inventory"]) and not a["source_references"]
                and a["global_history"]=="unverified","Local seed evidence does not cover the preserved filesystem.")
        verify_nested=bind(nested.inspect,dict(nested.inspect.__globals__,BLOCKS=BLOCKS,MANIFESTS=MAN,
            OWNER=OWNER,ROOT=ROOT,RUNS=ROOT/"regime_market_runs",OUT=NESTED,seal=seal))
        verify_nested()
        claimed=set()
        slots={}
        for role,block in BLOCKS.items():
            n,m=block["start"],block["capacity"]
            ids=list(range(n,n+m))
            require(a["candidates"][role]==dict(seed_start=n,seed_end=ids[-1],capacity=m,overlaps=[],
                      local_status="no_local_collision_found") and not claimed.intersection(ids),
                    "At least one proposed seed is in use or reserved.")
            claimed.update(ids)
            slots[role]=dict(block,count=m,seeds=ids)
        before=read(PILOT/"manifests/seed_manifest.json")["seed_blocks"]
        require(not claimed.intersection(seed for role in before.values() for seed in role["seeds"]),
                "The final evaluation shares seeds with the previously inspected pilot.")
        seal(SEEDS,dict(status="PASS",seed_blocks=slots,global_history="unverified",local_status="no_local_collision_found",
          preserved_scientific_before_sha256=sha(baseline),local_scan_sha256=sha(SEED_AUDIT),nested_coverage_sha256=sha(NESTED),
          local_scanned_files=len(actual),local_coverage_gaps=len(a["coverage_gaps"]),nested_historical_manifests=read(NESTED)["files_checked"],
          shared_across_inventories=True,shared_across_scenarios=True,shared_across_policies=True,
          separate_from_pilot=True,registered_at=now()))
    print(f"[seeds] sealed {MATCHES:,} fresh matched evaluation identities and a separate smoke block",flush=True)


def registration():
    primary=[dict(id=i+1,inventory=lot,scenario=sc,candidate=a,comparator=b)
             for i,(lot,sc,a,b) in enumerate((l,s,p,q) for l,s in CELLS for p,q in COMPARE)]
    seal(REGISTRY,dict(status="LOCKED",primary=primary,family_size=30,policies=list(P),
         domain="matched seed episode reward in native price ticks per initial lot, all seeds including early completion",
         bootstrap_replicates=BOOTSTRAPS,bootstrap_seed=BOOT_SEED,
         shared_draw="same PCG64 seed multiplicities per replicate across policies, all three scenarios and both inventories",
         intervals="two-sided centered maximum absolute standardized paired mean, fixed observed standard errors across the single 30-contrast family",
         supported_superiority="simultaneous 95% lower endpoint strictly greater than zero",
         lower_performance="simultaneous upper endpoint strictly less than zero; otherwise report inconclusive",
         absolute_reward_interval="marginal whole-seed percentile 95%",
         oracle_fraction="secondary descriptive ratio only where simultaneous Oracle15−G15 lower endpoint is positive; no clipping",
         pilot="comparison for reference only, no pooling or architecture selection",registered_at=now()))
    print("[statistics] the single 30-contrast family is locked",flush=True)


if __name__=="__main__":
    sys.path.insert(0,str(ROOT))
    require(sys.dont_write_bytecode and len(sys.argv)==2,"Use Python -B and one stage.")
    {"sources":sources,"seeds":reserve,"register":registration}[sys.argv[1]]()

