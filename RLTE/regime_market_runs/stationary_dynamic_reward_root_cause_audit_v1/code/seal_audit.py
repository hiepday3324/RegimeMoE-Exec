"""Independent read-back of scientific integrity, episode coverage and primary statistics."""
from collections import defaultdict
import json
import math
import re
import sys

import numpy as np
from PIL import Image

from analyze_audit import rows
from audit_io import (ANALYSIS, BOOTSTRAPS, CONDITIONS, DIAG, LOTS, MANIFESTS, MATCHES, MODELS, OWNER, POLICIES,
                      PREFLIGHT, PROTOCOL, ROOT, SEEDS, STATS, TOTAL, now, read, require, seal, sha, verified)
from audit_native import STATE_FIELDS
from audit_store import entries, load
from market_probe import RECEIPT as MARKET
from plot_audit import RECEIPT as FIGURE_RECEIPT
from run_audit import NATIVE_ROLLOUTS, REGISTRATION, lock

INTEGRITY=MANIFESTS/"integrity_audit.json"
SCI=MANIFESTS/"scientific_after.json"
GIT=MANIFESTS/"git_provenance_after.json"


def integrity():
    base=MANIFESTS/"scientific_before.json"
    sc,gi,source=read(SCI),read(GIT),read(MODELS)
    current=read(NATIVE_ROLLOUTS)
    require(sc["status"]=="PASS" and sc["baseline_sha256"]==sha(base)
            and sc["files"]==len(read(base)["files"])
            and not any(v for vals in sc["changes"].values() for v in vals.values()),
            "Scientific file preservation does not pass.")
    require(gi["status"]=="PASS" and gi["strict_git_fsck"]=="PASS" and gi["baseline_sha256"]==sha(MANIFESTS/"git_before.json")
            and gi["state"]==read(MANIFESTS/"git_provenance_start.json")["state"],
            "Git HEAD, branch, non-Codex refs or workspace status changed.")
    require(source["status"]=="PASS" and source["tensor_hashes"]==current["frozen_tensor_hashes"],
            "Frozen in-memory model tensors changed during the audit.")
    model_files={}
    for models in source["file_identities"].values():
        for c in models.values():
            path=ROOT/c["path"]
            require(sha(path)==c["file_sha256"],"Final frozen checkpoint bytes differ.")
            model_files[c["path"]]=c["file_sha256"]
    require(len(model_files)==6,"Incomplete frozen model read-back.")
    seal(INTEGRITY,dict(status="PASS", protected_scientific_files=sc["files"], git_paths_checked=gi["files_compared"],
          head=gi["state"]["head"],branch=gi["state"]["branch"],index_sha256=gi["state"]["index_sha256"],
          ordinary_refs_identical=True,working_tree_records_outside_owner_identical=True,
          working_tree_original_records=gi["state"]["status"],
          strict_git_fsck="PASS",scoped_codex_ref_log_changes=len(gi["snapshot_ref_audit"]),
          scoped_new_git_objects=len(gi["new_objects"]),scientific_baseline_sha256=sha(base),scientific_after_sha256=sha(SCI),
          git_provenance_sha256=sha(GIT),model_manifest_sha256=sha(MODELS),frozen_checkpoint_sha256=model_files,
          frozen_tensors_bit_exact=True,at=now()))


def crosscheck():
    ecert=read(NATIVE_ROLLOUTS)
    expected={f"{lot}/{sc}":MATCHES*len(POLICIES) for lot in LOTS for sc in CONDITIONS}
    require(ecert["status"]=="PASS" and ecert["counts"]==expected
            and ecert["native_protocol_sha256"]==sha(PROTOCOL) and ecert["main_native_episodes"]==TOTAL
            and ecert["complete_phase_prefix_parity"] and ecert["stationary_oracle_parity"] and ecert["restored_reset_parity"],
            "The recorded native coverage or timing gates failed.")
    roster=read(SEEDS)["seed_blocks"]
    seeds=set(roster["evaluation"]["seeds"])
    require(len(seeds)==MATCHES and not seeds.intersection(roster["smoke"]["seeds"])
            and not seeds.intersection(roster["market_only"]["seeds"])
            and not set(roster["smoke"]["seeds"]).intersection(roster["market_only"]["seeds"]),
            "Evaluation and smoke frame overlap.")
    recs={}
    ep_file=OWNER/"episodes/native_episode_summary.csv"
    for row in rows(ep_file):
        k=(int(row["inventory"]),row["condition"],row["policy"],int(row["seed"]))
        require(k[0] in LOTS and k[1] in CONDITIONS and k[2] in POLICIES and k[3] in seeds and k not in recs,
                "Duplicate or unauthorized seed/policy in the exported cohort.")
        recs[k]=row
    require(len(recs)==TOTAL,"CSV population does not account for all native episodes.")
    analyzed=read(ANALYSIS)
    measured=defaultdict(int)
    cubes=defaultdict(dict)
    partitions=0
    for meta,path in entries():
        key=path.relative_to(OWNER).as_posix()
        require(key in ecert["archived_shard_sha256"] and sha(path)==ecert["archived_shard_sha256"][key],
                "Shard content changed since execution.")
        z=load(path,meta)
        measured["native_decisions"]+=len(z["decisions"])
        measured["priced_fill_legs"]+=len(z["fills"])
        measured["execution_order_requests"]+=len(z["orders"])
        measured["actual_reversals"]+=len(z["events"])
        l,c=meta["lots"],meta["condition"]
        for i,e in enumerate(z["episodes"]):
            p,id=POLICIES[e["policy"]],int(e["seed"])
            row=recs[l,c,p,id]
            require(row["archive"]==key and int(row["archive_row"])==i and e["reward"]==float(row["native_reward"])
                    and e["completion_seconds"]==float(row["completion_s"]) and int(e["decisions"])==int(row["observed_decisions"])
                    and bool(e["initial_buy"])==(row["initial_regime"]=="BUY"),
                    "Episode CSV value changed relative to the actual native trajectory.")
            cubes[l,c,p][id]=(int(round(e["reward"]*l)),row["initial_regime"])
        partitions+=1
    require(partitions==len(ecert["archived_shard_sha256"])==96 and all(analyzed[k]==v for k,v in measured.items()),
            "Archive count mismatch on independent read.")
    plan=read(REGISTRATION)
    compare=rows(STATS/"primary_paired_comparisons.csv")
    bootstrap=read(STATS/"bootstrap_intervals.json")
    q=bootstrap["max_statistic_critical_value"]
    require(len(compare)==plan["family_size"]==bootstrap["family_size"]
            and bootstrap["resamples"]==BOOTSTRAPS and bootstrap["registration_sha256"]==sha(REGISTRATION)
            and bootstrap["simultaneous_table_sha256"]==sha(STATS/"primary_paired_comparisons.csv"),
            "Primary comparison scope or bootstrap identity drifted.")
    for reg,out in zip(plan["rows"],compare,strict=True):
        lot=reg["inventory"]
        n=[]
        for seed in sorted(seeds):
            d,regime=cubes[lot,"E1","G"][seed]
            if reg["initial_regime"] in ("ALL",regime):
                n.append(sum(w*cubes[lot,c,p][seed][0] for c,p,w in reg["terms"]))
        diff=np.asarray(n,dtype=float)/lot
        mean=int(sum(n))/(lot*len(n))
        scale=np.std(diff,ddof=1)/math.sqrt(len(n))
        require(json.loads(out["terms"])==reg["terms"] and int(out["id"])==reg["id"]
                and out["group"]==reg["group"] and int(out["inventory"])==lot
                and out["initial_regime"]==reg["initial_regime"] and out["contrast"]==reg["contrast"]
                and int(out["bootstrap_replicates"])==BOOTSTRAPS and int(out["seeds"])==len(n)
                and abs(float(out["mean"])-mean)<1e-12 and abs(float(out["sample_sd"])-np.std(diff,ddof=1))<1e-12
                and abs(float(out["simultaneous_ci95_low"])-(mean-q*scale))<1e-12
                and abs(float(out["simultaneous_ci95_high"])-(mean+q*scale))<1e-12
                and all(int(out[x])==int(y.sum()) for x,y in (("wins",diff>0),("losses",diff<0),("ties",diff==0))),
                f"Independent reconstruction changed paired statistic {reg['id']}.")
    for (l,c,p),by_seed in cubes.items():
        require(set(by_seed)==seeds,"An inventory/condition/policy did not cover the entire registered cohort.")
    return partitions,measured,len(compare)


def final():
    analysis=read(ANALYSIS)
    integrity=read(INTEGRITY)
    market=read(MARKET)
    pre=read(PREFLIGHT)
    pictures=read(FIGURE_RECEIPT)
    require(all(x["status"]=="PASS" for x in (analysis,integrity,market,pre,pictures))
            and market["probe_paths"]==512 and not market["completed_native_episodes"]
            and pre["total_smoke_episodes"]==448 and pictures["analysis_sha256"]==sha(ANALYSIS)
            and len(pictures["figures"])==8 and integrity["git_provenance_sha256"]==sha(GIT),
            "Technical, integrity or diagnostic deliverables are incomplete.")
    for catalog in (analysis["statistical_artifacts"],market["sha256"],pictures["figures"],read(PROTOCOL)["source"],read(PROTOCOL)["inputs"]):
        for name,digest in catalog.items():
            verified(OWNER,name,digest)
    for name in pictures["figures"]:
        with Image.open(OWNER/name) as f:
            require(f.format=="PNG" and min(f.size)>500,"Bad scientific figure.")
            f.verify()
    report=(OWNER/"REPORT.md").read_text(encoding="utf-8")
    require(report.startswith("# Why absolute reward changes") and "24,576" in report and all(
            k in report for k in ("Q1.","Q2–Q5.","Q6–Q7.","Q8–Q9.","Q10.","within its own regime","clock")),
            "Mandatory report sections did not render correctly.")
    links=re.findall(r"\[[^\]]+\]\(([^)]+)\)",report)
    require(all((OWNER/name).is_file() and (OWNER/name).resolve().is_relative_to(OWNER) for name in links),
            "Broken or out-of-owner report figure link.")
    partitions,count,primary=crosscheck()
    seal(DIAG/"independent_readback.json",dict(status="PASS",
      verified_native_episodes=TOTAL,verified_matched_seeds_per_condition=MATCHES,verified_native_partitions=partitions,
      verified_primary_comparisons=primary,verified_figure_links=len(links),verified_figure_pngs=len(pictures["figures"]),
      reset_state_fields=list(STATE_FIELDS),**count,checked_at=now()))
    ignored={".pending-","__pycache__"}
    catalog={}
    for dirname in ("code","tests","manifests","episodes","decisions","statistics","figures","diagnostics","attempts"):
        for file in sorted((OWNER/dirname).iterdir()):
            require(file.is_file() and not file.is_symlink() and not any(file.name.startswith(x) for x in ignored),
                    f"Unsafe pending or unexpected type in completed owner: {file}")
            catalog[file.relative_to(OWNER).as_posix()]=sha(file)
    for file in (PROTOCOL,OWNER/"REPORT.md"):
        catalog[file.name]=sha(file)
    receipt=dict(status="complete", new_native_episodes=TOTAL, primary_factorial_native_episodes=16384,
        exact_restoration_native_episodes=8192, new_native_decisions=count["native_decisions"],
        matching_initializations=MATCHES, native_policy_names=list(POLICIES),
        supported_inventory_conditions=len(LOTS)*len(CONDITIONS), unsupported_conditions=[],
        smoke_native_episodes=pre["total_smoke_episodes"],exact_1_vs_8_pairs=pre["exact_eight_worker_replays"],
        market_only_probes=market["probe_paths"],failed_or_uncommitted_main_jobs=0,
        global_history="unverified", bootstrap_replicates=BOOTSTRAPS,simultaneous_primary_comparisons=primary,
        protected_scientific_files=integrity["protected_scientific_files"],artifact_sha256=catalog,completed_at=now())
    seal(OWNER/"complete.json",receipt)
    require(read(OWNER/"complete.json")==receipt,"Completion artifact could not be read back.")
    print(f"[complete] {TOTAL:,} verified native episodes, {primary} primary comparisons and {len(catalog)} checksum-bound artifacts",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),
        "Use Python -B in the open audit owner.")
    with lock():
        {"integrity":integrity,"final":final}[sys.argv[1]]()

