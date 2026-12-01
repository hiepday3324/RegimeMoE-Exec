"""Independently verify native coverage, paired statistics, renders and preservation."""
from collections import Counter,defaultdict
import math
import re
import sys

import numpy as np
from PIL import Image

from analyze_dual_clock import EQUIV,csv_rows
from dc_io import (ANALYSIS, BOOTSTRAPS, LOTS, MANIFESTS, MATCHES, MODELS, NATIVE_COMPLETE, OWNER, PARITY, POLICIES,
                   PREFLIGHT, PROTOCOL, REGISTRY, ROOT, SCENARIOS, SEEDS, STATS, TIMING, TOTAL, now, read, require,
                   seal, sha, verified)
from dc_store import entries,load
from plot_dual_clock import FIG_RECEIPT
from report_dual_clock import INTEGRITY
from run_dual_clock import lock

SCI=MANIFESTS/"scientific_after.json"
GIT=MANIFESTS/"git_provenance_after.json"


def integrity():
    sc,git,base,pre,native,models=(read(p) for p in (SCI,GIT,MANIFESTS/"scientific_before.json",PREFLIGHT,NATIVE_COMPLETE,MODELS))
    require(sc["status"]==git["status"]=="PASS" and sc["baseline_sha256"]==sha(MANIFESTS/"scientific_before.json")
            and sc["files"]==len(base["files"]) and not any(z for v in sc["changes"].values() for z in v.values()),
            "Exact protected scientific file preservation failed.")
    require(git["strict_git_fsck"]=="PASS" and git["state"]==read(MANIFESTS/"git_provenance_start.json")["state"]
            and git["baseline_sha256"]==sha(MANIFESTS/"git_before.json"),"Scoped Git audit changed protected repository state.")
    require(native["final_frozen_guard"]==pre["frozen_guard"] and native["final_frozen_guard"]["classifier_parameters_sha256"]
            ==models["model_parameters_sha256"],"Frozen models differ after execution.")
    ids={}
    for group in ("strategic20","strategic60"):
        for v in models["frozen_source_identity"]["original"][group]["experts"].values():
            path=ROOT/v["path"]
            require(sha(path)==v["file_sha256"],"A pre-existing expert file changed.")
            ids[v["path"]]=v["file_sha256"]
    require(len(ids)==6,"Missing a checkpoint in independent file read-back.")
    seal(INTEGRITY,dict(status="PASS",protected_scientific_files=sc["files"],frozen_expert_file_sha256=ids,
         frozen_expert_tensors_and_classifier_state_unchanged=True,preexisting_source_and_checkpoints_unchanged=True,
         protected_working_tree_status_identical=True,git_paths_checked=git["files_compared"],head=git["state"]["head"],
         branch=git["state"]["branch"],index_sha256=git["state"]["index_sha256"],non_Codex_refs_unchanged=True,
         git_scope_evidence_sha256=sha(GIT),scientific_after_sha256=sha(SCI),models_sha256=sha(MODELS),
         scoped_snapshot_changes=len(git["snapshot_ref_audit"]),scoped_new_objects=len(git["new_objects"]),at=now()))


def reconciliation():
    registry=read(REGISTRY)
    arch=read(NATIVE_COMPLETE)
    seeds=read(SEEDS)["seed_blocks"]
    roster=set(seeds["evaluation"]["seeds"])
    require(len(roster)==MATCHES and not roster.intersection(seeds["smoke"]["seeds"])
            and arch["main_episodes"]==TOTAL and arch["failed_or_missing_main_rollouts"]==0
            and arch["protocol_sha256"]==sha(PROTOCOL)
            and arch["by_cell"]=={f"{l}/{s}":len(POLICIES)*MATCHES for l in LOTS for s in SCENARIOS},
            "Native execution scope does not match the registered pilot.")
    indices={}
    for row in csv_rows(OWNER/"episodes/native_episode_summary.csv"):
        k=(int(row["inventory"]),row["scenario"],row["policy"],int(row["seed"]))
        require(k not in indices and k[3] in roster,"Duplicated or unregistered summarized episode.")
        indices[k]=row
    require(len(indices)==TOTAL,"Missing independent episode ledger coverage.")
    native=Counter()
    calc=defaultdict(dict)
    partitions=set()
    for h,path in entries():
        rel=path.relative_to(OWNER).as_posix()
        require(sha(path)==arch["partitions_sha256"][rel],"Archive checksum differs from native execution.")
        d=load(path,h)
        l,s=h["inventory"],h["scenario"]
        for row,ep in enumerate(d["episodes"]):
            p,i=POLICIES[ep["policy"]],int(ep["seed"])
            z=indices[l,s,p,i]
            require(int(z["archive_row"])==row and z["archive"]==rel
                    and ep["reward"]==float(z["native_reward"]) and ep["completion_seconds"]==float(z["completion_s"])
                    and (z["initial_regime"]=="BUY")==ep["initial_buy"] and int(z["executed_lots"])==l,
                    "Exported metrics differ from matched native row.")
            calc[l,s,p][i]=int(round(float(ep["reward"])*l))
        native.update({k:len(d[k]) for k in ("decisions","router","events","fills","order_requests","execution_calls")})
        partitions.add(rel)
    a=read(ANALYSIS)
    require(partitions==set(arch["partitions_sha256"]) and len(partitions)==48
         and len(calc)==len(LOTS)*len(SCENARIOS)*len(POLICIES) and all(set(x)==roster for x in calc.values())
         and all(a[k]==v for k,v in native.items()),"Archive coverage, decisions, fills or labels fail independent read-back.")
    primary=csv_rows(STATS/"paired_comparisons.csv")
    bootstrap=read(STATS/"bootstrap_intervals.json")
    require(len(primary)==registry["family_size"]==a["primary_comparisons"]==54
            and bootstrap["resamples"]==BOOTSTRAPS and bootstrap["paired_table_sha256"]==sha(STATS/"paired_comparisons.csv")
            and bootstrap["registration_sha256"]==sha(REGISTRY),"Statistical protocol is incomplete.")
    q=bootstrap["simultaneous_max_statistic_quantile"]
    for spec,value in zip(registry["primary"],primary,strict=True):
        l,s,c,b=any_terms=tuple(spec[k] for k in ("inventory","scenario","candidate","comparator"))
        diffs=np.array([calc[l,s,c][i]-calc[l,s,b][i] for i in sorted(roster)],dtype=float)
        m=float(math.fsum(diffs)/(l*MATCHES))
        sd=float(np.std(diffs/l,ddof=1))
        half=q*sd/math.sqrt(MATCHES)
        require(all(str(v)==value[k] for v,k in zip(any_terms,("inventory","scenario","candidate","comparator")))
                and int(value["id"])==spec["id"] and int(value["seeds"])==MATCHES
                and abs(float(value["mean"])-m)<1e-12 and abs(float(value["sample_sd"])-sd)<1e-12
                and int(value["bootstrap_replicates"])==BOOTSTRAPS
                and abs(float(value["simultaneous_ci95_low"])-(m-half))<1e-12
                and abs(float(value["simultaneous_ci95_high"])-(m+half))<1e-12
                and all(int(value[k])==int(r.sum()) for k,r in (("wins",diffs>0),("losses",diffs<0),("ties",diffs==0))),
                "Preregistered contrast does not reconcile to independent native histories.")
    return native,len(partitions),len(primary)


def final():
    science,art,eq,fig,native,pre,par,timing=(read(p) for p in (INTEGRITY,ANALYSIS,EQUIV,FIG_RECEIPT,NATIVE_COMPLETE,PREFLIGHT,PARITY,TIMING))
    require(all(x["status"]=="PASS" for x in (science,art,eq,fig,native,pre,par,timing)) and pre["unit_tests"]==9
            and pre["one_vs_eight_pairs"]==168 and pre["smoke_episodes"]==384 and pre["extra_observer_probe_episodes"]==48
            and eq["same_binary_nomination"] and eq["same_deterministic_expert_action"] and eq["same_boundary_predictions"],
            "Technical or inference equivalence proof is incomplete.")
    for manifest in (art["outputs_sha256"],fig["artifacts"],read(PROTOCOL)["source"],read(PROTOCOL)["verified_inputs"]):
        for path,h in manifest.items():
            verified(OWNER,path,h)
    for path in fig["artifacts"]:
        with Image.open(OWNER/path) as pic:
            require(pic.format=="PNG" and min(pic.size)>500,"Malformed publication figure.")
            pic.verify()
    text=(OWNER/"REPORT.md").read_text(encoding="utf-8")
    require(text.index("## Absolute native reward")<text.index("## Matched reward comparisons")
          and "10,752" in text and all(f"Q{x}" in text for x in range(1,10)),"The report is missing its requested decision structure.")
    links=re.findall(r"\[[^]]+\]\(([^)]+)\)",text)
    require(links and all((OWNER/n).is_file() and (OWNER/n).resolve().is_relative_to(OWNER) for n in links),"Broken report link.")
    counts,partitions,comparisons=reconciliation()
    seal(OWNER/"diagnostics/independent_readback.json",dict(status="PASS",verified_matched_episodes=TOTAL,native_arrays=dict(counts),
            verified_native_partitions=partitions,checked_bootstrap_contrasts=comparisons,checked_report_links=len(links),
            verified_figures=len(fig["artifacts"]),readback_at=now()))
    outputs={}
    for dirname in ("code","tests","manifests","diagnostics","episodes","decisions","statistics","figures","attempts"):
        for path in sorted((OWNER/dirname).iterdir()):
            require(path.is_file() and not path.is_symlink() and not path.name.startswith(".pending-"),
                    "Incomplete or unexpected final artifact.")
            outputs[path.relative_to(OWNER).as_posix()]=sha(path)
    for path in (PROTOCOL,OWNER/"REPORT.md"):
        outputs[path.name]=sha(path)
    receipt=dict(status="complete",native_episodes=TOTAL,seeds_per_inventory_scenario=MATCHES,
        inventory_scenario_cells=len(LOTS)*len(SCENARIOS),policies=list(POLICIES),unsupported_configurations=[],
        failed_main_jobs=0,off_reference_policy_rollouts=0,smoke_native_episodes=pre["smoke_episodes"],
        exact_1_vs_8_pairs=pre["one_vs_eight_pairs"],probed_control_parity_pairs=pre["extra_observer_probe_episodes"],
        native_partition_count=partitions,native_decisions=counts["decisions"],recognition_ticks=counts["router"],
        primary_comparisons=comparisons,bootstraps=BOOTSTRAPS,protected_scientific_files=science["protected_scientific_files"],
        global_history="unverified",artifact_sha256=outputs,sealed_at=now())
    seal(OWNER/"complete.json",receipt)
    require(read(OWNER/"complete.json")==receipt,"Published receipt did not verify.")
    print(f"[complete] {TOTAL:,} verified native episodes, {comparisons} paired comparisons and {len(outputs)} sealed artifacts",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),"Use Python -B on the open owner.")
    with lock():
        {"integrity":integrity,"final":final}[sys.argv[1]]()

