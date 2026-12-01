"""Independently reconcile the delivered experiment and issue the completion receipt."""
from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from df_io import (ANALYSIS, BOOTSTRAPS, CELLS, COMPARE, DIAG, INTEGRITY, MAN, MATCHES, MODELS,
                   NATIVE, OWNER, P, PREFLIGHT, PROTOCOL, REGISTRY, ROOT, SEEDS, SMOKE_N, SOURCE,
                   STATS, TOTAL, now, read, require, seal, sha, verified)
from df_store import entries, file_data, ticks
from analyze_final import EPISODE_INDEX, csv_rows
from plot_final import FIGURES
from run_final import TIMING, lock

SCI=MAN/"scientific_after.json"
GIT=MAN/"git_provenance_after.json"
READBACK=DIAG/"independent_readback.json"


def integrity():
    base=MAN/"scientific_before.json"
    sc,git,native,pre,models=(read(p) for p in (SCI,GIT,NATIVE,PREFLIGHT,MODELS))
    require(sc["status"]==git["status"]=="PASS" and sc["baseline_sha256"]==sha(base)
            and sc["files"]==len(read(base)["files"])
            and not any(value for changes in sc["changes"].values() for value in changes.values()),
            "Exact scientific preservation failed.")
    require(git["strict_git_fsck"]=="PASS" and git["state"]==read(MAN/"git_provenance_start.json")["state"]
            and git["baseline_sha256"]==sha(MAN/"git_before.json"),"Scoped Git provenance failed.")
    guard=native["final_frozen_guard"]
    require(guard==pre["frozen_guard"] and guard["classifier_parameters_sha256"]==models["model_parameters_sha256"],
            "Frozen parameters changed during native execution.")
    hashes={}
    for group in ("strategic20","strategic60"):
        for v in models["frozen_source_identity"]["original"][group]["experts"].values():
            path=ROOT/v["path"]
            require(sha(path)==v["file_sha256"],"Frozen expert checksum changed.")
            hashes[v["path"]]=v["file_sha256"]
    require(len(hashes)==6,"Incomplete independent expert checksum read-back.")
    seal(INTEGRITY,dict(status="PASS",protected_scientific_files=sc["files"],frozen_expert_file_sha256=hashes,
        frozen_expert_tensors_classifiers_and_normalizers_unchanged=True,protected_working_tree_status_identical=True,
        git_paths_checked=git["files_compared"],head=git["state"]["head"],branch=git["state"]["branch"],
        index_sha256=git["state"]["index_sha256"],non_Codex_refs_unchanged=True,
        scoped_snapshot_changes=len(git["snapshot_ref_audit"]),scoped_new_objects=len(git["new_objects"]),
        git_scope_evidence_sha256=sha(GIT),scientific_after_sha256=sha(SCI),model_manifest_sha256=sha(MODELS),at=now()))


def reconcile_archives(native,seed_block):
    seeds=seed_block["evaluation"]["seeds"]
    require(len(seeds)==len(set(seeds))==MATCHES and set(seeds).isdisjoint(seed_block["smoke"]["seeds"])
            and native["episodes"]==TOTAL and native["matched_seed_resets"]==MATCHES
            and native["failed_or_missing_main_jobs"]==0 and native["protocol_sha256"]==sha(PROTOCOL)
            and native["episodes_by_cell"]=={f"{lot}/{sc}":MATCHES*len(P) for lot,sc in CELLS}
            and native["episodes_by_policy"]=={p:MATCHES*len(CELLS) for p in P},
            "Native episode totals differ from the registered scope.")
    partitions=set()
    counts=Counter()
    rewards={key:np.empty((MATCHES,len(P)),dtype=np.int64) for key in CELLS}
    episode_count=0
    with EPISODE_INDEX.open(encoding="utf-8",newline="") as f:
        index=csv.DictReader(f)
        for domain,path in entries():
            rel=path.relative_to(OWNER).as_posix()
            require(sha(path)==native["partitions_sha256"][rel] and rel not in partitions,
                    "Native partition is missing, changed or repeated.")
            block_identity,arrays=file_data(path,("episodes","decisions","fills","router","events","execution_calls","order_requests"))
            require(block_identity==domain,"Raw partition metadata disagrees with the registered identity.")
            e=arrays["episodes"]
            seed_list=domain["seeds"]
            require(len(e)==len(seed_list)*len(P) and np.array_equal(e["seed"],np.repeat(seed_list,len(P)))
                    and np.array_equal(e["policy"],np.tile(np.arange(len(P)),len(seed_list))),
                    "Raw episode keys differ from the registered matched cell.")
            lot,sc,start=domain["inventory"],domain["scenario"],domain["offset"]
            rewards[lot,sc][start:start+len(seed_list)]=ticks(e["reward"],lot).reshape(-1,len(P))
            for row,ep in enumerate(e):
                z=next(index,None)
                require(z is not None and z["archive"]==rel and int(z["archive_row"])==row
                        and int(z["inventory"])==lot and z["scenario"]==sc and z["policy"]==P[ep["policy"]]
                        and int(z["seed"])==ep["seed"] and float(z["native_reward"])==ep["reward"]
                        and float(z["completion_s"])==ep["completion_seconds"]
                        and (z["initial_regime"]=="BUY")==ep["initial_buy"] and int(z["executed_lots"])==lot,
                        "An episode index row disagrees with raw native records.")
            episode_count+=len(e)
            counts.update({name:len(data) for name,data in arrays.items()})
            partitions.add(rel)
        require(next(index,None) is None,"Episode index contains an unregistered additional record.")
    require(episode_count==TOTAL and len(partitions)==600 and partitions==set(native["partitions_sha256"])
            and counts==read(ANALYSIS)["counts"],"Independent archived data coverage disagrees with the analysis.")
    return rewards,len(partitions),dict(counts)


def equivalent(value,expected):
    return math.isclose(float(value),float(expected),rel_tol=0.,abs_tol=1e-10)


def reconcile_statistics(rewards,registry):
    p=STATS/"primary_paired_comparisons.csv"
    rows=csv_rows(p)
    boot=read(STATS/"bootstrap_intervals.json")
    require(len(rows)==registry["family_size"]==boot["primary_contrasts"]==30 and boot["resamples"]==BOOTSTRAPS
            and boot["primary_family_sha256"]==sha(REGISTRY) and boot["primary_results_sha256"]==sha(p)
            and boot["used_one_resampling_vector_per_matched_seed_across_all_cells"],
            "Bootstrap output does not correspond to the preregistered matched family.")
    critical=boot["simultaneous_critical_value"]
    order=[(l,s,c,b) for l,s in CELLS for c,b in COMPARE]
    for actual,spec,key in zip(rows,registry["primary"],order,strict=True):
        lot,sc,candidate,baseline=key
        require(tuple(spec[k] for k in ("inventory","scenario","candidate","comparator"))==key
                and all(str(spec[k])==actual[k] for k in ("inventory","scenario","candidate","comparator","id")),
                "A primary family contrast changed identity or order.")
        d=(rewards[lot,sc][:,P.index(candidate)]-rewards[lot,sc][:,P.index(baseline)])/lot
        mean=math.fsum(d)/MATCHES
        sd=np.std(d,ddof=1)
        low,high=mean-critical*sd/math.sqrt(MATCHES),mean+critical*sd/math.sqrt(MATCHES)
        checks=dict(mean_difference=mean,sample_sd_paired=sd,median_difference=np.median(d),
                    simultaneous_ci95_low=low,simultaneous_ci95_high=high)
        bins=dict(wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()))
        require(int(actual["bootstrap_replicates"])==BOOTSTRAPS and int(actual["seeds"])==MATCHES
                and all(equivalent(actual[k],v) for k,v in checks.items())
                and all(int(actual[k])==v and equivalent(actual[k[:-1]+"_rate"],v/MATCHES)
                        for k,v in (("wins",bins["wins"]),("ties",bins["ties"])))
                and int(actual["losses"])==bins["losses"] and equivalent(actual["loss_rate"],bins["losses"]/MATCHES)
                and actual["adjusted_significant"]==str(low>0 or high<0)
                and actual["supported_superiority"]==str(low>0),
                "A primary estimate, simultaneous interval, or sign tally does not match the native archives.")
    for name in ("absolute_rewards.csv","paper_results_table.csv"):
        rows=csv_rows(STATS/name)
        require(len(rows)==30,"Absolute table is not complete.")
        for row,(lot,sc,p) in zip(rows,((l,s,p) for l,s in CELLS for p in P),strict=True):
            y=rewards[lot,sc][:,P.index(p)]/lot
            require((int(row["inventory"]),row["scenario"],row["policy"],int(row["seeds"]))==(lot,sc,p,MATCHES)
                    and equivalent(row["mean_reward"],math.fsum(y)/MATCHES)
                    and equivalent(row["sample_sd"],np.std(y,ddof=1))
                    and equivalent(row["median_reward"],np.median(y))
                    and float(row["marginal_ci95_low"])<=float(row["marginal_ci95_high"]),
                    "Absolute reward table does not reconcile to native episodes.")
    return len(order)


def check_publication(fig):
    pairs=fig["artifacts"]
    require(fig["figure_pairs"]==5 and {str(Path(p).with_suffix("")) for p in pairs}==
            {str(Path(p).with_suffix("")) for p in pairs if p.endswith(".svg")}
            and sum(p.endswith(".svg") for p in pairs)==sum(p.endswith(".png") for p in pairs)==5,
            "The five vector and preview pairs are incomplete.")
    for name in pairs:
        p=OWNER/name
        if p.suffix==".png":
            with Image.open(p) as picture:
                require(picture.format=="PNG" and min(picture.size)>500,"Publication preview is unreadable.")
                picture.verify()
        else:
            elements=list(ElementTree.parse(p).getroot().iter())
            require(elements[0].tag.endswith("}svg") and any(x.tag.endswith("}path") for x in elements)
                    and not any(x.tag.endswith("}image") for x in elements),"Expected vector-only SVG geometry.")
    doc=(OWNER/"REPORT.md").read_text(encoding="utf-8")
    require(doc.index("## Absolute native reward")<doc.index("## Primary paired reward differences")
            and "300,000" in doc and all(f"Q{i}." in doc for i in range(1,8)),
            "Report is missing the requested decision structure or scope.")
    links=re.findall(r"\[[^]]+\]\(([^)]+)\)",doc)
    require(links and all((OWNER/n).is_file() and (OWNER/n).resolve().is_relative_to(OWNER) for n in links),
            "Report contains a missing file link.")
    return len(links)


def final():
    science,analysis,proof,fig,native,pre,seeds,source=(read(p) for p in
       (INTEGRITY,ANALYSIS,TIMING,FIGURES,NATIVE,PREFLIGHT,SEEDS,SOURCE))
    protocol,registry=read(PROTOCOL),read(REGISTRY)
    fixed_pairs=len(CELLS)*SMOKE_N
    require(all(x["status"]=="PASS" for x in (science,analysis,proof,fig,native,pre,seeds,source))
           and analysis["primary_contrasts"]==30 and analysis["native_complete_sha256"]==sha(NATIVE)
           and pre["unit_tests"]==6 and pre["worker_pairs"]==fixed_pairs*len(P)
           and pre["probed_control_pairs"]==fixed_pairs*2 and pre["continuous_scoring_parity_pairs"]==fixed_pairs
           and pre["completed_native_smoke_episodes"]==fixed_pairs*(len(P)*2+3)
           and pre["boundary_parity_sha256"]==sha(TIMING) and proof["boundary_only_bitwise_identical"]
           and proof["zero_intermediate_order_requests_and_mutations"]
           and fig["analysis_sha256"]==sha(ANALYSIS),"A required scientific or correctness gate is missing.")
    for m in (analysis["artifact_sha256"],fig["artifacts"],protocol["source"],protocol["pinned_inputs"]):
        for p,h in m.items():
            verified(OWNER,p,h)
    link_count=check_publication(fig)
    rewards,num_shards,array_counts=reconcile_archives(native,seeds["seed_blocks"])
    n_compare=reconcile_statistics(rewards,registry)
    seal(READBACK,dict(status="PASS",native_arrays=array_counts,verified_matched_episodes=TOTAL,
        native_partitions=num_shards,checked_primary_contrasts=n_compare,publication_figure_pairs=5,
        archive_hashes_match=True,report_links_checked=link_count,checked_at=now()))
    outputs={}
    for parent in ("code","tests","manifests","episodes","decisions","statistics","figures","diagnostics","attempts"):
        for file in sorted((OWNER/parent).rglob("*")):
            if file.is_file():
                outputs[file.relative_to(OWNER).as_posix()]=sha(file)
    for name in ("protocol.json","REPORT.md"):
        outputs[name]=sha(OWNER/name)
    attempts=sorted(p for p in outputs if p.startswith("attempts/"))
    seal(OWNER/"complete.json",dict(status="complete",main_episodes=TOTAL,main_partitions=num_shards,
        matched_fresh_seeds_per_inventory_scenario_policy=MATCHES,episodes_by_cell=native["episodes_by_cell"],
        episodes_by_policy=native["episodes_by_policy"],primary_simultaneous_comparisons=n_compare,bootstrap_resamples=BOOTSTRAPS,
        completed_native_smoke_episodes=pre["completed_native_smoke_episodes"],native_array_counts=array_counts,
        protected_scientific_files=science["protected_scientific_files"],scoped_git_provenance="PASS",
        global_history=seeds["global_history"],failed_or_missing_main_jobs=0,unsupported_main_conditions=[],
        historical_archive_and_model_preservation="PASS",previous_attempt_evidence=attempts,independent_readback="PASS",
        artifact_sha256=outputs,completed_at=now()))
    print(f"[seal] {TOTAL:,} native episodes, {n_compare} paired comparisons, {len(outputs):,} verified artifacts",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),
            "Use Python -B against the open experiment owner.")
    with lock():
        {"integrity":integrity,"final":final}[sys.argv[1]]()

