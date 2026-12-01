
"""Resolve confirmation opportunities and censoring using the already archived records."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
from zipfile import ZipFile

import numpy as np

from audit_data import CELLS, ID, N, STEPS, ticks
from audit_integrity import BENCHMARK, OWNER, read, require, seal
from audit_stats import summary
from audit_study import table

H, O, G = ID["Hybrid-5s"], ID["Hybrid-Old"], ID["G"]


def opportunities(source, rows):
    root=BENCHMARK/source["analysis_directory"]
    counts=defaultdict(lambda:defaultdict(int))
    with gzip.open(root/"routing_events.csv.gz","rt",encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            policy=row["policy"]
            if policy not in ("Hybrid-Old","Hybrid-5s") or row["event"]!="requested_reversal" or row["opportunity"]!="True":
                continue
            key=(row["inventory"]+"/"+row["scenario"],policy)
            counts[key]["sufficient"]+=1
            if row["confirmation_delay"]:
                counts[key]["confirmed"]+=1
                group="confirmed within the observed epoch"
            else:
                counts[key]["missed"]+=1
                if not row["nomination_delay"]:
                    group="missed, no correct nomination"
                else:
                    at=int(row["time_seconds"])+int(row["nomination_delay"])
                    last=int(row["first_post_decision_seconds"])+(int(row["post_decisions"])-1)*5
                    require(at<=last,"A correct nomination exceeds the eligible observation window.")
                    group="missed, correct nomination only at final observation" if at==last else "missed, correct nomination with another observation remaining"
            counts[key][group]+=1
            counts[key]["target "+row["true_regime"]+" "+group]+=1
    published=read(root/"switching_diagnostics.json")["results"]
    form=("confirmed within the observed epoch","missed, no correct nomination",
          "missed, correct nomination only at final observation","missed, correct nomination with another observation remaining")
    for (cell,policy),by in counts.items():
        ref=published[cell][policy]["confirmations_on_sufficient_opportunities"]
        require(by["sufficient"]==ref["N"] and by["confirmed"]==ref["matched"] and by["missed"]==ref["missed"]
                and sum(by[label] for label in form)==by["sufficient"],"Missed opportunity partition mismatch.")
        for label in form:
            rows.append(dict(condition=cell,inventory=cell.split("/")[0],scenario=cell.split("/")[1], policy=policy,
                cohort="executed reversal, prior expert differs and at least two observations until next reversal",
                unit="actual reversal opportunity",eligible_denominator=by["sufficient"],missed_denominator=by["missed"],
                group=label,n=by[label],share_of_eligible=by[label]/by["sufficient"],
                target_BUY=by["target buy "+label],target_SELL=by["target sell "+label]))


def correctness(source,rows):
    root=BENCHMARK/source["analysis_directory"]
    index=read(root/"decision_archive_index.json")["results"]
    for lots,case in CELLS:
        cell=f"{lots}/{case}"
        groups=defaultdict(list)
        totals=0
        for name,meta in index.items():
            if meta["inventory"]!=lots or meta["scenario"]!=case:
                continue
            with ZipFile(BENCHMARK/name) as archive:
                with archive.open("episodes.npy") as stream:
                    ep=np.lib.format.read_array(stream,allow_pickle=False).reshape(-1,7)
                with archive.open("decisions.npy") as stream:
                    step=np.lib.format.read_array(stream,allow_pickle=False)
            require(len(ep)*7==meta["episodes"] and len(step)==meta["decisions"],"Unexpected secondary diagnostic shape.")
            totals+=len(ep)
            candidate=ep[:,H]
            first=candidate["first_decision"].astype(int)
            n=candidate["decisions"].astype(int)
            expanded=first[:,None]+np.arange(STEPS)
            valid=np.arange(STEPS)<n[:,None]
            active=step[np.where(valid,expanded,0)]
            correct=(active["probability_buy"]>=.5)==active["buy"]
            matched=active["expert"]==np.where(active["buy"],1,2)
            all_directions=(n>=2)&(correct|~valid).all(axis=1)
            all_experts=(matched|~valid).all(axis=1)
            seen_reversal=(valid&(active["recent_reversal"]>=0)).any(axis=1)
            value=np.column_stack((candidate["reward"]-ep[:,G]["reward"],
                                   candidate["completion_seconds"],ep[:,G]["completion_seconds"],candidate["executed_reversals"],
                                   seen_reversal,candidate["native_terminal_liquidation"],candidate["initial_buy"]))
            masks={"all directions right from reset, at least one later decision":all_directions,
                   "matching specialist active at every decision":all_experts,
                   "matching specialist active at every decision and no reversal observed":all_experts&~seen_reversal,
                   "matching specialist active at every decision and reversal observed":all_experts&seen_reversal,
                   "all directions right from reset, at least one observed reversal":all_directions&seen_reversal}
            for label,mask in masks.items():
                groups[label].append(value[mask])
        require(totals==N,"Exact cohort coverage failed during phase conditioning.")
        for label,blocks in groups.items():
            a=np.concatenate(blocks)
            x=a[:,0]
            n=len(a)
            rows.append(dict(condition=cell,inventory=lots,scenario=case,cohort=label,
                             unit="paired seed conditional on Hybrid-5s trajectory",eligible_denominator=N,
                             mean_hybrid_completion_seconds=float(a[:,1].mean()) if n else None,
                             mean_g_completion_seconds=float(a[:,2].mean()) if n else None,
                             executed_reversals=int(a[:,3].sum()) if n else 0,
                             seeds_with_observed_reversal=int(a[:,4].sum()) if n else 0,
                             seeds_liquidating=int(a[:,5].sum()) if n else 0,
                             buy_start_seeds=int(a[:,6].sum()) if n else 0,
                             **summary(x,cell,"strict correct",label,reward_ticks=ticks(x,lots),lots=lots)))


def main():
    source=read(BENCHMARK/"complete.json")
    require(read(OWNER/"diagnostics/analysis_summary.json")["status"]=="PASS","Main audit not complete.")
    a,b=[],[]
    opportunities(source,a)
    correctness(source,b)
    catalog={"adaptation_opportunity_breakdown":table("adaptation_opportunity_breakdown",a),
             "correctness_exposure_profile":table("correctness_exposure_profile",b)}
    seal(OWNER/"diagnostics/opportunity_followup.json",dict(status="PASS",tables=catalog,
         source_slice="sealed episode and decision records only",new_episodes=0))
    print("[audit] verified opportunity timing and fully correct routing cohorts")


if __name__=="__main__":
    main()
