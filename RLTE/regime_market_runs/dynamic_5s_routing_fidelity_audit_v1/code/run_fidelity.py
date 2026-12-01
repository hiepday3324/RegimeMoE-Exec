
"""Read-only whole-seed routing fidelity analysis over the published native benchmark."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import csv
import gzip
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from fidelity_core import DECISION_FIELDS, HYBRIDS, ID, N, checked_cells, decision_ledger, trace
from fidelity_events import EVENT_FIELDS, curve_rows, events, opportunity_rows, write_events
from fidelity_io import BENCHMARK, DIAG, LOSS, MANIFESTS, OWNER, TABLES, descriptor, now, read, require, seal, sha, table
from fidelity_stats import (Bootstrap, EPISODE_FIELDS, classification_and_causes, exposure, fidelity_rows,
                             phenotype_reward, regime_reward)
from audit_stats import REPS, SEED

def preregister():
    plan=dict(stage="exploratory diagnostic audit",native_rollouts=0,model_fits=0,
        diagnostic_binary_cutoff="existing benchmark diagnostic P(BUY)>=0.50 only, independent of original nomination",
        routing_thresholds="A for P(BUY)<=0.20, F for P(BUY)>=0.60, otherwise G",
        confirmation_count=2,stale_definition="continuously retained opposite specialist since most recent executed event",
        duration="held expert measured from pre-action decision to next observation or closure, split at actual executed Strategic event times",
        adapted_opportunity="executed, needed different specialist, at least two further observations in actual epoch",
        delayed="first confirmed correct switch after the second available post-event decision",
        stable="first matching decision on the all-matching suffix of at least two observed decisions within the actual epoch",
        loss_of_activation="a later observed nonmatching choice in the same epoch after correct active exposure",
        high_correct_time_thresholds=[.8,.9,.95],g_dominance_fraction=.5,repeat_rich="two or more repeat switches in unchanged observed regimes",
        bootstrap_unit="whole matched seed; shared old/new weights within condition, empirical conditional whole-seed resampling for reward subgroups",
        bootstrap_reps=REPS,base_seed=SEED,
        auc="exact tie-aware empirical point estimate; first-order seed-cluster intervals for AUC",
        multiplicity="exploratory diagnostic intervals; original 24 primary reward results unchanged",
        local_reward_scope="preserved native totals; crossing intervals separate; policy trajectories and realized exposure can differ",
        source_completion_sha256=sha(BENCHMARK/"complete.json"),
        reuse_of_cohort="diagnostic only, no new allocation or parameter fitting")
    target=MANIFESTS/"analysis_protocol.json"
    if target.exists():
        require(read(target)==plan,"Analytical definitions changed after registration.")
    else:
        seal(target,plan)


def read_inputs():
    require(read(MANIFESTS/"source_verification.json")["status"]=="PASS"
            and read(MANIFESTS/"frozen_input_verification.json")["status"]=="PASS"
            and read(MANIFESTS/"git_provenance_start.json")["status"]=="PASS"
            and read(MANIFESTS/"scientific_before.json")["files"], "Source verification or independent workspace baseline missing.")
    source=read(BENCHMARK/"complete.json")
    protocol=read(BENCHMARK/"protocol.json")["protocol"]
    analysis=BENCHMARK/source["analysis_directory"]
    published=read(analysis/"switching_diagnostics.json")["results"]
    paired=read(analysis/"paired_comparisons.json")["results"]
    with (LOSS/"tables/correctness_exposure_profile.csv").open(newline="",encoding="utf-8") as f:
        strict={row["condition"]:row for row in csv.DictReader(f)
                if row["cohort"]=="matching specialist active at every decision"}
    return source,protocol,published,paired,strict


def compare_stacks(cell,bank,group,data):
    for phase in ("ALL","BUY","SELL"):
        older,x=group["Hybrid-Old"][phase]
        newer,y=group["Hybrid-5s"][phase]
        row=dict(condition=cell.key,inventory=cell.lots,scenario=cell.scenario,true_regime=phase,
            unit="paired seed, separately realized routing windows",matched_seed_denominator=N,
            old_decisions=older["decisions"],new_decisions=newer["decisions"],
            old_seconds=older["seconds"],new_seconds=newer["seconds"])
        for key in y:
            row["older_"+key]=older[key]
            row["newer_"+key]=newer[key]
            bank.delta(row,"new_minus_old_"+key,y[key],x[key])
        data["hybrid_old_vs_new_routing"].append(row)


def verify_matched(cell,paired):
    gap=cell.e["reward"][:,ID["Hybrid-5s"]]-cell.e["reward"][:,ID["G"]]
    for name,mask in (("ALL",np.ones(N,dtype=bool)),("BUY",cell.initial_buy),("SELL",~cell.initial_buy)):
        expected=paired[cell.key][name]["Hybrid-5s minus G"]
        require(int(mask.sum())==expected["N"] and abs(gap[mask].mean()-expected["mean"])<2e-14,
                f"Paired archive does not reproduce the source reward contrast for {cell.key}/{name}.")
    return float(gap.mean())


def run():
    require(sys.dont_write_bytecode and not any(TABLES.iterdir()),"Use -B and an empty independent table directory.")
    source,protocol,published,paired,strict=read_inputs()
    preregister()
    tables=defaultdict(list)
    evidence={}
    ledger_specs={"hybrid5s_decision_ledger.csv.gz":DECISION_FIELDS,
                  "executed_reversal_ledger.csv.gz":EVENT_FIELDS,
                  "episode_fidelity_ledger.csv.gz":EPISODE_FIELDS}
    lengths=dict.fromkeys(ledger_specs,0)
    with TemporaryDirectory(dir=DIAG,prefix=".fidelity-ledgers-") as tmp:
        temp=Path(tmp).resolve()
        require(temp.is_relative_to(OWNER),"Temporary ledger storage outside audit owner.")
        with ExitStack() as stack:
            writers={}
            for name,fields in ledger_specs.items():
                f=stack.enter_context(gzip.open(temp/name,"xt",encoding="utf-8",newline="",compresslevel=2))
                writers[name]=csv.writer(f,lineterminator="\n")
                writers[name].writerow(fields)
            for cell,proof in checked_cells(source,protocol):
                print(f"[audit] read and reconciled {cell.key} with {cell.evidence['decision_rows']:,} native observations",flush=True)
                group={}
                bank=Bootstrap(cell.key)
                detail={}
                for policy in HYBRIDS:
                    t=trace(cell,policy)
                    windows=events(cell,t,published[cell.key])
                    group[policy]=fidelity_rows(cell,t,bank,tables)
                    classification_and_causes(cell,t,bank,tables)
                    for row in opportunity_rows(cell,t,windows,bank):
                        tables["post_reversal_adaptation"].append(row)
                    tables["post_reversal_fidelity_curve"].extend(curve_rows(cell,t))
                    lengths["executed_reversal_ledger.csv.gz"]+=write_events(cell,t,windows,writers["executed_reversal_ledger.csv.gz"])
                    stats=exposure(cell,t,windows,bank,tables,writers["episode_fidelity_ledger.csv.gz"])
                    lengths["episode_fidelity_ledger.csv.gz"]+=N
                    phenotype_reward(cell,t,stats,tables)
                    regime_reward(cell,t,tables)
                    if policy=="Hybrid-5s":
                        lengths["hybrid5s_decision_ledger.csv.gz"]+=decision_ledger(cell,t,writers["hybrid5s_decision_ledger.csv.gz"])
                        p=stats["expert_perfect"]
                        require(int(p.sum())==int(strict[cell.key]["n"])
                                and int(np.sum(p&(stats["turns"]>0)))==int(strict[cell.key]["seeds_with_observed_reversal"]),
                                "Previously audited perfect routing cohort differs from the original archives.")
                    detail[policy]=dict(episodes=N,observed_decisions=int(t["valid"].sum()),executed_reversals=len(windows["seed"]),
                        observed_reversals=int((windows["post_count"]>0).sum()),
                        confirmed_switches=int(t["switch"].sum()),within_epoch_repeats=int(t["repeat"].sum()),
                        perfect_binary_episodes=int(stats["binary_perfect"].sum()),
                        perfect_specialist_episodes=int(stats["expert_perfect"].sum()))
                compare_stacks(cell,bank,group,tables)
                bank.finish()
                evidence[cell.key]=dict(source=cell.evidence,probabilities=proof,analysed_hybrids=detail,
                                             hybrid_minus_g_mean=verify_matched(cell,paired))
                print(f"[audit] {cell.key}: whole-seed intervals, exposure and adaptation verified",flush=True)
        total_h=sum(x["analysed_hybrids"]["Hybrid-5s"]["episodes"] for x in evidence.values())
        total_d=sum(x["analysed_hybrids"]["Hybrid-5s"]["observed_decisions"] for x in evidence.values())
        total_src=sum(x["source"]["episode_rows"] for x in evidence.values())
        require(len(evidence)==6 and total_h==60000 and total_src==420000 and total_d==lengths["hybrid5s_decision_ledger.csv.gz"]
                and lengths["episode_fidelity_ledger.csv.gz"]==120000
                and sum(x["source"]["decision_rows"] for x in evidence.values())==5177698,
                "Decision ledger or native cohort incomplete.")
        ledger={}
        for name,n in lengths.items():
            dest=TABLES/name
            with (temp/name).open("rb") as source_file, dest.open("xb") as published_file:
                copyfileobj(source_file,published_file,length=1024*1024)
            ledger[name]=descriptor(dest,n)
    catalogue={name:table(name,value) for name,value in sorted(tables.items())}
    seal(DIAG/"analysis_receipt.json",dict(status="PASS",source_complete_sha256=sha(BENCHMARK/"complete.json"),
        source_episodes=total_src,source_decisions=5177698,hybrid5s_episodes=total_h,hybrid5s_decisions=total_d,
        independent_seeds=60000,source_primary_family_unchanged=24,new_native_rollouts=0,model_fits=0,
        conditions=evidence,ledgers=ledger,tables=catalogue,bootstrap_reps=REPS,platform=sys.version.split()[0],numpy=np.__version__,
        completed_at=now()))
    print(f"[audit] {total_h:,} Hybrid-5s episodes and {total_d:,} decisions verified and accounted for",flush=True)


if __name__=="__main__":
    run()
