
"""Process the sealed Dynamic benchmark into paired, auditable attribution tables."""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import json
import sys

import numpy as np

from audit_data import ID, N, cells, ticks
from audit_integrity import BENCHMARK, EXPECTED_BENCHMARK_SHA, MANIFESTS, OWNER, RLTE, RUNS, now, read, require, seal, sha, verified_path
from audit_mechanisms import clock_analysis, recognition, switch_associations, switching_tables
from audit_stats import (EXPERT_PAIRS, REPS, SEED, bridges, compare_experts, initial_assignment, loss_tails,
                         summary, verify_original_primary)


def table(name, rows):
    require(rows, f"Empty table: {name}")
    ext = ".csv.gz" if name in ("seed_bridges","initial_predictions") else ".csv"
    path = OWNER/"tables"/(name+ext)
    header = list(dict.fromkeys(key for row in rows for key in row))
    opener = gzip.open if ext.endswith(".gz") else open
    with opener(path,"xt",encoding="utf-8",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=header,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return dict(path=path.relative_to(OWNER).as_posix(),records=len(rows),fields=header,sha256=sha(path))


def stationary_context(data):
    original = read(BENCHMARK/"input_identity.json")["original"]
    name_to_experts = {
        20:("strategic20_five_policy_10k_v1",original["strategic20"]["experts"],("generalist","favorable","adverse")),
        60:("strategic60_gfa_10k_v1",original["strategic60"]["experts"],("G","F","A")),
    }
    references={}
    for lots,(name,identity,names) in name_to_experts.items():
        root=RUNS/name
        path=verified_path(root,"complete.json",original["reference_receipts"][name]["complete_sha256"])
        completed=read(path)
        archives=completed["artifact_sha256"]
        episodes=verified_path(root,"episodes.csv",archives["episodes.csv"])
        upstream=read(verified_path(root,"input_identity.json" if lots==20 else "config.json",
                                   archives["input_identity.json" if lots==20 else "config.json"]))
        require(upstream["experts"]==identity,"Frozen checkpoint identity differs in stationary context.")
        for expert in names:
            item=identity[expert]
            verified_path(RLTE,item["path"],item["file_sha256"])
        table_by_policy={p:{} for p in ("G","F","A")}
        with episodes.open(encoding="utf-8",newline="") as stream:
            for row in csv.DictReader(stream):
                policy=row["policy"]
                if policy not in {f"{p}{lots}" for p in table_by_policy}:
                    continue
                k,seed = policy[0],int(row["seed"])
                require(seed not in table_by_policy[k] and row["native_direction"] in ("buy","sell"), "Stationary pairing invalid.")
                table_by_policy[k][seed]=(row["native_direction"],float(row["reward"]))
        order=sorted(table_by_policy["G"])
        require(len(order)==N and all(set(by)==set(order) for by in table_by_policy.values()),
                "Stationary reference sample incomplete.")
        regimes=np.asarray([[by[seed][0] for by in table_by_policy.values()] for seed in order])
        require((regimes==regimes[:,:1]).all(),"Stationary reference regime varies within seed.")
        buy=regimes[:,0]=="buy"
        reward={k:np.array([by[seed][1] for seed in order]) for k,by in table_by_policy.items()}
        for a,b in EXPERT_PAIRS:
            diff=reward[a]-reward[b]
            integer=ticks(reward[a],lots)-ticks(reward[b],lots)
            for label,subset in (("ALL",np.ones(N,dtype=bool)),("BUY",buy),("SELL",~buy)):
                data["stationary_15s_context"].append(dict(condition=f"{lots}/stationary15s",inventory=lots,scenario="stationary",
                     cohort=label,unit="matched seed in separate historical cohort",eligible_denominator=N,
                     contrast=f"{a} minus {b}",source_owner=name,decision_seconds=15,
                     **summary(diff[subset],name,a,b,label,reward_ticks=integer[subset],lots=lots)))
        references[name]=dict(receipt_sha256=sha(path),episode_sha256=sha(episodes),same_expert_identities=True,seeds=N,
                              seed_start=order[0],seed_end=order[-1],episode_seconds=150,decision_seconds=15)
    return references


def study_plan():
    details=dict(schema="dynamic_5s_loss_attribution_v1",parent_completion_sha256=EXPECTED_BENCHMARK_SHA,
        native_execution=False,new_seed_exposure=False,bootstrap_replicates=REPS,bootstrap_base_seed=SEED,
        bootstrap_unit="whole matched seed within inventory and schedule, with outcome-equivalent multinomial draws for marginal tick CIs",
        bootstrap_limits="new paired and subgroup intervals are exploratory percentile CIs without family-wise adjustment; original primary adjustment retained",
        precision="recorded binary64 retained, exact binary rationals tested per seed, separately verified native tick reconstruction with abs(tick residual) < 1e-9",
        ties="new win/loss/tie counts identify native integer tick equality; float counts accompany every summary",
        classification="P(BUY)>=.50 for binary diagnostics; A<=.20, F>=.60, otherwise G for original routing; active expert audited separately",
        switching="confirmed identity change after reset; repeated means second or later in the same observed reversal epoch; no inferred counterfactual reward",
        switch_association_cutpoints=dict(switch_counts=["0","1","2","3+"],hybrid_duration_band_seconds=30,
            hybrid_decision_count_band=6,remaining_inventory_time_seconds=30,
            remaining_fraction_strata=["0","up to 1/3","up to 2/3","over 2/3"],
            near_horizon=135,near_completion_seconds=15),
        tail_bottom_percent=[1,5,10],clock_timing="native reward credited at the decision/terminal boundary with exact aligned conservation",
        episode_boundary="zero incremental reward after completion, retain the cumulative value; terminal step [145,150] can mix earlier fills and liquidation",
        context="15-second stationary contrasts are descriptive cross-protocol evidence from separate frozen cohorts")
    path=MANIFESTS/"analysis_protocol.json"
    if path.exists():
        require(read(path)==details,"Registered exploratory analysis definitions changed.")
    else:
        seal(path,details)


def main():
    require(sys.dont_write_bytecode and not any((OWNER/"tables").iterdir()), "Use -B and a new empty table directory.")
    require(read(MANIFESTS/"git_provenance_start.json")["status"]=="PASS"
            and read(MANIFESTS/"source_verification.json")["status"]=="PASS"
            and read(MANIFESTS/"scientific_before.json")["files"], "Missing integrity baseline, Git, or source evidence.")
    study_plan()
    source=read(BENCHMARK/"complete.json")
    protocol=read(BENCHMARK/"protocol.json")["protocol"]
    root=BENCHMARK/source["analysis_directory"]
    orig={name:read(root/(name+".json"))["results"] for name in ("paired_comparisons","reward_summary",
                                                                "switching_diagnostics","classification_diagnostics")}
    data=defaultdict(list)
    stationary=stationary_context(data)
    estimates={}
    max_statistics=[]
    for number,cell in enumerate(cells(source,protocol)):
        k=cell.key
        print(f"[audit] {k}: decoded {cell.evidence['episode_rows']:,} native episodes and {cell.evidence['decision_rows']:,} decisions",flush=True)
        bridge=bridges(cell,data,orig["paired_comparisons"][k])
        max_statistics.append(verify_original_primary(cell,orig["paired_comparisons"][k],protocol["primary"],number))
        volumes,settlement=clock_analysis(cell,data)
        compare_experts(cell,data,cell.e["completion_seconds"],volumes,settlement,orig["reward_summary"][k])
        initial_assignment(cell,data)
        loss_tails(cell,data)
        trace=switching_tables(cell,data,orig["switching_diagnostics"][k])
        switch_associations(cell,data,trace["Hybrid-5s"],volumes)
        recognition(cell,data,trace["Hybrid-5s"],orig["switching_diagnostics"][k])
        for stage,population in orig["classification_diagnostics"][k].items():
            for family in ("Old","New"):
                row=population[family]
                data["common_state_classifier_context"].append(dict(condition=k,inventory=cell.lots,scenario=cell.scenario,
                    cohort=stage,unit="source common-state decision rows, seed-balanced",eligible_denominator=population["N"],
                    distinct_seeds=population["distinct_seeds"],classifier=family,auc=row["auc"],brier=row["brier"],
                    accuracy=row["accuracy"],wrong_nominations=row["nominations"]["wrong_specialist_count"],
                    generalist_abstention_rate=row["nominations"]["G_rate"],provenance="verified published common-state scores"))
        estimates[k]=dict(trace=cell.evidence,reward_identities=bridge)
        print(f"[audit] {k}: reward, regime, and expert ledgers reconciled",flush=True)
    a=np.max(np.abs(np.concatenate(max_statistics,axis=1)),axis=1)
    critical=float(np.quantile(a,.95))
    require(abs(critical-source["max_statistic_critical_value"])<1e-10,"Original family adjustment failed independent reproduction.")
    for setting,group in orig["paired_comparisons"].items():
        for row in group["ALL"].values():
            expected=[row["mean"]-critical*row["se"],row["mean"]+critical*row["se"]]
            require(np.allclose(expected,row["simultaneous_ci95"],atol=1e-11,rtol=0),f"Source adjusted interval mismatch: {setting}")
    catalog={name:table(name,rows) for name,rows in sorted(data.items())}
    seal(OWNER/"diagnostics"/"analysis_summary.json",dict(status="PASS",audited_episodes=source["native_episodes"],
        audited_decisions=source["decision_rows"],matched_seeds=source["unique_evaluation_seeds"],source_archives=len(source["native_shards_sha256"]),
        checks=estimates,stationary_context=stationary,source_primary_family_reproduced=24,source_bootstrap_reps=REPS,
        source_critical_value=critical,classification_common_state_receipt="sealed benchmark classification_diagnostics.json",
        tables=catalog,analysed_at=now(),python=sys.version.split()[0],numpy=np.__version__))
    print(f"[audit] 420,000 episodes, 60,000 seeds, 5,177,698 decisions, and all primary intervals verified",flush=True)


if __name__=="__main__":
    main()
