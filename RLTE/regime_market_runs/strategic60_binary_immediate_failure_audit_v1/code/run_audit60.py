
"""Offline-only reconstruction from sealed Strategic60 and Strategic20 native archives."""
from contextlib import ExitStack
import csv
import gzip
import os
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

from audit60_archives import strategy_events_g
from audit60_cell import BRIDGE_FIELDS, cell, native_rows, temporal_rows
from audit60_io import (ANALYSIS, BINARY, CELLS, DIAG, MANIFESTS, ORACLES, PROTOCOL, SEEDS,
                        TABLES, now, read, require, seal, sha, verified)
from audit60_paths import (DIVERGENCE_FIELDS, EVENT_FIELDS, GROUPS, RESET_FIELDS, WINDOW_FIELDS,
                          classifier_metrics)
from audit60_summary import (CONTRASTS, GROUP_MEANINGFUL, check_partition, cumulative, event_tables,
                             first_window, probability_distribution, reward_groups, strata, tail_diagnostics)
from fidelity_core import frozen_models

LEDGERS={
    "reset_seed_ledger":RESET_FIELDS,
    "seed_settlement_windows":WINDOW_FIELDS,
    "first_divergence_by_seed":DIVERGENCE_FIELDS,
    "buy_to_sell_error_sequences":EVENT_FIELDS,
    "sell_to_buy_error_sequences":EVENT_FIELDS,
    "binary_oracle_g_reward_bridge":BRIDGE_FIELDS,
}
GZIP={"reset_seed_ledger","seed_settlement_windows"}
LABELS=(("Binary-Immediate","G"),("Oracle-Immediate","Binary-Immediate"),("Oracle-Immediate","G"))


def ledger(staged,name,fields,stack):
    path=staged/(name+(".csv.gz" if name in GZIP else ".csv"))
    stream=(gzip.open(path,"xt",encoding="utf-8",newline="",compresslevel=3)
            if name in GZIP else path.open("x",encoding="utf-8",newline=""))
    stack.enter_context(stream)
    w=csv.writer(stream)
    w.writerow(fields)
    return w


def write_table(path,rows):
    require(bool(rows),f"No records for {path.name}.")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def published(path,field):
    receipt=read(path/"complete.json")
    name,expected=next((p,v) for p,v in receipt["artifacts_sha256"].items() if p.endswith("/bootstrap_intervals.json"))
    data=read(verified(path,name,expected))
    return {(r["condition"],r["candidate"],r["comparator"]):r for r in data[field] if r["initial_regime"]=="ALL"}


def check_published(meta,root,archives):
    rows=[]
    for k,(name,i,j) in enumerate(CONTRASTS):
        direction=-1 if k==1 else 1
        record=archives[int(k==2)][(meta["condition"],*LABELS[k])]
        values=root["reward"][:,i]-root["reward"][:,j]
        tick_values=root["ticks"][:,i]-root["ticks"][:,j]
        mean=float(values.mean())
        sd=float(values.std(ddof=1))
        win=float((direction*tick_values>0).mean())
        loss=float((direction*tick_values<0).mean())
        tie=float((tick_values==0).mean())
        diffs=tuple(abs(u-v) for u,v in zip((direction*mean,sd,win,loss,tie),
                   (record["mean_difference"],record["sample_sd"],record["win_rate"],
                    record["loss_rate"],record["tie_rate"]),strict=True))
        require(len(values)==record["matched_seeds"]==10000 and max(diffs)<2e-14,
                f"Fresh archive extraction does not reproduce {meta['condition']} {name}: {diffs}.")
        low,high=record["raw_ci_low"],record["raw_ci_high"]
        a,b=record["simultaneous_ci_low"],record["simultaneous_ci_high"]
        rows.append(dict(meta,contrast=name,seeds=len(values),mean_difference=mean,sample_sd=sd,median=float(np.median(values)),
            published_raw_ci95_low=low if direction==1 else -high,published_raw_ci95_high=high if direction==1 else -low,
            published_simultaneous_ci95_low=a if direction==1 else -b,published_simultaneous_ci95_high=b if direction==1 else -a,
            published_family_size=30 if k==2 else 36,source_mean_and_sd_reproduced=True,
            native_tick_win=float((tick_values>0).mean()),native_tick_loss=float((tick_values<0).mean()),native_tick_tie=tie,
            archived_float_win=float((values>0).mean()),archived_float_loss=float((values<0).mean()),
            archived_float_tie=float((values==0).mean())))
    return rows


def main():
    require(sys.dont_write_bytecode,"Use -B to protect the workspace.")
    require(not ANALYSIS.exists() and not any(TABLES.iterdir()),"An earlier complete output exists. Inspect it before rerunning.")
    for p in (PROTOCOL,SEEDS,MANIFESTS/"audit_inputs.json",MANIFESTS/"scientific_before.json",
              MANIFESTS/"git_provenance_start.json"):
        require(p.is_file(),f"Required preflight evidence missing: {p.name}.")
    start=now()
    roster=read(SEEDS)["evaluation"]
    flat=[x for key in roster for x in roster[key]]
    require(len(flat)==len(set(flat))==60000 and len(roster)==len(CELLS)
            and all(len(roster[f"{lots}/{scenario}"])==10000 for lots,scenario in CELLS),"Bad archived population.")
    archives=(published(BINARY,"rows"),published(ORACLES,"comparisons"))
    events=strategy_events_g()
    models=frozen_models()
    stages={}
    proofs={}
    with TemporaryDirectory(dir=DIAG,prefix="in_progress_") as scratch:
        stage=DIAG/scratch
        with ExitStack() as stack:
            writers={k:ledger(stage,k,v,stack) for k,v in LEDGERS.items()}
            for lots,scenario in CELLS:
                key=f"{lots}/{scenario}"
                cohort=dict(inventory=lots,scenario=scenario,condition=key)
                print(f"[archives] Starting {key}",flush=True)
                d,counter,legs,divergence,proof=cell(cohort,roster[key],events,models,writers if lots==60 else None)
                groups,origins=strata(d)
                phase,age=event_tables(cohort,counter,d)
                early,price_qty=first_window(cohort,d,groups)
                accuracy=dict(cohort,**classifier_metrics(d["p"],d["truth"]))
                targets={
                    "initial_regime_confusion":[accuracy],
                    "reset_error_probability_distribution":probability_distribution(cohort,d),
                    "first_5s_execution_comparison":early,
                    "first_window_quantity_price_accounting":price_qty,
                    "divergence_summary":divergence,
                    "sell_error_persistence":phase,
                    "post_reversal_age_profiles":age,
                    "temporal_error_by_true_regime":temporal_rows(cohort,d),
                    "native_reward_and_liquidation":native_rows(cohort,d,groups),
                    "cumulative_reward_gap":cumulative(cohort,d,groups),
                    "verified_published_reward_comparisons":check_published(cohort,d,archives),
                }
                if lots==60:
                    reset=reward_groups(cohort,d,{k:groups[k] for k in GROUPS},"four reset groups, mutually exclusive")
                    origin=reward_groups(cohort,d,origins,"first error origin, mutually exclusive")
                    check_partition(cohort,d,reset)
                    check_partition(cohort,d,origin)
                    group_results=reward_groups(cohort,d,groups,"descriptive masks, overlapping except explicitly named partitions")
                    first_reached=d["post"][:,:,1].sum(axis=1)>0
                    active_correct=groups[GROUP_MEANINGFUL]
                    targets.update(reset_group_reward_comparisons=reset,
                        first_error_origin_reward_partition=origin,
                        classifier_error_reward_association=group_results,
                        tail_concentration=tail_diagnostics(cohort,d,groups,legs))
                    proof["perfect_meaningful_seeds"]=int(active_correct.sum())
                    proof["at_least_one_observed_reversal_seeds"]=int(first_reached.sum())
                e=[r for r in phase if r["reversal_direction"]=="BUY→SELL"][0]
                a={p["policy"]:p for p in early if p["group"]=="All seeds"}
                current=(d["reward"][:,1]-d["reward"][:,2])
                summary_control=dict(cohort,cohort_seeds=len(current),reset_accuracy=accuracy["accuracy"],reset_auc=accuracy["auc"],
                    true_sell_reset_predicted_buy_rate=accuracy["sell_error_rate"],
                    buy_to_sell_false_buy_rate=e["false_decision_rate"],
                    buy_to_sell_wrong_time_rate=e["wrong_seconds_rate"],
                    buy_to_sell_observed_epoch_count=e["observed"],buy_to_sell_persistent_two_observation_epochs=e["persistent_with_two"],
                    buy_to_sell_median_successful_first_correct_s=e["median_first_delay_seconds"],
                    buy_to_sell_episode_count_with_persistent_errors=e["episodes_with_persistent_error"],
                    buy_to_sell_max_wrong_streak_mean_among_observed=float(d["post"][d["post"][:,0,1]>0,0,9].mean()),
                    mean_binary_first_lots=a["Binary-Immediate"]["mean_filled_lots"],
                    mean_g_first_lots=a["G"]["mean_filled_lots"],
                    mean_oracle_first_lots=a["Oracle-Immediate"]["mean_filled_lots"],
                    mean_binary_excess_vs_g_first_lots=a["Binary-Immediate"]["mean_filled_lots_minus_g"],
                    mean_binary_excess_vs_g_first_parent_fraction=a["Binary-Immediate"]["mean_filled_lots_minus_g"]/lots,
                    mean_binary_minus_oracle_final=float(current.mean()))
                for k in (1,2,3,6,12,15,18,30):
                    for j,name in ((0,"g"),(2,"oracle")):
                        summary_control[f"binary_minus_{name}_sold_at_{5*k}s_lots"]=float((d["sold"][:,1,k]-d["sold"][:,j,k]).mean())
                        summary_control[f"binary_minus_{name}_sold_at_{5*k}s_parent_fraction"]=summary_control[f"binary_minus_{name}_sold_at_{5*k}s_lots"]/lots
                        summary_control[f"binary_minus_{name}_native_reward_at_{5*k}s"]=float((d["settled"][:,1,k]-d["settled"][:,j,k]).mean()/lots)
                targets["strategic20_vs_60_diagnostics"]=[summary_control]
                for name,rows in targets.items():
                    stages.setdefault(name,[]).extend(rows)
                proofs[key]=proof
                print(f"[verified] {key}: {proof['seed_count']:,} seeds, {proof['archived_decisions']:,} aligned decisions, "
                      f"reset accuracy {accuracy['accuracy']:.3%}, mean B−O {current.mean():+.6f}",flush=True)
        for name,rows in stages.items():
            write_table(stage/(name+".csv"),rows)
        artifacts={}
        for file in sorted(stage.iterdir()):
            destination=TABLES/file.name
            with file.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src,dst,length=2**20)
                dst.flush()
                os.fsync(dst.fileno())
            source_hash=sha(file)
            require(source_hash==sha(destination),f"Written table does not verify: {file.name}.")
            artifacts[str(destination.relative_to(TABLES.parent)).replace("\\","/")]=source_hash
        seal(ANALYSIS,dict(status="PASS",protocol_sha256=sha(PROTOCOL),seed_manifest_sha256=sha(SEEDS),
             new_native_rollouts=0,fits=0,primary_matched_seeds=30000,secondary_matched_seeds=30000,
             archived_native_episodes=180000,per_cell=proofs,table_hashes=artifacts,started=start,completed=now()))
    print(f"[analysis] 60,000 matched seed triples verified. Published {len(artifacts)} diagnostic tables.",flush=True)


if __name__=="__main__":
    main()
