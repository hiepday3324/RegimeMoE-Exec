
"""Build manuscript tables and two prespecified simultaneous seed-bootstrap families."""
from collections import defaultdict
import csv
import math
import sys

import numpy as np

from benchmark_integrity import DIAG, MAN, STATS, now, read, require, seal, sha
from benchmark_protocol import (
    BOOT_SEEDS, CELLS, EXTERNAL, MATCHED, N_MAIN, RATES, RESAMPLES, REWARD_UNIT,
    cohort, family, primary,
)
from benchmark_results import policies, prepare, source_for

UNAVAILABLE = "NOT AVAILABLE"
BOOT_CHUNK = 64
PLOT_DATA = STATS/"plotting_data"


def csv_table(path,records):
    require(bool(records),f"Empty result table: {path.name}")
    with path.open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def stratified_family_differences(bank,registered):
    diffs = []
    groups = defaultdict(list)
    for j,contrast in enumerate(registered):
        q,s,a,b = (contrast[k] for k in ("inventory","scenario","candidate","comparator"))
        columns = bank[q,s,a]["reward_ticks"]-bank[q,s,b]["reward_ticks"]
        require(np.isfinite(columns).all() and np.all(columns==np.rint(columns)), "Paired tick ecdf is not integral or aligned.")
        diffs.append(columns.astype(np.int64))
        groups[cohort(q,s)].append(j)
    real = np.column_stack(diffs)
    shape = np.array([r["inventory"] for r in registered],dtype=float)
    return real,real/shape,groups


def seed_max_bootstrap(x,groups,seed,replicates=RESAMPLES):
    n,m = x.shape
    centers = x.mean(axis=0)
    stderr = x.std(axis=0,ddof=1)/math.sqrt(n)
    require(np.all(np.isfinite(x)) and all(np.all(x[:,i]==x[0,i]) for i in np.flatnonzero(stderr==0)),
            "A zero bootstrap scale must reflect a constant paired difference.")
    rng = np.random.Generator(np.random.PCG64(seed))
    max_statistics = np.empty(replicates,dtype=np.float64)
    grouped = [(indices,np.ascontiguousarray(x[:,indices])) for indices in groups.values()]
    for begin in range(0,replicates,BOOT_CHUNK):
        end = min(replicates,begin+BOOT_CHUNK)
        batch = end-begin
        maximum = np.zeros(batch)
        for indices,values in grouped:
            picked = rng.integers(0,n,size=(batch,n),dtype=np.int64)
            picked += np.arange(batch)[:,None]*n
            counts = np.bincount(picked.ravel(),minlength=batch*n).reshape(batch,n)
            require(np.all(counts.sum(axis=1)==n), "Whole-seed draw changed its matched cohort size.")
            deviation = np.abs(np.divide(counts @ values / n-centers[indices],stderr[indices],
                                         out=np.zeros((batch,len(indices))),where=stderr[indices]>0))
            maximum = np.maximum(maximum,deviation.max(axis=1))
        max_statistics[begin:end] = maximum
    critical = float(np.quantile(max_statistics,.95,method="higher"))
    return critical, centers-critical*stderr, centers+critical*stderr


def conclusion(lo,hi):
    if lo>0:
        return "supported superiority"
    if hi<0:
        return "supported lower reward"
    return "inconclusive"


def contrasts(bank):
    spec = read(MAN/"statistical_registration.json")
    require(spec["status"]=="LOCKED" and spec["families"]==primary() and spec["resamples"]==RESAMPLES
            and spec["pcg64_seeds"]==BOOT_SEEDS,"The prespecified primary comparison families differ.")
    combined = []
    record = {}
    for name,identity in spec["families"].items():
        ticks,x,groups = stratified_family_differences(bank,identity)
        expect = 6 if name=="Stationary" else 18
        expected_groups = (3,3) if name=="Stationary" else (18,)
        require(x.shape==(MATCHED,expect) and tuple(map(len,groups.values()))==expected_groups,
                "Pairing dependency structure differs from the sealed cohorts.")
        critical,lower,upper = seed_max_bootstrap(x,groups,BOOT_SEEDS[name])
        record[name] = dict(resamples=RESAMPLES,critical_value=critical,
                            resampling_groups=dict(groups),random_seed=BOOT_SEEDS[name])
        for j,detail in enumerate(identity):
            q,s,a,b = (detail[k] for k in ("inventory","scenario","candidate","comparator"))
            means = float(x[:,j].mean())
            mean_a = float(bank[q,s,a]["reward"].mean())
            mean_b = float(bank[q,s,b]["reward"].mean())
            require(abs(means-(mean_a-mean_b))<1e-12, "Paired and absolute mean-decomposition check failed.")
            d = ticks[:,j]
            wins,ties,losses = (int((d>0).sum()),int((d==0).sum()),int((d<0).sum()))
            require(wins+ties+losses==MATCHED,"Invalid paired win–tie–loss denominator.")
            lo,hi = float(lower[j]),float(upper[j])
            combined.append(dict(family=name,**detail,matched_n=MATCHED,mean_candidate=mean_a,mean_comparator=mean_b,
                mean_paired_gap=means,sample_sd_paired=float(x[:,j].std(ddof=1)),simultaneous_ci95_low=lo,
                simultaneous_ci95_high=hi,wins=wins,ties=ties,losses=losses,win_rate=wins/MATCHED,
                tie_rate=ties/MATCHED,loss_rate=losses/MATCHED,adjusted_conclusion=conclusion(lo,hi),
                bootstrap_resamples=RESAMPLES,unit=REWARD_UNIT))
        print(f"[statistics] {name} {expect} paired contrasts, critical value {critical:.8f}",flush=True)
    seal(STATS/"bootstrap_intervals.json",dict(status="PASS",families=record,
         independent_max_statistic_per_family=True,quantile_algorithm="higher",batch_draws=BOOT_CHUNK,
         registration_sha256=sha(MAN/"statistical_registration.json")))
    return combined


def avail_mean(x):
    if np.isnan(x).all():
        return UNAVAILABLE
    require(np.isfinite(x).all(),"An execution metric is observed for only part of a matched cell.")
    return float(x.mean())


def native_tail(y):
    tail = math.ceil(.05*len(y))
    return dict(median_reward=float(np.median(y)),p05_reward=float(np.quantile(y,.05)),
                worst_5pct_mean_reward=float(np.partition(y,tail-1)[:tail].mean()),worst_5pct_n=tail,
                min_reward=float(y.min()))


def tables(bank,primary_rows):
    paper, direction, conditional, execution, tail, participation = [],[],[],[],[],[]
    for q,s in CELLS:
        name = family(s)
        for p in policies(s):
            d = bank[q,s,p]
            key = dict(family=name,inventory=q,scenario=s,policy=p,source=source_for(q,s,p)[0],
                       source_records=source_for(q,s,p)[1])
            y = d["reward"]
            t = native_tail(y)
            paper.append(dict(**key,n=MATCHED,mean_reward=float(y.mean()),sample_sd=float(y.std(ddof=1)),unit=REWARD_UNIT))
            tail.append(dict(**key,n=MATCHED,mean_reward=float(y.mean()),sample_sd=float(y.std(ddof=1)),**t,unit=REWARD_UNIT))
            for label,buy in (("BUY",1),("SELL",0)):
                select = d["initial_buy"]==buy
                selected = y[select]
                require(len(selected)>1,"Invalid starting-regime subgroup.")
                direction.append(dict(**key,initial_regime=label,n=len(selected),mean_reward=float(selected.mean()),
                        sample_sd=float(selected.std(ddof=1)),**native_tail(selected),unit=REWARD_UNIT))

            terminal = d["terminal"]
            terminal_rate = UNAVAILABLE if np.isnan(terminal).all() else float((terminal>0).mean())
            has_terminal = not isinstance(terminal_rate,str)
            require(not has_terminal or (np.isfinite(terminal).all() and np.array_equal(d["natural"]==1,terminal==0)),
                    "Observed terminal quantities and natural completion flags disagree.")
            execution.append(dict(**key,n=MATCHED,natural_completion_rate=float(d["natural"].mean()),
                horizon_completion_rate=float((d["elapsed"]==150).mean()),mean_completion_time_s=float(d["elapsed"].mean()),
                median_completion_time_s=float(np.median(d["elapsed"])),mean_executed_lots=avail_mean(d["executed"]),
                mean_regular_executed_lots=avail_mean(d["regular"]),mean_regular_passive_lots=avail_mean(d["passive"]),
                mean_regular_aggressive_lots=avail_mean(d["regular_aggressive"]),mean_aggressive_all_lots=avail_mean(d["aggressive"]),
                passive_fill_share=float(d["passive"].sum()/d["executed"].sum()),
                terminal_liquidation_rate=terminal_rate,mean_terminal_liquidation_lots=avail_mean(terminal),
                terminal_data="priced native terminal fills" if has_terminal else "NOT AVAILABLE in Stationary control tapes",
                mean_submitted_regular_market_lots=avail_mean(d["market_requests"]),
                mean_submitted_limit_lots=avail_mean(d["limit_requests"]),
                mean_submitted_terminal_market_lots=avail_mean(d["terminal_requests"]),
                mean_realized_turns=avail_mean(d["realized_turns"])))
            if p=="Heuristic POV":
                rate,num,den = RATES[q]
                share = d["share_total"][np.isfinite(d["share_total"])]
                external = d["share_external"][np.isfinite(d["share_external"])]
                participation.append(dict(**key,n=MATCHED,frozen_total_share=rate/100,frozen_external_coefficient=f"{num}/{den}",
                     mean_external_lots=avail_mean(d["external"]),mean_regular_filled_lots=avail_mean(d["regular"]),
                     mean_regular_requested_lots=avail_mean(d["market_requests"]),mean_terminal_liquidation_lots=avail_mean(terminal),
                     terminal_liquidation_rate=terminal_rate,mean_realized_total_share=float(share.mean()),
                     total_share_defined_n=len(share),mean_realized_external_ratio=float(external.mean()),
                     external_ratio_defined_n=len(external)))
    for row in primary_rows:
        name,q,s,a,b = (row[k] for k in ("family","inventory","scenario","candidate","comparator"))
        left,right = bank[q,s,a],bank[q,s,b]
        for label,buy in (("BUY",1),("SELL",0)):
            selected = left["initial_buy"]==buy
            native = left["reward_ticks"][selected]-right["reward_ticks"][selected]
            conditional.append(dict(family=name,inventory=q,scenario=s,candidate=a,comparator=b,initial_regime=label,
                matched_n=int(selected.sum()),mean_paired_gap=float((native/q).mean()),paired_sd=float((native/q).std(ddof=1)),
                win_rate=float((native>0).mean()),tie_rate=float((native==0).mean()),loss_rate=float((native<0).mean()),
                inference="descriptive subgroup",unit=REWARD_UNIT))

    for name in ("Stationary","Dynamic"):
        prefix = name.lower()
        csv_table(STATS/f"{prefix}_paper_results_table.csv",[r for r in paper if r["family"]==name])
        csv_table(STATS/f"{prefix}_primary_paired_comparisons.csv",[r for r in primary_rows if r["family"]==name])
        csv_table(STATS/f"{prefix}_direction_analysis.csv",[r for r in direction if r["family"]==name])
        csv_table(STATS/f"{prefix}_direction_paired.csv",[r for r in conditional if r["family"]==name])
        csv_table(PLOT_DATA/f"{prefix}_reward_points.csv",[r for r in paper if r["family"]==name])
    csv_table(STATS/"execution_metrics.csv",execution)
    csv_table(STATS/"lower_tail_metrics.csv",tail)
    csv_table(STATS/"pov_participation_metrics.csv",participation)
    csv_table(PLOT_DATA/"paired_forest_points.csv",primary_rows)
    csv_table(PLOT_DATA/"natural_completion_points.csv",execution)
    require(len(paper)==len(execution)==len(tail)==64 and len(direction)==128 and len(conditional)==48
            and len(participation)==8 and len(primary_rows)==24,"Unexpected manuscript result coverage.")


def run():
    manifest = MAN/"analysis_complete.json"
    require(not manifest.exists(),"Preserve previously published analysis.")
    bank = prepare()
    paired = contrasts(bank)
    tables(bank,paired)
    seal(manifest,dict(status="PASS",main_episode_rows=N_MAIN,archived_controls=400000,primary_contrasts=24,
         separately_adjusted_families={"Stationary":6,"Dynamic":18},bootstrap_resamples_per_family=RESAMPLES,
         calculation_sources_sha256={name:sha(STATS.parent/"scripts"/name)
                                    for name in ("analyze_benchmark.py","benchmark_results.py")},
         table_files_sha256={p.relative_to(STATS).as_posix():sha(p) for p in sorted(STATS.rglob("*")) if p.is_file()},
         accounting_readback_sha256=sha(DIAG/"native_accounting_readback.json"),checked_at=now()))
    print("[analysis] All absolute, conditional, primary paired, execution, tail and POV tables published",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==1,"Use Python -B for final analysis.")
    run()
