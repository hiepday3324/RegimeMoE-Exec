"""One joint 30-contrast seed bootstrap plus paper-ready absolute and pilot comparisons."""
import math

import numpy as np

from df_io import (BOOTSTRAPS, BOOT_SEED, CELLS, DUAL, G, MATCHES, O, P, REGISTRY, SOURCE, STATS, require, read, seal, sha)
from df_store import table


def joint_bootstrap(x):
    """Shared PCG64 seed multiplicities retain every policy and scenario dependency."""
    n,m=x.shape
    require(n==MATCHES and m==60 and np.isfinite(x).all(),"Invalid complete-cohort inference input.")
    rng=np.random.Generator(np.random.PCG64(BOOT_SEED))
    estimates=np.empty((BOOTSTRAPS,m))
    chunk=64
    for start in range(0,BOOTSTRAPS,chunk):
        stop=min(start+chunk,BOOTSTRAPS)
        b=stop-start
        sample=rng.integers(0,n,size=(b,n),dtype=np.int64)
        sample+=np.arange(b,dtype=np.int64)[:,None]*n
        counts=np.bincount(sample.ravel(),minlength=b*n).reshape(b,n)
        require(np.all(counts.sum(axis=1)==n),"Bootstrap changed matched cohort size.")
        estimates[start:stop]=counts@x/n
    return estimates


def effect(ci_low,ci_high):
    if ci_low>0:
        return "supported superiority"
    if ci_high<0:
        return "supported lower reward"
    return "inconclusive"


def estimate(cells):
    prereg=read(REGISTRY)
    registry=prereg["primary"]
    require(len(registry)==prereg["family_size"]==30,"The confirmatory comparison family changed.")
    raw=[]
    locations=[]
    for lot,sc in CELLS:
        d=cells[lot,sc]
        for j,p in enumerate(P):
            raw.append(d["reward_ticks"][:,j]/lot)
            locations.append((lot,sc,p))
    effects=[]
    for r in registry:
        lot,sc=r["inventory"],r["scenario"]
        data=cells[lot,sc]["reward_ticks"]
        a,b=(P.index(r[k]) for k in ("candidate","comparator"))
        effects.append((data[:,a]-data[:,b])/lot)
    joint=np.column_stack(raw+effects)
    require(joint.shape==(MATCHES,60),"Incomplete absolute or paired comparison input.")
    draws=joint_bootstrap(joint)
    means=joint.mean(axis=0)
    sd=joint.std(axis=0,ddof=1)
    q=np.quantile(draws,(.025,.975),axis=0)
    center=means[30:]
    scales=sd[30:]/math.sqrt(MATCHES)
    centered=np.abs(np.divide(draws[:,30:]-center,scales,out=np.zeros_like(draws[:,30:]),where=scales>0))
    max_stat=centered.max(axis=1)
    q_family=float(np.quantile(max_stat,.95,method="higher"))
    for j,z in enumerate(scales):
        if z==0:
            require(np.all(effects[j]==effects[j][0]),"Degenerate bootstrap scale is not explained by a constant paired contrast.")
    absolute=[]
    execution=[]
    for n,(lot,sc,p) in enumerate(locations):
        j=P.index(p)
        d=cells[lot,sc]
        y=joint[:,n]
        duration=d["completion_s"][:,j]
        terminal_qty=d["liquidation_lots"][:,j]
        qty=d["executed_lots"][:,j]
        avg_p=d["average_fill_price"][:,j]
        require((qty==lot).all() and np.isfinite(avg_p).all(),"Archived cash and fully executed quantity are required.")
        k5=math.ceil(MATCHES*.05)
        tail=float(np.partition(y,k5-1)[:k5].mean())
        p01,p05,p25,p50,p75,p95,p99=np.quantile(y,(.01,.05,.25,.5,.75,.95,.99))
        ids=dict(inventory=lot,scenario=sc,policy=p,seeds=MATCHES,execution_interval_s=15)
        absolute.append(dict(ids,mean_reward=float(means[n]),sample_sd=float(sd[n]),median_reward=float(p50),
         marginal_ci95_low=float(q[0,n]),marginal_ci95_high=float(q[1,n]),
         q01=float(p01),q05=float(p05),q25=float(p25),q75=float(p75),q95=float(p95),q99=float(p99),
         worst_five_percent_mean=tail,worst_five_percent_n=k5,positive_reward_rate=float((y>0).mean()),
         unit="native price ticks per initial parent-order lot"))
        hit=terminal_qty>0
        execution.append(dict(ids,natural_completion_rate=float((~hit).mean()),natural_completions=int((~hit).sum()),
          mean_completion_time_s=float(duration.mean()),median_completion_time_s=float(np.median(duration)),
          mean_executed_lots=float(qty.mean()),total_executed_lots=int(qty.sum()),
          terminal_liquidation_rate=float(hit.mean()),terminal_liquidation_episodes=int(hit.sum()),
          mean_terminal_liquidation_lots=float(terminal_qty.mean()),
          total_terminal_liquidation_lots=int(terminal_qty.sum()),
          mean_terminal_lots_if_liquidated=float(terminal_qty[hit].mean()) if hit.any() else None,
          all_fill_legs_priced=True,volume_weighted_average_native_fill_price=float((avg_p*qty).sum()/qty.sum()),
          mean_passive_fill_fraction=float(d["passive_share"][:,j].mean()),mean_native_decisions=float(d["decisions"][:,j].mean()),
          scheduled_reversal_events=int(d["scheduled_turns"][:,j].sum()),
          executed_reversal_events=int(d["executed_turns"][:,j].sum()),
          observed_reversal_events_at_active_boundary=int(d["observed_turns"][:,j].sum()),
          native_reward_q05=float(p05),native_reward_q01=float(p01),worst_five_percent_mean=tail,worst_five_percent_n=k5))
    contrasts=[]
    for j,r in enumerate(registry):
        n=30+j
        x=joint[:,n]
        w,l,t=(int(v.sum()) for v in (x>0,x<0,x==0))
        lo,hi=float(center[j]-q_family*scales[j]),float(center[j]+q_family*scales[j])
        require(w+l+t==MATCHES and lo<=hi,"Invalid paired comparison denominator or interval.")
        contrasts.append(dict(r,contrast=r["candidate"]+" − "+r["comparator"],seeds=MATCHES,mean_difference=float(means[n]),
         sample_sd_paired=float(sd[n]),median_difference=float(np.median(x)),
         marginal_ci95_low=float(q[0,n]),marginal_ci95_high=float(q[1,n]),simultaneous_ci95_low=lo,simultaneous_ci95_high=hi,
         wins=w,losses=l,ties=t,win_rate=w/MATCHES,loss_rate=l/MATCHES,tie_rate=t/MATCHES,
         adjustment_result=effect(lo,hi),adjusted_significant=bool(lo>0 or hi<0),
         supported_superiority=bool(lo>0),bootstrap_replicates=BOOTSTRAPS))
    table(STATS/"absolute_rewards.csv",absolute)
    table(STATS/"execution_metrics.csv",execution)
    table(STATS/"primary_paired_comparisons.csv",contrasts)
    fixed={(r["inventory"],r["scenario"],r["candidate"],r["comparator"]):r for r in contrasts}
    pilot={(int(r["inventory"]),r["scenario"]):r for r in read(SOURCE)["pilot_contrasts"]}
    ratios=[]
    check=[]
    paper=[]
    by_level={(r["inventory"],r["scenario"],r["policy"]):r for r in absolute}
    for lot,sc in CELLS:
        gain=fixed[lot,sc,DUAL,G]
        oracle=fixed[lot,sc,O,G]
        gap=fixed[lot,sc,O,DUAL]
        require(abs(oracle["mean_difference"]-gain["mean_difference"]-gap["mean_difference"])<1e-12,
                "The paired Oracle reward bridge fails.")
        allowed=oracle["simultaneous_ci95_low"]>0
        ratios.append(dict(inventory=lot,scenario=sc,seeds=MATCHES,
           dual_minus_g=gain["mean_difference"],oracle_minus_g=oracle["mean_difference"],oracle_minus_dual=gap["mean_difference"],
           oracle_minus_g_simultaneous_low=oracle["simultaneous_ci95_low"],
           oracle_minus_g_simultaneous_high=oracle["simultaneous_ci95_high"],
           fraction_of_oracle_advantage_captured=gain["mean_difference"]/oracle["mean_difference"] if allowed else None,
           denominator_decision="supported positive Oracle−G" if allowed else "uncertain denominator; ratio unreported",
           scope="secondary descriptive ratio; no clipping"))
        before=pilot[lot,sc]
        check.append(dict(inventory=lot,scenario=sc,pilot_seed_count=int(before["seeds"]),
           pilot_dual_minus_g=float(before["mean"]),final_seed_count=MATCHES,final_dual_minus_g=gain["mean_difference"],
           final_simultaneous_ci95_low=gain["simultaneous_ci95_low"],final_simultaneous_ci95_high=gain["simultaneous_ci95_high"],
           supported_superiority=gain["supported_superiority"],confirmatory_result=gain["adjustment_result"],
           delta_from_pilot=gain["mean_difference"]-float(before["mean"]),no_pooled_estimate=True))
        paper.extend(dict(inventory=lot,scenario=sc,policy=p,**{key:by_level[lot,sc,p][key] for key in
                          ("seeds","mean_reward","sample_sd","median_reward","marginal_ci95_low","marginal_ci95_high","unit")}) for p in P)
    table(STATS/"oracle_advantage_analysis.csv",ratios)
    table(STATS/"pilot_vs_final_comparison.csv",check)
    table(STATS/"paper_results_table.csv",paper)
    manifest=STATS/"bootstrap_intervals.json"
    seal(manifest,dict(status="PASS",primary_contrasts=len(contrasts),resamples=BOOTSTRAPS,prespecified_seed=BOOT_SEED,
        used_one_resampling_vector_per_matched_seed_across_all_cells=True,simultaneous_critical_value=q_family,
        primary_family_sha256=sha(REGISTRY),primary_results_sha256=sha(STATS/"primary_paired_comparisons.csv"),
        marginal_absolute_intervals="whole-seed percentile",paired_ci="simultaneous max standardized bootstrap deviations"))
    return len(contrasts)

