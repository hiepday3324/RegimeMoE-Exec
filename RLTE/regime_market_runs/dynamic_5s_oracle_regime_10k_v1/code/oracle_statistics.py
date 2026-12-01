
"""Paired complete-policy contrasts with the preregistered 30-comparison family."""
from fractions import Fraction
import math

import numpy as np

from oracle_io import BOOTSTRAPS, BOOT_SEED, CONTRASTS, POLICIES, require
from audit_data import ticks


def tail(values):
    n=math.ceil(.05*len(values))
    return float(np.partition(values,n-1)[:n].mean())


def reward_summary(values):
    return dict(n=len(values),mean_reward=float(values.mean()),sample_sd=float(values.std(ddof=1)),
                median_reward=float(np.median(values)),minimum=float(values.min()),maximum=float(values.max()),
                reward_p05=float(np.quantile(values,.05)),worst_5pct_mean=tail(values))


def paired_equalities(raw,lots):
    q=ticks(raw,lots)
    c,h,g_i,g_h=q[:,0],q[:,1],q[:,3],q[:,2]
    require(np.array_equal(g_i-c,(g_i-h)+(h-c)) and np.array_equal(g_i-c,(g_i-g_h)+(g_h-c)),
            "Paired native tick bridges failed.")
    for row in raw:
        g,hy,oh,oi=(Fraction.from_float(float(v)) for v in row)
        require(oi-g==(oi-hy)+(hy-g) and oi-g==(oi-oh)+(oh-g),
                "Paired bridges failed in exact rational operations on native binary64 rewards.")
    total=raw[:,3]-raw[:,0]
    left=(raw[:,3]-raw[:,1])+(raw[:,1]-raw[:,0])
    right=(raw[:,3]-raw[:,2])+(raw[:,2]-raw[:,0])
    return dict(seeds=len(q),exact_native_tick_rows=len(q),exact_binary64_rational_rows=len(q),
                hybrid_bridge_raw_float_rounding_max=float(np.abs(total-left).max()),
                hysteresis_bridge_raw_float_rounding_max=float(np.abs(total-right).max()))


def draws(tick_differences,lot,cell_index,population):
    rng=np.random.default_rng(np.random.SeedSequence((BOOT_SEED,cell_index,population)))
    out=np.empty((BOOTSTRAPS,tick_differences.shape[1]))
    n=len(tick_differences)
    for base in range(0,BOOTSTRAPS,128):
        m=min(128,BOOTSTRAPS-base)
        indices=rng.integers(0,n,size=(m,n),dtype=np.int32)
        out[base:base+m]=tick_differences[indices].sum(axis=1,dtype=np.int64)/(lot*n)
    return out


def comparisons(lot,scenario,reward,truth,old,cell_index):
    tx=ticks(reward,lot)
    raw=np.column_stack([reward[:,i]-reward[:,j] for i,j in CONTRASTS])
    integer=np.column_stack([tx[:,i]-tx[:,j] for i,j in CONTRASTS])
    observed=[]
    max_cell=None
    for label,mask,population in (("ALL",np.ones(len(truth),dtype=bool),0),("BUY",truth,1),("SELL",~truth,2)):
        pair_count=int(mask.sum())
        require(pair_count>1,"No estimable paired population.")
        simulated=draws(integer[mask],lot,cell_index,population)
        means=raw[mask].mean(axis=0)
        corrected=integer[mask].mean(axis=0)/lot
        require(np.allclose(means,corrected,atol=2e-14,rtol=0),"Native reward rounding is larger than the verified tolerance.")
        se=raw[mask].std(axis=0,ddof=1)/np.sqrt(pair_count)
        lower,upper=np.quantile(simulated,(.025,.975),axis=0)
        scaled=np.divide(np.abs(simulated-corrected[None,:]),se[None,:],
                         out=np.zeros_like(simulated),where=se[None,:]>0)
        observed_t=np.divide(np.abs(corrected),se,out=np.zeros_like(se),where=se>0)
        if population==0:
            max_cell=scaled.max(axis=1)
        for column,(i,j) in enumerate(CONTRASTS):
            v=raw[mask,column]
            signs=integer[mask,column]
            observed.append(dict(condition=f"{lot}/{scenario}",inventory=lot,scenario=scenario,initial_regime=label,
                contrast=POLICIES[i]+" minus "+POLICIES[j],candidate=POLICIES[i],comparator=POLICIES[j],
                origin="new paired diagnostic contrast",matched_seeds=pair_count,mean_difference=float(means[column]),
                sample_sd=float(v.std(ddof=1)),standard_error=float(se[column]),median_difference=float(np.median(v)),
                raw_ci_low=float(lower[column]),raw_ci_high=float(upper[column]),worst_5pct_mean=tail(v),
                difference_p05=float(np.quantile(v,.05)),minimum=float(v.min()),
                win_rate=float((signs>0).mean()),loss_rate=float((signs<0).mean()),tie_rate=float((signs==0).mean()),
                bootstrap_replicates=BOOTSTRAPS,
                raw_p=float((1+(scaled[:,column]>=observed_t[column]).sum())/(1+BOOTSTRAPS))
                    if se[column]>0 else (1. if corrected[column]==0 else None),
                simultaneous_ci_low=None,simultaneous_ci_high=None,p_adjusted=None,
                conclusion="exploratory subgroup" if population else None))
        ref=old[label]["Hybrid-5s minus G"]
        observed.append(dict(condition=f"{lot}/{scenario}",inventory=lot,scenario=scenario,initial_regime=label,
            contrast="Hybrid-5s minus G",candidate="Hybrid-5s",comparator="G",origin="original published 24-comparison benchmark",
            matched_seeds=ref["N"],mean_difference=ref["mean"],standard_error=ref["se"],median_difference=ref["median"],
            raw_ci_low=ref["raw_ci95"][0],raw_ci_high=ref["raw_ci95"][1],worst_5pct_mean=ref["worst_5_percent_mean"],
            minimum=ref["worst_difference"],win_rate=ref["win_share"],loss_rate=ref["loss_share"],tie_rate=ref["tie_share"],
            bootstrap_replicates=BOOTSTRAPS,raw_p=ref["raw_p"],
            simultaneous_ci_low=ref.get("simultaneous_ci95",[None,None])[0],
            simultaneous_ci_high=ref.get("simultaneous_ci95",[None,None])[1],p_adjusted=ref.get("adjusted_p"),
            conclusion=ref.get("simultaneous_conclusion","published descriptive subgroup")))
    return observed,max_cell


def simultaneous(rows,max_by_cell):
    target=[r for r in rows if r["initial_regime"]=="ALL" and r["origin"]=="new paired diagnostic contrast"]
    require(len(target)==30 and len(max_by_cell)==6,"The preregistered comparison family changed.")
    max_stats=np.max(np.stack(max_by_cell),axis=0)
    require(max_stats.shape==(BOOTSTRAPS,) and np.isfinite(max_stats).all(),"Invalid bootstrap maximum statistics.")
    critical=float(np.quantile(max_stats,.95))
    for r in target:
        mean,se=r["mean_difference"],r["standard_error"]
        lo,hi=mean-critical*se,mean+critical*se
        r.update(simultaneous_ci_low=lo,simultaneous_ci_high=hi,
                 p_adjusted=float((1+(max_stats>=abs(mean)/se).sum())/(BOOTSTRAPS+1)) if se else (1. if mean==0 else None),
                 conclusion="above zero" if lo>0 else ("below zero" if hi<0 else "includes zero"))
    return critical
