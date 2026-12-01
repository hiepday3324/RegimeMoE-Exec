
"""Whole-seed inference, primary multiplicity, and the exact Oracle reward bridge."""
from fractions import Fraction

import numpy as np

from fixed_io import BOOTSTRAPS, BOOT_SEED, CONTRASTS, POLICIES, bind, require
from audit_data import ticks
from oracle_statistics import draws, reward_summary, tail
from binary_statistics import simultaneous

bootstrap=bind(draws,dict(draws.__globals__,BOOTSTRAPS=BOOTSTRAPS,BOOT_SEED=BOOT_SEED))


def verify_bridge(reward,lot):
    tick=ticks(reward,lot)
    b,o,f=tick[:,2],tick[:,4],tick[:,6]
    require(np.array_equal(o-b,(f-b)+(o-f)),"Native tick Oracle gap bridge did not reconcile.")
    for row in reward:
        practical,oracle,restored=(Fraction.from_float(float(row[i])) for i in (2,4,6))
        require(oracle-practical==(restored-practical)+(oracle-restored),
                "Exact rational Oracle reward bridge failed.")
    replay=reward[:,4]-reward[:,2]
    alternate=(reward[:,6]-reward[:,2])+(reward[:,4]-reward[:,6])
    return dict(exact_native_tick_rows=len(reward),exact_rational_rows=len(reward),
                max_binary64_display_residual=float(np.abs(replay-alternate).max()))


def summarize_differences(raw,integer,drawn,lot):
    size=len(raw)
    mean=float(raw.mean())
    tick_mean=float(integer.mean()/lot)
    require(abs(mean-tick_mean)<2e-14,"Paired native tick and binary64 means differed.")
    error=float(raw.std(ddof=1)/np.sqrt(size))
    lo,hi=np.quantile(drawn,[.025,.975])
    observed=np.abs(drawn-tick_mean)
    empirical=(1+np.count_nonzero(observed>=abs(tick_mean)))/(1+BOOTSTRAPS)
    return dict(matched_seeds=size,mean_difference=mean,sample_sd=float(raw.std(ddof=1)),standard_error=error,
        median_difference=float(np.median(raw)),raw_ci_low=float(lo),raw_ci_high=float(hi),
        difference_p05=float(np.quantile(raw,.05)),worst_5pct_mean=tail(raw),minimum=float(raw.min()),maximum=float(raw.max()),
        win_rate=float((integer>0).mean()),loss_rate=float((integer<0).mean()),tie_rate=float((integer==0).mean()),
        raw_p=float(empirical),bootstrap_replicates=BOOTSTRAPS,p_adjusted=None,
        simultaneous_ci_low=None,simultaneous_ci_high=None)


def contrasts(meta,reward,truth,cell_index):
    lot=meta["inventory"]
    spec=verify_bridge(reward,lot)
    native=ticks(reward,lot)
    combined=(*CONTRASTS,(4,2))
    integer=np.column_stack([native[:,i]-native[:,j] for i,j in combined])
    raw=np.column_stack([reward[:,i]-reward[:,j] for i,j in combined])
    result=[]
    for population,mask in enumerate((np.ones(len(truth),bool),truth,~truth)):
        label=("ALL","BUY","SELL")[population]
        res=bootstrap(integer[mask],lot,cell_index,population)
        if not population:
            errors=raw[:,0:6].std(axis=0,ddof=1)/np.sqrt(len(raw))
            center=integer[:,0:6].mean(axis=0)/lot
            maxi=np.abs(np.divide(res[:,:6]-center,errors[None,:],where=errors[None,:]>0,
                                  out=np.zeros_like(res[:,:6]))).max(axis=1)
            num,den=raw[:,1].mean(),raw[:,-1].mean()
            valid=res[:,-1]!=0
            ratios=res[valid,1]/res[valid,-1]
            stable=(res[:,-1]>0).all() or (res[:,-1]<0).all()
            interval=np.quantile(ratios,[.025,.975]) if stable else (None,None)
            det=dict(meta,**spec,seeds=len(truth),new_binary_gain=float(num),original_oracle_gap=float(den),
                     remaining_oracle_gap=float(raw[:,4].mean()),recovery_fraction=float(num/den) if den else None,
                     recovery_ci_low=float(interval[0]) if stable else None,recovery_ci_high=float(interval[1]) if stable else None,
                     denominator_ci_low=float(np.quantile(res[:,-1],.025)),denominator_ci_high=float(np.quantile(res[:,-1],.975)),
                     bootstrap_valid_ratios=int(valid.sum()),denominator_sign_stable=bool(stable),bootstrap_reps=BOOTSTRAPS,
                     method="paired joint percentile, no clipping; undefined interval if denominator crosses zero")
        for j,(a,b) in enumerate(CONTRASTS):
            match=summarize_differences(raw[mask,j],integer[mask,j],res[:,j],lot)
            result.append(dict(meta,id=f"C{j+1}",candidate=POLICIES[a],comparator=POLICIES[b],
                contrast=POLICIES[a]+" minus "+POLICIES[b],initial_regime=label,origin="new paired diagnostic contrast",
                **match,conclusion=None if not population else "exploratory paired subgroup"))
    return result,det,maxi


def subgroup_associations(meta,groups,events,reward,cell_index):
    """Observed classification error groups. Membership depends on realized Binary paths."""
    n=len(reward)
    lot=meta["inventory"]
    native=ticks(reward,lot)
    grid=((6,4),(6,0))
    out=[]
    for k,(name,mask) in enumerate(groups.items(),10):
        count=int(mask.sum())
        if not count:
            continue
        vals=np.column_stack([reward[mask,i]-reward[mask,j] for i,j in grid])
        td=np.column_stack([native[mask,i]-native[mask,j] for i,j in grid])
        drawn=bootstrap(td,lot,cell_index,k) if count>1 else np.tile(td,(BOOTSTRAPS,1))/lot
        for col,(i,j) in enumerate(grid):
            stat=(summarize_differences(vals[:,col],td[:,col],drawn[:,col],lot) if count>1
                  else dict(matched_seeds=1,mean_difference=float(vals[0,col]),sample_sd=None,raw_ci_low=None,raw_ci_high=None))
            out.append(dict(meta,group=name,contrast=POLICIES[i]+" minus "+POLICIES[j],fraction_of_all=count/n,
                observed_post_reversal_epochs=int(events[mask,0].sum()),meaningful_epochs=int(events[mask,1].sum()),
                contribution_to_full_cell_mean=float(td[:,col].sum()/(n*lot)),**stat))
    return out
