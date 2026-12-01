
"""Seed-level summaries, interval price/quantity accounting and exploratory uncertainty."""
from collections import Counter
import math

import numpy as np

from audit60_io import POLICIES, require
from audit60_paths import BINS, CLOCK, DIRECTION, GROUPS, classifier_metrics
from audit_stats import summary

CONTRASTS=(("Binary-Immediate − G",1,0),("Binary-Immediate − Oracle-Immediate",1,2),("Oracle-Immediate − G",2,0))
ORIGINS=("wrong reset","first error pre-reversal Temporal","first error after BUY→SELL",
         "first error after SELL→BUY","no observed error")
GROUP_NONE="Perfect observed predictions"
GROUP_ANY="Perfect predictions with ≥1 observed reversal"
GROUP_MEANINGFUL="Perfect predictions with a reversal and ≥2 observed decisions"
EARLY_NAMES=("All seeds","Correct reset","Wrong reset",*GROUPS)


def strata(d):
    base=np.ones(len(d["seed"]),dtype=bool)
    early={k:d["reset_group"]==j for j,k in enumerate(GROUPS)}
    good=(d["reset_group"]%2)==0
    later=d["later_errors"]>0
    perfect=good&~later
    witnessed=d["post"][:,:,1].sum(axis=1)>0
    meaningful=d["post"][:,:,2].sum(axis=1)>0
    t=d["post"]
    f=lambda k:t[:,0,k]>0
    result={"All seeds":base,"Correct reset":good,"Wrong reset":~good,**early,
        "Correct reset, no later errors":good&~later,"Correct reset, later errors":good&later,
        "Wrong reset, no later errors":~good&~later,"Wrong reset, later errors":~good&later,
        "No later observed decisions":d["steps"]==1,
        "At least one observed BUY→SELL":f(1),"BUY→SELL correct at first eligible decision":f(3),
        "BUY→SELL delayed matching prediction":f(4),"BUY→SELL persistent false BUY":f(5),
        "BUY→SELL persistent false BUY, ≥2 observations":f(6),
        "SELL→BUY correct at first eligible decision":t[:,1,3]>0,"SELL→BUY delayed matching prediction":t[:,1,4]>0,
        "SELL→BUY persistent false SELL":t[:,1,5]>0,
        GROUP_NONE:perfect,GROUP_ANY:perfect&witnessed,GROUP_MEANINGFUL:perfect&meaningful,
        "Perfect predictions with ≥1 later decision":perfect&(d["steps"]>1),
        "Correct throughout observed BUY→SELL epochs":f(1)&(t[:,0,7]==0),
        "Observed BUY→SELL, longest wrong run 0":f(1)&(t[:,0,9]==0),
        "Observed BUY→SELL, longest wrong run 1":f(1)&(t[:,0,9]==1),
        "Observed BUY→SELL, longest wrong run 2":f(1)&(t[:,0,9]==2),
        "Observed BUY→SELL, longest wrong run ≥3":f(1)&(t[:,0,9]>=3)}
    return result,{label:d["error_origin"]==i for i,label in enumerate(ORIGINS)}


def nmean(values,mask):
    return float(values[mask].mean()) if mask.any() else None


def reward_groups(meta,d,groups,kind,*,bootstrap=True):
    lots=meta["inventory"]
    n=len(d["seed"])
    all_rows=[]
    cached={}
    for key,mask in groups.items():
        size=int(mask.sum())
        p=d["post"]
        common=dict(meta,group=key,group_type=kind,cohort_seeds=n,n=size,frequency=size/n,
                    observed_buy_to_sell=int(p[mask,0,1].sum()),observed_sell_to_buy=int(p[mask,1,1].sum()),
                    observed_reversals=int(p[mask,:,1].sum()),with_observed_reversal=int((p[mask,:,1].sum(axis=1)>0).sum()),
                    meaningful_reversals=int(p[mask,:,2].sum()),post_observation_seconds=float(p[mask,:,13].sum()),
                    binary_decisions=int(d["steps"][mask].sum()),without_later_decision=int((d["steps"][mask]==1).sum()),
                    binary_mean_reward=nmean(d["reward"][:,1],mask),g_mean_reward=nmean(d["reward"][:,0],mask),
                    oracle_mean_reward=nmean(d["reward"][:,2],mask),
                    mean_binary_completion_s=nmean(d["completion"][:,1],mask),mean_g_completion_s=nmean(d["completion"][:,0],mask),
                    mean_oracle_completion_s=nmean(d["completion"][:,2],mask),
                    mean_binary_remaining_at_5s=nmean(lots-d["sold"][:,1,1],mask),
                    mean_g_remaining_at_5s=nmean(lots-d["sold"][:,0,1],mask),
                    mean_oracle_remaining_at_5s=nmean(lots-d["sold"][:,2,1],mask),
                    mean_binary_minus_g_remaining_at_15s=nmean(d["sold"][:,0,3]-d["sold"][:,1,3],mask),
                    mean_binary_minus_oracle_remaining_at_15s=nmean(d["sold"][:,2,3]-d["sold"][:,1,3],mask))
        packed=np.packbits(mask).tobytes()
        if packed not in cached:
            results=[]
            for contrast,i,j in CONTRASTS:
                values=d["reward"][mask,i]-d["reward"][mask,j]
                units=d["ticks"][mask,i]-d["ticks"][mask,j]
                result=summary(values,"audit60 group",meta["condition"],key,contrast,bootstrap=bootstrap,reward_ticks=units,lots=lots)
                contribution=int(units.sum())
                result.update(dict(contrast=contrast,contribution_native_ticks=contribution,
                    contribution_to_cell_mean=contribution/(n*lots),
                    sample_unit="matched initialization seed",interval_kind="exploratory percentile from 20,000 whole-seed draws"))
                results.append(result)
            cached[packed]=results
        for stat in cached[packed]:
            all_rows.append(dict(common,**{k:v for k,v in stat.items() if k!="n"}))
    return all_rows


def check_partition(meta,d,rows):
    for contrast,i,j in CONTRASTS:
        raw=sum(q["contribution_native_ticks"] for q in rows if q["contrast"]==contrast)
        truth=int((d["ticks"][:,i]-d["ticks"][:,j]).sum())
        require(raw==truth,"Descriptive group contributions do not exactly sum to the cell paired difference.")


def probability_distribution(meta,d):
    p=d["p"]; truth=d["truth"]
    edges=np.linspace(0.,1.,21)
    rows=[]
    for label,mask in (("BUY",truth),("SELL",~truth)):
        values=p[mask]
        size=len(values)
        wrong=(values<.5) if label=="BUY" else (values>=.5)
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            select=(values>=lo)&((values<=hi) if i==19 else (values<hi))
            total=int(select.sum())
            rows.append(dict(meta,true_regime=label,low=float(lo),high=float(hi),closed_right=i==19,
                denominator=size,observations=total,wrong_predictions=int((select&wrong).sum()),
                fraction=total/size,average_probability=nmean(values,select)))
    return rows


def first_window(meta,d,groups):
    lots=meta["inventory"]
    out=[]
    decomp=[]
    for label in EARLY_NAMES:
        m=groups[label]
        n=int(m.sum())
        for j,policy in enumerate(POLICIES):
            q=d["sold"][m,j,1]
            r=d["settled"][m,j,1]
            qty=int(q.sum())
            row=dict(meta,group=label,policy=policy,seeds=n,cohort_seeds=len(m),native_window="decision 0 through first settled 5-second boundary",
                mean_first_market_allocation=nmean(d["actions"][:,j,0],m),mean_first_wait_allocation=nmean(d["actions"][:,j,6],m),
                mean_market_submitted_lots=nmean(d["submitted"][:,j,0],m),mean_limit_submitted_lots=nmean(d["submitted"][:,j,1],m),
                mean_unallocated_or_inactive_lots=nmean(lots-d["submitted"][:,j,:].sum(axis=-1),m),
                mean_filled_lots=float(q.mean()) if n else None,share_of_parent_order=float(q.mean()/lots) if n else None,
                mean_remaining_lots=float(lots-q.mean()) if n else None,no_fill_episodes=int((q==0).sum()),
                mean_settlement_s=nmean(d["first_end"][:,j],m),
                volume_weighted_vwap_relative_to_native_reference=float(r.sum()/qty) if qty else None,
                mean_settled_reward=float(r.mean()/lots) if n else None,
                mean_filled_lots_minus_g=nmean(d["sold"][:,j,1]-d["sold"][:,0,1],m),
                mean_reward_minus_g=nmean((d["settled"][:,j,1]-d["settled"][:,0,1])/lots,m))
            for k in range(1,6):
                row[f"mean_limit_submitted_level_{k}_lots"]=nmean(d["level_submitted"][:,j,k],m)
            if j==1:
                row.update(mean_native_active_filled_lots=nmean(d["binary_first_active"],m),
                           mean_native_passive_filled_lots=nmean(d["binary_first_passive"],m),
                           mean_first_native_fill_s=float(d["binary_first_fill_time"][m&(d["sold"][:,1,1]>0)].mean()) if qty else None,
                           direct_absolute_binary_vwap=float(d["binary_first_gross"][m].sum()/qty) if qty else None)
            out.append(row)
        for tag,i,j in CONTRASTS:
            a,b=d["sold"][m,i,1],d["sold"][m,j,1]
            ra,rb=d["settled"][m,i,1].astype(float),d["settled"][m,j,1].astype(float)
            common=(a>0)&(b>0)
            px=ra[common]/a[common]; py=rb[common]/b[common]
            quantity=(a[common]-b[common])*(px+py)/2
            price=(a[common]+b[common])*(px-py)/2
            one=(ra-rb)[~common]
            require(abs(float(quantity.sum()+price.sum()+one.sum()-(ra-rb).sum()))<1e-9,
                    "Exact matched price/quantity account did not reconcile.")
            decomp.append(dict(meta,group=label,contrast=tag,seeds=n,both_fill_seeds=int(common.sum()),
                one_fills_seeds=int(((a>0)^(b>0)).sum()),neither_fills_seeds=int(((a==0)&(b==0)).sum()),
                quantity_component_per_seed=float(quantity.sum()/(n*lots)) if n else None,
                relative_price_component_per_seed=float(price.sum()/(n*lots)) if n else None,
                one_sided_fill_residual_per_seed=float(one.sum()/(n*lots)) if n else None,
                observed_first_window_reward_gap=float((ra-rb).mean()/lots) if n else None,
                method="symmetric accounting on both-filled seeds and separate exact one-sided contribution"))
    return out,decomp


def cumulative(meta,d,groups):
    lots=meta["inventory"]
    series=[]
    focus=(*EARLY_NAMES,GROUP_NONE,GROUP_MEANINGFUL,
           "BUY→SELL delayed matching prediction","BUY→SELL persistent false BUY, ≥2 observations")
    for group in focus:
        m=groups[group]
        n=int(m.sum())
        for k,time in enumerate(CLOCK):
            for tag,i,j in CONTRASTS:
                ra,rb=d["settled"][:,i,k],d["settled"][:,j,k]
                a,b=d["sold"][:,i,k],d["sold"][:,j,k]
                act=d["live"][:,i,k]&d["live"][:,j,k]&m
                series.append(dict(meta,group=group,contrast=tag,nominal_clock_s=int(time),n=n,
                    candidate_active_at_clock=int(d["live"][m,i,k].sum()),comparator_active_at_clock=int(d["live"][m,j,k].sum()),
                    both_active_at_clock=int(act.sum()),mean_cumulative_reward_gap=nmean((ra-rb)/lots,m),
                    mean_cumulative_reward_gap_both_active_descriptive=nmean((ra-rb)/lots,act),
                    mean_cumulative_filled_gap_lots=nmean(a-b,m),mean_cumulative_filled_gap_parent_share=nmean((a-b)/lots,m),
                    candidate_mean_sold_lots=nmean(a,m),comparator_mean_sold_lots=nmean(b,m),
                    interpretation="all seeds with completed paths carried forward; strictly prior settled intervals at clock"))
    return series


def event_tables(meta,events,d):
    e=[]
    age=[]
    for k,side in enumerate(DIRECTION):
        x=d["post"][:,k,:]
        total=x.sum(axis=0)
        cols=("executed","observed","observed_with_two","first_observation_correct","delayed","persistent",
              "persistent_with_two","false_decisions","decisions","episode_max_streak_unused","wrong_seconds",
              "elapsed_native_epoch_seconds","wrong_seconds_before_first_observation","observed_epoch_seconds",
              "censored_wrong_end","false_returns","isolated_runs","two_error_runs","three_or_more_error_runs",
              "terminated_with_error","reversed_with_error")
        v={name:float(value) if i in (10,11,12,13) else int(value)
           for i,(name,value) in enumerate(zip(cols,total,strict=True)) if i!=9}
        e.append(dict(meta,reversal_direction=side,matched_seeds=len(x),
                      episodes_with_observed_reversal=int((x[:,1]>0).sum()),
                      episodes_with_persistent_error=int((x[:,5]>0).sum()),
                      episodes_with_persistent_two_observations=int((x[:,6]>0).sum()),
                      episodes_with_false_return=int((x[:,15]>0).sum()),
                      executed_without_observation=int(total[0]-total[1]),**v,
                      false_decision_rate=float(total[7]/total[8]) if total[8] else None,
                      wrong_seconds_rate=float(total[10]/total[11]) if total[11] else None,
                      wrong_seconds_after_first_observation_rate=float((total[10]-total[12])/total[13]) if total[13] else None,
                      **{f"median_{key}_delay_seconds":float(np.median(events.delays[side,key])) if events.delays[side,key] else None
                         for key in ("first","two","stable")},
                      first_delay_n=len(events.delays[side,"first"]),stable_delay_n=len(events.delays[side,"stable"]),
                      two_delay_n=len(events.delays[side,"two"])))
        require(v["first_observation_correct"]+v["delayed"]+v["persistent"]==v["observed"],
                "Post-reversal outcome categories are not exhaustive.")
        for i,label in enumerate(BINS):
            c=events.ages[side,i]
            n=c["n"]
            age.append(dict(meta,reversal_direction=side,elapsed_bin_seconds=label,observed_decisions=n,
                false_decisions=c["wrong"],false_prediction_rate=c["wrong"]/n if n else None,
                average_p_buy=c["sum_p"]/n if n else None,
                mean_confidence_when_wrong=c["sum_wrong_confidence"]/c["wrong"] if c["wrong"] else None,
                elapsed_seconds=c["total_seconds"],wrong_seconds=c["wrong_seconds"],observed_seconds=c["observed_seconds"],
                wrong_seconds_observed=c["observed_wrong_seconds"],
                wrong_time_rate=c["wrong_seconds"]/c["total_seconds"] if c["total_seconds"] else None,
                wrong_time_rate_after_first_observation=c["observed_wrong_seconds"]/c["observed_seconds"] if c["observed_seconds"] else None,
                denominator="valid pre-action decisions or actual clock exposure within executed epoch"))
    return e,age


def concentration(values,alpha):
    if not len(values):
        return None,None,None
    n=math.ceil(alpha*len(values))
    bottom=np.partition(values,n-1)[:n]
    return n,float(bottom.mean()),float(np.maximum(-bottom,0).sum())


def tail_diagnostics(meta,d,groups,legs):
    out=[]
    def add(domain,window,tag,values,group):
        losses=float(np.maximum(-values,0).sum())
        for a in (.01,.05):
            k,avg,gross=concentration(values,a)
            out.append(dict(meta,domain=domain,window=window,comparison=tag,group=group,n=len(values),
                fraction=a,lowest_number=k,lowest_mean=avg,lowest_gross_adverse=gross,gross_adverse=losses,
                fraction_of_gross_adverse_in_lowest=gross/losses if losses and gross is not None else None,
                mean_excluding_lowest=(float((values.sum()-avg*k)/(len(values)-k)) if k is not None and k<len(values) else None)))
    for name in ("All seeds","Correct reset","Wrong reset",GROUP_MEANINGFUL,"BUY→SELL persistent false BUY, ≥2 observations"):
        mask=groups[name]
        for tag,i,j in CONTRASTS:
            early=(d["settled"][:,i,1]-d["settled"][:,j,1])/meta["inventory"]
            add("matched seed","first settled 5s",tag,early[mask],name)
            add("matched seed","complete episode",tag,(d["reward"][:,i]-d["reward"][:,j])[mask],name)
    for name,value in legs.items():
        add("individual Binary native fill leg",name,"Binary matched proceeds relative to its native bid",np.asarray(value),"All seeds")
    return out
