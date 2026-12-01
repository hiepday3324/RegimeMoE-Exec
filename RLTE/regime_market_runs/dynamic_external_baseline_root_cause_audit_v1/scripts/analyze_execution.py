"""Matched bootstrap and descriptive reward, timing and order diagnostics."""
from hashlib import sha256
import math

import numpy as np

from extract_tapes import AUDIT, CATEGORIES, EXTRACT, LEVELS, bank_key
from offline_inputs import (
    BOOT_SEED,EXTERNAL,HEUR,HORIZON,N,POLICIES,REGISTRATION,RESAMPLES,RL,SCHEDULES,STATIONARY,STATS,
    UNAVAILABLE,CELLS,cohort,describe,read,require,rows,seal,sha,sign_conclusion,table,
)

O,MOE="Oracle15","DualClock MoE"
REGIMES=("ALL","BUY","SELL")
PAIR_TYPES=((O,"SL"),(O,"TWAP"),(MOE,"TWAP"))
SOURCE="RL final decisions/*.npz and external final episodes/execution_archives/*.sqlite3"


def div(num,den):
    return float(num/den) if den else UNAVAILABLE


def mean(x):
    return float(np.mean(x)) if len(x) else UNAVAILABLE


def filter_regime(part,key):
    return np.ones(len(part),bool) if key=="ALL" else part["initial_buy"][:,0]==(key=="BUY")


def combo(q,s,p,r="ALL"):
    initial=() if r=="ALL" else ("BUY" if r=="BUY" else "SELL",)
    directions = initial[0] if initial else "both"
    if initial:
        directions=" → ".join(directions if not (i%2) else ("SELL" if directions=="BUY" else "BUY")
                              for i in range(len(SCHEDULES[s])+1))
    return dict(inventory=q,scenario=s,policy=p,initial_regime=r,scheduled_path=directions)


def offset_value(a,category):
    den=int(a["qty"][:,category].sum())
    return div(a["cash"][:,category].sum(),den)


def paired(ticks,q):
    r=ticks/q
    d=describe(r)
    return dict(n=d["n"],mean_paired_difference=d["mean"],sample_sd=d["sd"],median_paired_difference=d["median"],
                p05_paired_difference=d["p05"],wins=int((ticks>0).sum()),ties=int((ticks==0).sum()),
                losses=int((ticks<0).sum()),win_rate=mean(ticks>0),tie_rate=mean(ticks==0),loss_rate=mean(ticks<0))


def boot(x,seed):
    n,m=x.shape
    x=np.ascontiguousarray(x)
    draws=np.empty((RESAMPLES,m))
    rng=np.random.default_rng(seed)
    for i in range(0,RESAMPLES,64):
        batch=min(64,RESAMPLES-i)
        ids=rng.integers(0,n,size=(batch,n),dtype=np.int64)
        ids+=np.arange(batch)[:,None]*n
        counts=np.bincount(ids.ravel(),minlength=batch*n).reshape(batch,n)
        require(np.all(counts.sum(axis=1)==n),"Lost a matched bootstrap seed.")
        draws[i:i+batch]=counts@x/n
    return draws


def inference(bank):
    idx={p:i for i,p in enumerate(POLICIES)}
    reg=read(REGISTRATION)
    definitions=[(q,s,p) for q,s in CELLS for p in HEUR]
    require(reg["primary"]==[dict(inventory=q,scenario=s,contrast="Oracle15 minus "+p) for q,s,p in definitions],
            "Oracle primary family changed after registration.")
    ints=np.column_stack([bank[q,s]["reward_ticks"][:,idx[O]]-bank[q,s]["reward_ticks"][:,idx[p]]
                      for q,s,p in definitions])
    denominators=np.array([q for q,s,p in definitions])
    x=ints/denominators
    centers=x.mean(axis=0)
    se=x.std(axis=0,ddof=1)/math.sqrt(N)
    replicates=boot(x,BOOT_SEED)
    require(np.all(se>0),"Degenerate primary comparison.")
    maximum=np.max(np.abs((replicates-centers)/se),axis=1)
    critical=float(np.quantile(maximum,.95,method="higher"))
    low,high=centers-critical*se,centers+critical*se
    summary=[]
    for j,(q,s,p) in enumerate(definitions):
        summary.append(dict(inventory=q,scenario=s,candidate=O,comparator=p,
                            **paired(ints[:,j],q),simultaneous_ci95_low=float(low[j]),
                            simultaneous_ci95_high=float(high[j]),conclusion=sign_conclusion(low[j],high[j]),
                            method="20,000 matched draws, maximum absolute centered standardized statistic; 18 contrasts",
                            source=SOURCE))
    table("oracle_external_paired_comparisons.csv",summary)
    seal(STATS/"oracle_primary_bootstrap.json",dict(status="PASS",replicates=RESAMPLES,pcg64_seed=BOOT_SEED,
         family_size=len(definitions),critical_value=critical,centers=centers.tolist(),standard_errors=se.tolist(),
         maximum_sha256=sha256(maximum.astype("<f8").tobytes()).hexdigest(),
         aligned_reuse="one Dynamic seed index sampled jointly for all cells, inventories and policies"))
    scope=[]
    keys=[(q,s,l,r) for q,s in CELLS for l,r in PAIR_TYPES]
    tick=np.column_stack([bank[q,s]["reward_ticks"][:,idx[l]]-bank[q,s]["reward_ticks"][:,idx[r]]
                          for q,s,l,r in keys])
    for k,direction in enumerate(("BUY","SELL"),1):
        subset=filter_regime(bank[20,"S1"],direction)
        y=tick[subset]
        n=np.array([q for q,s,l,r in keys])
        intervals=np.quantile(boot(y/n,BOOT_SEED+k),[.025,.975],axis=0)
        for j,(q,s,left,right) in enumerate(keys):
            scope.append(dict(inventory=q,scenario=s,initial_regime=direction,candidate=left,comparator=right,
                              **paired(y[:,j],q),exploratory_ci95_low=float(intervals[0,j]),
                              exploratory_ci95_high=float(intervals[1,j]),
                              method="20,000 percentile paired seed draws within initial direction; marginal exploratory"))
    table("direction_specific_paired_comparisons.csv",scope)


def verify_absolute(absolute):
    p=EXTERNAL/"statistics/dynamic_paper_results_table.csv"
    locked={(int(r["inventory"]),r["scenario"],r["policy"]):r for r in rows(p)}
    require(len(locked)==len(absolute)==48,"Incomplete previous or current result table.")
    for r in absolute:
        key=(r["inventory"],r["scenario"],r["policy"])
        e=locked[key]
        require(int(e["n"])==r["n"] and abs(float(e["mean_reward"])-r["mean_reward"])<1e-12
                and abs(float(e["sample_sd"])-r["sample_sd"])<1e-12,"Absolute results differ from the sealed benchmark.")


def bridge(bank):
    cols={p:i for i,p in enumerate(POLICIES)}
    result=[]
    other=[]
    for q,s in CELLS:
        r=bank[q,s]["reward_ticks"]
        avg=r.mean(axis=0)
        leader=max(HEUR,key=lambda p:avg[cols[p]])
        ex,o,dual=r[:,cols[leader]],r[:,cols[O]],r[:,cols[MOE]]
        a,b=ex-o,o-dual
        require(np.array_equal(ex-dual,a+b),"Oracle reward bridge failed.")
        result.append(dict(inventory=q,scenario=s,strongest_external=leader,
                           external_minus_MoE=mean((ex-dual)/q),external_minus_Oracle=mean(a/q),
                           Oracle_minus_MoE=mean(b/q),external_minus_MoE_paired_sd=float(((ex-dual)/q).std(ddof=1)),
                           Oracle_minus_MoE_paired_sd=float((b/q).std(ddof=1)),n=len(r),exact_for_every_seed=True,
                           interpretation="arithmetic only; leader chosen descriptively by observed mean",source=SOURCE))
        for left,right in ((MOE,O),(MOE,leader),*( (O,p) for p in RL[:3])):
            other.append(dict(inventory=q,scenario=s,candidate=left,comparator=right,
                              **paired(r[:,cols[left]]-r[:,cols[right]],q),
                              inference="descriptive; prior sealed internal inference unchanged",source=SOURCE))
    table("oracle_reward_bridge.csv",result)
    table("secondary_paired_differences.csv",other)


def components(q,s,p,reg,a):
    for j,kind in enumerate(CATEGORIES):
        qty=a["qty"][:,j]
        price_proceeds=a["cash"][:,j]+a["reference_bid"].astype("i8")*qty
        n=int(qty.sum())
        yield dict(**combo(q,s,p,reg),category=kind,n=len(a),n_nonzero_qty=int((qty>0).sum()),
                   sum_lots=n,mean_lots=mean(qty),fraction_parent=mean(qty/q),
                   mean_reward_contribution=mean(a["cash"][:,j]/q),
                   per_episode_sample_sd=float((a["cash"][:,j]/q).std(ddof=1)),
                   fill_vwap=div(price_proceeds.sum(),n),fill_vwap_minus_each_reference=offset_value(a,j),
                   lot_weighted_time_s=div(a["time_lots"][:,j].sum(),n),
                   mean_total_reconstructed_reward=mean(a["reward_ticks"]/q),
                   zero_volume_rule="zero reward contribution and excluded from pooled per-lot price/time",source=SOURCE)


def compare_components(q,s,reg,pa,pb,a,b):
    for j,kind in enumerate(CATEGORIES):
        q_a,q_b=mean(a["qty"][:,j]),mean(b["qty"][:,j])
        p_a,p_b=offset_value(a,j),offset_value(b,j)
        # Use the present side's price only to close the identity for an absent component.
        center = 0 if not (q_a or q_b) else p_b if not q_a else p_a if not q_b else (p_a+p_b)/2
        volume = (q_a-q_b)*center/q
        price = ((p_a-p_b)*(q_a+q_b)/2/q) if q_a and q_b else 0.
        delta=a["cash"][:,j]-b["cash"][:,j]
        require(abs(mean(delta/q)-(volume+price))<1e-12,"Failed component volume-price identity.")
        yield dict(inventory=q,scenario=s,initial_regime=reg,candidate=pa,comparator=pb,category=kind,
                   **paired(delta,q),mean_lots_candidate=q_a,mean_lots_comparator=q_b,
                   candidate_fill_price_offset=p_a,comparator_fill_price_offset=p_b,
                   lot_weighted_time_candidate=div(a["time_lots"][:,j].sum(),a["qty"][:,j].sum()),
                   lot_weighted_time_comparator=div(b["time_lots"][:,j].sum(),b["qty"][:,j].sum()),
                   symmetric_quantity_term=volume,symmetric_price_term=price,
                   interpretation="exact descriptive mean product split. Absent component: full change listed as volume.",
                   source=SOURCE)


def timing(q,s,p,reg,a):
    stat=describe(a["completion"])
    for j,v in enumerate(("completion",*LEVELS)):
        arr=a["completion"] if v=="completion" else a["milestones"][:,j-1]
        yield dict(**combo(q,s,p,reg),metric="completion" if j==0 else f"time_to_{int(v*100)}_pct",
                   **(stat if j==0 else describe(arr)),fraction_before_terminal=mean(arr<HORIZON),
                   natural_completion_rate=mean(a["qty"][:,2]==0),source=SOURCE)


def reversals(q,s,p,reg,a):
    for i,t in enumerate(SCHEDULES[s]):
        central=a["pre_turn_remaining"][:,i]
        lower=a["pre_turn_remaining_min"][:,i]
        active=central>0
        exists=a["realized_s"][:,i]>=0
        after=a["lots_after_realized"][:,i]
        for scope,use in (("all_matched",np.ones(len(a),bool)),("still_holding_at_scheduled",active),("realized_turn",exists)):
            cnt=int(use.sum())
            yield dict(**combo(q,s,p,reg),turn_index=i+1,scheduled_seconds=t,scope=scope,n=cnt,
                       matched_base=len(a),completed_strictly_before_turn=int((a["completion"][use]<t).sum()),
                       completed_strictly_before_rate=mean(a["completion"][use]<t),
                       n_inventory_positive=int(active[use].sum()),n_realized=int(exists[use].sum()),
                       n_observed_at_live_boundary=int(a["observed_flags"][use,i].sum()),
                       mean_remaining_lots=mean(central[use]),min_bound_mean_remaining_lots=mean(lower[use]),
                       mean_remaining_parent_frac=mean(central[use]/q),mean_already_executed_frac=mean(1.-central[use]/q),
                       mean_lots_after_realized_turn=mean(after[use&exists]),
                       tied_passive_quantity_ambiguity_lots=int((central[use].astype(int)-lower[use]).sum()),
                       observed_definition=("compatibility observation marker strictly after actual turn" if p in HEUR
                                            else "active native decision strictly after actual turn"),
                       source=SOURCE)


def segment(q,s,p,reg,a):
    for i in range(len(SCHEDULES[s])+1):
        active=a["realized"]>=i
        label="both" if reg=="ALL" else (reg if not i%2 else "SELL" if reg=="BUY" else "BUY")
        qty=a["segment_lots"][:,i,:]
        cash=a["segment_ticks"][:,i,:]
        for scope,use in (("all_matched",np.ones(len(a),bool)),("segment_reached",active)):
            sumlots=int(qty[use].sum())
            yield dict(**combo(q,s,p,reg),segment_index=i,segment_direction=label,scope=scope,n=int(use.sum()),
                       base_n=len(a),n_with_nonzero_qty=int((qty[use].sum(axis=1)>0).sum()),
                       mean_executed_lots=mean(qty[use].sum(axis=1)),mean_executed_fraction=mean(qty[use].sum(axis=1)/q),
                       mean_passive_lots=mean(qty[use,0]),mean_aggressive_regular_lots=mean(qty[use,1]),
                       mean_terminal_lots=mean(qty[use,2]),
                       fill_vwap_minus_native_reference=div(cash[use].sum(),sumlots),
                       regular_vwap_minus_native_reference=div(cash[use,:2].sum(),qty[use,:2].sum()),
                       mean_native_reward_contribution=mean(cash[use].sum(axis=1)/q),
                       mean_passive_reward=mean(cash[use,0]/q),mean_regular_aggressive_reward=mean(cash[use,1]/q),
                       mean_terminal_reward=mean(cash[use,2]/q), source=SOURCE)


def activity(q,s,p,reg,a):
    n=len(a)
    decisions=int(a["active_decisions"].sum())
    fractions=[div((a["target_fracs"][:,k]*a["active_decisions"]).sum(),decisions)
               if p in RL else UNAVAILABLE for k in range(3)]
    regular_limit=a["requests_count"][:,1].sum()
    passive=a["qty"][:,0].sum()
    return dict(**combo(q,s,p,reg),n=n,active_observation_or_decision_boundaries=decisions,
                intended_market_fraction=fractions[0],intended_all_limit_fractions=fractions[1],
                intended_inactive_fraction=fractions[2],mean_requested_regular_market_lots=mean(a["submitted_lots"][:,0]),
                mean_requested_limit_lots=mean(a["submitted_lots"][:,1]),mean_num_regular_market_orders=mean(a["requests_count"][:,0]),
                mean_num_limit_orders=mean(a["requests_count"][:,1]),mean_regular_cancel_requests=mean(a["requests_count"][:,2]),
                mean_terminal_cancel_requests=mean(a["requests_count"][:,3]),mean_regular_passive_filled_lots=mean(a["qty"][:,0]),
                mean_regular_aggressive_filled_lots=mean(a["qty"][:,1]),passive_fill_share_parent=mean(a["qty"][:,0]/q),
                regular_aggressive_fill_share_parent=mean(a["qty"][:,1]/q),
                order_fill_prob_at_least_one_lot=div(a["passive_resting_orders"].sum(),regular_limit)
                   if p in ("SL","TWAP") else UNAVAILABLE,
                lot_weighted_passive_resting_seconds_low=div(a["rest_life_lot_seconds"][:,0].sum(),passive)
                   if p in ("SL","TWAP") else UNAVAILABLE,
                lot_weighted_passive_resting_seconds_high=div(a["rest_life_lot_seconds"][:,1].sum(),passive)
                   if p in ("SL","TWAP") else UNAVAILABLE,
                passive_age_identified_share=div(a["passive_age_identified_lots"].sum(),passive)
                   if p in ("SL","TWAP") else UNAVAILABLE,
                mean_passive_cross_reversal_lots_lower_bound=mean(a["persistent_lots"][:,0]),
                mean_passive_cross_reversal_lots_upper_bound=(mean(a["persistent_lots"][:,1]) if p not in RL else UNAVAILABLE),
                persistence_definition=("actual reversal between matched native submission and fill, with ID/time bounds"
                                        if p not in RL else "guaranteed lots after actual reversal and before next action; fill IDs absent"),
                aggressive_regular_lots_with_pre_action_quotes=int(a["exact_quote_reg_lots"].sum()),
                aggressive_regular_vwap_minus_pre_action_best_bid=div(a["exact_quote_slippage"].sum(),a["exact_quote_reg_lots"].sum()),
                passive_fill_price_vs_current_quotes=UNAVAILABLE,source=SOURCE)


def cancellations(q,s,p,reg,a):
    for kind,values in zip(("retain expert","switch expert"),a["cancellation_stats"].sum(axis=0)):
        eligible,cancel,both,count,outstanding=(int(x) for x in values)
        yield dict(**combo(q,s,p,reg),episode_count=len(a),prior_resting_positive_decisions=eligible,
                   decision_relation=kind,decisions_with_cancellation=cancel,decisions_with_cancel_and_limit_request=both,
                   cancellations_per_eligible_decision=div(count,eligible),
                   rate_cancellation_any=div(cancel,eligible),rate_cancel_and_place=div(both,eligible),
                   mean_outstanding_lots_before=div(outstanding,eligible),
                   caveat="endogenous decision grouping; cancel plus new limit does not establish same-order repricing")


def terminal(q,s,p,reg,a):
    qty=a["qty"][:,2]
    t=qty>0
    r=a["qty"][:,:2].sum(axis=1)>0
    mean_offset=a["cash"][t,2]/qty[t]
    before=a["cash"][t&r,:2].sum(axis=1)/a["qty"][t&r,:2].sum(axis=1)
    after=a["cash"][t&r,2]/qty[t&r]
    volume=int(qty.sum())
    slippage=(a["terminal_best"][t]-a["reference_bid"][t])*qty[t]-a["cash"][t,2]
    return dict(**combo(q,s,p,reg),**describe(qty),liquidation_episodes=int(t.sum()),liquidation_rate=mean(t),
                mean_residual_if_liquidated=mean(qty[t]),median_residual_if_liquidated=describe(qty[t])["median"],
                p95_residual_if_liquidated=describe(qty[t])["p95"],max_residual=int(qty.max()),
                terminal_fill_vwap=div((a["cash"][:,2]+a["reference_bid"].astype("i8")*qty).sum(),volume),
                terminal_fill_vwap_relative_to_each_reference=div(a["cash"][:,2].sum(),volume),
                mean_episode_terminal_price_relative_to_reference=mean(mean_offset),
                episodes_with_both_regular_and_terminal_fills=int((t&r).sum()),
                mean_terminal_minus_earlier_regular_vwap=mean(after-before),
                mean_terminal_reward_contribution=mean(a["cash"][:,2]/q),
                mean_terminal_reward_if_liquidated=mean(a["cash"][t,2]/q),
                mean_terminal_depth_levels_crossed=mean(a["terminal_unique_levels"][t]),
                terminal_fill_vwap_minus_best_bid=div(-slippage.sum(),volume),
                fill_top_bid_definition="highest matched bid at native sweep, also directly checked against external pre-call bid",
                source=SOURCE)


def terminal_pairs(q,s,reg,oracle,twap):
    advantage=twap["reward_ticks"]-oracle["reward_ticks"]
    t=twap["qty"][:,2]>oracle["qty"][:,2]
    o=oracle["completion"]<twap["completion"]
    paired_wins=advantage>0
    dp=twap["cash"][:,0]-oracle["cash"][:,0]
    dt=twap["cash"][:,2]-oracle["cash"][:,2]
    late=twap["timing_cash"][:,1]-oracle["timing_cash"][:,1]
    both=(twap["timing_qty"][:,1]>0)&(oracle["timing_qty"][:,1]>0)
    price_higher=twap["timing_cash"][:,1]*oracle["timing_qty"][:,1]>oracle["timing_cash"][:,1]*twap["timing_qty"][:,1]
    cases={"twap_higher_reward":paired_wins,
           "twap_higher_reward_and_more_terminal":paired_wins&t,
           "oracle_higher_reward_and_earlier":(advantage<0)&o,
           "ordinary_passive_dominates":paired_wins&(dp>0)&(2*dp>advantage)&(dp>=dt),
           "late_price_dominates":paired_wins&(2*late>advantage)&both&price_higher}
    for name,k in cases.items():
        yield dict(inventory=q,scenario=s,initial_regime=reg,pattern=name,n_total=len(k),n_pattern=int(k.sum()),
                   fraction=mean(k),twap_reward_win_count=int(paired_wins.sum()),
                   mean_twap_minus_oracle=mean(advantage[k]/q),
                   mean_twap_minus_oracle_passive=mean(dp[k]/q),mean_twap_minus_oracle_terminal=mean(dt[k]/q),
                   mean_twap_minus_oracle_late_120_contribution=mean(late[k]/q),
                   mean_twap_minus_oracle_terminal_lots=mean(twap["qty"][k,2].astype(int)-oracle["qty"][k,2]),
                   caveat="patterns can overlap. The contribution for an incomplete fill tape is descriptive only.",
                   source=SOURCE)


def build(bank):
    absolute,direction,component,paired_c,times,exposure,segments,orders,cancel,term,patterns=[],[],[],[],[],[],[],[],[],[],[]
    for q,s in CELLS:
        part=bank[q,s]
        for reg in REGIMES:
            mask=filter_regime(part,reg)
            for j,p in enumerate(POLICIES):
                a=part[mask,j]
                stat=describe(a["reward_ticks"]/q)
                values=dict(**combo(q,s,p,reg),n=stat["n"],mean_reward=stat["mean"],sample_sd=stat["sd"],
                            median_reward=stat["median"],p05_reward=stat["p05"],
                            natural_completion_rate=mean(a["qty"][:,2]==0),mean_completion_s=mean(a["completion"]),
                            passive_share_parent=mean(a["qty"][:,0]/q),mean_terminal_lots=mean(a["qty"][:,2]),
                            source=SOURCE)
                (absolute if reg=="ALL" else direction).append(values)
                component.extend(components(q,s,p,reg,a))
                times.extend(timing(q,s,p,reg,a))
                exposure.extend(reversals(q,s,p,reg,a))
                segments.extend(segment(q,s,p,reg,a))
                orders.append(activity(q,s,p,reg,a))
                term.append(terminal(q,s,p,reg,a))
                if p in RL:
                    cancel.extend(cancellations(q,s,p,reg,a))
            for h in ("SL","TWAP"):
                for ref in (O,MOE):
                    a,b=part[mask,POLICIES.index(h)],part[mask,POLICIES.index(ref)]
                    paired_c.extend(compare_components(q,s,reg,h,ref,a,b))
            patterns.extend(terminal_pairs(q,s,reg,part[mask,POLICIES.index(O)],part[mask,POLICIES.index("TWAP")]))
    verify_absolute(absolute)
    outputs=dict(final_reward_comparison=absolute,direction_specific_results=direction,reward_decomposition=component,
                 paired_reward_components=paired_c,execution_timing=times,inventory_at_reversals=exposure,
                 actual_regime_segments=segments,passive_aggressive_analysis=orders,specialist_cancel_analysis=cancel,
                 terminal_liquidation_analysis=term,matched_terminal_patterns=patterns)
    for name,values in outputs.items():
        table(name+".csv",values)


def stationary_summary(bank):
    external=[]
    _,seeds=cohort()
    for q in (20,60):
        b=bank[q,"Stationary"]
        reference={int(r["seed"]):r["native_direction"]=="buy" for r in rows(STATIONARY[q]/"episodes.csv")
                   if r["policy"]==f"G{q}"}
        expect=np.array([reference[seed] for seed in seeds[q]])
        require(np.all(b["initial_buy"]==expect[:,None]),"Stationary matched seed labels mismatch.")
        for i,p in enumerate(HEUR):
            for side in REGIMES:
                a=b[filter_regime(b,side),i]
                external.extend(components(q,"Stationary",p,side,a))
    table("stationary_external_fill_components.csv",external)


def run():
    receipt=read(AUDIT)
    require(receipt["status"]=="PASS" and sha(EXTRACT)==receipt["extracted_sha256"],"Need a passing fill reconstruction.")
    with np.load(EXTRACT,allow_pickle=False) as bundle:
        bank={(q,s):bundle[bank_key(q,s)] for q,s in (*CELLS,(20,"Stationary"),(60,"Stationary"))}
    inference(bank)
    print("[analysis] Matched primary and direction-specific bootstraps finished",flush=True)
    bridge(bank)
    build(bank)
    stationary_summary(bank)
    print("[analysis] Reward, timing, action and terminal tables finished",flush=True)


if __name__ == "__main__":
    run()
