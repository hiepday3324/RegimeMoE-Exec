
"""Populate the matched-seed ledger and verify recorded execution against native accounting."""
from collections import Counter
from fractions import Fraction

import numpy as np

from audit60_archives import primary_batches
from audit60_io import POLICIES, SCHEDULES, require
from audit60_paths import (CLOCK, DIRECTION, GROUPS, EventCounter, divergence, record_reset,
                           reset_group, reset_orders, settled_clock, write_windows)
from audit60_summary import CONTRASTS, ORIGINS
from audit_data import ticks

POST_KEYS=("executed","observed","observed_two","first_correct","delayed","persistent","persistent_two",
           "wrong_decisions","decisions","max_streak","wrong_seconds","epoch_seconds","wrong_before_obs",
           "observed_epoch_seconds","censored_wrong","wrong_after_correct","one","two","three",
           "terminated_with_error","reversed_with_error")
BRIDGE_FIELDS=("inventory","scenario","seed","reset_group","earliest_error_origin","later_errors",
               "binary_observed_reversals","binary_meaningful_post_reversal_epochs","g_reward","binary_reward","oracle_reward",
               "binary_minus_g","binary_minus_oracle","oracle_minus_g","bg_native_ticks","bo_native_ticks","og_native_ticks")
DIFF_TIMES=("first_binary_error_s","first_observation_diff_s","first_expert_diff_s","first_action_diff_s",
            "first_pre_action_inventory_diff_s","first_pre_action_true_regime_diff_s","first_settlement_time_diff_decision_s",
            "first_fill_aggregate_diff_decision_s","first_fill_aggregate_comparable_by_s",
            "first_inventory_diff_at_joint_settlement_s","first_cumulative_native_reward_diff_at_joint_settlement_s",
            "first_cumulative_raw_binary64_diff_at_joint_settlement_s","first_settled_clock_inventory_diff_s",
            "first_settled_clock_reward_diff_s","first_unshared_decision_s","first_termination_diff_s")
FLAGS=("pre_error_common_state_exact","unexplained_execution_divergence_before_prediction_error","exact_initial_action",
       "exact_initial_settlement","identical_complete_execution_on_archived_fields",
       "first_route_error_matches_first_expert_disagreement","first_action_disagreement_at_first_error",
       "first_fill_aggregate_disagreement_assigned_to_first_error_decision","perfect_prediction_complete_match")
STREAK_GROUPS=("All seeds","Correct reset","Wrong reset",*GROUPS)


def allocation(seeds):
    n=len(seeds)
    three=(n,len(POLICIES))
    clocked=(*three,len(CLOCK))
    d={"seed":np.asarray(seeds,dtype=np.int64),"truth":np.empty(n,dtype=bool),"p":np.empty(n),
       "reset_group":np.empty(n,dtype=np.int8),"steps":np.empty(n,dtype=np.int8),"later_errors":np.empty(n,dtype=np.int8),
       "error_origin":np.empty(n,dtype=np.int8),"post":np.zeros((n,len(DIRECTION),len(POST_KEYS))),
       "temporal_regime":np.zeros((n,2,6)), "reward":np.empty(three),"ticks":np.empty(three,dtype=np.int32),
       "completion":np.empty(three),"first_end":np.empty(three),"passive_share":np.empty(three),
       "liquidation":np.empty(three,dtype=bool),"last_ticks":np.empty(three,dtype=np.int32),
       "last_volume_before":np.empty(three,dtype=np.int16),"real_events":np.empty(three,dtype=np.int8),
       "sold":np.empty(clocked,dtype=np.int16),"settled":np.empty(clocked,dtype=np.int32),"live":np.empty(clocked,dtype=bool),
       "actions":np.empty((*three,7),dtype=np.float32),"level_submitted":np.empty((*three,7),dtype=np.int16),
       "submitted":np.empty((*three,2),dtype=np.int16),"binary_first_active":np.empty(n,dtype=np.int16),
       "binary_first_passive":np.empty(n,dtype=np.int16),"binary_first_fill_time":np.full(n,np.nan),
       "binary_first_gross":np.empty(n),"binary_liquidated_lots":np.empty(n,dtype=np.int16),
       "binary_liquidation_native_ticks":np.empty(n,dtype=np.int32),"binary_horizon_reached":np.empty(n,dtype=bool)}
    return d


def temporal_exposure(ep,wrong):
    """Strictly causal decision labels plus realized clock exposure across executed event boundaries."""
    v=ep.steps
    total=np.zeros((2,6))
    for k,is_buy in enumerate((False,True)):
        seen=(v["time"]>0)&(v["buy"]==is_buy)
        miss=seen&wrong
        p=v["probability_buy"]
        total[k,0]=seen.sum()
        total[k,1]=miss.sum()
        total[k,4]=p[seen].sum()
        total[k,5]=(1-p[miss] if is_buy else p[miss]).sum()
    start=0.
    is_buy=bool(ep.e["initial_buy"])
    finish=float(ep.e["completion_seconds"])
    for end,side_after in (*ep.executed,(finish,None)):
        w=np.maximum(0.,np.minimum(v["next_time"],end)-np.maximum(v["time"],start))
        total[int(is_buy),2]+=w.sum()
        total[int(is_buy),3]+=w[v["expert"]!=(1 if is_buy else 2)].sum()
        start=end
        is_buy=side_after
    require(abs(total[:,2].sum()-finish)<1e-10,"Whole-episode true-regime time does not cover completion.")
    return total


def error_origin(ep,wrong):
    bad=np.flatnonzero(wrong)
    if not len(bad):
        return 4
    j=int(bad[0])
    if j==0:
        return 0
    if ep.steps[j]["recent_reversal"]<0:
        return 1
    return 3 if ep.steps[j]["buy"] else 2


def leg_account(ep,population,d,i,lots):
    f=ep.fills
    early=f["decision"]==0
    first=f[early]
    aq=int(first["quantity"][first["mode"]==0].sum())
    pq=int(first["quantity"][first["mode"]==1].sum())
    d["binary_first_active"][i]=aq
    d["binary_first_passive"][i]=pq
    d["binary_first_gross"][i]=np.dot(first["quantity"].astype(float),first["execution_price"])
    if len(first):
        d["binary_first_fill_time"][i]=float(first["native_event_seconds"][0])
    moved=f["quantity"]*(f["execution_price"]-ep.reference_bid)
    liq=f["native_terminal_liquidation"]
    require(np.isclose(moved.sum(),d["ticks"][i,1],atol=1e-10,rtol=0)
            and aq+pq==d["sold"][i,1,1],"Binary native fill legs do not reproduce the matched execution totals.")
    d["binary_liquidated_lots"][i]=f["quantity"][liq].sum()
    d["binary_liquidation_native_ticks"][i]=moved[liq].sum()
    d["binary_horizon_reached"][i]=bool(ep.e["completion_seconds"]==150)
    for name,mask in (("first settled 5s",early),("native forced liquidation only",liq)):
        population[name].extend((moved[mask]/lots).tolist())
    population["all native fill legs"].extend((moved/lots).tolist())


def cell(meta,seeds,g_events,models,writers):
    lots=meta["inventory"]
    scenario=meta["scenario"]
    root=allocation(seeds)
    proof=Counter()
    events=EventCounter()
    seen=Counter()
    divs={label:{key:Counter() for key in (*DIFF_TIMES,*FLAGS)} for label in STREAK_GROUPS}
    fill_legs={k:[] for k in ("first settled 5s","all native fill legs","native forced liquidation only")}
    total=0
    for offset,(batch,verified) in enumerate(primary_batches(lots,scenario,seeds,g_events,models)):
        require(all(seed==seeds[total+j] for j,(seed,_) in enumerate(batch)),"Matched seed order changed inside the audited cell.")
        for key in ("n","exact_probabilities"):
            proof[key]+=verified[key]
        proof["max_probability_error"]=max(proof["max_probability_error"],verified["max_probability_error"])
        for seed,paths in batch:
            i=total
            g,b,o=paths
            for ep in paths:
                proof["archived_decisions"]+=len(ep.steps)
            p=float(b.steps[0]["probability_buy"])
            y=bool(b.e["initial_buy"])
            group=reset_group(p,y)
            root["truth"][i]=y
            root["p"][i]=p
            root["reset_group"][i]=group
            root["steps"][i]=len(b.steps)
            settle=tuple(settled_clock(ep,lots) for ep in paths)
            order=(record_reset(lots,scenario,seed,group,paths,writers["reset_seed_ledger"])
                   if writers else [reset_orders(ep.steps[0]["action"],lots) for ep in paths])
            for j,(ep,(sold,reward,_,live),q) in enumerate(zip(paths,settle,order,strict=True)):
                v=ep.steps
                root["reward"][i,j]=ep.e["reward"]
                root["ticks"][i,j]=reward[-1]
                root["last_ticks"][i,j]=ticks(np.asarray([v[-1]["reward"]]),lots)[0]
                root["last_volume_before"][i,j]=v[-1]["volume_before"]
                root["completion"][i,j]=ep.e["completion_seconds"]
                root["first_end"][i,j]=v[0]["next_time"]
                root["passive_share"][i,j]=ep.e["passive_fill_share"]
                root["liquidation"][i,j]=ep.e["native_terminal_liquidation"]
                root["real_events"][i,j]=len(ep.executed)
                root["sold"][i,j]=sold
                root["settled"][i,j]=reward
                root["live"][i,j]=live
                root["actions"][i,j]=v[0]["action"]
                root["level_submitted"][i,j]=q
                root["submitted"][i,j]=(q[0],sum(q[1:-1]))
            leg_account(b,fill_legs,root,i,lots)
            raw=root["reward"][i]
            iu=root["ticks"][i]
            diff=tuple(float(raw[a]-raw[c]) for _,a,c in CONTRASTS)
            dt=tuple(int(iu[a]-iu[c]) for _,a,c in CONTRASTS)
            rational_g,rational_b,rational_o=map(Fraction.from_float,map(float,raw))
            require(dt[0]==dt[1]+dt[2] and rational_b-rational_g==(rational_b-rational_o)+(rational_o-rational_g),
                    "Per-seed reward bridge failed.")
            proof["exact_paired_bridge_rows"]+=1
            proof["raw_bridge_nonzero"]+=int(diff[0]!=diff[1]+diff[2])
            proof["raw_bridge_max_residual"]=max(proof["raw_bridge_max_residual"],abs(diff[0]-diff[1]-diff[2]))
            row,wrong=divergence(lots,scenario,seed,group,b,o,settle[1],settle[2],diff,
                                 writers.get("first_divergence_by_seed") if writers else None)
            first_error=row["first_binary_error_s"]
            row["first_route_error_matches_first_expert_disagreement"]=int(first_error==row["first_expert_diff_s"])
            row["first_action_disagreement_at_first_error"]=int(first_error is not None and first_error==row["first_action_diff_s"])
            row["first_fill_aggregate_disagreement_assigned_to_first_error_decision"]=int(
                first_error is not None and first_error==row["first_fill_aggregate_diff_decision_s"])
            row["perfect_prediction_complete_match"]=int(first_error is None and row["identical_complete_execution_on_archived_fields"])
            for label in ("All seeds","Wrong reset" if group%2 else "Correct reset",GROUPS[group]):
                seen[label]+=1
                for f in DIFF_TIMES:
                    if row[f] is not None:
                        divs[label][f][float(row[f])]+=1
                for f in FLAGS:
                    divs[label][f][True]+=row[f]
            root["later_errors"][i]=wrong[1:].sum()
            root["error_origin"][i]=error_origin(b,wrong)
            root["temporal_regime"][i]=temporal_exposure(b,wrong)
            counters=events.process(lots,scenario,seed,group,b,diff,
                       {side:writers[name] for side,name in zip(DIRECTION,("buy_to_sell_error_sequences","sell_to_buy_error_sequences"))}
                       if writers else None)
            root["post"][i]=[[counters[side][k] for k in POST_KEYS] for side in DIRECTION]
            if writers:
                write_windows(lots,scenario,seed,group,paths,settle,order,writers["seed_settlement_windows"])
                writers["binary_oracle_g_reward_bridge"].writerow((lots,scenario,seed,GROUPS[group],ORIGINS[root["error_origin"][i]],
                    int(root["later_errors"][i]),int(root["post"][i,:,1].sum()),int(root["post"][i,:,2].sum()),*map(float,raw),*diff,*dt))
            total+=1
        if offset%16==15:
            print(f"[archives] {meta['condition']} {total:,}/{len(seeds):,} matched seeds",flush=True)
    require(total==len(seeds) and proof["exact_paired_bridge_rows"]==len(seeds),"Cell did not close over exactly the source seeds.")
    require(np.array_equal(root["real_events"][:,1],root["post"][:,:,0].sum(axis=1)), "An executed Binary epoch went unaccounted for.")
    require(root["temporal_regime"][:,:,0].sum()==root["steps"].sum()-len(seeds)
            and root["temporal_regime"][:,:,1].sum()==root["later_errors"].sum(),"Whole Temporal coverage did not close.")
    require(np.array_equal(root["binary_liquidated_lots"]>0,root["liquidation"][:,1]),"Binary forced liquidation inventory did not close.")
    check_native=(root["settled"][:,:,-1]==root["ticks"]).all()
    require(check_native and (root["sold"][:,:,-1]==lots).all(),"Final native inventory or reward is inconsistent.")
    timeline=[]
    for label,counters in divs.items():
        for f in (*DIFF_TIMES,*FLAGS):
            c=counters[f]
            totals=int(c.total())
            vals=np.repeat(sorted(c),[c[k] for k in sorted(c)]) if f in DIFF_TIMES else np.asarray([])
            timeline.append(dict(meta,reset_stratum=label,field=f,cohort_seeds=seen[label],count=totals,
                                 rate=totals/seen[label],absent=seen[label]-totals,
                                 median_s=float(np.median(vals)) if len(vals) else None,
                                 first_s=float(vals[0]) if len(vals) else None,
                                 last_s=float(vals[-1]) if len(vals) else None,
                                 distribution="|".join(f"{k:g}:{c[k]}" for k in sorted(c)) if len(vals) else None))
    proof.update(seed_count=total,primary_policies=len(POLICIES),exact_reset_observations=total)
    return root,events,fill_legs,timeline,dict(proof)


def temporal_rows(meta,d):
    rows=[]
    x=d["temporal_regime"]
    for j,side in enumerate(("SELL","BUY")):
        n,bad,elapsed,unmatched,prob,confidence=x[:,j].sum(axis=0)
        rows.append(dict(meta,true_regime=side,later_pre_action_decisions=int(n),false_decisions=int(bad),
            temporal_error_rate=float(bad/n),mean_temporal_p_buy=float(prob/n),
            mean_confidence_when_wrong=float(confidence/bad) if bad else None,
            valid_episode_seeds=int((x[:,j,0]>0).sum()),total_realized_clock_seconds=float(elapsed),
            actual_wrong_specialist_seconds=float(unmatched),actual_wrong_specialist_time_rate=float(unmatched/elapsed),
            temporal_clock_rate_includes_reset_interval=True,
            temporal_decision_rate_excludes_reset=True))
    return rows


def native_rows(meta,d,groups):
    lots=meta["inventory"]
    result=[]
    for label in ("All seeds","Correct reset","Wrong reset",*GROUPS):
        m=groups[label]
        for j,p in enumerate(POLICIES):
            term=d["liquidation"][m,j]
            stop=d["completion"][m,j]
            rows=dict(meta,reset_stratum=label,policy=p,seeds=int(m.sum()),ending_at_horizon=int((stop==150).sum()),
                native_forced_liquidation_episodes=int(term.sum()),
                binary_mean_forced_quantity_all_seeds=float(d["binary_liquidated_lots"][m].mean()) if j==1 else None,
                binary_mean_forced_quantity_conditional=float(d["binary_liquidated_lots"][m][term].mean()) if j==1 and term.any() else None,
                binary_mean_forced_reward_contribution=float(d["binary_liquidation_native_ticks"][m].mean()/lots) if j==1 else None,
                mean_parent_lots_filled=float(d["sold"][m,j,-1].mean()),remaining_lots_at_terminal=0,
                mean_remaining_lots_at_5s=float(lots-d["sold"][m,j,1].mean()),
                mean_remaining_lots_at_15s=float(lots-d["sold"][m,j,3].mean()),
                mean_remaining_lots_at_145s=float(lots-d["sold"][m,j,29].mean()),
                mean_final_step_pre_action_inventory=float(d["last_volume_before"][m,j].mean()),
                mean_combined_final_step_reward=float(d["last_ticks"][m,j].mean()/lots),
                mean_passive_fill_share=float(d["passive_share"][m,j].mean()),
                mean_completion_s=float(stop.mean()),median_completion_s=float(np.median(stop)),
                mean_requested_reversal_count=len(SCHEDULES[meta["scenario"]]),
                realized_reversals=int(d["real_events"][m,j].sum()), requested_reversals_unreached=int(len(SCHEDULES[meta["scenario"]])*m.sum()-d["real_events"][m,j].sum()))
            result.append(rows)
    return result
