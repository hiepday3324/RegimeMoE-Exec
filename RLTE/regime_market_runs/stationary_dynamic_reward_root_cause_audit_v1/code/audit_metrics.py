"""Native priced leg accounting and matched observation/execution diagnostics."""
from collections import defaultdict
import csv
from itertools import product

import numpy as np

from audit_data import ticks
from audit_io import CONDITIONS, EFFECTS, HORIZON, LOTS, MATCHES, ORACLE, OWNER, POLICIES, REVERSAL, STATS, require
from audit_statistics import REGIMES, population
from audit_store import offsets
from run_audit import table

GRID=np.arange(0,HORIZON,15)
CLOCK_FIELDS=("market_order_flow_imbalance","limit_order_flow_imbalance",
              "cancellation_flow_imbalance","short_midpoint_drift_div10")
PHASES=("before_native_75s_turn","after_native_75s_turn")
PHASE_COLS=("decisions","lots","market_lots","limit_lots","gross","reward","active_seconds","entry_lots","exit_lots",
            "terminal_lots","terminal_reward","quote_lots","quote_reward","midpoint_move_reward","fill_vs_midpoint_reward",
            "missing_quote_reward","phase_eligible","orders_market","orders_limit","orders_cancel","submitted_market",
            "submitted_limit","cancelled_lots","decision_action_market_sum","decision_action_inactive_sum",
            "quoted_active_lots","quoted_passive_lots","active_minus_bid_cash","passive_minus_ask_cash")
P={x:i for i,x in enumerate(PHASE_COLS)}
GRID_COLS=("bid","ask","bid_depth_5","ask_depth_5","inventory_pre_action","regime_buy_if_observed","settled_remaining",
           "settled_reward","changed_depth_slots","max_depth_log_change")
CORE=("reward","lots","market_lots","limit_lots","terminal_lots","terminal_reward","quote_reward",
      "midpoint_move_reward","fill_vs_midpoint_reward","missing_quote_reward","submitted_market","submitted_limit",
      "cancelled_lots","orders_cancel")


def divide(a,b):
    return float(a/b) if b else None


def feature_names(lot):
    return ("elapsed_fraction","inventory_fraction","bid_drift_div10","mid_drift_div10","spread_div10",
           "top5_order_book_imbalance",*(f"best_bid_depth_norm_{i+1}" for i in range(5)),
           *(f"best_ask_depth_norm_{i+1}" for i in range(5)),
           *(f"ask_working_fraction_level_{i+1}" for i in range(5)),"ask_working_fraction_outside","inactive_fraction",
           *(f"native_order_level_slot_{i+1}" for i in range(lot)),
           *(f"native_queue_position_slot_{i+1}" for i in range(lot)),*CLOCK_FIELDS)


def native_phase_and_paths(lot,data):
    e,d,f,o,q=(data[x] for x in ("episodes","decisions","fills","orders","quotes"))
    n=len(e)
    start,_,ep,_=offsets(e)
    phase_f=2*f["episode"]+f["after_cut"]
    phase_o=2*o["episode"]+o["after_cut"]
    phase_d=2*ep+(d["time"]>REVERSAL)
    terms=np.zeros((n,2,len(PHASE_COLS)))
    target=terms.reshape(-1,len(PHASE_COLS))
    qty=f["qty"].astype(float)
    price=f["price"]
    reference=data["reference_bid"][f["episode"]]
    midpoint=(f["bid"]+f["ask"])/2
    has=np.isfinite(midpoint)
    net=qty*(price-reference)/lot
    mid_reward=np.where(has,qty*(midpoint-reference)/lot,0.)
    micro=np.where(has,qty*(price-midpoint)/lot,0.)
    active_quote=(f["mode"]==0)&np.isfinite(f["bid"])
    passive_quote=(f["mode"]==1)&np.isfinite(f["ask"])
    measure_fit={
        "lots":qty,"market_lots":qty*(f["mode"]==0),"limit_lots":qty*(f["mode"]==1),"gross":qty*price,
        "reward":net,"terminal_lots":qty*f["liquidation"],"terminal_reward":net*f["liquidation"],
        "quote_lots":qty*has,"quote_reward":net*has,"midpoint_move_reward":mid_reward,
        "fill_vs_midpoint_reward":micro,"missing_quote_reward":net*~has,
        "quoted_active_lots":qty*active_quote,"quoted_passive_lots":qty*passive_quote,
        "active_minus_bid_cash":np.where(active_quote,qty*(price-f["bid"]),0.),
        "passive_minus_ask_cash":np.where(passive_quote,qty*(price-f["ask"]),0.),
    }
    for k,v in measure_fit.items():
        target[:,P[k]]=np.bincount(phase_f,weights=v,minlength=2*n)
    terms[:,0,P["entry_lots"]]=lot
    terms[:,0,P["exit_lots"]]=terms[:,1,P["entry_lots"]]=lot-terms[:,0,P["lots"]]
    ends=e["completion_seconds"]
    terms[:,0,P["active_seconds"]]=np.minimum(ends,REVERSAL)
    terms[:,1,P["active_seconds"]]=np.maximum(ends-REVERSAL,0)
    target[:,P["decisions"]]=np.bincount(phase_d,minlength=2*n)
    terms[:,:,P["phase_eligible"]]=((terms[:,:,P["active_seconds"]]>0)|
                                   (terms[:,:,P["lots"]]>0)|(terms[:,:,P["decisions"]]>0))
    target[:,P["decision_action_market_sum"]]=np.bincount(phase_d,weights=d["action"][:,0],minlength=2*n)
    target[:,P["decision_action_inactive_sum"]]=np.bincount(phase_d,weights=d["action"][:,-1],minlength=2*n)
    for p,name in enumerate(("market","limit","cancel")):
        target[:,P["orders_"+name]]=np.bincount(phase_o,weights=o["kind"]==p,minlength=2*n)
        v=("submitted_market","submitted_limit","cancelled_lots")[p]
        target[:,P[v]]=np.bincount(phase_o,weights=o["lots"]*(o["kind"]==p),minlength=2*n)
    require(np.array_equal(ticks(terms[:,:,P["reward"]].sum(axis=1),lot),ticks(e["reward"],lot))
        and np.array_equal(terms[:,:,P["lots"]].sum(axis=1),np.full(n,lot))
        and np.allclose(terms[:,:,P["quote_reward"]],terms[:,:,P["midpoint_move_reward"]]+terms[:,:,P["fill_vs_midpoint_reward"]],
                        rtol=0,atol=2e-13)
        and np.array_equal(ticks(terms[:,:,P["quote_reward"]]+terms[:,:,P["missing_quote_reward"]],lot),
                           ticks(terms[:,:,P["reward"]],lot)),
        "Market-relative arithmetic or native fill accounting differs.")
    series=np.full((n,len(GRID),len(GRID_COLS)),np.nan)
    local=np.full((n,len(GRID)),-1)
    for step,t in enumerate(GRID):
        j=np.flatnonzero(d["time"]==t)
        selected=ep[j]
        local[selected,step]=j
        names=GRID_COLS[:4]
        series[selected,step,:4]=np.column_stack([q[key][j] for key in names])
        series[selected,step,4]=d["volume_before"][j]
        series[selected,step,5]=d["buy"][j]
        leading=f["time"]<=t
        series[:,step,6]=lot-np.bincount(f["episode"][leading],weights=qty[leading],minlength=n)
        series[:,step,7]=np.bincount(f["episode"][leading],weights=net[leading],minlength=n)
        series[selected,step,8]=q["changed_depth_slots"][j]
        series[selected,step,9]=q["max_native_depth_log_change"][j]
    require(np.array_equal(local[:,0],start),"Missing initial decision input record.")
    return terms,series,local


class FeatureTally:
    def __init__(self):
        self.entries={}

    def add(self,lot,label,a,b,index):
        if not len(a):
            return
        real=np.asarray(a,dtype="f8")
        alternative=np.asarray(b,dtype="f8")
        delta=alternative-real
        part=(len(real),real.sum(axis=0),alternative.sum(axis=0),delta.sum(axis=0),
              np.abs(delta).sum(axis=0),np.abs(delta).max(axis=0),(delta!=0).sum(axis=0))
        key=(lot,*label,int(index))
        if key in self.entries:
            old=self.entries[key]
            self.entries[key]=tuple(x+y if k!=5 else np.maximum(x,y)
                                    for k,(x,y) in enumerate(zip(old,part)))
        else:
            self.entries[key]=part

    def chunk(self,lot,pairs,locs):
        for j,key in enumerate(POLICIES):
            for i,t in enumerate(GRID):
                for label,a,b in (("native_5s_state_native_vs_15s_projected","E2","E2"),
                                  ("native_5s_state_native_vs_15s_projected","E4","E4"),
                                  ("restored_5s_state_native_vs_actor","E5","E5"),
                                  ("restored_5s_state_native_vs_actor","E6","E6"),
                                  ("matched_but_endogenous_native_5s_minus_15s","E1","E2"),
                                  ("matched_but_endogenous_native_5s_minus_15s","E3","E4")):
                    left=locs[a][j::len(POLICIES),i]
                    right=locs[b][j::len(POLICIES),i]
                    ok=(left>=0)&(right>=0)
                    l,r=left[ok],right[ok]
                    x=pairs[a]["native_observations"][l]
                    y=pairs[b]["native_observations"][r].copy()
                    if a==b:
                        y[:,-4:]=pairs[b]["lookbacks"][r,1]
                    self.add(lot,(label,a,b,key),x,y,t)

    def output(self):
        rows=[]
        for (lot,kind,left,right,key,t),(n,a,b,d,abs_d,max_d,changes) in self.entries.items():
            for i,feat in enumerate(feature_names(lot)):
                direct=kind!="matched_but_endogenous_native_5s_minus_15s"
                if direct and i<len(a)-4:
                    require(max_d[i]==0,"Direct observation restoration changed a non-window input.")
                rows.append(dict(inventory=lot,comparison=kind,left_condition=left,right_condition=right,carrier_policy=key,
                    native_pre_action_seconds=t,feature_index=i,feature=feat,direct_window_dependency=feat in CLOCK_FIELDS,
                    matched_observations=n,denominator="one pre-action record per surviving seed/policy at the configured time",
                    inference="same normalized native float32 inputs as the frozen actor; no extra normalizer",
                    mean_left=a[i]/n,mean_right=b[i]/n,mean_right_minus_left=d[i]/n,
                    mean_absolute_difference=abs_d[i]/n,max_absolute_difference=max_d[i],
                    changed_observations=int(changes[i])))
        table(STATS/"expert_observation_feature_comparison.csv",rows)


def average(field,mask=None):
    x=field if mask is None else field[mask]
    ok=np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else None


def phase_row(lot,sc,p,reg,half,z):
    n=len(z)
    totals=z.sum(axis=0)
    eligible=z[:,P["phase_eligible"]]>0
    turn_current=(reg if half==0 or not CONDITIONS[sc][1] else ("SELL" if reg=="BUY" else "BUY"))
    return dict(inventory=lot,condition=sc,clock_s=CONDITIONS[sc][0],expert_lookback_s=CONDITIONS[sc][2],
        initial_regime=reg,phase=PHASES[half],current_regime=turn_current,policy=p,initial_regime_matched_seeds=n,
        seeds_active_in_phase=int(eligible.sum()),observed_execution_decisions=int(totals[P["decisions"]]),
        executed_lots_total=int(totals[P["lots"]]),market_lots_total=int(totals[P["market_lots"]]),
        limit_lots_total=int(totals[P["limit_lots"]]),mean_executed_lots_per_seed=totals[P["lots"]]/n,
        reward_contribution_per_start=totals[P["reward"]]/n,
        reward_contribution_per_active_seed=divide(totals[P["reward"]],eligible.sum()),
        reward_per_executed_lot=divide(totals[P["reward"]]*lot,totals[P["lots"]]),
        realized_price_per_lot=divide(totals[P["gross"]],totals[P["lots"]]),
        price_minus_native_ref_per_lot=divide(totals[P["reward"]]*lot,totals[P["lots"]]),
        quote_covered_lots=int(totals[P["quote_lots"]]),
        active_fill_minus_pre_match_bid=divide(totals[P["active_minus_bid_cash"]],totals[P["quoted_active_lots"]]),
        passive_fill_minus_pre_match_ask=divide(totals[P["passive_minus_ask_cash"]],totals[P["quoted_passive_lots"]]),
        fill_price_minus_pre_match_mid_per_covered_lot=divide(totals[P["fill_vs_midpoint_reward"]]*lot,totals[P["quote_lots"]]),
        market_mid_move_from_reference_per_covered_lot=divide(totals[P["midpoint_move_reward"]]*lot,totals[P["quote_lots"]]),
        mean_phase_entry_inventory_lots=totals[P["entry_lots"]]/n,
        mean_phase_entry_inventory_fraction=totals[P["entry_lots"]]/n/lot,
        mean_phase_entry_inventory_if_active=average(z[:,P["entry_lots"]],eligible),
        mean_phase_exit_inventory_lots=totals[P["exit_lots"]]/n,mean_active_seconds_per_start=totals[P["active_seconds"]]/n,
        mean_terminal_liquidation_lots=totals[P["terminal_lots"]]/n,
        mean_terminal_liquidation_reward=totals[P["terminal_reward"]]/n)


def write_metrics(episodes,phases,paths,initial_actions,refs,market_cuts,boot):
    phase_rows=[]
    econ=[]
    completion=[]
    path_rows=[]
    before=[]
    phase_boot=[]
    phase_clock_boot=[]
    components=[]
    actions=[]
    for lot in LOTS:
        truth=episodes[lot]["E1"]["initial_buy"][:,0]
        for sc,j in product(CONDITIONS,range(len(POLICIES))):
            d=episodes[lot][sc][:,j]
            pay=phases[lot][sc][:,j]
            x=paths[lot][sc][:,j]
            p=POLICIES[j]
            e75=market_cuts[lot][sc][:,j]
            bids=refs[lot][sc][:,j]
            cash=pay[:,:,P["gross"]].sum(axis=1)
            require(np.array_equal(ticks(cash/lot-bids,lot),ticks(d["reward"],lot)), "Parent-order cash reconciliation failed.")
            for reg in REGIMES:
                mask=population(truth,reg)
                n=int(mask.sum())
                stats=dict(inventory=lot,condition=sc,policy=p,initial_regime=reg,seeds=n)
                complete=d["completion_seconds"][mask]
                horizon=d["native_terminal_liquidation"][mask]
                remaining=pay[mask,1,P["entry_lots"]]
                starts=pay[mask,0,P["entry_lots"]]
                total=pay[mask].sum(axis=1)
                entered=e75[mask]>0
                require(np.array_equal(entered,remaining>0),"Actual cutoff inventory and priced-leg sum differ.")
                avg=lambda arr:float(np.mean(arr))
                completion.append(dict(stats,median_completion_s=float(np.median(complete)),mean_completion_s=avg(complete),
                   early_completed=int((~horizon).sum()),reached_horizon=int(horizon.sum()),completion_rate=float((d["terminal_inventory"][mask]==0).mean()),
                   mean_final_inventory=avg(d["terminal_inventory"][mask]),mean_lots_remaining_at_75s=avg(remaining),
                   mean_parent_fraction_remaining_at_75s=avg(remaining/lot),proportion_active_at_native_75s=avg(entered),
                   active_at_75s=int(entered.sum()),mean_remaining_if_active_at_75s=average(remaining,entered),
                   executed_turns=int(d["executed_reversals"][mask].sum()),
                   observed_turns=int(((d["executed_reversals"][mask]>0)&(pay[mask,1,P["decisions"]]>0)).sum()),
                   mean_number_decisions=avg(d["decisions"][mask]),mean_liquidation_lots=avg(total[:,P["terminal_lots"]])))
                econ.append(dict(stats,mean_initial_reference_bid=avg(bids[mask]),mean_fill_price=avg(cash[mask]/lot),
                    mean_cumulative_reward=avg(d["reward"][mask]),quote_lots_covered=int(total[:,P["quote_lots"]].sum()),
                    filled_lots_total=int(lot*n),mean_passive_share=avg(d["passive_fill_share"][mask]),
                    mean_market_allocation_per_observed_decision=divide(total[:,P["decision_action_market_sum"]].sum(),total[:,P["decisions"]].sum()),
                    mean_inactive_allocation_per_observed_decision=divide(total[:,P["decision_action_inactive_sum"]].sum(),total[:,P["decisions"]].sum()),
                    **{"mean_"+k:avg(total[:,P[k]]) for k in CORE}))
                for index,t in enumerate(GRID):
                    a=x[mask,index]
                    available=np.isfinite(a[:,0])&np.isfinite(a[:,1])
                    path_rows.append(dict(stats,native_seconds=int(t),observed_pre_action_books=int(available.sum()),
                      observed_pre_action_inventories=int(np.isfinite(a[:,4]).sum()),
                      mean_pre_action_bid=average(a[:,0],available),mean_pre_action_ask=average(a[:,1],available),
                      mean_pre_action_mid_change_from_initial_mid=average(
                         (a[:,0]+a[:,1]-x[mask,0,0]-x[mask,0,1])/2,available),
                      mean_pre_action_top5_bid_lots=average(a[:,2],available),mean_pre_action_top5_ask_lots=average(a[:,3],available),
                      mean_pre_action_remaining_if_observed=average(a[:,4]),mean_settled_remaining=avg(a[:,6]),
                      mean_settled_remaining_fraction=avg(a[:,6]/lot),mean_settled_native_reward=avg(a[:,7]),
                      observed_books_with_depth_log_mutation=int((a[:,8]>0).sum()),
                      mean_logged_depth_scaling_max_change=average(a[:,9]),
                      time_convention="quote before action; settled priced fills include recorded legs through timestamp"))
                if reg=="ALL":
                    continue
                for half in (0,1):
                    phase_rows.append(phase_row(lot,sc,p,reg,half,pay[mask,half]))
                    if j not in (1,2):
                        continue
                    gap=ticks(pay[:,half,P["reward"]],lot)-ticks(phases[lot][sc][:,0,half,P["reward"]],lot)
                    phase_boot.append((dict(inventory=lot,condition=sc,initial_regime=reg,phase=PHASES[half],
                        current_regime=phase_rows[-1]["current_regime"],policy=p,contrast=p+"−G",
                        exposed_policy=int(pay[mask,half,P["phase_eligible"]].sum()),
                        exposed_g=int(phases[lot][sc][mask,0,half,P["phase_eligible"]].sum()),
                        selection="all matched seeds at the given initial regime; zero incremental fill contributions after completion"),
                        gap/lot,mask))
        for a,b in (("E1","E3"),("E2","E4"),("E5","E6")):
            for j,reg in product(range(len(POLICIES)),REGIMES):
                mask=population(truth,reg)
                l,r=(phases[lot][sc][mask,j,0] for sc in (a,b))
                require(np.array_equal(l,r),f"Aligned price and inventory phase differs before reversal for {lot}/{a}/{b}/{j}.")
                before.append(dict(inventory=lot,stationary=a,with_future_reversal=b,policy=POLICIES[j],
                    initial_regime=reg,seeds=len(l),phase="native events before the Strategic t=75 event; includes earlier-ordered events at 75",
                    exact_input_action_fill_prefix=True,exact_priced_phase=True,
                    mean_stationary_pre_turn_reward=float(l[:,P["reward"]].mean()),
                    mean_dynamic_pre_turn_reward=float(r[:,P["reward"]].mean()),
                    mean_lots_pre_turn=float(l[:,P["lots"]].mean()),mean_clock_matched_difference=0.))
        for a,b in (("E1","E2"),("E2","E5"),("E1","E5"),("E3","E4"),("E4","E6"),("E3","E6")):
            for reg,j,half in product(REGIMES[1:],(0,1,2,3),(0,1)):
                mask=population(truth,reg)
                l,r=(phases[lot][sc][:,j,half] for sc in (a,b))
                current=reg if half==0 or not CONDITIONS[a][1] else ("SELL" if reg=="BUY" else "BUY")
                def difference(x,y):
                    return (ticks(y[:,P["reward"]],lot)-ticks(x[:,P["reward"]],lot))/lot
                reward=difference(l,r)
                bg=difference(phases[lot][a][:,0,half],phases[lot][b][:,0,half])
                phase_clock_boot.append((dict(inventory=lot,baseline=a,comparison=b,initial_regime=reg,
                   current_regime=current,policy=POLICIES[j],phase=PHASES[half],estimate="policy reward contribution change",
                   active_baseline=int(l[mask,P["phase_eligible"]].sum()),active_comparison=int(r[mask,P["phase_eligible"]].sum()),
                   denominator="matched initial-regime starts, zero incremental fills after completion"),reward,mask))
                if j:
                    phase_clock_boot.append((dict(phase_clock_boot[-1][0],estimate="change relative to G"),reward-bg,mask))
        for tag in EFFECTS:
            for j,reg,half in product(range(len(POLICIES)),REGIMES,(0,1)):
                mask=population(truth,reg)
                s=sum(n*phases[lot][sc][mask,j,half] for n,sc in zip(EFFECTS[tag],CONDITIONS) if n)
                reward=s[:,P["reward"]].mean()
                parts=sum(s[:,P[k]].mean() for k in ("midpoint_move_reward","fill_vs_midpoint_reward","missing_quote_reward"))
                require(abs(reward-parts)<1e-12,"Paired economic components do not sum to native reward.")
                components.append(dict(inventory=lot,policy=POLICIES[j],initial_regime=reg,phase=PHASES[half],
                    contrast=tag,seeds=int(mask.sum()),interpretation="paired realized components, no causal mediator attribution",
                    **{"mean_change_"+k:float(s[:,P[k]].mean()) for k in CORE}))
        for a,b in (("E1","E2"),("E3","E4"),("E1","E5"),("E3","E6"),("E2","E5"),("E4","E6")):
            for j,reg in product(range(len(POLICIES)),REGIMES):
                mask=population(truth,reg)
                x,y=(initial_actions[lot][sc][mask,j] for sc in (a,b))
                delta=np.abs(x.astype("f8")-y.astype("f8"))
                actions.append(dict(inventory=lot,left_condition=a,right_condition=b,policy=POLICIES[j],
                    initial_regime=reg,matched_initial_seeds=len(delta),time_s=0,
                    affected_pairs=int((delta>0).any(axis=1).sum()),mean_l1_difference=float(delta.sum(axis=1).mean()),
                    max_component_difference=float(delta.max()),mean_left_market_allocation=float(x[:,0].mean(dtype="f8")),
                    mean_right_market_allocation=float(y[:,0].mean(dtype="f8")),
                    mean_left_passive_allocation=float(x[:,1:-1].sum(axis=1).mean(dtype="f8")),
                    mean_right_passive_allocation=float(y[:,1:-1].sum(axis=1).mean(dtype="f8")),
                    mean_left_inactive=float(x[:,-1].mean(dtype="f8")),mean_right_inactive=float(y[:,-1].mean(dtype="f8"))))
    table(STATS/"native_regime_phase_execution.csv",phase_rows)
    table(STATS/"specialist_own_regime_performance.csv",[r for r in phase_rows
          if (r["policy"],r["current_regime"]) in (("F","BUY"),("A","SELL"))])
    table(STATS/"specialist_opposite_regime_performance.csv",[r for r in phase_rows
          if (r["policy"],r["current_regime"]) in (("F","SELL"),("A","BUY"))])
    table(STATS/"post_reversal_specialist_performance.csv",[r for r in phase_rows
           if CONDITIONS[r["condition"]][1] and r["phase"]==PHASES[1]])
    table(STATS/"matched_pre_reversal_comparison.csv",before)
    estimated,_=boot.run(phase_boot)
    table(STATS/"specialist_phase_matched_reward_gaps.csv",estimated)
    phase_effects,_=boot.run(phase_clock_boot)
    table(STATS/"specialist_aligned_phase_clock_restoration.csv",phase_effects)
    table(STATS/"paired_reward_component_changes.csv",components)
    table(STATS/"reward_component_attribution.csv",econ)
    table(STATS/"inventory_and_completion_analysis.csv",completion)
    table(STATS/"market_price_inventory_paths.csv",path_rows)
    table(STATS/"expert_action_difference_at_reset.csv",actions)
    return phase_rows,econ,completion,path_rows,actions,estimated

