
"""Observable aligned execution, exact native timing and realized prediction streaks."""
from collections import Counter, defaultdict

import numpy as np

from audit60_io import require
from audit_data import ticks

CLOCK=np.arange(0,151,5,dtype=int)
RECENCY=np.asarray((5,10,15,30,1000))
BINS=("(0,5]","(5,10]","(10,15]","(15,30]","(30,150]")
EXPERTS=("G","F","A")
GROUPS=("BUY→F correct","BUY→A incorrect","SELL→A correct","SELL→F incorrect")
DIRECTION=("BUY→SELL","SELL→BUY")
DIVERGENCE_FIELDS=("inventory","scenario","seed","reset_group","initial_true","first_binary_error_s","first_observation_diff_s",
 "first_expert_diff_s","first_action_diff_s","first_pre_action_inventory_diff_s","first_pre_action_true_regime_diff_s",
 "first_settlement_time_diff_decision_s","first_fill_aggregate_diff_decision_s","first_fill_aggregate_comparable_by_s",
 "first_inventory_diff_at_joint_settlement_s","first_cumulative_native_reward_diff_at_joint_settlement_s",
 "first_cumulative_raw_binary64_diff_at_joint_settlement_s","first_settled_clock_inventory_diff_s",
 "first_settled_clock_reward_diff_s","first_unshared_decision_s","first_termination_diff_s","binary_completion_s","oracle_completion_s",
 "common_prefix_decisions","pre_error_common_state_exact","unexplained_execution_divergence_before_prediction_error",
 "exact_initial_action","exact_initial_settlement","identical_complete_execution_on_archived_fields",
 "binary_minus_g","binary_minus_oracle","oracle_minus_g")
RESET_FIELDS=("inventory","scenario","seed","reset_group","true_regime","p_buy","predicted_regime","binary_expert","oracle_expert",
 "binary_action","g_action","oracle_action","binary_initial_market_submission","binary_initial_limit_submission",
 "g_initial_market_submission","g_initial_limit_submission","oracle_initial_market_submission","oracle_initial_limit_submission",
 "binary_first_native_settlement_s","g_first_native_settlement_s","oracle_first_native_settlement_s",
 "binary_first_native_fill_s","binary_last_first_window_fill_s","binary_first_window_active_lots","binary_first_window_passive_lots",
 "binary_first_window_actual_price","binary_native_reference_bid","binary_first_window_fill_legs","binary_first_window_submitted_limit_prices")
WINDOW_FIELDS=("inventory","scenario","seed","reset_group","policy","window","clock_or_event_s","cutoff_kind","actual_native_settlement_s",
 "observed_at_cutoff","event_executed_on_this_policy","selected_expert_at_decision","action_at_decision","market_submission_at_decision_lots",
 "limit_submission_at_reset_lots","cumulative_sold_lots","remaining_lots","cumulative_native_reward","window_filled_lots",
 "window_reward","native_reference_relative_window_vwap","direct_absolute_window_vwap_binary_only")
EVENT_FIELDS=("inventory","scenario","seed","reset_group","reversal_index","direction","effective_s","epoch_end_s","end_reason",
 "observed_decisions","first_eligible_decision_s","initial_active_expert","matching_expert_needed_at_event","nominal_valid_opportunities",
 "false_decisions","false_initial_streak","longest_false_streak","one_error_runs","two_error_runs","three_plus_error_runs",
 "all_observed_wrong","persistent_with_two_observations","last_observed_wrong_censored","false_return_after_correct",
 "first_matching_delay_s","first_two_matching_delay_s","stable_suffix_delay_s","wrong_seconds","wrong_seconds_before_first_observation",
 "observed_epoch_seconds","actual_elapsed_epoch_seconds","mean_wrong_prediction_confidence","p_buy_trace","pre_action_seconds",
 "remaining_inventory_trace","binary_minus_g","binary_minus_oracle","oracle_minus_g")


def regime_name(is_buy):
    return "BUY" if is_buy else "SELL"


def reset_group(p,truth):
    return (0 if p>=.5 else 1) if truth else (3 if p>=.5 else 2)


def reset_orders(action,lots):
    """Native RLAgent rounds each component, consuming its remaining budget in order."""
    budget=lots
    targets=[]
    for q in action:
        quantity=min(int(np.round(q*lots)),budget)
        targets.append(quantity)
        budget-=quantity
    targets[-1]+=budget
    require(len(targets)==7 and sum(targets)==lots and min(targets)>=0,"Native action allocation did not conserve initial lots.")
    return targets


def encode(values):
    return "|".join(str(float(v)) for v in values)


def settled_clock(ep,lots):
    d=ep.steps
    preceding=np.searchsorted(d["time"],CLOCK,side="left")-1
    valid=preceding>=0
    pos=preceding[valid]
    require((d["next_time"][pos]<=CLOCK[valid]).all(),"A native interval remains unsettled at an accounting clock.")
    sold=np.zeros(len(CLOCK),dtype=np.int16)
    reward=np.zeros(len(CLOCK),dtype=np.int32)
    settled=np.full(len(CLOCK),np.nan)
    active=np.isin(CLOCK,d["time"])
    sold[valid]=lots-d["volume_after"][pos]
    reward[valid]=ticks(d["cumulative_reward"][pos],lots)
    settled[valid]=d["next_time"][pos]
    require(sold[-1]==lots and reward[-1]==ticks(np.asarray([ep.e["reward"]]),lots)[0],"Archive accounting curve misses native closure.")
    return sold,reward,settled,active


def record_reset(lots,scenario,seed,group,paths,writer):
    g,b,o=paths
    af=[reset_orders(e.steps[0]["action"],lots) for e in paths]
    f=b.fills[b.fills["decision"]==0]
    q=f["quantity"]
    first=b.steps[0]
    require(int(q.sum())==int(first["volume_before"])-int(first["volume_after"]),"First-window Binary fill tape mismatch.")
    submitted=af[1]
    require(int(q[f["mode"]==0].sum())<=submitted[0] and int(q[f["mode"]==1].sum())<=sum(submitted[1:-1]),
            "Recorded fills exceed the reconstructed submitted reset quantity.")
    writer.writerow((lots,scenario,seed,GROUPS[group],regime_name(b.e["initial_buy"]),float(first["probability_buy"]),
       regime_name(first["probability_buy"]>=.5),EXPERTS[int(first["expert"])],EXPERTS[int(o.steps[0]["expert"])],
       *(encode(ep.steps[0]["action"]) for ep in (b,g,o)),
       *(v for j in (1,0,2) for v in (af[j][0],sum(af[j][1:-1]))),
       *(float(ep.steps[0]["next_time"]) for ep in (b,g,o)),
       float(f["native_event_seconds"][0]) if len(f) else None,float(f["native_event_seconds"][-1]) if len(f) else None,
       int(q[f["mode"]==0].sum()),int(q[f["mode"]==1].sum()),
       float(np.dot(q.astype(float),f["execution_price"])/q.sum()) if len(f) else None,
       b.reference_bid,len(f),encode([b.reference_bid+j for j in range(1,6) if submitted[j]])))
    return af


def write_windows(lots,scenario,seed,group,paths,clocks,orders,writer):
    binary_event=paths[1].executed[0][0] if paths[1].executed else None
    for j,(p,clock,quantity,policy) in enumerate(zip(paths,clocks,orders,("G","Binary-Immediate","Oracle-Immediate"),strict=True)):
        sold,rt,z,live=clock
        d=p.steps
        for label,k in (("initial decision",0),("first settled boundary",1),("10s settled boundary",2),("15s settled boundary",3),
                        ("Binary first executed reversal clock",binary_event//5 if binary_event is not None else None),("termination",None)):
            if k is None:
                if label!="termination":
                    continue
                stamp=float(p.e["completion_seconds"])
                leg=int(d[-1]["volume_before"])-int(d[-1]["volume_after"])
                rw=float(d[-1]["reward"])
                f=p.fills[p.fills["decision"]==len(d)-1] if p.fills is not None else None
                done_px=float(np.dot(f["quantity"].astype(float),f["execution_price"])/leg) if f is not None and leg else None
                writer.writerow((lots,scenario,seed,GROUPS[group],policy,label,stamp,"after native termination",stamp,False,False,
                   None,None,None,None,lots,0,float(p.e["reward"]),leg,rw,rw*lots/leg if leg else None,done_px))
                continue
            stamp=int(CLOCK[k])
            decision=d[d["time"]==stamp]
            if len(decision):
                a=decision[0]
                expert=EXPERTS[int(a["expert"])]
                action=encode(a["action"])
                market=min(int(np.round(a["action"][0]*int(a["volume_before"]))),int(a["volume_before"]))
            else:
                expert=action=market=None
            step_qty=int(sold[k]-sold[k-1]) if k else 0
            step_reward=int(rt[k]-rt[k-1])/lots if k else 0.
            f=p.fills[p.fills["decision"]==k-1] if p.fills is not None and k else None
            px=float(np.dot(f["quantity"].astype(float),f["execution_price"])/step_qty) if f is not None and step_qty else None
            writer.writerow((lots,scenario,seed,GROUPS[group],policy,label,stamp,"pre-action clock with prior settled states",
                float(z[k]) if k else None,bool(live[k]),any(t==stamp for t,_ in p.executed),expert,action,market,
                sum(quantity[1:-1]) if k==0 else None,int(sold[k]),lots-int(sold[k]),int(rt[k])/lots,step_qty,step_reward,
                lots*step_reward/step_qty if step_qty else None,px))


def first(indices,values):
    return values[indices[0]].item() if len(indices) else None


def divergence(lots,scenario,seed,group,b,o,closed_b,closed_o,rewards,writer=None):
    x,y=b.steps,o.steps
    n=min(len(x),len(y))
    a,c=x[:n],y[:n]
    require(np.array_equal(a["time"],c["time"]),"Common decision slots have unequal clocks.")
    time=a["time"]
    wrong=(x["probability_buy"]>=.5)!=x["buy"]
    bad=np.flatnonzero(wrong)
    error=int(bad[0]) if len(bad) else len(x)
    p=first(bad,x["time"])
    obs_mismatch=np.any(b.observations[:n].view("<u4")!=o.observations[:n].view("<u4"),axis=1)
    expert_mismatch=a["expert"]!=c["expert"]
    action_mismatch=np.any(a["action"].view("<u4")!=c["action"].view("<u4"),axis=1)
    init_inv=a["volume_before"]!=c["volume_before"]
    truth=a["buy"]!=c["buy"]
    ends=a["next_time"]!=c["next_time"]
    fill_delta=(a["volume_before"].astype(int)-a["volume_after"])!=(c["volume_before"].astype(int)-c["volume_after"])
    proceeds=ticks(a["reward"],lots)!=ticks(c["reward"],lots)
    end_inv=a["volume_after"]!=c["volume_after"]
    end_reward=ticks(a["cumulative_reward"],lots)!=ticks(c["cumulative_reward"],lots)
    end_raw=a["cumulative_reward"]!=c["cumulative_reward"]
    actual_compare=np.maximum(a["next_time"],c["next_time"])
    search=lambda mask,grid=time:first(np.flatnonzero(mask),grid)
    pre=obs_mismatch|expert_mismatch|action_mismatch|init_inv|truth
    post=ends|fill_delta|proceeds|end_inv|end_reward
    head_diff=pre|post
    before_a=np.arange(n)<error
    before_b=np.arange(n)<=error
    unexplained=bool((head_diff&before_a).any() or ((obs_mismatch|init_inv|truth)&before_b).any())
    # A complete native outcome can differ in coverage even when one prefix is identical.
    if len(x)<len(y) and error==len(x) or len(y)<len(x) and error>=len(y):
        unexplained=True
    support=(int(x[n]["time"]) if len(x)>n else (int(y[n]["time"]) if len(y)>n else None))
    closure=(min(float(b.e["completion_seconds"]),float(o.e["completion_seconds"]))
             if b.e["completion_seconds"]!=o.e["completion_seconds"] else None)
    clockinv=closed_b[0]!=closed_o[0]
    clockreward=closed_b[1]!=closed_o[1]
    sametrajectory=bool(not head_diff.any() and support is None and closure is None
                 and b.e["terminal_observation_sha256"]==o.e["terminal_observation_sha256"]
                 and b.e["passive_fill_share"]==o.e["passive_fill_share"] and b.executed==o.executed
                 and b.e["reward"]==o.e["reward"])
    prefix=search(head_diff)
    common_count=n if prefix is None else int(prefix)//5
    row=(lots,scenario,seed,GROUPS[group],regime_name(b.e["initial_buy"]),p,search(obs_mismatch),search(expert_mismatch),
         search(action_mismatch),search(init_inv),search(truth),search(ends),search(fill_delta|proceeds),
         search(fill_delta|proceeds,actual_compare),search(end_inv,actual_compare),search(end_reward,actual_compare),
         search(end_raw,actual_compare),search(clockinv,CLOCK),search(clockreward,CLOCK),support,closure,
         float(b.e["completion_seconds"]),float(o.e["completion_seconds"]),common_count,
         int(not unexplained),int(unexplained),int(not action_mismatch[0]),int(not post[0]),int(sametrajectory),*rewards)
    if writer:
        writer.writerow(row)
    return dict(zip(DIVERGENCE_FIELDS,row,strict=True)),wrong


def classifier_metrics(p,truth):
    p=np.asarray(p)
    truth=np.asarray(truth)
    buy=p>=.5
    n=len(p)
    true=int(truth.sum())
    tp=int((buy&truth).sum())
    tn=int((~buy&~truth).sum())
    fp=int((buy&~truth).sum())
    fn=int((~buy&truth).sum())
    if 0<true<n:
        neg=np.sort(p[~truth])
        wins=np.searchsorted(neg,p[truth],"left")+np.searchsorted(neg,p[truth],"right")
        auc=float(wins.sum()/(2*true*(n-true)))
    else:
        auc=None
    errors=buy!=truth
    return dict(n=n,true_buy=true,true_sell=n-true,buy_as_buy=tp,buy_as_sell=fn,sell_as_sell=tn,sell_as_buy=fp,
                accuracy=float((tp+tn)/n),wrong_high_confidence_buy=int((truth&(p<=.2)).sum()),
                wrong_high_confidence_sell=int((~truth&(p>=.8)).sum()),
                auc=auc,brier=float(np.square(p-truth).mean()),buy_error_rate=fn/true if true else None,
                sell_error_rate=fp/(n-true) if true<n else None)


def lengths_of_runs(values):
    padded=np.r_[False,values,False].astype(int)
    boundaries=np.diff(padded)
    return np.flatnonzero(boundaries==-1)-np.flatnonzero(boundaries==1)


class EventCounter:
    def __init__(self):
        self.ages=defaultdict(Counter)
        self.delays=defaultdict(list)

    def process(self,lots,scenario,seed,group,b,rewards,writers):
        d=b.steps
        active=d["expert"]
        state=d["buy"]
        p=d["probability_buy"]
        time=d["time"].astype(int)
        stop=d["next_time"]
        out={name:Counter() for name in DIRECTION}
        for j,(stamp,after) in enumerate(b.executed):
            end=float(b.executed[j+1][0]) if j+1<len(b.executed) else float(b.e["completion_seconds"])
            end_reason="next executed reversal" if j+1<len(b.executed) else "termination or horizon"
            label=DIRECTION[int(after)]
            chosen=np.flatnonzero(d["recent_reversal"]==stamp)
            n=len(chosen)
            require((state[chosen]==after).all() and (time[chosen]>stamp).all(),"Invalid observed post-reversal direction or clock.")
            sel=1 if after else 2
            incorrect=active[chosen]!=sel
            runs=lengths_of_runs(incorrect)
            good=np.flatnonzero(~incorrect)
            delay=int(time[chosen[good[0]]]-stamp) if len(good) else None
            consecutive=np.flatnonzero(~incorrect[:-1]&~incorrect[1:])
            first_two=int(time[chosen[consecutive[0]]]-stamp) if len(consecutive) else None
            suffix=(n-int(np.flatnonzero(incorrect)[-1])-1) if incorrect.any() else n
            stable=int(time[chosen[n-suffix]]-stamp) if suffix>=2 else None
            early_wrong=int(good[0]) if len(good) else n
            persistence=int(n>0 and early_wrong==n)
            need=bool(active[np.flatnonzero(time<=stamp)[-1]]!=sel)
            pre_first=float(time[chosen[0]]) if n else end
            weight=np.maximum(0.,np.minimum(stop,end)-np.maximum(time,stamp))
            pre=np.maximum(0.,np.minimum(stop,pre_first)-np.maximum(time,stamp))
            require(abs(float(weight.sum())-(end-stamp))<=1e-10,"Actual reversal exposure did not partition native time.")
            wrong_s=float(weight[active!=sel].sum())
            wrong_early=float(pre[active!=sel].sum())
            out[label].update(executed=1,observed=int(n>0),observed_two=int(n>=2),first_correct=int(n>0 and early_wrong==0),
                              delayed=int(0<early_wrong<n),persistent=persistence,persistent_two=int(n>=2 and persistence),
                              censored_wrong=int(n>0 and incorrect[-1]),wrong_after_correct=int(bool(len(good)) and early_wrong+len(good)<n),
                              wrong_decisions=int(incorrect.sum()),decisions=n,epoch_seconds=end-stamp,wrong_seconds=wrong_s,
                              wrong_before_obs=wrong_early,observed_epoch_seconds=max(0.,end-pre_first),
                              confirmation_delays=int(delay is not None),
                              error_runs=len(runs),one=int((runs==1).sum()),two=int((runs==2).sum()),
                              three=int((runs>=3).sum()),terminated_with_error=int(n>0 and incorrect[-1] and end_reason=="termination or horizon"),
                              reversed_with_error=int(n>0 and incorrect[-1] and end_reason=="next executed reversal"))
            out[label]["max_streak"]=max(out[label]["max_streak"],int(runs.max()) if len(runs) else 0)
            for key,value in (("first",delay),("stable",stable),("two",first_two)):
                if value is not None:
                    self.delays[label,key].append(value)
            ages=time[chosen]-stamp
            bins=np.searchsorted(RECENCY,ages,side="left")
            for i in range(len(RECENCY)):
                ids=bins==i
                part=chosen[ids]
                lo=0 if i==0 else int(RECENCY[i-1])
                stop_at=min(end,stamp+int(RECENCY[i]))
                w=np.maximum(0.,np.minimum(stop,stop_at)-np.maximum(time,stamp+lo))
                observed_weight=np.maximum(0.,np.minimum(stop,stop_at)-np.maximum(time,max(pre_first,stamp+lo)))
                self.ages[label,i].update(n=len(part),wrong=int(incorrect[ids].sum()),sum_p=float(p[part].sum()),
                    sum_wrong_confidence=float((1-p[part][incorrect[ids]] if after else p[part][incorrect[ids]]).sum()),
                    total_seconds=float(w.sum()),wrong_seconds=float(w[active!=sel].sum()),
                    observed_seconds=float(observed_weight.sum()),observed_wrong_seconds=float(observed_weight[active!=sel].sum()))
            if writers:
                writer=writers[label]
                writer.writerow((lots,scenario,seed,GROUPS[group],j+1,label,stamp,end,end_reason,n,
                    int(time[chosen[0]]) if n else None,EXPERTS[int(active[np.flatnonzero(time<=stamp)[-1]])],int(need),n,
                    int(incorrect.sum()),early_wrong,int(runs.max()) if len(runs) else 0,
                    int((runs==1).sum()),int((runs==2).sum()),int((runs>=3).sum()),persistence,int(n>=2 and persistence),
                    int(n>0 and incorrect[-1]),int(bool(len(good)) and early_wrong+len(good)<n),delay,first_two,stable,
                    wrong_s,wrong_early,max(0.,end-pre_first),end-stamp,
                    float((1-p[chosen][incorrect] if after else p[chosen][incorrect]).mean()) if incorrect.any() else None,
                    encode(p[chosen]),encode(time[chosen]),encode(d["volume_before"][chosen]),*rewards))
        return out
