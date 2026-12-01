
"""Native-order routing, adaptation and inventory summaries for complete paired cohorts."""
from collections import Counter
import csv
import math

import numpy as np

from oracle_io import FIDELITY, NEW, POLICIES, require

REGIME = ("SELL","BUY")
ACTIVATION = ("correct","wrong","generalist")
EVENT_FIELDS=("inventory","scenario","policy","seed","reversal_index","requested_s","effective_s","direction_before","direction_after",
              "epoch_end_s","epoch_end_reason","active_at_event","observations_after","needed","eligible_for_rule",
              "eligible_at_least_two","adapted","delay_s","opposite_seconds","pre_observation_seconds","outcome")


def ratio(a,b):
    return a/b if b else None


def active_regime_match(expert,buy):
    return expert==(1 if buy else 2)


def verified_archive_row(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def original_hybrid_metrics():
    source=FIDELITY/"tables"
    routing=[]
    for file in ("routing_fidelity_by_condition.csv","routing_fidelity_by_regime.csv"):
        for x in verified_archive_row(source/file):
            if x["policy"]!="Hybrid-5s" or x["phase"]!="ALL":
                continue
            row=dict(condition=x["condition"],inventory=int(x["inventory"]),scenario=x["scenario"],policy=x["policy"],
                     actual_regime=x["true_regime"],evidence="original audited native benchmark")
            row.update(decisions=int(x["decisions"]),seconds=float(x["seconds"]))
            for label,raw in zip(ACTIVATION,("correct_specialist","wrong_specialist","g"),strict=True):
                row[label+"_decisions"]=int(x[raw+"_decisions"])
                row[label+"_seconds"]=float(x[raw+"_seconds"])
                row[label+"_decision_share"]=ratio(row[label+"_decisions"],row["decisions"])
                row[label+"_time_share"]=ratio(row[label+"_seconds"],row["seconds"])
            routing.append(row)
    switches=[]
    for x in verified_archive_row(source/"post_reversal_adaptation.csv"):
        if x["policy"]!="Hybrid-5s":
            continue
        row={k:x[k] for k in ("condition","scenario","policy","reversal_direction")}
        row.update(inventory=int(x["inventory"]),evidence="original audited native benchmark",required_observations=2)
        for new,old in (("requested","requested_reversals"),("executed","executed_reversals"),("not_reached","never_executed"),
                        ("observed","observed_reversals"),("executed_unobserved","executed_unobserved"),
                        ("observed_at_least_two","observed_with_two_decisions"),("eligible","eligible_needed_opportunities"),
                        ("eligible_common_two","eligible_needed_opportunities"),("confirmed_eligible","confirmed_needed_correct"),
                        ("missed_with_opportunity","missed_with_sufficient_observations"),
                        ("observed_needed_insufficient","observed_needed_but_insufficient"),
                        ("correct_observed_at_some_decision","observed_correct_active"),
                        ("total_switches_in_observed_regimes","confirmed_switches_in_executed_epochs")):
            row[new]=int(x[old])
        for new,old in (("median_confirmed_delay_seconds","confirmed_adaptation_seconds"),
                        ("previous_specialist_seconds","total_previous_specialist_seconds"),
                        ("elapsed_reversal_seconds","total_epoch_seconds"),
                        ("pre_first_observation_seconds","seconds_before_first_observation")):
            row[new]=float(x[old]) if x[old] else None
        row["eligible_confirmation_rate"]=ratio(row["confirmed_eligible"],row["eligible"])
        row["observed_correct_activation_coverage"]=ratio(row["correct_observed_at_some_decision"],row["observed"])
        row["previous_specialist_fraction"]=ratio(row["previous_specialist_seconds"],row["elapsed_reversal_seconds"])
        if row["reversal_direction"]=="ALL":
            flags=verified_archive_row(source/"routing_event_flags.csv")
            for key,name in (("total_switches","all confirmed switches"),("within_regime_repeat_switches","repeated switch in unchanged regime")):
                matches=[x1 for x1 in flags if x1["condition"]==x["condition"] and x1["policy"]=="Hybrid-5s" and x1["event"]==name]
                require(len(matches)==1,"Missing sealed Hybrid switch summary.")
                row[key]=int(matches[0]["events"])
        switches.append(row)
    require(len(routing)==18 and len(switches)==18,"Incomplete historical Hybrid routing summaries.")
    return routing,switches


class OracleRouting:
    def __init__(self,lots,scenario,policy,schedule):
        self.lots,self.scenario,self.policy,self.schedule=lots,scenario,policy,schedule
        self.meta=dict(inventory=lots,scenario=scenario,condition=f"{lots}/{scenario}",policy=policy,
                       evidence="new independent native Oracle trajectory")
        self.need=1 if policy==NEW[1] else 2
        self.counts=[[0]*3 for _ in REGIME]
        self.seconds=[[0.]*3 for _ in REGIME]
        self.events=[Counter(),Counter()]
        self.delays=[[],[]]
        self.matched_events={}
        self.switches=0
        self.repeat=0

    def episode(self,e,s,r,writer):
        t=s["time"].astype(float)
        end=s["next_time"]
        close=float(e["completion_seconds"])
        initial=int(e["initial_buy"])
        stamps=list(map(int,r["effective_seconds"]))
        active=s["expert"]
        require(np.isin(active,(1,2)).all(),"Unexpected generalist activation in Oracle diagnostics.")
        changes=np.r_[False,active[1:]!=active[:-1]]
        indices=np.flatnonzero(changes)
        recent=s["recent_reversal"][indices]
        self.switches+=len(indices)
        self.repeat+=int(np.sum(recent[1:]==recent[:-1]))
        for i in range(len(self.schedule)):
            self.events[initial^((i+1)%2)]["requested"]+=1
        for truth in (0,1):
            at=s["buy"]==bool(truth)
            correct=active_regime_match(active,truth)
            self.counts[truth][0]+=int(np.count_nonzero(at&correct))
            self.counts[truth][1]+=int(np.count_nonzero(at&~correct))
        ranges=[0,*stamps,close]
        total=0.
        for j,(start,end_at) in enumerate(zip(ranges,ranges[1:])):
            true=initial^(j%2)
            elapsed=np.maximum(0.,np.minimum(end,end_at)-np.maximum(t,start))
            good=active_regime_match(active,true)
            right_seconds=float(elapsed[good].sum())
            wrong_seconds=float(elapsed[~good].sum())
            self.seconds[true][0]+=right_seconds
            self.seconds[true][1]+=wrong_seconds
            total+=right_seconds+wrong_seconds
            if j==0:
                continue
            self.reversal(e,s,j,start,end_at,t,elapsed,good,changes,wrong_seconds,true,writer,j<len(stamps))
        require(math.isclose(total,close,rel_tol=0.,abs_tol=1e-10),"Regime exposure did not partition native elapsed execution time.")

    def reversal(self,e,s,index,start,stop,t,elapsed,good,changes,wrong_seconds,truth,writer,next_event):
        active=s["expert"]
        at=np.flatnonzero(t<=start)[-1]
        post=np.flatnonzero((t>start)&(s["recent_reversal"]==start))
        n=len(post)
        correct=post[good[post]]
        needs=not bool(good[at])
        eligible=needs and n>=self.need
        common=needs and n>=2
        adapted=needs and len(correct)>0
        if adapted:
            first=int(correct[0])
            lag=int(t[first]-start)
            require(changes[first] and len(post)>=self.need and first==post[self.need-1],
                    "Oracle failed to activate at its first permitted decision.")
        else:
            lag=None
        require(not eligible or adapted,"Oracle missed an eligible adaptation.")
        e_counts=self.events[truth]
        e_counts.update(executed=1,observed=bool(n),executed_unobserved=not n,observed_at_least_two=n>=2,
                        eligible=eligible,eligible_common_two=common,confirmed_eligible=eligible and adapted,
                        missed_with_opportunity=eligible and not adapted,observed_needed_insufficient=needs and 0<n<self.need,
                        correct_observed_at_some_decision=bool(len(correct)),already_matching_at_event=not needs,
                        total_switches_in_observed_regimes=int(changes[post].sum()),
                        previous_specialist_seconds=wrong_seconds,elapsed_reversal_seconds=float(stop-start),
                        pre_first_observation_seconds=float((t[post[0]] if n else stop)-start))
        if adapted:
            self.delays[truth].append(lag)
        if common:
            self.matched_events[int(e["seed"]),index]=lag
        label=("executed-unobserved" if not n else "already-active" if not needs else
               "eligible-confirmed" if adapted else "insufficient-observations")
        writer.writerow((self.lots,self.scenario,self.policy,int(e["seed"]),index,self.schedule[index-1],start,
                        REGIME[1-truth],REGIME[truth],stop,"next actual reversal" if next_event else "episode closure",
                        "F" if active[at]==1 else "A",n,int(needs),int(eligible),int(common),int(adapted),
                        lag,wrong_seconds,float((t[post[0]] if n else stop)-start),label))

    def routing_rows(self):
        rows=[]
        groups=[(x,self.counts[i],self.seconds[i]) for i,x in enumerate(REGIME)]
        groups.insert(0,("ALL",[sum(xs) for xs in zip(*self.counts)],[sum(xs) for xs in zip(*self.seconds)]))
        for regime,counts,seconds in groups:
            data=dict(self.meta,actual_regime=regime,decisions=sum(counts),seconds=sum(seconds))
            for tag,a,b in zip(ACTIVATION,counts,seconds,strict=True):
                data.update({tag+"_decisions":a,tag+"_seconds":b,tag+"_decision_share":ratio(a,sum(counts)),
                              tag+"_time_share":ratio(b,sum(seconds))})
            require(counts[2]==0 and self.repeat==0 and (self.need==2 or counts[1]==0),
                    "Oracle correctness at a pre-action decision boundary failed.")
            rows.append(data)
        return rows

    def switching_rows(self):
        rows=[]
        sums=self.events[0]+self.events[1]
        for label,events,delays in (("ALL",sums,self.delays[0]+self.delays[1]),("BUY→SELL",self.events[0],self.delays[0]),
                                   ("SELL→BUY",self.events[1],self.delays[1])):
            row=dict(self.meta,reversal_direction=label,required_observations=self.need,
                     not_reached=events["requested"]-events["executed"],
                     median_confirmed_delay_seconds=float(np.median(delays)) if delays else None,
                     eligible_confirmation_rate=ratio(events["confirmed_eligible"],events["eligible"]),
                     observed_correct_activation_coverage=ratio(events["correct_observed_at_some_decision"],events["observed"]),
                     previous_specialist_fraction=ratio(events["previous_specialist_seconds"],events["elapsed_reversal_seconds"]))
            row.update({k:events[k] for k in (
                "requested","executed","observed","executed_unobserved","observed_at_least_two","eligible","eligible_common_two",
                "confirmed_eligible","missed_with_opportunity","observed_needed_insufficient","correct_observed_at_some_decision",
                "already_matching_at_event","total_switches_in_observed_regimes","previous_specialist_seconds",
                "elapsed_reversal_seconds","pre_first_observation_seconds")})
            if label=="ALL":
                row.update(total_switches=self.switches,within_regime_repeat_switches=self.repeat)
            rows.append(row)
        return rows


def matched_delay(slow,fast):
    keys=sorted(set(slow.matched_events)&set(fast.matched_events))
    gaps=np.asarray([slow.matched_events[k]-fast.matched_events[k] for k in keys])
    require((gaps==5).all(),"Unexpected Oracle lag on common observed reversal opportunities.")
    return dict(condition=fast.meta["condition"],inventory=fast.lots,scenario=fast.scenario,
        matched_actual_reversal_opportunities=len(keys),distinct_matched_seeds=len({s for s,_ in keys}),
        hysteresis_minus_immediate_median_s=float(np.median(gaps)) if len(keys) else None,
        hysteresis_minus_immediate_min_s=int(gaps.min()) if len(keys) else None,
        hysteresis_minus_immediate_max_s=int(gaps.max()) if len(keys) else None)


def store_profile(dest,seed_index,policy,episode,steps):
    n=len(steps)
    require(steps["volume_after"][-1]==0 and steps["cumulative_reward"][-1]==episode["reward"],
            "Incomplete or misaligned path for the inventory/settled reward profiles.")
    dest["inventory"][seed_index,policy,:n]=steps["volume_before"]
    dest["settled"][seed_index,policy,:]=episode["reward"]
    dest["settled"][seed_index,policy,1:n+1]=steps["cumulative_reward"]
    dest["settled"][seed_index,policy,0]=0.
    dest["observed"][seed_index,policy,:n]=True


def profile_rows(lot,scenario,profile,initial):
    rows=[]
    for label,mask in (("ALL",np.ones(len(initial),dtype=bool)),("BUY",initial),("SELL",~initial)):
        for j,p in enumerate(POLICIES):
            for k,time in enumerate(range(0,151,5)):
                valid=profile["observed"][mask,j,k]
                remaining=profile["inventory"][mask,j,k]
                base=profile["inventory"][mask,0,k]
                delta=remaining.astype(float)-base
                settled=profile["settled"][mask,j,k]-profile["settled"][mask,0,k]
                rows.append(dict(condition=f"{lot}/{scenario}",inventory=lot,scenario=scenario,policy=p,initial_regime=label,
                    native_clock_seconds=time,matched_seed_count=int(mask.sum()),observed_active_decisions=int(valid.sum()),
                    mean_remaining_lots_all=float(remaining.mean()),mean_completed_fills_all=float(lot-remaining.mean()),
                    mean_remaining_lots_at_observed_decisions=float(remaining[valid].mean()) if valid.any() else None,
                    mean_paired_remaining_lots_minus_G=float(delta.mean()),mean_gap_in_settled_interval_reward_vs_G=float(settled.mean()),
                    mean_settled_interval_reward=float(profile["settled"][mask,j,k].mean())))
    return rows
