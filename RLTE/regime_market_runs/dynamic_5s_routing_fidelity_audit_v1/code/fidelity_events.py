
"""Verify actual reversal windows, timing, censoring, and adaptation evidence."""
from __future__ import annotations

import numpy as np

from fidelity_core import DT, EXPERTS, ID, N, STEPS, REGIMES
from fidelity_io import require

OUTCOMES = ("executed but unobserved","already using target at execution","censored with fewer than two observations",
            "confirmed within first two observations","confirmed after first two observations","missed with sufficient observations")
END = 999
AGE_BUCKETS = np.arange(5,151,5)
EVENT_FIELDS = (
    "inventory","scenario","policy","seed","episode_id","executed_reversal_index","effective_event_seconds","direction",
    "epoch_end_seconds","epoch_end_reason","post_reversal_decisions","first_post_observation_seconds","expert_at_reversal",
    "needs_new_specialist","at_least_two_observations","eligible_needed_opportunity","first_matching_nomination_delay_seconds",
    "first_correct_active_decision_delay_seconds","first_confirmed_adaptation_delay_seconds","stable_suffix_delay_seconds",
    "stable_suffix_observations","correct_activation_lost_later","opposite_specialist_switches",
    "confirmed_switches_in_epoch","previous_regime_specialist_seconds",
    "continuous_initial_stale_seconds","epoch_seconds_before_first_post_observation","correct_specialist_seconds",
    "opposite_specialist_seconds","generalist_seconds","outcome",
)


def events(cell,t,published):
    e,s,v=t["ep"],t["s"],t["valid"]
    n=len(e)
    d=np.arange(STEPS)
    executed=e["executed_reversals"]
    initial=e["initial_buy"]
    duration=e["completion_seconds"]
    slices=[]
    for index,at in enumerate(cell.schedule):
        position=np.flatnonzero(executed>index)
        if not len(position):
            continue
        p=position[:,None]
        observed=v[p,d]&(s["recent_reversal"][p,d]==at)
        post_count=observed.sum(axis=1)
        next_reversal=executed[position]>index+1
        stop=np.where(next_reversal,cell.schedule[index+1],duration[position]) if index+1<len(cell.schedule) else duration[position]
        require((stop>=at).all(),"Reversal epoch ends before its execution.")
        new_buy=initial[position] ^ ((index+1)%2==1)
        target=np.where(new_buy,1,2)
        stage=s["time"][p,d].astype(int)
        end=s["next_time"][p,d]
        previous_index=np.max(np.where(v[p,d]&(stage<=at),d,-1),axis=1)
        require((previous_index>=0).all(),"No active expert at an executed reversal.")
        active0=t["active"][position,previous_index]
        enough=post_count>=2
        needed=active0!=target
        elig=enough&needed
        first=np.min(np.where(observed,d,END),axis=1)
        safe=np.minimum(first,STEPS-1)
        require(np.array_equal(active0[post_count>0],t["previous"][position,safe][post_count>0]),
                "Expert at effective reversal differs from the immediately pre-observation expert.")
        first_nom=np.min(np.where(observed&(t["nomination"][p,d]==target[:,None]),d,END),axis=1)
        is_right=t["active"][p,d]==target[:,None]
        first_correct=np.min(np.where(observed&is_right,d,END),axis=1)
        first_switch=np.min(np.where(observed&t["switch"][p,d]&is_right,d,END),axis=1)
        require(np.array_equal(first_correct[needed],first_switch[needed]),"First correct active route lacks the required switch record.")
        last_wrong=np.max(np.where(observed&~is_right,d,-1),axis=1)
        stable=observed&(d>last_wrong[:,None])
        stable_count=stable.sum(axis=1)
        stable_idx=np.min(np.where(stable,d,END),axis=1)
        stable_idx=np.where(stable_count>=2,stable_idx,END)
        lost=(observed&~is_right&((d>first_correct[:,None])|(~needed)[:,None])).any(axis=1)
        wrong_switch=observed&t["switch"][p,d]&(t["active"][p,d]!=0)&~is_right
        all_switch=observed&t["switch"][p,d]
        any_next_switch=np.min(np.where(all_switch,d,END),axis=1)
        seconds=np.maximum(0.,np.minimum(end,stop[:,None])-np.maximum(stage,at))*v[p,d]
        right_s=(seconds*is_right).sum(axis=1)
        g_s=(seconds*(t["active"][p,d]==0)).sum(axis=1)
        wrong_s=(seconds*~is_right*(t["active"][p,d]!=0)).sum(axis=1)
        require(np.allclose(right_s+g_s+wrong_s,stop-at,rtol=0,atol=1e-11),"Malformed reversal clock exposure.")
        initial_stale=np.where((active0!=0)&needed,np.minimum(stop,any_next_switch*DT)-at,0.)
        first_post=np.where(first<END,first*DT,-1)
        preobs= np.where(first<END,first*DT,stop)-at
        outcome=np.select((post_count==0,(post_count>0)&~needed,needed&~enough,
                          elig&(first_switch<=first+1),elig&(first_switch<END)),(0,1,2,3,4), default=5)
        delay=lambda data: np.where(data<END,data*DT-at,-1)
        slices.append(dict(seed=position,index=np.full(len(position),index+1),at=np.full(len(position),at),
                           buy=new_buy,end=stop,next_reversal=next_reversal,post_count=post_count,first_post=first_post,
                           active0=active0,needed=needed,enough=enough,eligible=elig,
                           nomination=delay(first_nom),correct=delay(first_correct),confirmation=delay(first_switch),
                           stable=delay(stable_idx),stable_count=stable_count,lost=lost,wrong_switches=wrong_switch.sum(axis=1),
                           switches=all_switch.sum(axis=1),wrong_seconds=wrong_s,initial_stale=initial_stale,
                           preobs=preobs,correct_seconds=right_s,g_seconds=g_s,outcome=outcome))
    fields={key:np.concatenate([rows[key] for rows in slices]) for key in slices[0]}
    ledger=published[t["policy"]]
    require(len(fields["seed"])==ledger["executed"] and int(t["switch"].sum())==ledger["confirmed_switches"]
            and int(t["repeat"].sum())==ledger["repeat_switches_within_regime"]
            and len(fields["seed"])==int(e["executed_reversals"].sum()),f"Native reversal totals disagree for {cell.key}/{t['policy']}.")
    observed=fields["post_count"]>0
    confirmed=fields["eligible"]&(fields["confirmation"]>=0)
    eligible=fields["eligible"]
    delays=ledger["confirmations_on_sufficient_opportunities"]
    matched=fields["confirmation"][confirmed]
    require(int(eligible.sum())==delays["N"] and int(confirmed.sum())==delays["matched"]
            and (float(np.median(matched)) if matched.size else None)==delays["median_seconds"]
            and int(np.sum(~observed))==ledger.get("executed_without_post_observation",0),
            f"Opportunity or latency does not match the sealed event results for {cell.key}/{t['policy']}.")
    return fields


def write_events(cell,t,fields,writer):
    for j in range(len(fields["seed"])):
        k=int(fields["seed"][j])
        seed=int(cell.seeds[k])
        pending_delay=lambda name: int(fields[name][j]) if fields[name][j]>=0 else ""
        row=(cell.lots,cell.scenario,t["policy"],seed,f"{cell.key}/{seed}/{t['policy']}",int(fields["index"][j]),
             int(fields["at"][j]),"SELL→BUY" if fields["buy"][j] else "BUY→SELL",float(fields["end"][j]),
             "next executed reversal" if fields["next_reversal"][j] else "termination or horizon",
             int(fields["post_count"][j]),pending_delay("first_post"),
             EXPERTS[int(fields["active0"][j])],int(fields["needed"][j]),int(fields["enough"][j]),int(fields["eligible"][j]),
             *(pending_delay(k) for k in ("nomination","correct","confirmation","stable")),int(fields["stable_count"][j]),
             int(fields["lost"][j]),int(fields["wrong_switches"][j]),int(fields["switches"][j]),float(fields["wrong_seconds"][j]),
             float(fields["initial_stale"][j]),float(fields["preobs"][j]),float(fields["correct_seconds"][j]),
             float(fields["wrong_seconds"][j]),float(fields["g_seconds"][j]),OUTCOMES[int(fields["outcome"][j])])
        writer.writerow(row)
    return len(fields["seed"])


def by_seed(fields,mask,weights=None):
    return np.bincount(fields["seed"][mask],weights=weights[mask] if weights is not None else None,minlength=N)


def opportunity_rows(cell,t,fields,bank):
    e=t["ep"]
    counts=np.zeros((N,2),dtype=int)
    for index,_ in enumerate(cell.schedule,1):
        after=e["initial_buy"] ^ (index%2==1)
        counts[np.arange(N),after.astype(int)]+=1
    rows=[]
    for name,true in (("ALL",None),("BUY→SELL",False),("SELL→BUY",True)):
        selection=np.ones(len(fields["seed"]),dtype=bool) if true is None else fields["buy"]==true
        requested=counts.sum(axis=1) if true is None else counts[:,int(true)]
        observed=selection&(fields["post_count"]>0)
        enough=selection&fields["enough"]
        elig=selection&fields["eligible"]
        correct=observed&(fields["correct"]>=0)
        nomination=observed&(fields["nomination"]>=0)
        confirmed=elig&(fields["confirmation"]>=0)
        delayed=confirmed&(fields["outcome"]==4)
        missed=elig&~confirmed
        stable=observed&(fields["stable"]>=0)
        unobserved=selection&~observed
        exposed=fields["end"]-fields["at"]
        count=lambda m:int(np.count_nonzero(m))
        sum_=lambda name:float(fields[name][selection].sum())
        a,b,c,d=(by_seed(fields,m) for m in (selection,observed,elig,confirmed))
        row=dict(condition=cell.key,inventory=cell.lots,scenario=cell.scenario,policy=t["policy"],reversal_direction=name,
                unit="executed reversal opportunity or observed reversal, as labeled",total_matched_seeds=N,
                requested_reversals=int(requested.sum()),executed_reversals=count(selection),
                never_executed=int(requested.sum())-count(selection),observed_reversals=count(observed),executed_unobserved=count(unobserved),
                observed_with_two_decisions=count(enough),matching_expert_already_at_event=count(selection&~fields["needed"]),
                eligible_needed_opportunities=count(elig),observed_target_needed=count(observed&fields["needed"]),
                observed_needed_but_insufficient=count(observed&fields["needed"]&~fields["enough"]),
                short_window_correct_activations=count(correct&fields["needed"]&~fields["enough"]),
                observed_correct_nomination=count(nomination),eligible_correct_nomination=count(elig&nomination),
                observed_correct_active=count(correct),confirmed_needed_correct=count(confirmed),
                timely_confirmations=count(confirmed&~delayed),delayed_confirmations=count(delayed),
                missed_with_sufficient_observations=count(missed),
                missed_with_no_correct_nomination=count(missed&~nomination),
                missed_despite_nomination=count(missed&nomination),
                missed_ending_at_next_reversal=count(missed&fields["next_reversal"]),
                missed_ending_at_termination=count(missed&~fields["next_reversal"]),
                insufficient_windows_ending_at_next_reversal=count(observed&fields["needed"]&~fields["enough"]&fields["next_reversal"]),
                insufficient_windows_ending_at_termination=count(observed&fields["needed"]&~fields["enough"]&~fields["next_reversal"]),
                observed_with_wrong_direction_switch=count(observed&(fields["wrong_switches"]>0)),
                wrong_direction_confirmed_switches=int(fields["wrong_switches"][selection].sum()),
                epochs_with_multiple_switches=count(observed&(fields["switches"]>=2)),
                confirmed_switches_in_executed_epochs=int(fields["switches"][selection].sum()),
                later_loss_of_correct_activation=count(observed&fields["lost"]),observed_stable_suffix=count(stable),
                total_epoch_seconds=float(exposed[selection].sum()),total_previous_specialist_seconds=sum_("wrong_seconds"),
                total_continuous_stale_seconds=sum_("initial_stale"),total_generalist_seconds=sum_("g_seconds"),
                seconds_before_first_observation=sum_("preobs"))
        bank.ratio(row,"observed_fraction_of_executed",b,a)
        bank.ratio(row,"opportunity_confirmation_rate",d,c)
        bank.ratio(row,"all_observed_correct_activation_coverage",by_seed(fields,correct),b)
        bank.ratio(row,"all_observed_correct_nomination_coverage",by_seed(fields,nomination),b)
        bank.ratio(row,"stable_coverage",by_seed(fields,stable),b)
        bank.ratio(row,"previous_specialist_duration_fraction",by_seed(fields,selection,fields["wrong_seconds"]),
                   by_seed(fields,selection,exposed))
        for key,mask,metric in (("first_correct_nomination_seconds",nomination,"nomination"),
                                ("first_correct_active_seconds",correct,"correct"),
                                ("confirmed_adaptation_seconds",confirmed,"confirmation"),
                                ("stable_suffix_seconds",stable,"stable")):
            sample=fields[metric][mask]
            row[key+"_events"]=len(sample)
            bank.cluster_median(row,key,fields["seed"][mask],sample)
        rows.append(row)
    return rows


def curve_rows(cell,t):
    s=t["s"];valid=t["valid"]
    tm=s["time"].astype(int)
    recent=s["recent_reversal"]
    observed=valid&(recent>=0)
    age=tm-recent
    output=[]
    for key,truth in (("ALL",None),("BUY→SELL",False),("SELL→BUY",True)):
        grouped=observed if truth is None else observed&(s["buy"]==truth)
        for upper in AGE_BUCKETS:
            mask=grouped&(age>upper-5)&(age<=upper)
            if not mask.any():
                continue
            n=int(mask.sum())
            output.append(dict(condition=cell.key,inventory=cell.lots,scenario=cell.scenario,policy=t["policy"],direction=key,
                unit="observed decision after actual reversal",age_bin_lower_exclusive_seconds=int(upper-5),
                age_bin_upper_inclusive_seconds=int(upper),mean_actual_seconds=float(age[mask].mean()),
                decisions=n,seeds=int(mask.any(axis=1).sum()),
                matching_nomination_rate=float((t["nomination"][mask]==t["target"][mask]).mean()),
                correct_activation_rate=float(t["correct"][mask].mean()),
                wrong_activation_rate=float(t["wrong"][mask].mean()),g_activation_rate=float(t["g"][mask].mean())))
    return output
