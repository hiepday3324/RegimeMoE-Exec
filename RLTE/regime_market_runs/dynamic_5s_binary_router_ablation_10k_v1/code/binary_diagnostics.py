
"""Realized decision and time-weighted fidelity, event-level adaptation and price evidence."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from binary_io import NEW, ORACLES, POLICIES, bind, read, require
from oracle_diagnostics import OracleRouting, REGIME, active_regime_match, ratio, store_profile, profile_rows as prior_profile

profile_rows=bind(prior_profile,dict(prior_profile.__globals__,POLICIES=POLICIES))
ACTIVATION=("correct","wrong","generalist")
EVENT_FIELDS=("inventory","scenario","policy","seed","reversal_index","requested_s","effective_s","direction_before","direction_after",
    "epoch_end_s","epoch_end_reason","active_at_event","observations_after","needed","eligible_for_rule","eligible_at_least_two",
    "adapted","first_matching_nomination_delay_s","first_matching_activation_delay_s","opposite_specialist_seconds",
    "seconds_until_first_observation","incorrect_activations_in_epoch","outcome")


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def control_routes():
    source=read(ORACLES/"manifests/oracle_analysis_complete.json")["artifacts_sha256"]
    paths={Path(name).name:ORACLES/name for name in source}
    fidelity=csv_rows(paths["oracle_routing_metrics.csv"])
    switches=csv_rows(paths["oracle_switching_metrics.csv"])
    require(len(fidelity)==54 and len(switches)==54,"Existing comparison routing branches are incomplete.")
    for row in fidelity:
        if row["policy"]=="Oracle-Immediate":
            require(float(row["correct_decision_share"])==1.,"Sealed immediate Oracle fidelity changed.")
    return fidelity,switches


def add_precision(row):
    for unit in ("decisions","seconds"):
        a=float(row[f"correct_{unit}"])
        b=float(row[f"wrong_{unit}"])
        row["specialist_precision_by_"+("decision" if unit=="decisions" else "time")]=ratio(a,a+b)
    return row


def frequency(num,key):
    return float(np.median(num[key])) if num[key] else None


class PredictionSummary:
    """Separate binary diagnostics from the frozen policy's nominations and actual experts."""

    def __init__(self,lots,scenario,policy):
        self.meta=dict(condition=f"{lots}/{scenario}",inventory=lots,scenario=scenario,policy=policy)
        self.cells={}

    def add(self,steps):
        bp=steps["probability_buy"]
        buy=steps["buy"]
        binary=bp>=.5
        active=steps["expert"]
        wanted=np.where(buy,1,2)
        recent=steps["recent_reversal"]
        index=steps["time"]>0
        # Pointwise counts first. Inferential reward contrasts use whole matched seeds elsewhere.
        labels=(("ALL",np.ones(len(bp),dtype=bool)),("Static reset",~index),("Temporal later",index),
                ("post BUY→SELL",recent>=0),("post SELL→BUY",recent>=0))
        for phase,mask in labels:
            group=(1,) if phase=="post SELL→BUY" else ((0,) if phase=="post BUY→SELL" else (0,1))
            for value in group:
                chosen=mask&(buy==bool(value))
                for range_name,keep in (("ALL",chosen),("prior Hybrid neutral band",chosen&(bp>.2)&(bp<.6))):
                    n=np.count_nonzero(keep)
                    if not n:
                        continue
                    k=(phase,REGIME[value],range_name)
                    cell=self.cells.setdefault(k,Counter())
                    cell.update(decisions=int(n),correct_binary=int(np.count_nonzero((binary==buy)&keep)),
                                predicted_buy=int(np.count_nonzero(binary&keep)),active_matching=int(np.count_nonzero((active==wanted)&keep)),
                                active_opposite=int(np.count_nonzero((active!=0)&(active!=wanted)&keep)),
                                active_g=int(np.count_nonzero((active==0)&keep)),
                                nominated_f=int(np.count_nonzero((steps["nomination"]==1)&keep)),
                                nominated_a=int(np.count_nonzero((steps["nomination"]==2)&keep)),
                                nominated_g=int(np.count_nonzero((steps["nomination"]==0)&keep)),
                                sum_brier=float(np.square(bp[keep]-buy[keep]).sum()))

    def rows(self):
        fields=("decisions","correct_binary","predicted_buy","active_matching","active_opposite","active_g",
                "nominated_f","nominated_a","nominated_g","sum_brier")
        result=[]
        phases=("ALL","Static reset","Temporal later","post BUY→SELL","post SELL→BUY")
        for phase in phases:
            regimes=("BUY",) if phase=="post SELL→BUY" else (("SELL",) if phase=="post BUY→SELL" else ("SELL","BUY","ALL"))
            for regime in regimes:
                for zone in ("ALL","prior Hybrid neutral band"):
                    k=(phase,regime,zone)
                    count=(self.cells.get((phase,"SELL",zone),Counter())+self.cells.get((phase,"BUY",zone),Counter())
                           if regime=="ALL" else self.cells.get(k,Counter()))
                    d={key:count[key] for key in fields}
                    n=d["decisions"]
                    require(d["active_matching"]+d["active_opposite"]+d["active_g"]==n,"Activation accounting failed.")
                    result.append(dict(self.meta,phase=phase,true_regime=regime,probability_range=zone,**d,
                        binary_accuracy=ratio(d["correct_binary"],n),predict_buy_share=ratio(d["predicted_buy"],n),
                        active_correct_share=ratio(d["active_matching"],n),active_opposite_share=ratio(d["active_opposite"],n),
                        active_generalist_share=ratio(d["active_g"],n),brier=ratio(d["sum_brier"],n),
                        unit="observed pre-action decisions; separately realized policy paths"))
        return result


class BinaryRouting(OracleRouting):
    def __init__(self,lots,scenario,policy,schedule):
        super().__init__(lots,scenario,policy,schedule)
        self.need=1 if policy==NEW[1] else 2
        self.meta["evidence"]="new independent native Binary trajectory"
        self.nomination_delays=[[],[]]
        self.correct_without_opportunity=Counter()

    def reversal(self,e,s,index,start,stop,t,elapsed,good,changes,wrong_seconds,truth,writer,next_event):
        active=s["expert"]
        at=np.flatnonzero(t<=start)[-1]
        post=np.flatnonzero((t>start)&(s["recent_reversal"]==start))
        n=len(post)
        correct=post[good[post]]
        nomination=post[active_regime_match(s["nomination"][post],truth)]
        needed=not bool(good[at])
        eligible=needed and n>=self.need
        common=needed and n>=2
        adapted=needed and len(correct)>0
        lag=int(t[correct[0]]-start) if adapted else None
        nominee_lag=int(t[nomination[0]]-start) if len(nomination) else None
        wrong=int((changes[post]&~good[post]).sum())
        next_pre=float((t[post[0]] if n else stop)-start)
        counts=self.events[truth]
        counts.update(executed=1,observed=bool(n),executed_unobserved=not n,observed_at_least_two=n>=2,
            eligible=eligible,eligible_common_two=common,confirmed_eligible=eligible and adapted,
            missed_with_opportunity=eligible and not adapted,observed_needed_insufficient=needed and 0<n<self.need,
            correct_observed_at_some_decision=bool(len(correct)),already_matching_at_event=not needed,
            total_switches_in_observed_regimes=int(changes[post].sum()),wrong_specialist_switches=wrong,
            correct_nomination_observed=bool(len(nomination)),eligible_without_matching_nomination=eligible and not len(nomination),
            eligible_matching_nomination_but_missed=eligible and bool(len(nomination)) and not adapted,
            previous_specialist_seconds=wrong_seconds,elapsed_reversal_seconds=float(stop-start),pre_first_observation_seconds=next_pre)
        if eligible and adapted:
            require(changes[correct[0]],"Missing specialist activation event.")
            self.delays[truth].append(lag)
        if n and nominee_lag is not None:
            self.nomination_delays[truth].append(nominee_lag)
        self.correct_without_opportunity[truth]+=int(adapted and not eligible)
        outcome=("executed-unobserved" if not n else "already matching" if not needed else
              "eligible confirmed" if eligible and adapted else "eligible missed" if eligible else
              "short window with confirmation" if adapted else "insufficient observations")
        writer.writerow((self.lots,self.scenario,self.policy,int(e["seed"]),index,self.schedule[index-1],start,REGIME[1-truth],
            REGIME[truth],stop,"next actual reversal" if next_event else "episode closure","F" if active[at]==1 else "A",
            n,int(needed),int(eligible),int(common),int(adapted),nominee_lag,lag,wrong_seconds,next_pre,wrong,outcome))

    def routing_rows(self):
        out=[]
        groups=[(key,self.counts[i],self.seconds[i]) for i,key in enumerate(REGIME)]
        groups.insert(0,("ALL",[sum(xs) for xs in zip(*self.counts)],[sum(xs) for xs in zip(*self.seconds)]))
        for regime,counts,seconds in groups:
            d=dict(self.meta,actual_regime=regime,decisions=sum(counts),seconds=sum(seconds))
            require(counts[2]==0 and seconds[2]==0,"Binary activated an unregistered generalist.")
            for tag,a,b in zip(ACTIVATION,counts,seconds,strict=True):
                d.update({tag+"_decisions":a,tag+"_seconds":b,tag+"_decision_share":ratio(a,sum(counts)),
                          tag+"_time_share":ratio(b,sum(seconds))})
            out.append(add_precision(d))
        return out

    def switching_rows(self):
        rows=super().switching_rows()
        for row,i in zip(rows,(-1,0,1),strict=True):
            counts=self.events[i] if i>=0 else self.events[0]+self.events[1]
            lags=self.nomination_delays[i] if i>=0 else self.nomination_delays[0]+self.nomination_delays[1]
            row.update({k:counts[k] for k in ("correct_nomination_observed","eligible_without_matching_nomination",
                                              "eligible_matching_nomination_but_missed","wrong_specialist_switches")})
            row["short_window_actual_correct_adaptations"]=self.correct_without_opportunity[i] if i>=0 else sum(self.correct_without_opportunity.values())
            row["median_matching_nomination_delay_seconds"]=float(np.median(lags)) if lags else None
        return rows
