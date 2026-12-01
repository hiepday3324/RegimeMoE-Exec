
"""Reset classification, Temporal exposure, and actual reversal diagnostics."""
from collections import Counter, defaultdict

import numpy as np

from fixed_io import NEW, require
from reset_static_models import metrics

ROUTE_LABEL=("G","F","A")
PREV_LABEL=("SELL","BUY")
EVENT_COLUMNS=("inventory","scenario","policy","seed","event_index","actual_effective_s","pre_regime","post_regime",
    "epoch_end_s","end_reason","active_before_reversal","subsequent_observations","eligible_opportunity",
    "first_matching_nomination_delay_s","first_matching_active_delay_s","wrong_specialist_s","generalist_s","wrong_binary_decisions",
    "longest_wrong_run","wrong_entire_observed_epoch","pending_at_epoch_end","post_times","post_probabilities","post_active_experts")
SEQUENCE_COLUMNS=("inventory","scenario","policy","seed","initial_regime","decisions","later_predictions_wrong",
                  "actual_reversals","observed_epochs","two_obs_epochs","max_post_reversal_opposite_prediction_streak",
                  "decision_times","p_buy","true_regimes","active_specialists","binary_error_flags")


def rate(value,denom):
    return value/denom if denom else None


def longest_run(flags):
    d=np.diff(np.r_[False,flags,False].astype(np.int8))
    return int((np.flatnonzero(d==-1)-np.flatnonzero(d==1)).max(initial=0))


def encoded(x):
    return "|".join(map(str,x))


def tails(prob,y):
    if not len(prob):
        return dict(decisions=0)
    a,_=metrics(y,prob)
    return dict(decisions=a.pop("n"),**a)


class Predictions:
    """Accumulate probability/label pairs by phase within the realized trajectory."""

    def __init__(self,meta,policy):
        self.meta=dict(meta,policy=policy)
        self.items=defaultdict(list)

    def add(self,d):
        later=d["time"]>0
        executed=d["recent_reversal"]>=0
        for k,mask in (("all later",later),("pre-reversal later",later&~executed),("after any reversal",executed),
                       ("BUY→SELL",executed&~d["buy"]),("SELL→BUY",executed&d["buy"])):
            if mask.any():
                self.items[k].append((d["probability_buy"][mask],d["buy"][mask],d["expert"][mask]))

    def rows(self):
        out=[]
        for name in ("all later","pre-reversal later","after any reversal","BUY→SELL","SELL→BUY"):
            stored=self.items[name]
            if not stored:
                out.append(dict(self.meta,phase=name,decisions=0))
                continue
            p,y,active=map(np.concatenate,zip(*stored,strict=True))
            m=tails(p,y)
            target=np.where(y,1,2)
            out.append(dict(self.meta,phase=name,**m,
                            false_buy_rate=rate(m["sell_as_buy"],m["sell"]),
                            false_sell_rate=rate(m["buy_as_sell"],m["buy"]),
                            observed_actual_correct_specialist=int((active==target).sum()),
                            observed_actual_wrong_specialist=int(((active!=0)&(active!=target)).sum()),
                            observed_actual_generalist=int((active==0).sum()),
                            denominator="pooled realized decision rows; AUC undefined in single-truth directional slices"))
        return out


class RouteTrack:
    """Decision and actual elapsed-epoch exposures, using per-policy event ledgers."""

    def __init__(self,meta,policy,confirmations,schedule):
        self.meta=dict(meta,policy=policy)
        self.need=confirmations
        self.planned=schedule
        self.regime=np.zeros((2,3),dtype=np.int64)
        self.seconds=np.zeros((2,3),dtype=float)
        self.counts=(Counter(),Counter())
        self.confirm_delay=([],[])
        self.nomination_delay=([],[])
        self.switches=0
        self.repeat=0
        self.episodes=0
        self.diagnostic_predictions=policy in NEW

    def episode(self,e,step,executed,write=None,sequence=None):
        start_dir=int(e["initial_buy"])
        stamp_list=[int(s) for s in executed]
        t=step["time"].astype(float)
        end=step["next_time"]
        finish=float(e["completion_seconds"])
        active=step["expert"]
        switch=np.r_[False,active[1:]!=active[:-1]]
        self.switches+=int(switch.sum())
        self.episodes+=1
        for j in range(len(self.planned)):
            self.counts[start_dir^((j+1)%2)]["requested"]+=1
        bounds=[0,*stamp_list,finish]
        max_streak=0
        touched=0
        meaningful=0
        total_seconds=0.
        for truth in (0,1):
            sel=1 if truth else 2
            valid=step["buy"]==bool(truth)
            matching=active==sel
            other=(active!=0)&~matching
            self.regime[truth]+=np.asarray(((matching&valid).sum(),(other&valid).sum(),((active==0)&valid).sum()))
        for j,(start,stop) in enumerate(zip(bounds,bounds[1:])):
            truth=start_dir^(j%2)
            sel=1 if truth else 2
            matching=active==sel
            other=(active!=0)&~matching
            g=active==0
            elapsed=np.maximum(0.,np.minimum(end,stop)-np.maximum(t,start))
            w=np.asarray((elapsed[matching].sum(),elapsed[other].sum(),elapsed[g].sum()))
            self.seconds[truth]+=w
            total_seconds+=w.sum()
            if j==0:
                pre=step["recent_reversal"]<0
                self.repeat+=max(0,int((pre&switch).sum())-1)
                continue
            count=self.counts[truth]
            before=np.flatnonzero(t<=start)[-1]
            after=np.flatnonzero(step["recent_reversal"]==start)
            require((t[after]>start).all() and (step["buy"][after]==bool(truth)).all(),
                    "Transition diagnostics used nominal or future state.")
            n=len(after)
            needed=not matching[before]
            eligible=needed and n>=self.need
            good=after[matching[after]]
            nominate=after[step["nomination"][after]==sel]
            lag=int(t[good[0]]-start) if needed and len(good) else None
            nom_lag=int(t[nominate[0]]-start) if len(nominate) else None
            changes=int(switch[after].sum())
            opp=other[after]
            truth_errors=(step["probability_buy"][after]>=.5)!=bool(truth)
            streak=longest_run(truth_errors) if np.isfinite(step["probability_buy"][after]).all() else 0
            max_streak=max(max_streak,streak)
            touched+=int(n>0)
            meaningful+=int(n>=2)
            self.repeat+=max(0,changes-1)
            count.update(executed=1,observed=int(n>0),observed_at_least_two=int(n>=2),
                        executed_unobserved=int(n==0),eligible=int(eligible),
                        common_two_eligible=int(needed and n>=2),
                        confirmed_eligible=int(eligible and lag is not None),missed=int(eligible and lag is None),
                        needed_but_insufficient=int(needed and 0<n<self.need),
                        already_matching=int(not needed),
                        wrong_specialist_switches=int((switch[after]&opp).sum()),switches_in_observed_epochs=changes,
                        matching_nomination_available=int(nom_lag is not None),epoch_seconds=stop-start,
                        opposite_seconds=float(w[1]),generalist_seconds=float(w[2]),
                        before_first_post_observation_s=float((t[after[0]] if n else stop)-start),
                        all_observed_predictions_wrong=int(n>0 and streak==n and self.diagnostic_predictions),
                        persistent_at_least_two_wrong=int(n>=2 and streak==n and self.diagnostic_predictions))
            if lag is not None and eligible:
                self.confirm_delay[truth].append(lag)
            if nom_lag is not None:
                self.nomination_delay[truth].append(nom_lag)
            if write:
                write.writerow((self.meta["inventory"],self.meta["scenario"],self.meta["policy"],int(e["seed"]),j,start,
                       PREV_LABEL[1-truth],PREV_LABEL[truth],stop,"next executed reversal" if j<len(stamp_list) else "terminal",
                       ROUTE_LABEL[active[before]],n,int(eligible),nom_lag,lag,w[1],w[2],int(truth_errors.sum()),streak,
                       int(n>0 and streak==n),int(n>0 and step["pending_count"][after[-1]]>0),
                       encoded(t[after]),encoded(step["probability_buy"][after]),encoded([ROUTE_LABEL[z] for z in active[after]])))
        require(abs(total_seconds-finish)<1e-10,"Actual regimes did not partition native execution time.")
        errors=(step["probability_buy"]>=.5)!=step["buy"]
        if sequence:
            sequence.writerow((self.meta["inventory"],self.meta["scenario"],self.meta["policy"],int(e["seed"]),PREV_LABEL[start_dir],
                     len(step),int(errors[1:].sum()),len(stamp_list),touched,meaningful,max_streak,
                     encoded(t),encoded(step["probability_buy"]),encoded([PREV_LABEL[int(z)] for z in step["buy"]]),
                     encoded([ROUTE_LABEL[z] for z in active]),encoded(errors.astype(int))))
        return touched,meaningful,max_streak

    def summaries(self):
        fidelity=[]
        adaptation=[]
        for group,truth,counts,seconds in (("ALL",None,self.regime.sum(axis=0),self.seconds.sum(axis=0)),
                              ("SELL",0,self.regime[0],self.seconds[0]),("BUY",1,self.regime[1],self.seconds[1])):
            meta=dict(self.meta,episodes=self.episodes,decision_truth=group,
                      decision_count=int(counts.sum()),execution_seconds=float(seconds.sum()))
            row=dict(meta)
            for j,label in enumerate(("correct","wrong","generalist")):
                row.update({label+"_decisions":int(counts[j]),label+"_seconds":float(seconds[j]),
                            label+"_decision_share":rate(int(counts[j]),int(counts.sum())),
                            label+"_time_share":rate(float(seconds[j]),float(seconds.sum()))})
            row.update(specialist_precision=rate(int(counts[0]),int(counts[0]+counts[1])))
            if self.meta["policy"]==NEW[1]:
                require(counts[2]==0 and seconds[2]==0.,"Corrected binary router abstained.")
            fidelity.append(row)
            directions=("BUY→SELL","SELL→BUY")
            if truth is None:
                cnt=self.counts[0]+self.counts[1]
                lag=self.confirm_delay[0]+self.confirm_delay[1]
                nm=self.nomination_delay[0]+self.nomination_delay[1]
            else:
                cnt,lag,nm=self.counts[truth],self.confirm_delay[truth],self.nomination_delay[truth]
            record=dict(self.meta,episodes=self.episodes,reversal_direction="ALL" if truth is None else directions[truth],
                      min_required_observations=self.need,**{k:cnt[k] for k in (
                      "requested","executed","observed","executed_unobserved","observed_at_least_two","eligible",
                      "common_two_eligible","confirmed_eligible","missed","needed_but_insufficient","already_matching",
                      "wrong_specialist_switches","switches_in_observed_epochs","matching_nomination_available","epoch_seconds",
                      "opposite_seconds","generalist_seconds","before_first_post_observation_s","all_observed_predictions_wrong",
                      "persistent_at_least_two_wrong")})
            record.update(censored_requested=cnt["requested"]-cnt["executed"],eligible_adapted_rate=rate(cnt["confirmed_eligible"],cnt["eligible"]),
                median_first_confirmed_delay_s=float(np.median(lag)) if lag else None,confirmation_delay_denominator=len(lag),
                median_first_matching_nomination_delay_s=float(np.median(nm)) if nm else None,nomination_delay_denominator=len(nm),
                repeat_switches_in_same_regime=self.repeat if truth is None else None,
                switches=self.switches if truth is None else None)
            adaptation.append(record)
        return fidelity,adaptation
