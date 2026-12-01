
"""Seed-resampled fidelity, cause tables, and exploratory reward comparisons."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math

import numpy as np

from fidelity_core import ACTIVATION, DECISION_CAUSE, DT, EXPERTS, ID, N, PENDING_OUTCOMES, REGIMES, STEPS, WRONG_CAUSE
from fidelity_events import by_seed
from fidelity_io import require
from audit_data import ticks
from audit_stats import REPS, rng_for, summary


class Bootstrap:
    """Shared whole-seed counts for all registered columns in a condition."""

    def __init__(self,tag):
        self.tag=tag
        self.arrays=[]
        self.repeated={}
        self.jobs=[]

    def column(self,values):
        result=np.ascontiguousarray(values,dtype=np.float64)
        require(result.shape==(N,) and np.isfinite(result).all(),"Invalid seed contribution.")
        name=hashlib.sha256(result).digest()
        if name not in self.repeated:
            self.repeated[name]=len(self.arrays)
            self.arrays.append(result)
        return self.repeated[name]

    def ratio(self,row,key,numerator,denominator,resample=True):
        a,b=map(np.asarray,(numerator,denominator))
        den=float(b.sum())
        row[key]=float(a.sum()/den) if den else None
        row.update({key+"_ci_low":None,key+"_ci_high":None})
        if den and resample:
            self.jobs.append((row,key,"ratio",(self.column(a),self.column(b))))

    def delta(self,row,key,new,old):
        a,b=new
        c,d=old
        if b.sum() and d.sum():
            row[key]=float(a.sum()/b.sum()-c.sum()/d.sum())
            self.jobs.append((row,key,"delta",tuple(map(self.column,(a,b,c,d)))))
        else:
            row[key]=None

    def cluster_median(self,row,key,seed,value):
        row[key]=float(np.median(value)) if len(value) else None
        row.update({key+"_ci_low":None,key+"_ci_high":None})
        if len(value):
            require(np.asarray(value).dtype.kind in "iu" and (value>=0).all(),"Expected actual integer decision latency.")
            points=np.unique(value)
            columns=tuple(self.column(np.bincount(seed[value==point],minlength=N)) for point in points)
            self.jobs.append((row,key,"median",(points,columns)))

    def auc(self,row,key,seed,truth,prob):
        """Exact tie-aware point AUC with a first-order seed bootstrap interval."""
        p=np.sort(prob[truth]); q=np.sort(prob[~truth])
        row.update({key:None,key+"_linearized_ci_low":None,key+"_linearized_ci_high":None})
        if not (len(p) and len(q)):
            return
        a,b=prob[truth],prob[~truth]
        win_pos=(np.searchsorted(q,a,"left")+np.searchsorted(q,a,"right"))/(2*len(q))
        win_neg=1.-(np.searchsorted(p,b,"left")+np.searchsorted(p,b,"right"))/(2*len(p))
        auc=float(win_pos.mean())
        require(abs(auc-win_neg.mean())<1e-12,"AUC rank identity failed.")
        influence=(np.bincount(seed[truth],weights=(win_pos-auc)/len(p),minlength=N)
                  +np.bincount(seed[~truth],weights=(win_neg-auc)/len(q),minlength=N))
        row[key]=auc
        self.jobs.append((row,key,"auc",(auc,self.column(influence))))

    def finish(self):
        rng=rng_for("fidelity_seed_matrix",self.tag)
        matrix=np.column_stack(self.arrays)
        draws=np.empty((REPS,matrix.shape[1]),dtype=float)
        offset=np.arange(256,dtype=np.int64)[:,None]*N
        for i in range(0,REPS,256):
            length=min(256,REPS-i)
            seeds=rng.integers(0,N,size=(length,N),dtype=np.int32)
            counts=np.bincount((seeds+offset[:length]).ravel(),minlength=length*N).reshape(length,N)
            draws[i:i+length]=counts.astype(float)@matrix
        def divide(x,y):
            return np.divide(x,y,out=np.full_like(x,np.nan),where=y!=0)
        for row,key,name,args in self.jobs:
            suffix=""
            if name=="ratio":
                a,b=args
                sample=divide(draws[:,a],draws[:,b])
            elif name=="delta":
                a,b,c,d=args
                sample=divide(draws[:,a],draws[:,b])-divide(draws[:,c],draws[:,d])
            elif name=="auc":
                center,x=args
                sample=np.clip(center+draws[:,x],0.,1.)
                suffix="_linearized"
            else:
                x,cols=args
                freq=np.rint(draws[:,cols]).astype(np.int64)
                accumulated=np.cumsum(freq,axis=1)
                size=accumulated[:,-1]
                lower=(accumulated<((size+1)//2)[:,None]).sum(axis=1)
                upper=(accumulated<((size+2)//2)[:,None]).sum(axis=1)
                sample=np.where(size>0,(x[np.minimum(lower,len(x)-1)]+x[np.minimum(upper,len(x)-1)])/2,np.nan)
            finite=np.isfinite(sample)
            if not finite.any():
                continue
            lo,hi=np.quantile(sample[finite],[.025,.975])
            row.update({key+suffix+"_ci_low":float(lo),key+suffix+"_ci_high":float(hi)})
            if not finite.all():
                row[key+"_finite_bootstrap_draws"]=int(finite.sum())


def meta(cell,t,**extra):
    return dict(condition=cell.key,inventory=cell.lots,scenario=cell.scenario,policy=t["policy"],matched_seed_denominator=N,**extra)


def fidelity_rows(cell,t,bank,data):
    s,valid,duration=(t[k] for k in ("s","valid","duration"))
    previous=s["recent_reversal"]
    expert=t["active"]
    aggregate={}
    slices={"ALL":(valid,duration),"before first executed reversal":(valid&(previous<0),duration[:,:,:,:1]),
            "after executed reversal":(valid&(previous>=0),duration[:,:,:,1:])}
    for phase,(decision,clock) in slices.items():
        for regime,bit in (("ALL",None),("BUY",1),("SELL",0)):
            chosen=decision if bit is None else decision&(s["buy"]==bit)
            relevant=clock if bit is None else clock[:,:,bit:bit+1,:]
            hold=relevant.sum(axis=(2,3))
            if bit is None:
                c=(relevant[:,:,0,:].sum(axis=2)*(expert==2)+relevant[:,:,1,:].sum(axis=2)*(expert==1))
            else:
                c=hold*(expert==(1 if bit else 2))
            abstention=hold*(expert==0)
            w=np.maximum(0.,hold-c-abstention)
            require(np.allclose(c+w+abstention,hold,atol=1e-12,rtol=0),"Exposure time did not partition.")
            a=(chosen&t["correct"]).sum(axis=1)
            b=(chosen&t["wrong"]).sum(axis=1)
            g=(chosen&t["g"]).sum(axis=1)
            n=chosen.sum(axis=1)
            require(np.array_equal(a+b+g,n),"Activation rates do not account for every observed decision.")
            c_s,w_s,g_s,secs=(part.sum(axis=1) for part in (c,w,abstention,hold))
            row=meta(cell,t,true_regime=regime,phase=phase,
                     unit="observations, and held expert seconds split at actual events",
                     decisions=int(n.sum()),seeds_with_decisions=int((n>0).sum()),
                     correct_specialist_decisions=int(a.sum()),wrong_specialist_decisions=int(b.sum()),g_decisions=int(g.sum()),
                     active_f_decisions=int((chosen&(expert==1)).sum()),active_a_decisions=int((chosen&(expert==2)).sum()),
                     seconds=float(secs.sum()),seeds_with_positive_duration=int((secs>0).sum()),
                     correct_specialist_seconds=float(c_s.sum()),wrong_specialist_seconds=float(w_s.sum()),g_seconds=float(g_s.sum()),
                     active_f_seconds=float((hold*(expert==1)).sum()),active_a_seconds=float((hold*(expert==2)).sum()),
                     binary_correct_decisions=int((chosen&(t["binary"]==s["buy"])).sum()),
                     binary_incorrect_decisions=int((chosen&(t["binary"]!=s["buy"])).sum()))
            for key,u,v in (("decision_CSAR",a,n),("decision_WSAR",b,n),("decision_GAR",g,n),("decision_specialist_precision",a,a+b),
                            ("time_CSAR",c_s,secs),("time_WSAR",w_s,secs),("time_GAR",g_s,secs),("time_specialist_precision",c_s,c_s+w_s),
                            ("binary_accuracy",(chosen&(t["binary"]==s["buy"])).sum(axis=1),n)):
                bank.ratio(row,key,u,v)
            for weight in ("decision","time"):
                parts=[row[f"{weight}_{measure}"] for measure in ("CSAR","WSAR","GAR")]
                den=row["decisions" if weight=="decision" else "seconds"]
                require(all(value is None for value in parts) if not den else
                        all(value is not None for value in parts) and math.isclose(sum(parts),1.,rel_tol=0,abs_tol=3e-14),
                        "CSAR, WSAR and GAR did not partition the eligible exposure.")
            if bit is None:
                for name,code,target_truth in (("F",1,1),("A",2,0)):
                    active_on=(expert==code)
                    bank.ratio(row,f"decision_precision_when_{name}_active",
                               (chosen&active_on&(s["buy"]==target_truth)).sum(axis=1),(chosen&active_on).sum(axis=1))
                    bank.ratio(row,f"time_precision_when_{name}_active",
                               (relevant[:,:,target_truth,:].sum(axis=2)*active_on).sum(axis=1),(hold*active_on).sum(axis=1))
            data["routing_fidelity_by_condition" if regime=="ALL" else "routing_fidelity_by_regime"].append(row)
            if phase=="ALL":
                aggregate[regime]=(row,{"decision_CSAR":(a,n),"decision_WSAR":(b,n),"decision_GAR":(g,n),
                    "decision_specialist_precision":(a,a+b),"time_CSAR":(c_s,secs),"time_WSAR":(w_s,secs),
                    "time_GAR":(g_s,secs),"time_specialist_precision":(c_s,c_s+w_s),
                    "binary_accuracy":((chosen&(t["binary"]==s["buy"])).sum(axis=1),n)})
    return aggregate


def classification_and_causes(cell,t,bank,data):
    s,v=t["s"],t["valid"]
    truth=s["buy"]
    active=t["active"]
    diagnostic=t["binary"]
    probability=s["probability_buy"]
    for label,mask in (("Static reset",v&(t["position"]==0)),("Temporal later",t["later"])):
        tp=(mask&truth&diagnostic).sum(axis=1); tn=(mask&~truth&~diagnostic).sum(axis=1)
        fp=(mask&~truth&diagnostic).sum(axis=1); fn=(mask&truth&~diagnostic).sum(axis=1)
        n=mask.sum(axis=1)
        squared=np.where(mask,(probability-truth)**2,0.).sum(axis=1)
        row=meta(cell,t,classifier_stage=label,unit="pre-action observation, with seed bootstrap",
                 observed_decisions=int(n.sum()),seeds_with_predictions=int((n>0).sum()),correct_predictions=int((tp+tn).sum()),
                 incorrect_predictions=int((fp+fn).sum()),true_BUY=int((tp+fn).sum()),true_SELL=int((tn+fp).sum()),
                 true_BUY_predicted_BUY=int(tp.sum()),true_BUY_predicted_SELL=int(fn.sum()),
                 true_SELL_predicted_BUY=int(fp.sum()),true_SELL_predicted_SELL=int(tn.sum()))
        bank.ratio(row,"accuracy",tp+tn,n)
        bank.ratio(row,"buy_recall",tp,tp+fn)
        bank.ratio(row,"sell_recall",tn,tn+fp)
        bank.ratio(row,"brier",squared,n)
        seed_index=np.nonzero(mask)[0]
        bank.auc(row,"auc",seed_index,truth[mask],probability[mask])
        data["classifier_direction_metrics"].append(row)

    for phase,mask in (("ALL",v),("Static reset",v&(t["position"]==0)),("Temporal later",t["later"]),
                       ("before first executed reversal",v&(s["recent_reversal"]<0)),("after executed reversal",v&(s["recent_reversal"]>=0))):
        category=((t["reason"]>=0)&mask)
        n=int(mask.sum())
        for i,label in enumerate(DECISION_CAUSE):
            select=category&(t["reason"]==i)
            m=int(select.sum())
            data["decision_accounting"].append(meta(cell,t,phase=phase,unit="classified archived decision",category=label,decisions=m,
                denominator=n,share_of_decisions=m/n if n else None,
                observed_buyer_decisions=int((select&truth).sum()),observed_seller_decisions=int((select&~truth).sum())))
        require(sum(int((category&(t["reason"]==i)).sum()) for i in range(len(DECISION_CAUSE)))==n,"Cause taxonomy not exhaustive.")
        for right in (True,False):
            prediction=mask&((diagnostic==truth)==right)
            m=int(prediction.sum())
            for label,act in zip(ACTIVATION,(t["correct"],t["wrong"],t["g"]),strict=True):
                a=prediction&act
                for name,code in (("matching specialist",t["target"]),("G",0),("opposite specialist",3-t["target"])):
                    selected=a&(t["nomination"]==code)
                    count=int(selected.sum())
                    data["classifier_vs_actual_expert"].append(meta(cell,t,phase=phase,unit="archived pre-action decision",
                        binary_correct=right,activated_category=label,nomination_category=name,decisions=count,
                        denominator_all_decisions=n,denominator_binary_group=m,
                        correct_regime_nomination_share_within_binary_group=count/m if m else None,
                        seeds_with_decision=int(selected.any(axis=1).sum())))

    for phase,mask in (("ALL",v),("before first executed reversal",v&(s["recent_reversal"]<0)),
                      ("after executed reversal",v&(s["recent_reversal"]>=0))):
        for regime,buy in (("ALL",None),("BUY",True),("SELL",False)):
            included=mask if buy is None else mask&(truth==buy)
            wrong=included&t["wrong"]
            denom=int(wrong.sum())
            total=int(included.sum())
            for i,label in enumerate(WRONG_CAUSE,1):
                hit=wrong&(t["reason"]==i)
                m=int(hit.sum())
                data["wrong_specialist_cause_breakdown"].append(meta(cell,t,phase=phase,true_regime=regime,unit="wrong-active decision",
                    proximal_cause=label,decisions=m,denominator_wrong_decisions=denom,denominator_all_decisions=total,
                    share_of_wrong=m/denom if denom else None,share_of_all=m/total if total else None,
                    simultaneously_stale=int((hit&t["stale"]).sum()),binary_wrong=int((hit&(diagnostic!=truth)).sum()),
                    seeds=int(hit.any(axis=1).sum())))
            require(sum(int((wrong&(t["reason"]==i)).sum()) for i in range(1,6))==denom,"Wrong-active decomposition incomplete.")

    overlap={"wrong binary prediction":v&(diagnostic!=truth),"correct binary, active G":t["g"]&(diagnostic==truth),
             "wrong specialist nomination":v&(t["nomination"]!=t["target"])&(t["nomination"]!=0),
             "correct binary but opposite specialist active":t["wrong"]&(diagnostic==truth),
             "continuously retained prior regime specialist after reversal":t["stale"],
             "matching specialist pending":t["matching_pending"],
             "wrong-specialist confirmed change":t["switch"]&t["wrong"],"confirmed change to G":t["switch"]&t["g"],
             "all confirmed switches":t["switch"],"repeated switch in unchanged regime":t["repeat"]}
    overlap.update({label:(t["pending_end"]==i) for i,label in enumerate(PENDING_OUTCOMES) if i})
    for label,mask in overlap.items():
        pending_category=label in PENDING_OUTCOMES[1:]
        denominator=int((t["matching_pending"] if pending_category else v).sum())
        data["routing_event_flags"].append(meta(cell,t,unit="matching pending streak" if pending_category else "observed decision",
            event=label,events=int(mask.sum()),denominator=denominator,
            share=float(mask.sum()/denominator) if denominator else None,episodes=int(mask.any(axis=1).sum()),
            correct_binary_events=int((mask&(diagnostic==truth)).sum())))


def exposure(cell,t,fields,bank,data,writer):
    e,s,valid,clock=(t[k] for k in ("ep","s","valid","duration"))
    steps=valid.sum(axis=1)
    correct_d=t["correct"].sum(axis=1)
    wrong_d=t["wrong"].sum(axis=1)
    g_d=t["g"].sum(axis=1)
    active=t["active"]
    time=clock.sum(axis=(2,3))
    correct=(clock[:,:,0,:].sum(axis=2)*(active==2)+clock[:,:,1,:].sum(axis=2)*(active==1)).sum(axis=1)
    total=time.sum(axis=1)
    g=(time*(active==0)).sum(axis=1)
    wrong=np.maximum(0.,total-correct-g)
    share=lambda q: np.divide(q,total,out=np.zeros_like(total),where=total>0)
    c_fraction,w_fraction,g_fraction=map(share,(correct,wrong,g))
    switch=t["switch"].sum(axis=1)
    repeat=t["repeat"].sum(axis=1)
    binary_all=(~valid|(t["binary"]==s["buy"])).all(axis=1)
    experts_all=correct_d==steps
    require(np.allclose(correct+wrong+g,total,rtol=0,atol=1e-11),"Episode specialist and G exposure do not sum to elapsed time.")
    turns=by_seed(fields,fields["post_count"]>0)
    enough=by_seed(fields,fields["enough"])
    opp=by_seed(fields,fields["eligible"])
    adap=by_seed(fields,fields["eligible"]&(fields["confirmation"]>=0))
    missed=opp-adap
    turn_seconds=by_seed(fields,fields["post_count"]>0,fields["end"]-fields["at"])
    pos=total>0
    for i,seed in enumerate(cell.seeds):
        writer.writerow((cell.lots,cell.scenario,t["policy"],int(seed),REGIMES[int(e["initial_buy"][i])],
            int(steps[i]),int(correct_d[i]),int(wrong_d[i]),int(g_d[i]),float(total[i]),
            *map(float,(correct[i],wrong[i],g[i])),int(binary_all[i]),int(experts_all[i]),
            int(e["executed_reversals"][i]),int(turns[i]),int(enough[i]),int(opp[i]),int(adap[i]),int(missed[i]),
            float(turn_seconds[i]),int(switch[i]),int(repeat[i]),float(e["reward"][i]),float(cell.e["reward"][i,ID["G"]])))
    for axis,allowed,fields_by in (("decision",np.ones(N,dtype=bool),dict(CSAR=correct_d/steps,WSAR=wrong_d/steps,GAR=g_d/steps)),
                                 ("actual regime seconds",pos,dict(CSAR=c_fraction,WSAR=w_fraction,GAR=g_fraction))):
        for metric,all_ in fields_by.items():
            subset=all_[allowed]
            quantile=np.quantile(subset,[.05,.25,.5,.75,.95])
            dist=meta(cell,t,unit="episode (matched seed)",weighting=axis,metric=metric,seeds=len(subset),
                      zero_second_episodes=N-int(pos.sum()),mean_equal_episode_weight=float(subset.mean()),
                      **{key:float(x) for key,x in zip(("p05","p25","median","p75","p95"),quantile,strict=True)})
            bank.ratio(dist,"episode_weighted_mean",all_*allowed,allowed)
            data["routing_duration_distribution"].append(dist)
    indicators=[("zero wrong specialist decisions",wrong_d==0,np.ones(N,dtype=bool)),
                ("zero wrong specialist seconds",w_fraction<1e-13,pos)]
    indicators += [(f"correct specialist at least {cut}% of actual time",c_fraction>=cut/100,pos) for cut in (80,90,95)]
    for name,mask,den in indicators:
        row=meta(cell,t,unit="episode (matched seed)",metric=name,seeds=int(den.sum()),numerator=int((mask&den).sum()))
        bank.ratio(row,"fraction",mask&den,den)
        data["episode_routing_indicators"].append(row)
    return dict(correct_seconds=correct,wrong_seconds=wrong,g_seconds=g,total=total,correct_time=c_fraction,
        wrong_time=w_fraction,g_time=g_fraction,turns=turns,enough=enough,opportunity=opp,adapted=adap,missed=missed,
        turn_seconds=turn_seconds,wrong_d=wrong_d,expert_perfect=experts_all,binary_perfect=binary_all,
        repeat=repeat,switch=switch)


EPISODE_FIELDS=("inventory","scenario","policy","seed","initial_regime","observed_decisions","correct_specialist_decisions",
    "wrong_specialist_decisions","g_decisions","elapsed_episode_seconds","correct_specialist_seconds","wrong_specialist_seconds",
    "generalist_seconds","perfect_binary_at_all_observations","perfect_specialist_at_all_decisions","executed_reversals",
    "observed_reversals","observed_reversals_with_two_decisions","opportunities_needing_adaptation","correct_adaptations",
    "missed_adaptations","total_observed_reversal_epoch_seconds","confirmed_switches","within_epoch_repeats","policy_reward","g_reward")


def phenotype_reward(cell,t,v,data):
    a,vv=t["ep"],t["valid"]
    gap=a["reward"]-cell.e[:,ID["G"]]["reward"]
    dt=ticks(a["reward"],cell.lots)-ticks(cell.e[:,ID["G"]]["reward"],cell.lots)
    positive=v["total"]>0
    allm=np.ones(N,dtype=bool)
    qualifiers=(
        ("no wrong specialist at any decision",v["wrong_d"]==0,allm),("one or more wrong specialist decisions",v["wrong_d"]>0,allm),
        ("G for at least half of elapsed time",v["g_time"]>=.5,positive),
        ("80% or more correct-specialist time",v["correct_time"]>=.8,positive),
        ("90% or more correct-specialist time",v["correct_time"]>=.9,positive),
        ("95% or more correct-specialist time",v["correct_time"]>=.95,positive),
        ("90% or more correct time and an eligible reversal opportunity",(v["correct_time"]>=.9)&(v["opportunity"]>0),positive),
        ("at least one eligible correct adaptation",v["adapted"]>0,v["opportunity"]>0),
        ("all eligible adaptations confirmed",(v["adapted"]==v["opportunity"])&(v["opportunity"]>0),v["opportunity"]>0),
        ("at least one missed eligible adaptation",v["missed"]>0,v["opportunity"]>0),
        ("one or more within-epoch repeats",v["repeat"]>=1,allm),("two or more within-epoch repeats",v["repeat"]>=2,allm),
        ("zero within-epoch repeats",v["repeat"]==0,allm),
        ("at least one observed reversal with two decisions",v["enough"]>0,allm),
        ("at least one eligible needed adaptation opportunity",v["opportunity"]>0,allm),
        ("perfect binary at every observation",v["binary_perfect"],allm),
        ("perfect binary with at least one Temporal decision",v["binary_perfect"]&(a["decisions"]>=2),allm),
        ("perfect binary with observed reversal",v["binary_perfect"]&(v["turns"]>0),allm),
        ("perfect binary with enough post-reversal observations",v["binary_perfect"]&(v["enough"]>0),allm),
        ("perfect specialist active at every decision",v["expert_perfect"],allm),
        ("perfect specialist with observed reversal",v["expert_perfect"]&(v["turns"]>0),allm),
        ("perfect specialist with enough post-reversal observations",v["expert_perfect"]&(v["enough"]>0),allm),
        ("perfect specialist with eligible needed adaptation",v["expert_perfect"]&(v["opportunity"]>0),allm),
        ("perfect continuous specialist time",v["correct_time"]>=1-1e-13,positive),
        ("perfect continuous specialist time with an observed reversal",(v["correct_time"]>=1-1e-13)&(v["turns"]>0),positive))
    allq=list(qualifiers)
    for bit in (0,1):
        known=vv&(t["s"]["buy"]==bit)
        seen=known.any(axis=1)
        match=(~known|t["correct"]).all(axis=1)&seen
        count=t["duration"][:,:,bit,:].sum(axis=(1,2))
        actual_correct=(t["duration"][:,:,bit,:].sum(axis=2)*(t["active"]==(1 if bit else 2))).sum(axis=1)
        proportion=np.divide(actual_correct,count,out=np.zeros_like(count),where=count>0)
        reg=REGIMES[bit]
        allq.extend(((f"perfect specialist on observed {reg} decisions",match,seen),
                     (f"90% or more correct specialist time in actual {reg}",proportion>=.9,count>0),
                     (f"90% or more correct time in actual {reg} and enough reversal observations",(proportion>=.9)&(v["enough"]>0),count>0)))
    cache={}
    for name,m,den in allq:
        mask=m&den
        n=int(mask.sum())
        packed=np.packbits(mask).tobytes()
        if packed not in cache:
            cache[packed]=summary(gap[mask],"fidelity_reward",cell.key,t["policy"],name,reward_ticks=dt[mask],lots=cell.lots)
        row=meta(cell,t,unit="matched seed conditional on archived Hybrid path",group=name,eligible_seed_denominator=int(den.sum()),
                 n=n,contrast=str(t["policy"])+" minus G",buy_initial_seeds=int((mask&a["initial_buy"]).sum()),
                 seeds_with_observed_reversal=int((mask&(v["turns"]>0)).sum()),
                 observed_reversals=int(v["turns"][mask].sum()),enough_observation_reversals=int(v["enough"][mask].sum()),
                 eligible_needed_opportunities=int(v["opportunity"][mask].sum()),
                 total_observed_reversal_epoch_seconds=float(v["turn_seconds"][mask].sum()),
                 mean_hybrid_reward=float(a["reward"][mask].mean()) if n else None,
                 mean_g_reward=float(cell.e["reward"][mask,ID["G"]].mean()) if n else None,
                 mean_completion_seconds=float(a["completion_seconds"][mask].mean()) if n else None,
                 mean_correct_time_fraction=float(v["correct_time"][mask&positive].mean()) if (mask&positive).any() else None)
        row.update(cache[packed])
        data["routing_fidelity_reward_association"].append(row)
        if name.startswith("perfect binary"):
            data["perfect_prediction_reward"].append(row)
        if name.startswith("perfect specialist") or name.startswith("perfect continuous"):
            data["perfect_routing_reward"].append(row)


def regime_reward(cell,t,data):
    """Account for observed policy-specific regime paths with crossing windows kept separate."""
    values=[]
    exposures=[]
    for key in (t["policy"],"G"):
        j=ID[key]
        s,e,valid=cell.s[:,j],cell.e[:,j],cell.valid[:,j]
        start=s["time"]
        end=s["next_time"]
        term=valid&(np.arange(STEPS)+1==e["decisions"][:,None])
        changed=np.zeros_like(valid)
        for idx,stamp in enumerate(cell.schedule):
            changed|=(e["executed_reversals"][:,None]>idx)&(start<=stamp)&((stamp<end)|((stamp==end)&term))
        raw=ticks(s["reward"],cell.lots)
        masks=(valid&~changed&~s["buy"],valid&~changed&s["buy"],valid&changed)
        value=np.column_stack([(raw*m).sum(axis=1) for m in masks])
        require(np.array_equal(value.sum(axis=1),ticks(e["reward"],cell.lots)),"Regime interval rewards do not conserve terminal totals.")
        values.append(value)
        exposures.append([int(m.any(axis=1).sum()) for m in masks])
    for idx,label in enumerate(("entire interval in SELL","entire interval in BUY","interval straddles an actual reversal")):
        x=values[0][:,idx]-values[1][:,idx]
        data["regime_window_reward_accounting"].append(meta(cell,t,unit="matched seed, policy-specific interval bins",
            regime_window=label,policy_exposed_seeds=exposures[0][idx],g_exposed_seeds=exposures[1][idx],
            policy_reward_per_all_seeds=float(values[0][:,idx].mean()/cell.lots),g_reward_per_all_seeds=float(values[1][:,idx].mean()/cell.lots),
            **summary(x/cell.lots,"regime_interval",cell.key,t["policy"],label,reward_ticks=x,lots=cell.lots)))
