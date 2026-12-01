
"""Decode frozen traces, check probabilities and route state, and measure regime exposure."""
from __future__ import annotations

from collections import Counter
import math
from types import FunctionType

import numpy as np

from fidelity_io import TRAIN,read,require,sha
import audit_data as archive

POLICIES = archive.POLICIES
ID, N, STEPS, DT = archive.ID, archive.N, archive.STEPS, archive.DT
HYBRIDS = archive.HYBRIDS
EXPERTS = ("G","F","A")
REGIMES = ("SELL","BUY")
ACTIVATION = ("correct specialist","wrong specialist","G active")
WRONG_CAUSE = ("wrong specialist nominated",
               "matching specialist nomination pending",
               "stale previous-regime specialist with G pending",
               "earlier opposite specialist retained with G pending",
               "unresolved")
DECISION_CAUSE = ("correct specialist active",
                  "wrong active · wrong specialist nominated",
                  "wrong active · matching nomination pending",
                  "wrong active · previous-regime specialist, G pending",
                  "wrong active · earlier opposite specialist, G pending",
                  "wrong active · unresolved",
                  "G active · correct binary, neutral nominee",
                  "G active · incorrect binary, neutral nominee",
                  "G active · matching nomination pending",
                  "G active · opposite nomination pending")
PENDING_OUTCOMES = ("no matching pending nomination","confirmed next observation in current epoch",
                    "interrupted by a different nomination","expired at next executed reversal",
                    "expired at termination or horizon")
FEATURES = ("total_mof_5s","short_mid_drift_5s","obi_5_levels","cumulative_mid_change",
            "rolling_mof_mean","rolling_mof_population_sd","rolling_drift_population_sd")


def frozen_models():
    models={}
    for lots in (20,60):
        for kind in ("static","temporal"):
            root=TRAIN/"models"/f"{kind}{lots}"
            path=root/"normalizer.json"
            cfg,norm=read(root/"classifier.json"),read(path)
            expected=list(FEATURES if kind=="temporal" else (FEATURES[0],FEATURES[1],FEATURES[3]))
            require(cfg["classes"]=={"sell":0,"buy":1} and cfg["normalizer_sha256"]==sha(path)
                    and cfg["feature_names"]==norm["feature_names"]==expected
                    and cfg["window"]==norm["window"]==(3 if kind=="temporal" else 0)
                    and len(cfg["coefficient"])==len(norm["mean"])==len(norm["scale"])==len(expected),
                    f"Sealed {kind} feature definition disagrees for {lots} lots.")
            models[lots,kind]=(cfg["window"],*map(np.asarray,(norm["mean"],norm["scale"],cfg["coefficient"])),cfg["intercept"])
    return models


def forecast(model,x):
    _,mean,scale,weights,bias=model
    score=(((x-mean)/scale)*weights).sum(axis=-1)+bias
    return np.exp(-np.logaddexp(0.,-score))


def check_hybrid_model(e,steps,observations,lots,models):
    hybrid=e[e["policy"]==ID["Hybrid-5s"]]
    start=hybrid["first_decision"].astype(np.int64)
    length=hybrid["decisions"]
    valid=np.arange(STEPS)<length[:,None]
    offset=np.where(valid,start[:,None]+np.arange(STEPS),0)
    obs=observations[offset]
    signals=np.stack((obs[:,:,-4],obs[:,:,-1]*np.float32(10),obs[:,:,5],obs[:,:,3]*np.float32(10)),axis=-1).astype(float)
    static,temporal=(models[lots,name] for name in ("static","temporal"))
    prediction=np.empty(valid.shape,dtype=float)
    prediction[:,0]=forecast(static,signals[:,0][:,[0,1,3]])
    for index in range(1,STEPS):
        history=signals[:,max(0,index-temporal[0]+1):index+1,:2]
        x=np.column_stack((signals[:,index],history[:,:,0].mean(axis=1),
            history[:,:,0].std(axis=1,ddof=0),history[:,:,1].std(axis=1,ddof=0)))
        prediction[:,index]=forecast(temporal,x)
    stored=steps[offset[valid]]
    recomputed=prediction[valid]
    error=float(np.max(np.abs(stored["probability_buy"]-recomputed),initial=0.))
    require(error<=2e-15 and np.array_equal(archive.assigned(recomputed),stored["nomination"])
            and np.array_equal(recomputed>=.5,stored["probability_buy"]>=.5),
            "Reconstructed frozen likelihood changes a stored Hybrid-5s prediction or nomination.")
    return dict(probability_rows=len(stored),exact_binary64_rows=int((stored["probability_buy"]==recomputed).sum()),
                maximum_absolute_error=error)


def checked_cells(source,protocol):
    models=frozen_models()
    checks={}
    common=archive.cells.__globals__.copy()

    def read_checked(path,header,expected,lots):
        e,steps,obs=archive.read_shard(path,header,expected,lots)
        proof=check_hybrid_model(e,steps,obs,lots,models)
        key=f"{lots}/{header['scenario']}"
        previous=checks.setdefault(key,Counter())
        previous["probability_rows"]+=proof["probability_rows"]
        previous["exact_binary64_rows"]+=proof["exact_binary64_rows"]
        previous["maximum_absolute_error"]=max(previous["maximum_absolute_error"],proof["maximum_absolute_error"])
        return e,steps,obs

    common["read_shard"]=read_checked
    loader=FunctionType(archive.cells.__code__,common)
    for cell in loader(source,protocol):
        require(checks[cell.key]["probability_rows"]==int(cell.e["decisions"][:,ID["Hybrid-5s"]].sum()),
                "Frozen probability verification coverage mismatch.")
        yield cell,dict(checks[cell.key])


def regime_clock(cell,ep,s,valid):
    """Split held-expert time exactly at executed StrategicAgent event times."""
    executed=ep["executed_reversals"]
    start=s["time"].astype(int)
    stop=s["next_time"]
    initial=ep["initial_buy"]
    end=ep["completion_seconds"]
    shape=(*valid.shape,2,2)
    duration=np.zeros(shape,dtype=float)  # direction SELL/BUY and phase before/after real reversal
    actual=np.asarray(cell.schedule)
    prefix=executed[:,None]>np.arange(len(actual))
    completed_events=np.sum(prefix[:,None,:] & (start[:,:,None]>actual),axis=-1)
    required_recent=np.r_[-1,actual][completed_events]
    require(np.array_equal(s["buy"][valid],(initial[:,None] ^ (completed_events%2==1))[valid])
            and np.array_equal(s["recent_reversal"][valid],required_recent[valid]),
            f"Historical executed event time and pre-action direction mismatch for {cell.key}.")
    for index in range(len(actual)+1):
        lower=actual[index-1] if index else 0
        upper=np.where(executed>index,actual[index],end) if index<len(actual) else end
        hit=np.maximum(0.,np.minimum(stop,upper[:,None])-np.maximum(start,lower))
        hit*=valid&(executed>=index)[:,None]
        true=initial ^ (index%2==1)
        for direction in (0,1):
            duration[:,:,direction,int(index>0)]+=hit*(true==direction)[:,None]
    by_step=duration.sum(axis=(2,3))
    require(np.allclose(by_step,np.where(valid,stop-start,0.),atol=1e-12,rtol=0)
            and np.allclose(by_step.sum(axis=1),end,atol=1e-11,rtol=0),
            f"Continuous exposure does not equal observed episode seconds for {cell.key}.")
    return duration


def trace(cell,policy):
    i=ID[policy]
    ep,s=cell.e[:,i],cell.s[:,i]
    d=np.arange(STEPS)
    valid=d<ep["decisions"][:,None]
    later=valid&(d>0)
    active=s["expert"]
    nomination=s["nomination"]
    previous=np.column_stack((active[:,0],active[:,:-1]))
    pending_before=np.column_stack((np.full(len(ep),-1),s["pending"][:,:-1]))
    proposed=later&(nomination!=previous)
    used_count=np.where(proposed,np.where(nomination==pending_before,2,1),0)
    switched=used_count==2
    correct_state=np.where(switched,nomination,previous)
    pending=np.where(used_count==1,nomination,-1)
    require(np.array_equal(correct_state[valid],active[valid])
            and np.array_equal(switched,later&(active!=previous))
            and np.array_equal(pending[valid],s["pending"][valid])
            and np.array_equal((used_count[valid]==1).astype(int),s["pending_count"][valid])
            and np.array_equal(nomination[:,0],active[:,0])
            and np.array_equal(nomination[valid],archive.assigned(s["probability_buy"][valid])),
            f"Archived threshold or two-confirmation replay mismatch for {cell.key}/{policy}.")
    current=s["buy"]
    target=np.where(current,1,2)
    binary=s["probability_buy"]>=.5  # existing diagnostic cutoff, independent of the live G region
    good=valid&(active==target)
    g=valid&(active==0)
    wrong=valid&~(good|g)
    require((good.astype(int)+wrong+g==valid).all() and np.isin(active[valid],(0,1,2)).all(),"Invalid expert partition.")
    reason=np.full(valid.shape,-1,dtype=np.int8)
    tm=s["time"].astype(int)
    recent=s["recent_reversal"]
    last_index=np.maximum.accumulate(np.where(switched,d,-1),axis=1)
    prev_index=np.column_stack((np.full(len(ep),-1),last_index[:,:-1]))
    repeated=switched&(prev_index>=0)&(np.take_along_axis(recent,np.maximum(prev_index,0),axis=1)==recent)
    stale=wrong&(recent>=0)&(last_index*DT<=recent)
    match_pending=valid&(nomination==target)&~good&(used_count==1)
    wrong_nom=valid&(nomination!=0)&(nomination!=target)
    g_pending=wrong&(nomination==0)&(used_count==1)
    reason[good]=0
    reason[wrong]=5
    reason[wrong&wrong_nom]=1
    reason[wrong&match_pending]=2
    reason[g_pending&stale]=3
    reason[g_pending&~stale]=4
    reason[g&(nomination==0)&(binary==current)]=6
    reason[g&(nomination==0)&(binary!=current)]=7
    reason[g&(nomination==target)]=8
    reason[g&wrong_nom]=9
    require((reason[valid]>=0).all(),"Unclassified valid route decision.")
    next_valid=np.column_stack((valid[:,1:],np.zeros(len(ep),dtype=bool)))
    next_same=np.column_stack((recent[:,1:]==recent[:,:-1],np.zeros(len(ep),dtype=bool)))&next_valid
    next_matched=np.column_stack(((switched&good)[:,1:],np.zeros(len(ep),dtype=bool)))
    seen_counts=np.sum((tm[:,:,None]>np.asarray(cell.schedule)) & (
        ep["executed_reversals"][:,None,None]>np.arange(len(cell.schedule))),axis=2)
    upcoming=seen_counts<ep["executed_reversals"][:,None]
    pending_end=np.zeros_like(reason)
    pending_end[match_pending&next_same&next_matched]=1
    pending_end[match_pending&next_same&~next_matched]=2
    pending_end[match_pending&~next_same&upcoming]=3
    pending_end[match_pending&~next_same&~upcoming]=4
    require(np.array_equal(pending_end>0,match_pending),"Pending streaks are not fully accounted for.")
    nominee_changed=np.column_stack((np.ones(len(ep),dtype=bool),nomination[:,1:]!=nomination[:,:-1]))
    same_since=np.maximum.accumulate(np.where(nominee_changed,d,0),axis=1)
    active_since=np.maximum.accumulate(np.where(switched,d,0),axis=1)*DT
    duration=regime_clock(cell,ep,s,valid)
    return dict(policy=policy,ep=ep,s=s,valid=valid,later=later,active=active,previous=previous,nomination=nomination,
        target=target,binary=binary,correct=good,wrong=wrong,g=g,reason=reason,stale=stale,switch=switched,repeat=repeated,
        matching_pending=match_pending,pending_end=pending_end,counter=used_count,active_since=active_since,
        nomination_streak=d-same_since+1,duration=duration,position=d,term=valid&(d+1==ep["decisions"][:,None]))


def decision_ledger(cell,t,writer):
    ep,s=t["ep"],t["s"]
    for seed_index,position in zip(*np.nonzero(t["valid"]),strict=True):
        i,j=int(seed_index),int(position)
        seed=int(cell.seeds[i])
        row=s[i,j]
        good=t["correct"][i,j]
        wrong=t["wrong"][i,j]
        pending=int(row["pending"])
        history=tuple(x for x in cell.schedule[:int(ep["executed_reversals"][i])] if x<int(row["time"]))
        writer.writerow((cell.lots,cell.scenario,seed,f"{cell.key}/{seed}/{t['policy']}",j,
            int(row["time"]),float(row["next_time"]),REGIMES[int(row["buy"])],"/".join(map(str,history)),
            "Static-5s" if j==0 else "Temporal-5s",float(row["probability_buy"]),EXPERTS[int(row["nomination"])],
            EXPERTS[int(row["expert"])],EXPERTS[int(t["previous"][i,j])] if j else "",
            int(t["active_since"][i,j]),int(t["nomination_streak"][i,j]),int(t["counter"][i,j]),
            EXPERTS[pending] if pending>=0 else "",int(row["pending_count"]),
            int(t["switch"][i,j]),int(t["repeat"][i,j]),int(t["stale"][i,j]),
            int(t["binary"][i,j]==row["buy"]),ACTIVATION[0 if good else 1 if wrong else 2],DECISION_CAUSE[t["reason"][i,j]],
            PENDING_OUTCOMES[t["pending_end"][i,j]],int(row["volume_before"]),int(row["volume_after"]),
            int(t["term"][i,j]),float(ep["completion_seconds"][i]),float(row["reward"]),*map(float,row["action"])))
    return int(t["valid"].sum())


DECISION_FIELDS=("inventory","scenario","seed","episode_id","decision_index","pre_action_observation_seconds",
    "interval_end_seconds","visible_true_regime","executed_reversal_history_strictly_before_observation","classifier_source",
    "p_buy","nomination","active_expert","previous_active_expert","active_since_seconds","consecutive_same_nomination_run",
    "confirmation_count_used","pending_expert_after_decision","pending_count_after_decision","confirmed_switch","within_epoch_repeat",
    "continuously_retained_wrong_previous_regime_expert","binary_direction_correct","activation","proximal_category",
    "matching_pending_streak_outcome","remaining_lots_before_action","remaining_lots_after_interval","terminal_after_interval",
    "episode_completion_seconds","native_interval_reward",*(f"action_{i}" for i in range(7)))
