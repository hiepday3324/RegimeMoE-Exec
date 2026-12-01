"""Measure state shift and read already controlled historical evidence."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import math

import numpy as np

from offline_inputs import (
    CELLS, CONTROL, DIAG, DYNAMIC, N, RL, SOURCES, STATIONARY, UNAVAILABLE,
    archive_meta, cohort, db_read, describe, read, relative, require, rows, seal, table,
)

TIME_BINS = ((0,45),(45,90),(90,150))
FEATURES = (
    "remaining_time_fraction", "inventory_fraction", "book_imbalance", "cumulative_bid_drift_ticks",
    "cumulative_mid_drift_ticks", "short_mid_drift_ticks", "market_order_imbalance", "spread_ticks",
    "normalized_bid_depth_5", "normalized_ask_depth_5", "own_resting_inventory_fraction",
    "own_five_level_inventory_fraction", "own_visible_queue_position_lots", "intended_market_fraction",
)


def feature_matrix(x, q, d):
    shown=(x[:,23:23+q]>0)&(x[:,23:23+q]<1)
    queue=x[:,23+q:23+2*q]*40
    averages=np.divide((queue*shown).sum(axis=1),shown.sum(axis=1),
                       out=np.full(len(d),np.nan),where=shown.any(axis=1))
    return np.column_stack((1.-x[:,0],x[:,1],x[:,5],x[:,2]*10,x[:,3]*10,x[:,-1]*10,
                            x[:,-4],x[:,4]*10,x[:,6:11].sum(axis=1),x[:,11:16].sum(axis=1),
                            1.-x[:,22],x[:,16:21].sum(axis=1),averages,d["action"][:,0]))


def episode_means(idx, x, size):
    mask = np.isfinite(x)
    counts=np.zeros((size,x.shape[1]),dtype=int)
    totals=np.zeros((size,x.shape[1]),dtype=float)
    np.add.at(counts,idx,mask)
    np.add.at(totals,idx,np.where(mask,x,0))
    take=np.any(counts>0,axis=1)
    return np.divide(totals[take],counts[take],out=np.full(totals[take].shape,np.nan),where=counts[take]>0)


def histories(e,d):
    n=e["decisions"].astype(int)
    ix=np.repeat(np.arange(len(e)),n)
    prior_other=np.zeros(len(d),dtype=bool)
    earlier_f,earlier_a=np.zeros(len(e),dtype=bool),np.zeros(len(e),dtype=bool)
    for k in range(int(n.max())):
        at=n>k
        j=e["first_decision"][at]+k
        f,a=d["expert"][j]==1,d["expert"][j]==2
        prior_other[j]=(f&earlier_a[at])|(a&earlier_f[at])
        earlier_f[at]|=f
        earlier_a[at]|=a
    return ix,prior_other


def append_groups(bank, q,s,origin, e,d,x):
    ix, prior_other = histories(e,d)
    m = feature_matrix(x,q,d)
    reversible = d["recent_reversal"]>=0
    t = d["time"]
    for policy,expert,name0 in ((1,1,"F"),(2,2,"A")):
        own_true=d["buy"]==(expert==1)
        match=(d["expert"]==expert)&own_true
        fixed=(e["policy"][ix]==policy)&match
        labels = {"stationary_fixed_in_regime":fixed} if s=="E1" else {
            "fixed_pre_turn_in_regime":fixed&~reversible,
            "fixed_post_turn_in_regime":fixed&reversible,
        }
        if s!="E1":
            oracle=(e["policy"][ix]==(4 if origin=="final" else 3))&match
            labels.update(oracle_pre_turn=oracle&~reversible,
                          oracle_post_turn_after_other=oracle&reversible&prior_other,
                          oracle_post_turn_without_other=oracle&reversible&~prior_other)
        if origin=="final":
            dual=(e["policy"][ix]==3)&match
            labels["dualclock_post_turn_after_other_in_regime"]=dual&reversible&prior_other
        for low,high in TIME_BINS:
            for label,cond in labels.items():
                use=cond&(t>=low)&(t<high)
                if np.any(use):
                    ek=ix[use]
                    values=episode_means(ek,m[use],len(e))
                    bank[q,s,origin,name0,low,high,label].append((values,int(use.sum())))


PATH_FEATURES = ("bid_drift_ticks","ask_minus_initial_bid_ticks","mid_minus_initial_bid_ticks",
                 "spread_ticks","native_mof","normalized_depth_bid","normalized_depth_ask","book_imbalance")


def market_paths(e,d,x,paths):
    ix=np.repeat(np.arange(len(e)),e["decisions"])
    data=np.column_stack((x[:,2]*10,(x[:,2]+x[:,4])*10,(x[:,2]+x[:,4]/2)*10,
                         x[:,4]*10,x[:,-4],x[:,6:11].sum(axis=1),x[:,11:16].sum(axis=1),x[:,5]))
    for p,name in enumerate(RL):
        for buy in (False,True):
            label="BUY" if buy else "SELL"
            eligible=(e["policy"][ix]==p)&(e["initial_buy"][ix]==buy)
            for t in range(0,150,15):
                subset=data[eligible&(d["time"]==t)]
                if len(subset):
                    paths[name,label,t].append(subset)


def load_state_roles():
    require(read(SOURCES)["status"]=="PASS","Archive authentication required.")
    distributions=defaultdict(list)
    market=[]
    decisions_for_state=Counter()
    for q in (20,60):
        for scenario in ("E1","E3"):
            for path in sorted((CONTROL/"decisions").glob(f"audit_{q}_{scenario}_*.npz")):
                meta=archive_meta(path)
                require(meta["lots"]==q and meta["condition"]==scenario and
                        meta["policies"]==["G","F","A","Oracle-Immediate"],"Wrong historical policy order.")
                with np.load(path,allow_pickle=False) as z:
                    e,d,x=z["episodes"],z["decisions"],z["native_observations"]
                    append_groups(distributions,q,scenario,"controlled",e,d,x)
                    decisions_for_state[q,scenario,"controlled"]+=len(d)
    for q,s in CELLS:
        paths=defaultdict(list)
        for name in sorted((DYNAMIC/"decisions").glob(f"{q}_{s}_*.npz")):
            with np.load(name,allow_pickle=False) as z:
                e,d,x=z["episodes"],z["decisions"],z["expert_observations"]
                append_groups(distributions,q,s,"final",e,d,x)
                market_paths(e,d,x,paths)
                decisions_for_state[q,s,"final"]+=len(d)
        for (name,initial,t),pieces in paths.items():
            x=np.vstack(pieces)
            for j,feature in enumerate(PATH_FEATURES):
                market.append(dict(inventory=q,scenario=s,policy=name,initial_regime=initial,native_seconds=t,
                                   feature=feature,**describe(x[:,j]),
                                   source="Dynamic final decisions/*.npz expert_observations; live boundaries only"))
        print(f"[states] {q}/{s} native feature and quote distributions",flush=True)
    return distributions,market,decisions_for_state


def wasserstein(x,y):
    x,y=np.sort(x),np.sort(y)
    points=np.sort(np.r_[x,y])
    a=np.searchsorted(x,points[:-1],side="right")/len(x)
    b=np.searchsorted(y,points[:-1],side="right")/len(y)
    return float(np.dot(abs(a-b),np.diff(points)))


def compare_states(data):
    for (q,s,origin,expert,lo,hi,label),pieces in sorted(data.items()):
        base=data.get((q,"E1","controlled",expert,lo,hi,"stationary_fixed_in_regime"),())
        xb=np.vstack([a[0] for a in base]) if base else np.empty((0,len(FEATURES)))
        x=np.vstack([a[0] for a in pieces])
        for i,feat in enumerate(FEATURES):
            fv,bv=x[:,i],xb[:,i]
            fv,bv=fv[np.isfinite(fv)],bv[np.isfinite(bv)]
            metric=describe(fv)
            reference=describe(bv)
            if len(fv)>1 and len(bv)>1:
                delta=float(fv.mean()-bv.mean())
                scale=math.sqrt((fv.var(ddof=1)+bv.var(ddof=1))/2)
                smd=delta/scale if scale else (0. if not delta else UNAVAILABLE)
                w=wasserstein(fv,bv)
                outside=float(np.mean((fv<bv.min())|(fv>bv.max())))
            else:
                delta=smd=w=outside=UNAVAILABLE
            yield dict(inventory=q,scenario=s,source_population=origin,expert=expert,
                       current_regime="BUY" if expert=="F" else "SELL",group=label,
                       time_low_inclusive=lo,time_high_exclusive=hi,feature=feat,
                       eligible_decisions=sum(a[1] for a in pieces),reference_eligible_decisions=sum(a[1] for a in base),
                       **metric,reference_seed_episodes=reference["n"],reference_mean=reference["mean"],
                       reference_sd=reference["sd"],reference_p05=reference["p05"],reference_median=reference["median"],
                       reference_p95=reference["p95"],mean_delta=delta,standardized_mean_difference=smd,
                       wasserstein_1=w,outside_stationary_eval_range=outside,outside_training_range=UNAVAILABLE,
                       estimator="per-episode mean within active book/time/expert stratum; controlled E1 evaluation reference")


def stationary_readback():
    results=[]
    _,pop=cohort()
    for q,run in STATIONARY.items():
        sample={seed:i for i,seed in enumerate(pop[q])}
        policies = ["G","F","A","Static-Old","Hybrid-Temporal"]
        dataset=defaultdict(list)
        labels={}
        require(len(sample)==N,"Stationary seed coverage.")
        for row in rows(run/"episodes.csv"):
            seed=int(row["seed"])
            p=row["policy"].removesuffix(str(q))
            label=row["native_direction"].upper()
            fields=[float(row[k]) for k in ("reward","completion_time","passive_fill_share")]
            require(seed in sample and p in policies and label in ("BUY","SELL"),"Wrong Stationary archive key.")
            if seed not in labels:
                labels[seed]=label
            require(labels[seed]==label,"Archived Stationary seed direction varies by policy.")
            dataset[p,label].append((seed,*fields))
        for p in policies:
            joined=[seed for initial in ("BUY","SELL") for seed,*_ in dataset[p,initial]]
            require(len(joined)==len(set(joined))==N and set(joined)==set(sample),"Stationary policy seed coverage.")
        steps=defaultdict(lambda:np.zeros(4))
        for r in rows(run/"steps.csv"):
            p=r["policy"].removesuffix(str(q))
            if p not in ("G","F","A"):
                continue
            a=json.loads(r["action"])
            key=p,r["native_direction"].upper()
            steps[key]+=(1,a[0],sum(a[1:-1]),a[-1])
        with closing(db_read(run/"rollouts.sqlite3")) as db:
            (payload,) = db.execute("select payload from rollouts limit 1").fetchone()
            payload=json.loads(payload)
            tape=next((v[0] for v in payload.values() if isinstance(v,list) and v and isinstance(v[0],dict)),{})
        for p in policies:
            for scope in ("BUY","SELL","ALL"):
                obs=dataset[p,scope] if scope!="ALL" else dataset[p,"BUY"]+dataset[p,"SELL"]
                x=np.asarray(obs)
                a=steps[p,scope] if scope!="ALL" else steps[p,"BUY"]+steps[p,"SELL"]
                results.append(dict(inventory=q,policy=p,initial_regime=scope,n=len(x),mean_reward=float(x[:,1].mean()),
                                    mean_completion_s=float(x[:,2].mean()),passive_share=float(x[:,3].mean()),
                                    intended_decisions=int(a[0]) if a[0] else UNAVAILABLE,
                                    intended_market_fraction=a[1]/a[0] if a[0] else UNAVAILABLE,
                                    intended_limit_fraction=a[2]/a[0] if a[0] else UNAVAILABLE,
                                    intended_inactive_fraction=a[3]/a[0] if a[0] else UNAVAILABLE,
                                    terminal_lots=UNAVAILABLE,raw_state_vector=UNAVAILABLE,
                                    source=relative(run/"episodes.csv"),actions=relative(run/"steps.csv"),
                                    sqlite_payload_keys=";".join(sorted(payload)),
                                    sqlite_step_keys=";".join(sorted(tape))))
    return results


def diagnostic_context():
    base=CONTROL/"statistics"
    reversal=[r for r in rows(base/"factorial_reward_contrasts.csv") if r["contrast"]=="E3−E1"]
    table("prior_controlled_stationary_dynamic_contrasts.csv",
          (dict(**r,source=relative(base/"factorial_reward_contrasts.csv"),
                design="512 different seeds per inventory; Dynamic S1 versus Stationary at native 15s; separate historical inference")
           for r in reversal))
    x=defaultdict(list)
    cut=CONTROL/"diagnostics/market_only_paths.csv"
    for r in rows(cut):
        if r["condition"] in ("E1","E3"):
            q,s,i,t=(r[k] for k in ("inventory","condition","initial_regime","native_pre_action_seconds"))
            x[q,s,i,int(t)].append([float(r["mid"])-float(r["original_reference_bid"]),
                                    float(r["ask"])-float(r["bid"]),float(r["bid_depth_5"]),float(r["ask_depth_5"])])
    results=[]
    for (q,s,i,t),lst in sorted(x.items()):
        m=np.asarray(lst)
        results.append(dict(inventory=q,condition=s,initial_regime=i,native_seconds=t,seed_paths=len(m),
                            mean_mid_relative_to_initial_bid=float(m[:,0].mean()),
                            mean_spread=float(m[:,1].mean()),mean_bid_depth_5=float(m[:,2].mean()),
                            mean_ask_depth_5=float(m[:,3].mean()),source=relative(cut),
                            probe="prior no-parent-execution probe; these are separate paths"))
    table("prior_market_only_price_paths.csv",results)


def run():
    d,m,counts=load_state_roles()
    table("state_distribution_comparison.csv",compare_states(d))
    table("native_decision_quote_paths.csv",m)
    table("stationary_reference_behavior.csv",stationary_readback())
    diagnostic_context()
    seal(DIAG/"state_archive_coverage.json",dict(status="PASS",
         decisions_by_source={"/".join(map(str,k)):v for k,v in counts.items()},
         final_stationary_state_capture="observation hashes, decoded allocations and episode returns; raw arrays absent",
         training_coverage="training configs and checkpoint provenance; no full raw train-state tapes used",
         state_reference="controlled Stationary E1 native 15s from prior matched reversal study; evaluation only",
         native_OBI_and_MOF="as consumed by original actor, with existing state/clock semantics"))
    print("[states] State comparisons and historical controlled evidence finished",flush=True)


if __name__ == "__main__":
    run()
