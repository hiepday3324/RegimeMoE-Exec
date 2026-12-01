"""Independent arithmetic and controlled-history checks on stored results."""
from collections import defaultdict
import math

import numpy as np

from extract_tapes import AUDIT, DT, EXTRACT, bank_key
from offline_inputs import (
    CELLS, CONTROL, DIAG, EXTERNAL, HEUR, N, POLICIES, RL, SCHEDULES, STATS,
    archive_meta, exact_ticks, read, relative, require, rows, seal, sha, table,
)


def index(name, keys):
    out={}
    for row in rows(STATS/(name+".csv")):
        k=tuple(row[key] for key in keys)
        require(k not in out,f"Duplicate output key in {name}: {k}")
        out[k]=row
    return out


def independently_check_main(data):
    absolute=index("final_reward_comparison",("inventory","scenario","policy"))
    common=index("direction_specific_results",("inventory","scenario","policy","initial_regime"))
    comps=index("reward_decomposition",("inventory","scenario","policy","initial_regime","category"))
    pairs=index("oracle_external_paired_comparisons",("inventory","scenario","comparator"))
    exposure=index("inventory_at_reversals",("inventory","scenario","policy","initial_regime","turn_index","scope"))
    bridge=index("oracle_reward_bridge",("inventory","scenario"))
    critical=float(read(STATS/"oracle_primary_bootstrap.json")["critical_value"])
    for q,s in CELLS:
        a=data[bank_key(q,s)]
        require(a.shape==(N,len(POLICIES)) and a.dtype==DT,"Seed matrix format differs.")
        sd=[]
        for i,p in enumerate(POLICIES):
            b=a[:,i]
            qss=(str(q),s,p)
            stats=absolute[qss]
            h=b["reward_ticks"].astype("i8")
            native=h/(1.*q)
            total=int(h.sum())
            ss=int((h*h).sum())
            delta=total/q/N
            sample_sd=math.sqrt((ss-total*total/N)/(N-1))/q
            sd.append(delta)
            require(int(stats["n"])==N and abs(delta-float(stats["mean_reward"]))<1e-12
                 and abs(sample_sd-float(stats["sample_sd"]))<1e-12
                 and np.array_equal(h,b["cash"].sum(axis=1)) and np.all(b["qty"].sum(axis=1)==q)
                 and np.max(np.abs(native-b["archive_reward"]))<1e-10,"Independent cell arithmetic differs.")
            for group in ("ALL","BUY","SELL"):
                select=np.repeat(True,N) if group=="ALL" else (b["initial_buy"]==(group=="BUY"))
                c=b[select]
                n=len(c)
                if group!="ALL":
                    u=common[(*qss,group)]
                    require(n==int(u["n"]) and abs(math.fsum(c["reward_ticks"])/q/n-float(u["mean_reward"]))<1e-12,
                            "Wrong direction partition.")
                for j,category in enumerate(("regular_passive","regular_aggressive","terminal")):
                    u=comps[(*qss,group,category)]
                    w=int(c["qty"][:,j].sum())
                    require(int(u["sum_lots"])==w and int(u["n"])==n
                            and abs(math.fsum(c["cash"][:,j])/q/n-float(u["mean_reward_contribution"]))<1e-12,
                            "Signed component arithmetic differs.")
                    if w:
                        price=sum((int(k)*int(v)+int(r) for k,v,r in zip(c["reference_bid"],c["qty"][:,j],c["cash"][:,j])))/w
                        require(abs(price-float(u["fill_vwap"]))<1e-10,"Component VWAP is inconsistent.")
                for j,t in enumerate(SCHEDULES[s],1):
                    d=exposure[(*qss,group,str(j),"all_matched")]
                    before=np.asarray(c["pre_turn_remaining"][:,j-1])
                    require(int(d["n"])==n and abs(math.fsum(before)/n-float(d["mean_remaining_lots"]))<1e-12
                            and np.all(before[c["completion"]<t]==0),"Censored turn exposure differs.")
        l=max(HEUR,key=lambda p:sd[POLICIES.index(p)])
        h=bridge[str(q),s]
        require(h["strongest_external"]==l,"Best external label differs.")
        for p in HEUR:
            r=pairs[str(q),s,p]
            a1=a["reward_ticks"][:,4].astype("i8")-a["reward_ticks"][:,POLICIES.index(p)]
            mn=math.fsum(a1)/N/q
            st=math.sqrt((np.dot(a1,a1)-math.fsum(a1)**2/N)/(N-1))/q
            low,high=mn-critical*st/math.sqrt(N),mn+critical*st/math.sqrt(N)
            require(int(r["n"])==N and abs(mn-float(r["mean_paired_difference"]))<1e-12
                    and abs(st-float(r["sample_sd"]))<1e-12
                    and abs(low-float(r["simultaneous_ci95_low"]))<1e-12
                    and abs(high-float(r["simultaneous_ci95_high"]))<1e-12
                    and int(r["wins"])==np.sum(a1>0) and int(r["ties"])==np.sum(a1==0),
                    "Primary paired inference differs from exact raw sums.")
    prefix=[]
    for q in (20,60):
        a,b=data[bank_key(q,"S4")],data[bank_key(q,"S5")]
        for i,p in enumerate(POLICIES):
            require(np.array_equal(a["segment_lots"][:,i,0],b["segment_lots"][:,i,0])
                    and np.array_equal(a["segment_ticks"][:,i,0],b["segment_ticks"][:,i,0])
                    and np.array_equal(a["pre_turn_remaining"][:,i,0],b["pre_turn_remaining"][:,i,0])
                    and np.array_equal(a["pre_turn_remaining_min"][:,i,0],b["pre_turn_remaining_min"][:,i,0]),
                    "Future S4/S5 schedules changed the prefix fill accounting.")
            prefix.append(dict(inventory=q,policy=p,seeds=N,shared_first_turn_seconds=36,
                              identical_before_first_turn_by_seed="integer proceeds, lots by class, inventory and tie bounds",
                              source="Final Dynamic S4/S5 reward legs with recorded StrategicEvent times"))
    table("dynamic_s4_s5_prefix_check.csv",prefix)


def historical_e1_e3():
    aggregate=[]
    by_group={}
    n_leg=0
    n_episode=0
    max_real=0.
    for q in (20,60):
        changes=defaultdict(list)
        ctl=defaultdict(list)
        for offset in range(0,512,64):
            legs=CONTROL/"decisions"/f"audit_{q}_E1_{offset:03d}.npz"
            reversal=CONTROL/"decisions"/f"audit_{q}_E3_{offset:03d}.npz"
            names=archive_meta(legs)["policies"]
            require(archive_meta(legs)["seeds"]==archive_meta(reversal)["seeds"],"Historical controlled seeds differ.")
            measurements=[]
            for path in (legs,reversal):
                with np.load(path,allow_pickle=False) as f:
                    e,d,p,x,b=(f[key] for key in ("episodes","decisions","fills","native_observations","reference_bid"))
                    n=len(e)
                    revenue=np.bincount(p["episode"],weights=p["qty"]*(p["price"]-b[p["episode"]]),minlength=n)
                    quantity=np.bincount(p["episode"],weights=p["qty"],minlength=n)
                    native=np.rint(e["reward"]*q).astype("i8")
                    require(np.array_equal(revenue,native) and np.all(quantity==q),"Historical priced fill mismatch.")
                    max_real=max(max_real,float(np.max(abs(revenue/q-e["reward"]))))
                    n_leg+=len(p)
                    n_episode+=n
                    ep=np.repeat(np.arange(n),e["decisions"])
                    eligible=d["time"]<=75
                    pre_fills=(p["time"]<75)|((p["time"]==75)&(p["mode"]==0))
                    measurements.append((e,native,b,ep[eligible],d[eligible]["action"],x[eligible],
                                         p[pre_fills][["episode","time","mode","qty","price"]]))
            a,b=measurements
            require(all(np.array_equal(x,y) for x,y in zip(a[2:],b[2:]))
                    and np.array_equal(a[0]["seed"],b[0]["seed"])
                    and np.array_equal(a[0]["initial_buy"],b[0]["initial_buy"]),
                    "Historical E1/E3 common pre-turn inputs, actions or fills differ.")
            for p,name in enumerate(names):
                chosen=a[0]["policy"]==p
                x,y=a[1][chosen],b[1][chosen]
                init=a[0]["initial_buy"][chosen]
                for side in ("ALL","BUY","SELL"):
                    fil=np.ones(len(x),bool) if side=="ALL" else (init==(side=="BUY"))
                    changes[name,side].extend((y-x)[fil]/q)
                    ctl[name,side].extend(zip(x[fil]/q,y[fil]/q))
        for (p,side),delta in changes.items():
            abs_a,abs_b=zip(*ctl[p,side])
            m=math.fsum(delta)/len(delta)
            aggregate.append(dict(inventory=q,policy=p,initial_regime=side,n=len(delta),
                                  e1_stationary_mean=math.fsum(abs_a)/len(delta),e3_single_reversal_mean=math.fsum(abs_b)/len(delta),
                                  mean_paired_e3_minus_e1=m,paired_sample_sd=float(np.std(delta,ddof=1)),
                                  preturn_inputs_actions_fills_match=True,
                                  source="Prior controlled E1/E3 only; pre-action through 75s, fills before 75s plus own market fills at 75s"))
            by_group[q,p,side]=m
    for r in rows(STATS/"prior_controlled_stationary_dynamic_contrasts.csv"):
        require(abs(float(r["mean"])-by_group[int(r["inventory"]),r["policy"],r["initial_regime"]])<1e-12,
                "Controlled sealed contrast did not reproduce on priced data.")
    table("prior_controlled_reversal_readback.csv",aggregate)
    return n_episode,n_leg,max_real


def stationary_vs_dynamic():
    sa=index("stationary_external_fill_components",("inventory","policy","initial_regime","category"))
    da=index("reward_decomposition",("inventory","scenario","policy","initial_regime","category"))
    records=[]
    for q,s in CELLS:
        for p in HEUR:
            for init in ("ALL","BUY","SELL"):
                for component in ("regular_passive","regular_aggressive","terminal"):
                    a=sa[str(q),p,init,component]
                    b=da[str(q),s,p,init,component]
                    value=tuple(float(x["mean_reward_contribution"]) for x in (a,b))
                    records.append(dict(inventory=q,scenario=s,policy=p,initial_regime=init,category=component,
                                   station_n=a["n"],dynamic_n=b["n"],station_mean_total=a["mean_total_reconstructed_reward"],
                                   dynamic_mean_total=b["mean_total_reconstructed_reward"],
                                   station_mean_component_reward=value[0],dynamic_mean_component_reward=value[1],
                                   native_reward_component_delta=value[1]-value[0],station_mean_component_lots=a["mean_lots"],
                                   dynamic_mean_component_lots=b["mean_lots"],
                                   source="separate final Stationary and Dynamic seed cohorts; descriptive"))
    table("external_stationary_dynamic_behavior.csv",records)


def run():
    require(read(AUDIT)["extracted_sha256"]==sha(EXTRACT),"Wrong extraction identity.")
    with np.load(EXTRACT,allow_pickle=False) as z:
        independently_check_main(z)
    n_ep,n_fill,res=historical_e1_e3()
    stationary_vs_dynamic()
    seal(DIAG/"independent_analysis_readback.json",dict(status="PASS",main_Dynamic_episode_identity_count=N*len(POLICIES)*len(CELLS),
         simultaneous_primary_intervals_checked=18,full_component_identity_and_vwap_checks=True,
         dynamic_S4_S5_prefix_pairs=2*N*len(POLICIES),controlled_E1_E3_archived_episodes=n_ep,
         controlled_E1_E3_archived_priced_legs=n_fill,controlled_max_abs_residual=res,
         source="stored main seed-aligned execution metrics and original prior controlled NPZ partitions",
         native_simulator_starts=0,training_jobs=0))
    print("[readback] Main arithmetic and controlled 15s reversal data reproduced",flush=True)


if __name__ == "__main__":
    run()
