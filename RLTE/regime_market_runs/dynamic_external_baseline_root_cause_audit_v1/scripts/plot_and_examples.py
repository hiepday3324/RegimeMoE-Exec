"""Draw representative matched paths and summarize surviving heuristic quotes."""
from collections import defaultdict
from contextlib import closing
import json
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract_tapes import CATEGORIES, EXTRACT, bank_key, group_offsets, slice_at
from offline_inputs import (
    CELLS,CLOCK,DIAG,DYNAMIC,EXTERNAL,FIG,HEUR,HORIZON,POLICIES,RL,SCHEDULES,STATS,
    db_read,read,relative,require,rows,seal,sha,table,
)

EXAMPLE_METHODS=("G15","Oracle15","DualClock MoE","SL","TWAP")
COLORS={"G15":"#48556c","Oracle15":"#167d64","DualClock MoE":"#6147a6",
        "SL":"#b8640e","TWAP":"#176aac"}
REGIME_NAMES=("Oracle trails TWAP","Oracle leads TWAP","BUY-start shortfall","SELL-start shortfall")
CATEGORY_COLORS=("#17737a","#be6a39","#7277a5")
matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,
    "axes.spines.top":False, "axes.grid":True,"grid.alpha":.23,"grid.linewidth":.7,
    "svg.fonttype":"none","svg.hashsalt":"offline_dynamic_root_cause"})


def save(fig,name):
    for ext in ("svg","png"):
        path=FIG/f"{name}.{ext}"
        require(not path.exists(),f"Existing figure {name}")
        fig.savefig(path,dpi=220,bbox_inches="tight",facecolor="white",
                    metadata={"Date":None} if ext=="svg" else None)
    plt.close(fig)


def select():
    choices=[]
    with np.load(EXTRACT,allow_pickle=False) as z:
        seeds=z["dynamic_seeds"]
        for q in (20,60):
            a=z[bank_key(q,"S1")]
            ticks=a["reward_ticks"][:,POLICIES.index("Oracle15")]-a["reward_ticks"][:,POLICIES.index("TWAP")]
            buy=a["initial_buy"][:,0]
            for i,k in enumerate((ticks<0,ticks>0,(ticks<0)&buy,(ticks<0)&~buy)):
                candidates=np.flatnonzero(k)
                median=float(np.median(ticks[k]))
                best=min(candidates,key=lambda j:(abs(ticks[j]-median),seeds[j]))
                choices.append(dict(inventory=q,scenario="S1",role=REGIME_NAMES[i],example_id=f"q{q}_{i+1}",
                                    initial_regime="BUY" if buy[best] else "SELL",
                                    seed=int(seeds[best]),seed_index=int(best),subgroup_n=len(candidates),
                                    median_oracle_minus_twap=median/q,selected_oracle_minus_twap=float(ticks[best]/q)))
    return choices


def price_and_examples(choices):
    lookup={(x["inventory"],x["scenario"],x["seed"]) for x in choices}
    examples={}
    paths=defaultdict(lambda:np.zeros(5,dtype=float))
    for shard,hash0 in read(EXTERNAL/"manifests/native_complete.json")["worker_archive_sha256"].items():
        path=EXTERNAL/"episodes/execution_archives"/shard
        require(sha(path)==hash0,"A heuristic quote input shard changed.")
        with closing(db_read(path)) as db:
            for job,q,s,p,seed,body,blob in db.execute(
                "select job_id,inventory,scenario,policy,seed,summary_json,trace from episodes where scenario!='Stationary'"):
                b=json.loads(body)
                t=json.loads(zlib.decompress(blob))
                for time,bid,ask,_,_,_ in t["calls"]:
                    ref=b["reference_bid"]
                    key=q,s,p,b["initial_regime"],time
                    a=paths[key]
                    a[0]+=1
                    a[1]+=bid-ref
                    a[2]+=ask-ref
                    a[3]+=(bid+ask)/2-ref
                    a[4]+=ask-bid
                if (q,s,seed) in lookup and p in ("SL","TWAP"):
                    examples[q,s,seed,p]=(b,t,f"{relative(path)}#job_id={job}")
    table("heuristic_order_call_quote_paths.csv",(
        dict(inventory=q,scenario=s,policy=p,initial_regime=r,native_seconds=time,
             n_recorded_order_calls=int(a[0]),mean_bid_minus_reference=a[1]/a[0],
             mean_ask_minus_reference=a[2]/a[0],mean_mid_minus_reference=a[3]/a[0],
             mean_spread=a[4]/a[0],source="External final SQL trace.calls; only live calls with quotes, including t=150 if printed")
        for (q,s,p,r,time),a in sorted(paths.items())))
    return examples


def add_path(parts,key,time,metric,value,attachment=""):
    parts.append(dict(**key,native_seconds=float(time),metric=metric,value=value,detail=attachment))


def example_native(q,s,i,p):
    start=(i//100)*100
    path=DYNAMIC/"decisions"/f"{q}_{s}_{start:05d}.npz"
    j=(i-start)*len(RL)+RL.index(p)
    with np.load(path,allow_pickle=False) as z:
        e=z["episodes"][j]
        off=e["first_decision"]
        points=e["decisions"]
        d=z["decisions"][off:off+points]
        obs=z["expert_observations"][off:off+points]
        fills=z["fills"]
        f=slice_at(fills,group_offsets(fills,len(z["episodes"])),j)
        evt=z["events"]
        actual=slice_at(evt,group_offsets(evt,len(z["episodes"])),j)
        r=z["reference_bid"][j]
        orders=z["order_requests"]
        orders=slice_at(orders,group_offsets(orders,len(z["episodes"])),j)
    quotes=np.column_stack((d["time"],r+np.rint(obs[:,2]*10),r+np.rint((obs[:,2]+obs[:,4])*10)))
    passive=np.column_stack((d["time"],np.rint((1-obs[:,22])*d["volume_before"])))
    fills=[(float(a["time"]),int(a["lots"]),float(a["price"]),
            2 if a["liquidation"] else 1-int(a["mode"])) for a in f]
    order=[[float(a["time"]),str(a["kind"]),int(a["lots"]),float(a["price"])] for a in orders]
    return dict(ref=int(r),end=float(e["completion_seconds"]),reward=float(e["reward"]),quotes=quotes,
                inventory_queued=passive,fills=fills,orders=order,expert=np.column_stack((d["time"],d["expert"])),
                turns=actual["effective_seconds"].tolist(),initial_buy=bool(e["initial_buy"]),
                terminal=bool(e["native_terminal_liquidation"]),source=f"{relative(path)}#archive_row={j}")


def example_heur(b,t,path):
    return dict(ref=b["reference_bid"],end=b["completion_s"],reward=b["native_reward"],
               quotes=np.asarray([[a[0],a[1],a[2]] for a in t["calls"]]),
               inventory_queued=np.asarray([[a[0],a[2]] for a in t["boundaries"]]),
               fills=[(a[3],a[5],a[4],0 if a[6] else 2 if a[7] else 1) for a in t["fills"]],
               orders=[[call[0],kind,lots,price] for call in t["calls"]
                       for kind,side,price,lots,ident in call[-1]],
               expert=None,turns=[a["effective_strategic_event_time"] for a in t["realized_reversals"]],
               initial_buy=b["initial_regime"]=="BUY",terminal=b["terminal_liquidation_lots"]>0,source=path)


def draw_example(ex, models):
    fig,ax=plt.subplots(7,1,figsize=(10.7,13.0),sharex=True,
                         height_ratios=[1.05,1.0,1.1,1.12,1.35,1.0,1.05])
    fig.suptitle(f"Strategic{ex['inventory']} S1  |  {ex['role']}  |  seed {ex['seed']}",x=.13,ha="left",weight="bold")
    records=[]
    for j,(p,d) in enumerate(models.items()):
        c=COLORS[p]
        end,ref=d["end"],d["ref"]
        key=dict(example_id=ex["example_id"],inventory=ex["inventory"],scenario=ex["scenario"],
                 seed=ex["seed"],policy=p,source=d["source"])
        add_path(records,key,end,"termination",end,"terminal liquidation" if d["terminal"] else "natural")
        a=0.
        direction=d["initial_buy"]
        for turn in d["turns"]+[end]:
            ax[0].hlines(j,a,turn,color="#147f69" if direction else "#ae6127",linewidth=4.1)
            add_path(records,key,a,"actual_regime_to_time","BUY" if direction else "SELL",str(turn))
            a=turn
            direction=not direction
        ax[0].plot(end,j,marker="D" if d["terminal"] else "x",color=c,markersize=4)
        for turn in d["turns"]:
            ax[0].plot(turn,j,marker="|",color="black",markersize=7)
        if d["expert"] is not None:
            t,e=d["expert"].T
            for xx,ee in zip(t,e):
                add_path(records,key,xx,"chosen_expert",("G","F","A")[int(ee)])
            ax[1].step(np.r_[t,end],np.r_[e,e[-1]],where="post",label=p,color=c)
        f=np.asarray(d["fills"])
        time=np.r_[0.,f[:,0]]
        q=ex["inventory"]
        inventory=np.r_[q,q-np.cumsum(f[:,1])]
        ax[2].step(time,inventory,where="post",color=c,label=p)
        px=f[:,2]-ref
        cum_r=np.r_[0,np.cumsum(f[:,1]*px)/q]
        ax[6].step(time,cum_r,where="post",color=c,label=p)
        for mode,ls in ((0,"-"),(1,"--")):
            ax[3].step(time,np.r_[0,np.cumsum(np.where(f[:,3]==mode,f[:,1],0))],
                       where="post",color=c,linestyle=ls,linewidth=1.2)
        ax[4].scatter(d["quotes"][:,0],(d["quotes"][:,1]+d["quotes"][:,2])/2-ref,
                      marker=".",s=18,color=c,alpha=.65)
        ax[4].scatter(f[:,0],px,marker="x",s=f[:,1]*3+7,color=c,alpha=.62)
        ax[5].scatter(*d["inventory_queued"].T,marker=".",s=15,color=c,alpha=.82)
        for t,vol,price,mode in d["fills"]:
            add_path(records,key,t,"fill_lots",vol,f"{CATEGORIES[mode]} price={price} reference={ref}")
        for t,bid,ask in d["quotes"]:
            add_path(records,key,t,"mid_minus_own_reference",(bid+ask)/2-ref,f"bid={bid} ask={ask}")
        for t,k in d["inventory_queued"]:
            add_path(records,key,t,"outstanding_lots_at_observation",k)
        for t,kind,lots,price in d["orders"]:
            add_path(records,key,t,"order_request",kind,f"lots={lots}, price={price}")
        for t,r,x in zip(time,inventory,cum_r):
            add_path(records,key,t,"remaining_lots",r)
            add_path(records,key,t,"cumulative_reward",x)
        for aid,y in ((2,inventory[-1]),(6,cum_r[-1])):
            ax[aid].scatter(end,y,marker="D" if d["terminal"] else "x",color=c,s=24)
    ax[0].set_yticks(range(len(models)),list(models),fontsize=7.5)
    ax[0].set_title("True regime by live path. BUY in green, SELL in brown. Cross marks natural completion.",loc="left",fontsize=8.5)
    ax[1].set_yticks(range(3),["G","F","A"])
    ax[1].set_title("Active frozen expert (three RL methods)",loc="left",fontsize=8.5)
    ax[2].set_ylabel("Lots")
    ax[2].set_title("Remaining parent",loc="left",fontsize=8.5)
    ax[2].legend(ncols=5,loc="upper right",fontsize=7.5)
    ax[3].set_title("Cumulative regular fills. Passive solid, aggressive dashed.",loc="left",fontsize=8.5)
    ax[3].set_ylabel("Lots")
    ax[4].set_title("Recorded midpoint dots and realized execution-price crosses",loc="left",fontsize=8.5)
    ax[4].set_ylabel("Ticks vs reference")
    ax[5].set_title("Observed resting lots. Points mark archived boundaries only.",loc="left",fontsize=8.5)
    ax[5].set_ylabel("Lots")
    ax[6].set_title("Awarded reward. Diamond marks terminal liquidation.",loc="left",fontsize=8.5)
    ax[6].set_ylabel("Ticks per initial lot")
    ax[6].set_xlabel("Native time in seconds")
    for a in ax:
        for rev in SCHEDULES[ex["scenario"]]:
            a.axvline(rev,color="#606973",linestyle=":",linewidth=.8)
    ax[-1].set_xlim(-1,151)
    fig.subplots_adjust(hspace=.53,top=.942)
    save(fig,f"matched_trajectory_{ex['example_id']}")
    return records


def overview():
    ci=list(rows(STATS/"oracle_external_paired_comparisons.csv"))
    fig,ax=plt.subplots(1,2,figsize=(9.6,6.5),sharex=True)
    for a,q in zip(ax,(20,60)):
        p=[r for r in ci if int(r["inventory"])==q]
        y=np.arange(len(p))[::-1]
        for j,r in enumerate(p):
            center=float(r["mean_paired_difference"])
            lo,hi=float(r["simultaneous_ci95_low"]),float(r["simultaneous_ci95_high"])
            a.errorbar(center,y[j],xerr=[[center-lo],[hi-center]],color=COLORS.get(r["comparator"],"#8763ac"),
                       fmt="o",capsize=3,markersize=4)
        a.set_yticks(y,[r["scenario"]+"  "+r["comparator"] for r in p])
        a.axvline(0,color="#383e44",linewidth=1)
        a.set_title(f"Strategic{q}",weight="bold",loc="left")
        a.set_xlabel("Native ticks per initial lot")
    fig.suptitle("Perfect-current-regime routing versus heuristics\nMatched means with simultaneous 95% intervals",weight="bold")
    fig.tight_layout()
    save(fig,"oracle_external_forest")

    fig,axes=plt.subplots(2,3,figsize=(12.4,7.2),sharey=True)
    rs=list(rows(STATS/"paired_reward_components.csv"))
    for a,(q,s) in zip(axes.ravel(),CELLS):
        comparators=("SL","TWAP")
        for ix,p in enumerate(comparators):
            vals=[float(r["mean_paired_difference"]) for r in rs if int(r["inventory"])==q and r["scenario"]==s
                  and r["candidate"]==p and r["comparator"]=="Oracle15" and r["initial_regime"]=="ALL"]
            positive=negative=0
            for v,c in zip(vals,CATEGORY_COLORS):
                a.bar(ix,v,.59,bottom=positive if v>=0 else negative,color=c)
                positive+=max(v,0)
                negative+=min(v,0)
            a.scatter(ix,sum(vals),marker="D",color="#1c2027",s=24,zorder=3)
        a.set_xticks(range(2),comparators)
        a.axhline(0,color="#262b33",lw=.7)
        a.set_title(f"Strategic{q}  {s}",loc="left")
    handles=[plt.Line2D([],[],marker="s",linewidth=0,color=c,label=l) for c,l in zip(CATEGORY_COLORS,
             ("Regular passive","Regular aggressive","Terminal"))]
    handles+= [plt.Line2D([],[],marker="D",linewidth=0,color="#1c2027",label="Paired total")]
    fig.legend(handles=handles,loc="upper center",ncols=4,bbox_to_anchor=(.5,.94))
    fig.suptitle("Where the external–Oracle reward differences enter the account",weight="bold")
    fig.supylabel("Native ticks per initial lot")
    fig.tight_layout(rect=(0,.0,1,.88))
    save(fig,"paired_reward_decomposition")

    fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=True)
    inv=list(rows(STATS/"inventory_at_reversals.csv"))
    labels=("A15","Oracle15","DualClock MoE","SL","TWAP")
    cols=["#5f6c7c"]+[COLORS[p] for p in labels[1:]]
    for a,(q,s) in zip(axes.ravel(),CELLS):
        for j,(p,c) in enumerate(zip(labels,cols)):
            yy=[float(next(r["mean_remaining_parent_frac"] for r in inv if int(r["inventory"])==q and r["scenario"]==s
                      and r["policy"]==p and r["initial_regime"]==side and r["turn_index"]=="1"
                      and r["scope"]=="all_matched")) for side in ("BUY","SELL")]
            a.bar(np.arange(2)+(j-2)*.15,yy,.14,color=c)
        a.set_xticks(range(2),["BUY-start","SELL-start"])
        a.set_ylim(0,1.05)
        a.set_title(f"Strategic{q}  {s}  |  turn at {SCHEDULES[s][0]}s",loc="left",fontsize=9)
    fig.legend(handles=[plt.Line2D([],[],marker="s",lw=0,color=c,label=p) for p,c in zip(labels,cols)],
               loc="upper center",ncols=5,bbox_to_anchor=(.5,.94))
    fig.suptitle("Inventory still available at the first scheduled reversal",weight="bold")
    fig.supylabel("Parent fraction, all matched seeds")
    fig.tight_layout(rect=(0,.0,1,.88))
    save(fig,"inventory_exposure_by_initial_direction")


def run():
    examples=select()
    ext=price_and_examples(examples)
    table("representative_seed_selection.csv",examples)
    records=[]
    for ex in examples:
        q,s,i,seed=(ex[k] for k in ("inventory","scenario","seed_index","seed"))
        models={p:example_native(q,s,i,p) if p in RL else example_heur(*ext[q,s,seed,p])
                for p in EXAMPLE_METHODS}
        records.extend(draw_example(ex,models))
    table("representative_trajectory_events.csv",records)
    overview()
    seal(DIAG/"figure_sha256.json",dict(status="PASS",figures={p.name:sha(p) for p in sorted(FIG.iterdir())},
         sparse_quote_note="Recorded dots only. SL does not have a quote at every observation. Paths end on actual completion.",
         intermediate_market_data="No full all-agent tape in the final archives"))
    print("[figures] Native quote summaries and 11 figures completed",flush=True)


if __name__=="__main__":
    run()
