"""Stream the complete archive, reconcile fills and publish all specified results."""
from collections import Counter
from itertools import groupby
import csv
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from df_io import ANALYSIS, BOOTSTRAPS, CELLS, CLOCK, DUAL, MAN, MATCHES, NATIVE, OWNER, P, PROTOCOL, SCENARIOS, STATS, TOTAL
from df_io import now,read,require,seal,sha
from df_store import MatchedReset,atomic,entries,load,table,ticks,writer
from dc_store import episode_arrays
from df_statistics import estimate

EPISODE_INDEX=OWNER/"episodes/native_episode_summary.csv"
ROLE=P.index(DUAL)
NP=len(P)
EP_FIELDS=("inventory","scenario","seed","policy","initial_regime","native_reward","completion_s","execution_decisions",
           "executed_lots","average_native_fill_price","reference_bid_at_reset","liquidated_lots","terminal_liquidation",
           "scheduled_turns","executed_turns","observed_turns","passive_fill_share","archive","archive_row")
SCORES=np.dtype([("seed","<u4"),("time","u1"),("y","?"),("p","<f8"),("expert","i1"),("remaining","u1"),
                 ("since_turn","<i2"),("first_post_turn","?"),("changed_expert","?")])


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def avg(a):
    return float(np.mean(a)) if len(a) else None


def rates(rows,lot):
    p=rows["p"]
    y=rows["y"]
    active=rows["expert"]==np.where(y,1,2)
    use=p>=.5
    correct=use==y
    require(np.array_equal(correct,active),"An activated specialist differs from the frozen binary prediction.")
    wrong=rows["remaining"][~active]
    buy=y.sum()
    sell=len(y)-buy
    return dict(execution_boundaries=len(y),unique_eligible_seeds=len(np.unique(rows["seed"])),BUY_boundaries=int(buy),SELL_boundaries=int(sell),
        accuracy=avg(correct),brier=avg((p-y)**2),auc=float(roc_auc_score(y,p)) if buy and sell else None,
        BUY_recall=avg(use[y]),SELL_recall=avg(~use[~y]),
        correct_specialist_activations=int(active.sum()),wrong_specialist_activations=int((~active).sum()),
        correct_specialist_rate=avg(active),wrong_specialist_rate=avg(~active),
        generalist_activations=int((rows["expert"]==0).sum()),
        mean_remaining_lots_on_wrong_route=avg(wrong),
        median_remaining_lots_on_wrong_route=float(np.median(wrong)) if len(wrong) else None,
        mean_remaining_parent_fraction_on_wrong_route=avg(wrong/lot),
        specialist_switches_in_selected_boundaries=int(rows["changed_expert"].sum()),
        weighting="pooled actual decisions; descriptive; counts and denominators shown")


def measure(lot,sc,meta,d,sink):
    e,x,f,k=(d[q] for q in ("episodes","decisions","fills","events"))
    starts,length,ep,decision=episode_arrays(e)
    n=len(e)
    total=np.bincount(f["episode"],weights=f["lots"],minlength=n).astype(int)
    gross=np.bincount(f["episode"],weights=f["lots"]*f["price"],minlength=n)
    liq=np.bincount(f["episode"],weights=f["lots"]*f["liquidation"],minlength=n).astype(int)
    native=ticks(e["reward"],lot)
    require((total==lot).all() and np.array_equal(gross-d["reference_bid"]*total,native),
            "Episode gross proceeds or fill quantity disagrees with native reward.")
    avg_p=gross/total
    next_index=k["effective_seconds"]//CLOCK+1
    seen=next_index<length[k["episode"]]
    first_slots=starts[k["episode"][seen]]+next_index[seen]
    require(np.array_equal(x["recent_reversal"][first_slots],k["effective_seconds"][seen])
            and np.array_equal(x["buy"][first_slots],k["after_buy"][seen]) and len(np.unique(first_slots))==len(first_slots),
            "Native boundary observation does not line up with the executed reversal.")
    observed=np.bincount(k["episode"][seen],minlength=n)
    scheduled=np.repeat(len(SCENARIOS[sc]),n)
    numbers=dict(reward_ticks=native,completion_s=e["completion_seconds"],executed_lots=total,liquidation_lots=liq,
           average_fill_price=avg_p,passive_share=e["passive_fill_share"],decisions=length,scheduled_turns=scheduled,
           executed_turns=e["executed_reversals"],observed_turns=observed)
    archive=f"decisions/{lot}_{sc}_{meta['offset']:05d}.npz"
    sink.writerows({k1:v for k1,v in zip(EP_FIELDS,
       (lot,sc,int(a["seed"]),P[a["policy"]],"BUY" if a["initial_buy"] else "SELL",float(a["reward"]),
        float(a["completion_seconds"]),int(length[i]),int(total[i]),float(avg_p[i]),float(d["reference_bid"][i]),
        int(liq[i]),bool(a["native_terminal_liquidation"]),int(scheduled[i]),int(a["executed_reversals"]),int(observed[i]),
        float(a["passive_fill_share"]),archive,i),strict=True)} for i,a in enumerate(e))
    practical=e["policy"][ep]==ROLE
    history=x[practical]
    indices=ep[practical]
    score=np.empty(len(history),dtype=SCORES)
    score["seed"]=e["seed"][indices]
    score["time"],score["y"],score["p"]=history["time"],history["buy"],history["probability_buy"]
    score["expert"],score["remaining"]=history["expert"],history["volume_before"]
    score["since_turn"]=np.where(history["recent_reversal"]>=0,history["time"].astype(int)-history["recent_reversal"],-1)
    post=np.zeros(len(x),dtype=bool)
    post[first_slots]=True
    score["first_post_turn"]=post[practical]
    require(np.array_equal(score["first_post_turn"],(score["since_turn"]>0)&(score["since_turn"]<=CLOCK)),
            "First post-reversal boundary selection differs from valid native timestamps.")
    switch=np.r_[False, (ep[1:]==ep[:-1]) & (x["expert"][1:]!=x["expert"][:-1])]
    score["changed_expert"]=switch[practical]
    switches=np.bincount(ep[practical&switch],minlength=n)[e["policy"]==ROLE]
    d_initial=e["initial_buy"][e["policy"]==ROLE]
    direction=k["policy"]==ROLE
    actual=k["after_buy"][direction]
    actual_seen=seen[direction]
    planned=(d_initial[:,None]^(np.arange(1,len(SCENARIOS[sc])+1)[None,:]%2!=0)).ravel()
    exposure={}
    for name,y in (("ALL",None),("BUY→SELL",False),("SELL→BUY",True)):
        scheduled_scope=np.ones(len(planned),dtype=bool) if y is None else planned==y
        actual_scope=np.ones(len(actual),dtype=bool) if y is None else actual==y
        exposure[name]=np.array([scheduled_scope.sum(),actual_scope.sum(),(actual_scope&actual_seen).sum()])
    return {k:v.reshape(-1,NP) for k,v in numbers.items()},score,switches,exposure


def append_routing(lot,sc,scores,switches,exposure,rows,post):
    n=len(switches)
    require(n==MATCHES and len(scores[scores["time"]==0])==MATCHES
            and (scores["changed_expert"].sum()==switches.sum()),"Reset coverage or switching audit is incomplete.")
    for group,mask in (
        ("Static reset only",scores["time"]==0),
        ("Temporal all later boundaries",scores["time"]>0),
        ("Temporal pre-reversal only",(scores["time"]>0)&(scores["since_turn"]<0)),
        ("Temporal after any observed reversal",scores["since_turn"]>0),
        ("Temporal first boundary after reversal",scores["first_post_turn"]),
        ("All active routing including Static",scores["time"]>=0),
    ):
        rows.append(dict(inventory=lot,scenario=sc,policy=DUAL,scope=group,**rates(scores[mask],lot),
             total_specialist_switches_in_cell=int(switches.sum()),mean_switches_per_episode=float(switches.mean()),
             episodes_with_specialist_switch=int((switches>0).sum()),total_cell_episodes=n,
             scheduled_events=int(exposure["ALL"][0]),executed_events=int(exposure["ALL"][1]),
             observed_events_at_active_boundary=int(exposure["ALL"][2])))
    after=scores["since_turn"]>0
    for direction,y in (("ALL",None),("BUY→SELL",False),("SELL→BUY",True)):
        valid=np.ones(len(scores),dtype=bool) if y is None else scores["y"]==y
        count=exposure[direction]
        require(int((valid&scores["first_post_turn"]).sum())==int(count[2]),"Observed reversal count does not match its first boundary.")
        for label,mask in (("all subsequent eligible boundaries",after),("first valid boundary per executed reversal",scores["first_post_turn"])):
            post.append(dict(inventory=lot,scenario=sc,policy=DUAL,period=label,reversal_direction=direction,
                scheduled_events=int(count[0]),actual_executed_events=int(count[1]),
                events_observed_at_active_execution_boundary=int(count[2]),
                scheduled_events_not_executed=int(count[0]-count[1]),executed_events_without_next_active_boundary=int(count[1]-count[2]),
                **rates(scores[valid&mask],lot)))


def main():
    require(sys.dont_write_bytecode and not ANALYSIS.exists(),"Analysis is already sealed or bytecode is enabled.")
    state=read(NATIVE)
    require(state["status"]=="PASS" and state["episodes"]==TOTAL and state["protocol_sha256"]==sha(PROTOCOL),
            "The main native scope is still incomplete.")
    cross=MatchedReset()
    archive_index={}
    counts=Counter()
    cells={}
    routing=[]
    post=[]
    with atomic(EPISODE_INDEX,text=True) as f:
        index=writer(f,EP_FIELDS)
        for (lot,sc),it in groupby(entries(),key=lambda h:(h[0]["inventory"],h[0]["scenario"])):
            values=[]
            decisions=[]
            switches=[]
            exposure={k:np.zeros(3,dtype=np.int64) for k in ("ALL","BUY→SELL","SELL→BUY")}
            for head,path in it:
                rel=path.relative_to(OWNER).as_posix()
                digest=sha(path)
                require(digest==state["partitions_sha256"][rel],"An episode shard changed after native execution.")
                archive_index[rel]=digest
                data=load(path,head)
                cross.update(head,data)
                numbers,trace,sw,coverage=measure(lot,sc,head,data,index)
                values.append(numbers)
                decisions.append(trace)
                switches.append(sw)
                for direction,a in coverage.items():
                    exposure[direction]+=a
                counts.update({q:len(data[q]) for q in ("episodes","decisions","fills","router","events","execution_calls","order_requests")})
            cell={key:np.concatenate([v[key] for v in values],axis=0) for key in values[0]}
            require(set(v.shape for v in cell.values())=={(MATCHES,NP)},"Missing matched policy results in a cell.")
            cells[lot,sc]=cell
            append_routing(lot,sc,np.concatenate(decisions),np.concatenate(switches),exposure,routing,post)
            print(f"[analysis] Strategic{lot}/{sc} | {MATCHES*NP:,} native episodes and actual reversal routing verified",flush=True)
    require(counts["episodes"]==TOTAL and set(cells)==set(CELLS) and len(cross.physical)==MATCHES
            and archive_index==state["partitions_sha256"],"Offline read-back is incomplete.")
    results=estimate(cells)
    table(STATS/"routing_accuracy.csv",routing)
    table(STATS/"post_reversal_accuracy.csv",post)
    schema=MAN/"archive_schema.json"
    seal(schema,dict(status="PASS",storage="NPZ partitions with JSON identity and individually hashed typed arrays",
      join_key=["inventory","scenario","seed","policy"],primary_policy_order=list(P),
      roles=dict(episodes="one complete native episode per record",
        decisions="one actually executed pre-action native 15s boundary; true BUY, router probability and expert ID",
        router="real active DualClock history ticks; intermediate rows have no probability or nomination",
        expert_observations="unchanged native 67D or 147D float32 at execution boundaries",
        events="actual StrategicAgent turns, independent of nominal schedule",
        fills="priced execution legs, exact native time, active/passive and terminal flag",
        order_requests="requested native execution placements, cancels and replacements",
        execution_calls="native action timestamps and action SHA-256, including separate terminal liquidation",
        reset_state="warmed log, ordered events, physical book+queue, RNG and account checksums",
        static_features="original full 15s Static-Old reset features only on DualClock",
        reference_bid="actual native best bid at reset"),
      expert_ids={"0":"G","1":"F","2":"A","-1":"no router nomination"},
      class_and_boundary="BUY is positive; P(BUY)>=0.5 activates F. Tied native Strategic events occur after the execution-boundary observation."))
    artifacts={p.relative_to(OWNER).as_posix():sha(p) for p in sorted(STATS.iterdir())}
    artifacts[EPISODE_INDEX.relative_to(OWNER).as_posix()]=sha(EPISODE_INDEX)
    artifacts[schema.relative_to(OWNER).as_posix()]=sha(schema)
    seal(ANALYSIS,dict(status="PASS",counts=dict(counts),primary_contrasts=results,bootstrap_replicates=BOOTSTRAPS,
        native_complete_sha256=sha(NATIVE),artifact_sha256=artifacts,verified_at=now()))
    print(f"[analysis] {counts['episodes']:,} matched episodes; {results} simultaneous comparisons; {counts['fills']:,} actual priced legs reconciled",flush=True)


if __name__=="__main__":
    main()

