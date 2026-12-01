"""Isolate the awarded proceeds of identifiable orders spanning actual turns."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
import json
import math
import zlib

import numpy as np

from extract_tapes import EXTRACT, Leg, Order, bank_key, resting_submission_bounds
from offline_inputs import CELLS, EXTERNAL, N, POLICIES, db_read, require, table


def measure():
    metrics=defaultdict(lambda:[0]*10)
    timing=defaultdict(lambda:[0]*4)
    seen=set()
    for file in sorted((EXTERNAL/"episodes/execution_archives").glob("worker_*.sqlite3")):
        with closing(db_read(file)) as db:
            for q,s,p,seed,raw,blob in db.execute(
                "select inventory,scenario,policy,seed,summary_json,trace from episodes "
                "where scenario!='Stationary' and policy in ('SL','TWAP')"):
                key=q,s,p,seed
                require(key not in seen,"Duplicated persistent order episode.")
                seen.add(key)
                summary,tape=json.loads(raw),json.loads(zlib.decompress(blob))
                direction=summary["initial_regime"]
                ref=summary["reference_bid"]
                times=tuple(a["effective_strategic_event_time"] for a in tape["realized_reversals"])
                legs=[Leg(leg[3],leg[5],leg[4],0,leg[8],leg[9]=="strategic_agent")
                      for leg in tape["fills"] if leg[6]]
                orders=[Order(call[0],kind,lots or 0,price if price is not None else math.nan,
                              ident if ident is not None else -1)
                        for call in tape["calls"] for kind,_,price,lots,ident in call[-1]]
                _,groups,bounds=resting_submission_bounds(orders,legs)
                lower=upper=cash_lower=cash_upper=cash_sum=identified=0
                for oid,fills in groups.items():
                    lo,hi=bounds[oid]
                    for f in fills:
                        ticks=f.qty*(f.price-ref)
                        past=bisect_right(times,f.time) if f.from_strategic else bisect_left(times,f.time)
                        definite=bool(past and hi<=times[past-1])
                        possible=bool(past and lo<=times[past-1])
                        lower+=definite*f.qty
                        upper+=possible*f.qty
                        cash_lower+=ticks if definite else min(0,ticks) if possible else 0
                        cash_upper+=ticks if definite else max(0,ticks) if possible else 0
                        cash_sum+=ticks
                        identified+=(lo==hi)*f.qty
                        if definite:
                            current=tape["realized_reversals"][past-1]["direction_after"].upper()
                            timekey=(q,s,p,direction,past,current,lo,hi,int(f.time//15)*15)
                            sample=timing[timekey]
                            sample[0]+=1
                            sample[1]+=f.qty
                            sample[2]+=ticks
                            sample[3]+=f.time*f.qty
                for reg in ("ALL",direction):
                    res=metrics[q,s,p,reg]
                    for j,value in enumerate((1,lower,upper,cash_lower,cash_upper,cash_sum,summary["passive_lots"],
                                             identified,int(lower>0),int(upper>0))):
                        res[j]+=value
    require(len(seen)==120000,"Incomplete archival SL and TWAP cohort.")
    with np.load(EXTRACT,allow_pickle=False) as tape:
        for q,s in CELLS:
            for p in ("SL","TWAP"):
                data=tape[bank_key(q,s)][:,POLICIES.index(p)]
                n,lo,hi,cl,ch,passive,qty,_,_,_=metrics[q,s,p,"ALL"]
                require(n==N and lo==data["persistent_lots"][:,0].sum() and hi==data["persistent_lots"][:,1].sum()
                        and passive==data["cash"][:,0].sum() and qty==data["qty"][:,0].sum(),
                        "Follow-up passive order proceeds readback differs from primary reconstruction.")
    table("persistent_passive_reward.csv",(
        dict(inventory=q,scenario=s,policy=p,initial_regime=reg,n=n,
             persistent_lots_low=lo/n,persistent_lots_high=hi/n,reward_per_parent_low=cl/n/q,reward_per_parent_high=ch/n/q,
             mean_all_regular_passive_reward=pc/n/q,mean_all_passive_lots=qty/n,matched_quantity_with_exact_submit_time=known,
             count_episode_with_definite_persistence=has_low,count_episode_with_possible_persistence=has_high,
             sign_bound_rule="ambiguous signed proceeds enter with appropriate sign into low or high bound",
             source="SQL trace.calls, trace.fills.resting_order_id and realized_reversals")
        for (q,s,p,reg),(n,lo,hi,cl,ch,pc,qty,known,has_low,has_high) in sorted(metrics.items())))
    table("persistent_passive_submission_and_fill_times.csv",(
        dict(inventory=q,scenario=s,policy=p,initial_regime=reg,last_realized_turn_index=i,
             true_direction_at_fill=current,submit_time_low=lo,submit_time_high=hi,native_fill_window_start=win,
             fills=tot[0],lots=tot[1],signed_native_proceeds_ticks=tot[2],lot_weighted_fill_time=tot[3]/tot[1],
             filter="definitely spans most recent actual reversal; native tied strategic fill after event")
        for (q,s,p,reg,i,current,lo,hi,win),tot in sorted(timing.items())))
    print("[persistence] 120,000 passive heuristic episodes, quote-age bounds and signed proceeds accounted for",flush=True)


if __name__=="__main__":
    measure()
