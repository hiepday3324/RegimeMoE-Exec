"""Matched native price paths with no execution orders, plus a detached NoiseAgent check."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from itertools import product, zip_longest
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from audit_io import DIAG, LOTS, MARKET_END, OWNER, REVERSAL, SEEDS, WORKERS, now, read, require, seal, sha
from audit_native import ALL, Job, environment, quotes, reset_snapshot
from run_audit import table

PATHS=DIAG/"market_only_paths.csv"
PAIRS=DIAG/"market_only_matched_divergence.csv"
NOISE=DIAG/"market_only_shadow_noise.csv"
RECEIPT=DIAG/"market_only_receipt.json"
NATIVE=("E1","E2","E3","E4")


def order_signature(orders):
    return tuple((o.type,str(getattr(o,"side","")),int(o.volume),
                  None if not hasattr(o,"price") else float(o.price)) for o in orders)


def probe(args):
    lot,sc,seed=args
    clock,dynamic,_=ALL[sc]
    env=environment(Job(lot,sc,seed,"G"))
    account=env.agents["rl_agent"]
    noise=env.agents["noise_agent"]
    strategic=env.agents["strategic_agent"]
    get=account.get_observation
    generate=noise.generate_order
    affected=None
    affected_reads=[]
    noise_path=[]

    def observe(time,book):
        nonlocal affected
        # Keep the original logged row if this is the same LOB update.
        if affected is None or affected[0]!=book.update_n:
            affected=(book.update_n,book.data.bid_volumes[-1].copy(),book.data.ask_volumes[-1].copy(),float(time))
        return get(time,book)

    def noise_order(lob,time):
        altered=(affected is not None and affected[0]==lob.update_n
                and (not np.array_equal(affected[1],lob.data.bid_volumes[-1])
                     or not np.array_equal(affected[2],lob.data.ask_volumes[-1])))
        if altered:
            shadow=copy(noise)
            shadow.np_random=deepcopy(noise.np_random)
            detached=copy(lob)
            detached.data=copy(lob.data)
            detached.data.bid_volumes=[*lob.data.bid_volumes[:-1],affected[1].copy()]
            detached.data.ask_volumes=[*lob.data.ask_volumes[:-1],affected[2].copy()]
            control=type(noise).generate_order(shadow,detached,time)
        out=generate(lob,time)
        native=order_signature(out)
        if altered:
            comparator=order_signature(control)
            affected_reads.append(dict(inventory=lot,condition=sc,seed=seed,native_event_seconds=float(time),
                last_observation_seconds=affected[3],changed_order=native!=comparator,
                changed_wait_seconds=noise.waiting_time!=shadow.waiting_time,
                native_wait=float(noise.waiting_time),raw_depth_control_wait=float(shadow.waiting_time),
                native_order=repr(native),raw_depth_control_order=repr(comparator)))
        noise_path.append((float(time),native,float(noise.waiting_time)))
        return out

    account.get_observation=observe
    noise.generate_order=noise_order
    rows=[]
    action=np.array([0,0,0,0,0,0,1],dtype="f4")
    try:
        raw,info=env.reset()
        start=reset_snapshot(env)
        initial_dir=strategic.direction
        last=None
        for t in range(0,MARKET_END+1,clock):
            require(info["time"]==t and info["volume"]==lot and info["reward"]==0 and not info["terminated"]
                and account.active_volume==0,"Market-only path submitted an order or moved execution accounting.")
            if t%15==0:
                bid,ask,bd,ad=quotes(env.lob)
                last=dict(inventory=lot,condition=sc,seed=seed,native_pre_action_seconds=t,
                    initial_regime=str(initial_dir).upper(),pre_action_regime=str(strategic.direction).upper(),
                    bid=bid,ask=ask,mid=(bid+ask)/2,bid_depth_5=bd,ask_depth_5=ad,
                    original_reference_bid=float(account.reference_bid_price),
                    cumulative_native_noise_events=len(noise_path),
                    executed_strategy_reversals=len(getattr(strategic,"transitions",())))
                require(np.isfinite([bid,ask,bd,ad]).all(),"No finite book quote at a designated market-only observation.")
                rows.append(last)
            if t<MARKET_END:
                raw,reward,done,truncated,info=env.step(action)
                require(reward==0 and not done and not truncated,"Market-only probe accidentally executed or liquidated.")
        require(not any(x.agent_id=="rl_agent" for x in env.lob.data.orders)
                and len(rows)==MARKET_END//15+1
                and last["executed_strategy_reversals"]==int(dynamic),"Market-only window or reversal tape differs.")
    finally:
        env.close()
    state=[start[k] for k in ("native_event_logs_sha256","native_order_sequence_sha256","book_queue_sha256","rng_sha256","account_sha256")]
    return args,state,rows,noise_path,affected_reads


def first_difference(a,b):
    for index,(l,r) in enumerate(zip_longest(a,b)):
        if l!=r:
            return index+1,None if l is None else l[0],None if r is None else r[0]
    return None,None,None


def main():
    require(not RECEIPT.exists() and not (OWNER/"complete.json").exists(),"Market-only scope is already sealed.")
    seeds=read(SEEDS)["seed_blocks"]["market_only"]["seeds"]
    args=list(product(LOTS,NATIVE,seeds))
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=multiprocessing.get_context("spawn")) as pool:
        results={a:(state,rows,noise,reads) for a,state,rows,noise,reads in pool.map(probe,args,chunksize=4)}
    require(len(results)==len(args),"Market-only path coverage incomplete.")
    checks=[]
    for lot,seed in product(LOTS,seeds):
        member={sc:results[lot,sc,seed] for sc in NATIVE}
        require(all(x[0]==member["E1"][0] for x in member.values()),"Market-only matched physical reset differs.")
        for a,b in (("E1","E3"),("E2","E4")):
            x,y=member[a],member[b]
            require([z for z in x[2] if z[0]<REVERSAL]==[z for z in y[2] if z[0]<REVERSAL]
                    and all({k:v for k,v in l.items() if k!="condition"}=={k:v for k,v in r.items() if k!="condition"}
                            for l,r in zip(x[1],y[1]) if l["native_pre_action_seconds"]<=REVERSAL),
                    "Market-only stationarity differs before the Strategic order.")
        for a,b in (("E1","E2"),("E3","E4"),("E1","E3"),("E2","E4")):
            x,y=member[a],member[b]
            rank,left,right=first_difference(x[2],y[2])
            checks.append(dict(inventory=lot,seed=seed,initial_regime=x[1][0]["initial_regime"],earlier_condition=a,
                later_condition=b,compared_until_pre_action_seconds=MARKET_END,first_distinct_noise_event_index=rank,
                earlier_condition_event_seconds=left,later_condition_event_seconds=right))
    paths=[row for _,rows,_,_ in results.values() for row in rows]
    events=[row for _,_,_,rows in results.values() for row in rows]
    table(PATHS,paths)
    table(PAIRS,checks)
    table(NOISE,events)
    seal(RECEIPT,dict(status="PASS",probe_paths=len(results),completed_native_episodes=0,submitted_execution_orders=0,
        paired_market_seed_count=len(seeds),censored_pre_action_native_seconds=MARKET_END,
        recorded_price_rows=len(paths),noise_calls_on_an_observation_modified_depth_row=len(events),
        calls_with_changed_noise_order=sum(x["changed_order"] for x in events),
        calls_with_changed_noise_wait=sum(x["changed_wait_seconds"] for x in events),
        same_rng_shadow="One detached NoiseAgent evaluation at each affected real call. Uses a fresh copy of its RNG state and raw pre-observation stored depth, and submits no shadow order.",
        native_pressure_unchanged=True,sha256={p.relative_to(OWNER).as_posix():sha(p) for p in (PATHS,PAIRS,NOISE,Path(__file__))},
        verified_at=now()))
    print(f"[market-only] {len(results)} paths with no orders; {len(events)} paired detached NoiseAgent events",flush=True)


if __name__=="__main__":
    require(sys.dont_write_bytecode,"Run the market-only diagnostic with Python -B.")
    main()

