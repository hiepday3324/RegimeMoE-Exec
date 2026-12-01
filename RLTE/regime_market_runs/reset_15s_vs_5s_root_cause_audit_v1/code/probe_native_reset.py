
"""Capture the four genuine pre-action resets using unchanged native environment factories."""
from bisect import bisect_left
import copy
import gzip
import json
import sys

import numpy as np

from audit_reset_io import DIAG, MANIFESTS, TRAINING, read, require, seal, sha

sys.path.insert(1, str(TRAINING/"code"))
from native5 import make_environment
from experiments.dynamic import evaluate_dynamic_strategic as evaluation
from regimemoe.environments.dynamic import dynamic_strategic as dynamic

CONDITIONS = ("stationary15","dynamic15","stationary5","dynamic5")
CAPTURE = DIAG / "native_reset_snapshots.jsonl.gz"
TRACE = evaluation.trace
canonical = TRACE.canonical_snapshot


def rng_states(env):
    return {name:canonical(copy.deepcopy(stream.bit_generator.state)) for name,stream in (
        ("noise",env.agents["noise_agent"].np_random),("strategic",env.agents[dynamic.STRATEGIC_ID].rng))}


def physical_book(lob):
    return canonical(dict(orders={str(k):TRACE.order_copy(v) for k,v in lob.order_map.items()},
        by_agent={k:sorted(v) for k,v in lob.order_map_by_agent.items()},
        price_map={side:{str(price):list(ids) for price,ids in lob.price_map[side].items()} for side in ("bid","ask")},
        price_volume_map={side:list(lob.price_volume_map[side].items()) for side in ("bid","ask")},
        updates=lob.update_n))


def window(history, duration, t=0):
    time = history["time_stamps"]
    require(time[-1] <= t and time == sorted(time), "Captured history must be pre-action and ordered.")
    first = bisect_left(time, t-duration)
    require(first < len(time),"Window lacks a native tick.")
    pairs=(("market_buy","market_sell"),("limit_buy","limit_sell"),
           ("cancellation_limit_sell","cancellation_limit_buy"))
    result=[]
    flow_counts={}
    for from_buy,from_sell in pairs:
        buy = float(np.sum(history[from_buy][first:]))
        sell = float(np.sum(history[from_sell][first:]))
        result.append((buy-sell)/(buy+sell) if buy+sell else 0.)
        flow_counts[from_buy],flow_counts[from_sell]=buy,sell
    mid_now = (history["best_bid_prices"][-1]+history["best_ask_prices"][-1])/2
    mid_old = (history["best_bid_prices"][first]+history["best_ask_prices"][first])/2
    result.append((mid_now-mid_old)/10)
    details=dict(requested_lookback=duration,left_inclusive=t-duration,right_inclusive=t,
                 first_logged_timestamp=time[first],last_logged_timestamp=time[-1],
                 native_rows_considered=len(time)-first,requested_buy_volume=flow_counts["market_buy"],
                 requested_sell_volume=flow_counts["market_sell"],baseline_mid=mid_old,observed_mid=mid_now)
    return np.asarray(result,dtype=np.float32),details


def capture(lots, seed, schedule, name):
    is_dynamic = name.startswith("dynamic")
    seconds = 15 if name.endswith("15") else 5
    config = dynamic.RegimeConfig(mode="fixed",switch_times_seconds=tuple(schedule)) if is_dynamic else dynamic.RegimeConfig()
    plan = dynamic.materialize_schedule(seed, config)
    original_cfg = evaluation.native_config_identity()
    factory = dynamic.make_dynamic_strategic_market if seconds==15 else make_environment
    env = factory(lots, plan)
    try:
        require(evaluation.native_config_identity()==original_cfg,"Native configuration changed globally.")
        strat = env.agents[dynamic.STRATEGIC_ID]
        noise = env.agents["noise_agent"]
        exe = env.agents["rl_agent"]
        observer = env.agents["observation_agent"]
        require(strat.direction is None and noise.np_random is not strat.rng and strat.forced_direction is None,
                "Reset no longer starts from two distinct native RNG objects and a natural regime.")
        before = rng_states(env)
        initial_queue = sorted((agent.initial_event() for agent in env.agents.values()),key=tuple)
        shape = ((exe.start_time,exe.time_delta,exe.terminal_time),(observer.start_time,observer.time_delta,observer.terminal_time))
        require(shape==((0,seconds,150),(0,seconds,150-seconds))
                and [env.agents[k].start_time for k in ("initial_agent","noise_agent",dynamic.STRATEGIC_ID)]==[-15]*3,
                "Experimental factory clock or confirmed warm-up was not used.")
        obs, info = env.reset()
        lob=env.lob
        hist=canonical({k:v for k,v in vars(lob.data).items() if k!="orders"})
        orders=[TRACE.order_copy(o) for o in lob.data.orders]
        actual_strategic=sorted({int(o["time"]) for o in orders if o["agent_id"]==dynamic.STRATEGIC_ID})
        execution_orders=[o for o in orders if o["agent_id"]=="rl_agent"]
        turns=getattr(strat,"transitions",())
        direction=TRACE.canonical_native_direction(strat.direction)
        queue=sorted(env.pq.queue,key=tuple)
        require(not execution_orders and not turns and info["time"]==0 and exe.volume==lots and exe.active_volume==0
                and exe.cummulative_reward==0 and queue[0]==(0,0,"rl_agent")
                and actual_strategic==[-15,-12,-9,-6,-3] and obs.dtype==np.float32 and np.isfinite(obs).all()
                and obs.shape==({20:67,60:147}[lots],) and obs[0]==obs[3]==0 and obs[1]==1,
                "Reset did not end before execution or before the first Strategic reversal.")
        state = dict(history=hist,orders=orders,book=physical_book(lob),rng_after=rng_states(env),rng_before=before,
            root_queue=canonical(initial_queue), account=canonical({str(k):getattr(exe,k) for k in (
                "initial_volume","volume","active_volume","cummulative_reward","market_buys","market_sells","limit_buys",
                "limit_sells","reference_bid_price","reference_ask_price","reference_mid_price")}),
            true_initial_direction=direction,warmup_strategic_events=actual_strategic,
            quote=canonical([lob.get_best_price("bid"),lob.get_best_price("ask")]),
            first_log_timestamp=hist["time_stamps"][0],last_log_timestamp=hist["time_stamps"][-1],
            quote_info=canonical(info))
        expected,meta=window(hist,seconds)
        require(obs[-4:].tobytes()==expected.tobytes(),"Independent log-window reproduction is not bit-exact.")
        raw=evaluation.array_record(obs)
        variant=dict(config=name,pending_queue=canonical(queue),scenario_schedule=plan.record(),native_time=info["time"],
            clock=seconds,warmup_seconds=15,time_since_first_book=info["time"]-hist["time_stamps"][0],
            native_observation=raw,archive_observation_sha256=evaluation.c.fingerprint(raw),window=meta,
            execution_orders_before_reset=0,executed_reversals=0)
        return state, variant
    finally:
        env.close()


def main():
    require(sys.dont_write_bytecode and not CAPTURE.exists(), "Protect the existing reset archive and use -B.")
    manifest=MANIFESTS/"matched_seed_manifest.json"
    protocol=read(manifest)
    require(protocol["conditions"]==list(CONDITIONS) and protocol["planned_native_resets"]==2048
            and protocol["new_seed_registrations"]==0 and len(protocol["records"])==512,"Probe roster differs from the predeclared plan.")
    n=0
    discrepancies=[]
    with gzip.open(CAPTURE,"xt",encoding="utf-8",newline="",compresslevel=3) as stream:
        for r in protocol["records"]:
            states={}
            variants={}
            lots, seed = r["inventory"],r["seed"]
            for condition in CONDITIONS:
                before, obs = capture(lots,seed,r["requested_times"],condition)
                n+=1
                if condition.startswith("dynamic"):
                    expected = r[f"reset{obs['clock']}_sha256"]
                    require(obs["archive_observation_sha256"]==expected and obs["scenario_schedule"]["sha256"]==r["schedule_sha256"],
                            f"Probe reset differs from the same sealed historical pilot seed: {lots}/{seed}/{condition}.")
                require(before["true_initial_direction"]==r["direction"],f"Native initial direction differs: {lots}/{seed}.")
                states[condition]=before
                variants[condition]=obs
            ref = states["stationary15"]
            differing={name:[k for k in ref if ref[k]!=states[name][k]] for name in CONDITIONS[1:]}
            if any(differing.values()):
                discrepancies.append(dict(lots=lots,seed=seed,differing=differing))
            row=dict(inventory=lots,seed=seed,scenario=r["scenario"],native_time=0,episode_relative_time=0,
                cohort_seeds_per_inventory=256,initial_direction=r["direction"],common_market_state=ref,
                alternative_market_values={name:{k:states[name][k] for k in keys} for name,keys in differing.items()},
                variants=variants)
            stream.write(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    require(n==2048,"Incomplete four-way matched reset probes.")
    seal(DIAG/"probe_complete.json",dict(status="PASS" if not discrepancies else "HOLD",probe_roster_sha256=sha(manifest),
        matched_seed_pairs=512,native_reset_only_initializations=n,execution_agent_steps=0,execution_agent_orders=0,new_native_episodes=0,
        reset_snapshots_sha256=sha(CAPTURE),market_state_discrepancies=discrepancies,
        note="Only native warmup plus one pre-action observation per configuration. Future observation queue may vary by execution clock."))
    print(f"[probe] {n:,} reset-only initializations captured; market-state differences {len(discrepancies)}; execution steps 0",flush=True)


if __name__=="__main__":
    main()
