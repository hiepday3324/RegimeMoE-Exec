"""Reconstruct native episodes and priced-fill timing without starting a simulator."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
import math
from typing import NamedTuple
import zlib

import numpy as np

from offline_inputs import (
    CELLS, CLOCK, DIAG, DYNAMIC, EXTERNAL, HEUR, HORIZON, N, POLICIES, RL, SCHEDULES, SOURCES,
    archive_meta, cohort, db_read, exact_ticks, read, require, rows, seal, sha,
)

EXTRACT = DIAG / "seed_aligned_execution_metrics.npz"
AUDIT = DIAG / "reward_reconstruction.json"
LEVELS = (.25, .50, .75, .90)
CATEGORIES = ("regular_passive", "regular_aggressive", "terminal")
DT = np.dtype([
    ("reward_ticks","i4"), ("archive_reward","f8"), ("reference_bid","i2"), ("completion","f8"),
    ("initial_buy","?"), ("realized","u1"), ("observed","u1"), ("realized_s","i2",(3,)),
    ("observed_flags","?",(3,)), ("qty","u1",(3,)), ("cash","i4",(3,)), ("time_lots","f8",(3,)),
    ("milestones","f8",(4,)), ("timing_qty","u1",(2,)), ("timing_cash","i4",(2,)),
    ("pre_turn_remaining","u1",(3,)), ("pre_turn_remaining_min","u1",(3,)), ("pre_turns_outstanding","f8",(3,)),
    ("lots_after_realized","u1",(3,)), ("segment_lots","u1",(4,3)), ("segment_ticks","i4",(4,3)),
    ("terminal_best","f8"), ("terminal_unique_levels","u1"), ("requests_count","u1",(4,)),
    ("submitted_lots","i2",(3,)), ("active_decisions","u1"), ("route_wrong","u1"),
    ("target_fracs","f8",(3,)), ("cancellation_stats","i2",(2,5)),
    ("exact_quote_reg_orders","u1"), ("exact_quote_reg_lots","u1"), ("exact_quote_slippage","i4"),
    ("persistent_lots","f8",(2,)), ("rest_life_lot_seconds","f8",(2,)), ("passive_resting_orders","f8"),
    ("passive_age_identified_lots","f8"), ("external_max_split_legs","u1"),
])


class Leg(NamedTuple):
    time: float
    qty: int
    price: int
    category: int
    resting_id: int = -1
    from_strategic: bool = False


class Order(NamedTuple):
    time: float
    kind: str
    lots: int
    price: float
    resting_id: int


def bank_key(q, s):
    return f"Q{q}_{s}"


def group_offsets(array, n):
    idx = array["episode"]
    require(bool(np.all(idx[:-1] <= idx[1:])), "Unsorted episode order in an archive.")
    return np.r_[0,np.cumsum(np.bincount(idx,minlength=n))]


def slice_at(array, offsets, i):
    return array[offsets[i]:offsets[i+1]]


def resting_submission_bounds(orders, fills):
    """Bound IDs-to-submissions matches with native monotonically assigned IDs.

    Requests do not save native IDs on new limits. Earliest and latest feasible
    monotone matches bracket all assignments even when TWAP repeats a price.
    Terminal cancel IDs constrain the surviving orders.
    """
    create = [o for o in orders if o.kind=="limit"]
    by_id = {}
    for leg in fills:
        if leg.category==0:
            by_id.setdefault(leg.resting_id, []).append(leg)
    cancel = [o.resting_id for o in orders if o.kind=="cancellation"]
    require(-1 not in by_id and -1 not in cancel, "Missing heuristic resting order identity.")
    if not create:
        require(not by_id and not cancel, "Unexpected passive order in POV.")
        return create, by_id, {}
    groups = sorted(set(by_id) | set(cancel))
    possibilities = []
    for ident in groups:
        legs = by_id.get(ident, ())
        if legs:
            price = legs[0].price
            require(all(leg.price==price for leg in legs), "One resting order has different priced fills.")
            matched = sum(leg.qty for leg in legs)
            latest = min(leg.time for leg in legs)
            # A remaining order canceled at the horizon was only partially filled.
            max_q_needed = matched + (ident in cancel)
            possible = [i for i,o in enumerate(create) if o.time<=latest and o.price==price and o.lots>=max_q_needed]
        else:
            possible = list(range(len(create)))
        possibilities.append(possible)
    earliest = []
    prev = -1
    for cand in possibilities:
        feasible = next((x for x in cand if x>prev), None)
        require(feasible is not None, "Cannot link archived heuristic passive fills/cancels to ordered submissions.")
        earliest.append(feasible)
        prev = feasible
    latest = [0]*len(groups)
    prev = len(create)
    for idx in range(len(groups)-1,-1,-1):
        feasible = next((x for x in reversed(possibilities[idx]) if x<prev), None)
        require(feasible is not None, "No reverse-feasible monotone order linkage.")
        latest[idx] = prev = feasible
    bounds = {ident:(create[earliest[i]].time,create[latest[i]].time) for i,ident in enumerate(groups)}
    return create, by_id, bounds


def compatible_resting_links(orders, fills, turns):
    create, by_id, bounds = resting_submission_bounds(orders, fills)
    if not create:
        return [0.,0.], [math.nan,math.nan], math.nan, math.nan
    low_p = high_p = low_age = high_age = exact_qty = 0.
    for ident,legs in by_id.items():
        start_low, start_high = bounds[ident]
        for leg in legs:
            low_age += (leg.time-start_high)*leg.qty
            high_age += (leg.time-start_low)*leg.qty
            after = bisect_right(turns, leg.time) if leg.from_strategic else bisect_left(turns, leg.time)
            if after and start_high<=turns[after-1]:
                low_p += leg.qty
            if after and start_low<=turns[after-1]:
                high_p += leg.qty
            if start_low==start_high:
                exact_qty += leg.qty
    require(low_p<=high_p and low_age<=high_age, "Invalid heuristic lifetime bounds.")
    return [low_p,high_p], [low_age,high_age], len(by_id), exact_qty


def exact_pre_turn(leg, turn, external):
    if leg.time < turn:
        return True
    if leg.time > turn or leg.category==2:
        return False
    # A matched market request at a tied boundary has priority zero.
    return leg.category==1 or (external and not leg.from_strategic)


def signature(kind, condition, policy, q):
    return f"{kind}/{q}/{condition}/{policy}"


class Reconstruction:
    def __init__(self):
        self.records = defaultdict(lambda: {
            "episodes":0,"legs":0,"max_abs_residual":0.,"sum_abs_residual":0.,
            "nonzero_float_residuals":0,"residual_over_1e_minus_10":0,"integer_proceeds_mismatches":0,
            "inventory_mismatches":0,"terminal_episodes":0,"max_terminal_levels_crossed":0,
            "unresolved_native_passive_lots_at_actual_turns":0,
        })

    def check(self, key, reward, q, legs, qty, cash, raw_ticks):
        a = self.records[key]
        res = reward - sum(cash)/q
        a["episodes"] += 1
        a["legs"] += len(legs)
        a["max_abs_residual"] = max(a["max_abs_residual"], abs(res))
        a["sum_abs_residual"] += abs(res)
        a["nonzero_float_residuals"] += int(res!=0)
        a["residual_over_1e_minus_10"] += int(abs(res)>1e-10)
        a["integer_proceeds_mismatches"] += int(sum(cash)!=raw_ticks)
        a["inventory_mismatches"] += int(sum(qty)!=q)
        a["terminal_episodes"] += int(qty[2]>0)


def fill_stats(out, q, s, legs, turns, boundaries, end, init, reference, reward, raw_ticks, *,
               external, policy, audit):
    schedules = SCHEDULES[s]
    key = signature("external" if external else "RL", s, policy, q)
    require(turns==schedules[:len(turns)] and all(t<=end for t in turns)
            and all(t in turns for t in schedules if t<end), "Incorrect timing or censoring of actual turn.")
    require(all(0<=f.time<=end and f.qty>0 and f.price>0 and
                (f.category==2)==(f.time==HORIZON and f.category!=0) for f in legs), "Invalid priced fill.")
    require(all(f.time<=g.time for f,g in zip(legs,legs[1:])), "Fill stream not in native time order.")
    require(legs and legs[-1].time==end, "Archived completion does not equal last fill.")
    qty, cash, weighted_t = [0]*3,[0]*3,[0.]*3
    timing_qty, timing_cash = [0]*2,[0]*2
    milestone, thresholds = [],[math.ceil(v*q) for v in LEVELS]
    segment_q = [[0]*3 for _ in range(4)]
    segment_c = [[0]*3 for _ in range(4)]
    top_terminal = math.nan
    prices_terminal = set()
    nfilled = 0
    remaining = [q]*len(schedules)
    ambiguous = [0]*len(schedules)
    for f in legs:
        d = f.qty*(f.price-reference)
        cat = f.category
        qty[cat] += f.qty
        cash[cat] += d
        weighted_t[cat] += f.qty*f.time
        late = int(f.time>=120)
        timing_qty[late] += f.qty
        timing_cash[late] += d
        nfilled += f.qty
        while len(milestone)<len(thresholds) and nfilled>=thresholds[len(milestone)]:
            milestone.append(f.time)
        segment = bisect_left(turns,f.time)
        if segment<len(turns) and f.time==turns[segment] and not exact_pre_turn(f,f.time,external):
            segment += 1
        segment_q[segment][cat] += f.qty
        segment_c[segment][cat] += d
        for i,t in enumerate(schedules):
            if exact_pre_turn(f,t,external):
                remaining[i] -= f.qty
                continue
            if f.time==t and not external and cat==0:
                ambiguous[i] += f.qty
        if cat==2:
            if not prices_terminal:
                top_terminal = f.price
            prices_terminal.add(f.price)
    for i,t in enumerate(schedules):
        if t not in turns and end<=t:
            # There is no subsequent market path or inventory after completion.
            remaining[i] = ambiguous[i] = 0
    require(not prices_terminal or top_terminal==max(prices_terminal),"Terminal sweep is not recorded best price first.")
    require((qty[2]>0)==(end==HORIZON) and len(milestone)==len(LEVELS), "Full settlement or terminal flag does not reconcile.")
    observed = [any(t < time <= (turns[i+1] if i+1<len(turns) else HORIZON-1)
                    for time in boundaries) for i,t in enumerate(turns)]
    after = [sum(sum(v) for v in segment_q[i+1:]) for i in range(len(turns))]
    require(all(remaining[i]==after[i] for i in range(len(turns))), "Pre/post-turn inventory differs from fill partition.")

    out["archive_reward"],out["reference_bid"],out["completion"],out["initial_buy"] = reward,reference,end,init
    out["reward_ticks"],out["qty"],out["cash"],out["time_lots"],out["milestones"] = sum(cash),qty,cash,weighted_t,milestone
    out["realized"],out["observed"] = len(turns),sum(observed)
    out["realized_s"][:len(turns)] = turns
    out["observed_flags"][:len(turns)] = observed
    out["pre_turn_remaining"][:len(remaining)] = remaining
    out["pre_turn_remaining_min"][:len(remaining)] = np.subtract(remaining,ambiguous)
    require(all(r>=a for r,a in zip(remaining,ambiguous)), "Unresolved time ties exceed inventory.")
    out["lots_after_realized"][:len(after)] = after
    out["segment_lots"],out["segment_ticks"] = segment_q,segment_c
    out["timing_qty"],out["timing_cash"] = timing_qty,timing_cash
    out["terminal_best"],out["terminal_unique_levels"] = top_terminal,len(prices_terminal)
    audit.check(key,reward,q,legs,qty,cash,raw_ticks)
    a = audit.records[key]
    a["max_terminal_levels_crossed"] = max(a["max_terminal_levels_crossed"],len(prices_terminal))
    a["unresolved_native_passive_lots_at_actual_turns"] += sum(ambiguous)


def requests_stats(out, orders, legs, bid_by_time):
    reg_m = reg_l = term_m = c_reg = c_term = q_m = q_l = q_t = 0
    for o in orders:
        if o.kind=="market":
            if o.time==HORIZON:
                term_m+=1
                q_t+=o.lots
            else:
                reg_m+=1
                q_m+=o.lots
        elif o.kind=="limit":
            reg_l+=1
            q_l+=o.lots
        else:
            require(o.kind in {"cancellation","cancellation_by_price_volume"}, f"Unknown request type {o.kind}.")
            if o.time==HORIZON:
                c_term+=1
            else:
                c_reg+=1
    out["requests_count"] = (reg_m,reg_l,c_reg,c_term)
    out["submitted_lots"] = (q_m,q_l,q_t)
    require(q_t==out["qty"][2] and term_m==int(q_t>0) and out["qty"][1]<=q_m,
            "A market order was counted as filled without native settlement.")
    priced = [f for f in legs if f.category==1 and f.time in bid_by_time]
    out["exact_quote_reg_orders"] = len({f.time for f in priced})
    out["exact_quote_reg_lots"] = sum(f.qty for f in priced)
    out["exact_quote_slippage"] = sum(f.qty*(f.price-bid_by_time[f.time]) for f in priced)
    require(out["exact_quote_slippage"]<=0, "Regular aggressive fill above the recorded pre-action bid.")


def decode_native(data, offsets, i, q, s, p, out, audit):
    ep = data["episodes"][i]
    j, n = int(ep["first_decision"]),int(ep["decisions"])
    d = data["decisions"][j:j+n]
    x = data["expert_observations"][j:j+n]
    ref = int(data["reference_bid"][i])
    assert ref == data["reference_bid"][i]
    activity = data["execution_calls"]
    fills = slice_at(data["fills"],offsets["fills"],i)
    ords = slice_at(data["order_requests"],offsets["order_requests"],i)
    turns_tape = slice_at(data["events"],offsets["events"],i)
    turns = tuple(int(t) for t in turns_tape["effective_seconds"])
    end,init,reward = ep["completion_seconds"].item(),bool(ep["initial_buy"]),ep["reward"].item()
    clock = tuple(int(t) for t in d["time"])
    require(n>0 and clock==tuple(range(0,n*CLOCK,CLOCK)) and
            x.shape==(n,27+2*q) and bool(np.allclose(x[:,1]*q,d["volume_before"],rtol=0,atol=4e-6)) and
            all(bool(row["buy"])==(init^(bisect_left(turns,int(row["time"]))%2!=0)) for row in d)
            and all(bool(row["before_buy"])==(init^(k%2!=0)) and bool(row["after_buy"])!=bool(row["before_buy"])
                    and row["requested_seconds"]==row["effective_seconds"] for k,row in enumerate(turns_tape)),
            "Expert clock, native inventory, or causal regime label differs from input.")
    expected = np.where(d["buy"],1,2)
    if p=="Oracle15":
        require(np.array_equal(expected,d["expert"]),"An Oracle boundary used the wrong specialist.")
    elif p=="DualClock MoE":
        require(np.array_equal(np.where(d["probability_buy"]>=.5,1,2),d["expert"]), "Classifier mapping differs.")
        out["route_wrong"] = int(np.count_nonzero(expected!=d["expert"]))
    else:
        require(bool(np.all(d["expert"]==RL.index(p))),"Fixed expert changed.")

    calls = slice_at(activity,offsets["execution_calls"],i)
    require(tuple(calls["time"])==clock+((HORIZON,) if end==HORIZON else ()), "Unexpected native action call.")
    legs = [Leg(float(f["time"]),int(f["lots"]),int(f["price"]),
                2 if f["liquidation"] else 1-int(f["mode"])) for f in fills]
    require(all(f["price"]==leg.price and f["mode"] in (0,1) and
                int(f["decision"])<n and (leg.category!=2 or f["mode"]==0) for f,leg in zip(fills,legs)),
            "Noninteger native price, unsupported mode, or out-of-range decision.")
    fill_stats(out,q,s,legs,turns,clock,end,init,ref,reward,exact_ticks(reward,q),
               external=False,policy=p,audit=audit)
    after_qty = [0]*n
    after_cash = [0]*n
    for f, leg in zip(fills,legs):
        slot = int(f["decision"])
        require(clock[slot]<=leg.time<=d["next_time"][slot],"Fill assigned outside its valid decision window.")
        after_qty[slot]+=leg.qty
        after_cash[slot]+=leg.qty*(leg.price-ref)
    require(all(int(d["volume_before"][k])-int(d["volume_after"][k])==a and
                exact_ticks(d["reward"][k],q)==after_cash[k] for k,a in enumerate(after_qty))
            and exact_ticks(d["cumulative_reward"][-1],q)==out["reward_ticks"]
            and ep["executed_reversals"]==len(turns) and int(ep["terminal_inventory"])==0
            and (out["qty"][2]>0)==bool(ep["native_terminal_liquidation"])
            and abs(out["qty"][0]/q-ep["passive_fill_share"])<1e-12, "RL leg/account reconciliation failed.")
    orders = [Order(float(o["time"]),str(o["kind"]),int(o["lots"]),float(o["price"]),int(o["order_id"]))
              for o in ords]
    require(all(o.time in calls["time"] for o in orders),"RL order requested outside the execution clock.")
    bid_by_time = {t:ref+round(float(v)*10) for t,v in zip(clock,x[:,2])}
    requests_stats(out,orders,legs,bid_by_time)
    out["target_fracs"] = [float(d["action"][:,0].mean(dtype=float)),
                           float(d["action"][:,1:-1].sum(axis=1).mean(dtype=float)),
                           float(d["action"][:,-1].mean(dtype=float))]
    out["active_decisions"] = n
    cancels = Counter(o.time for o in orders if o.kind.startswith("cancellation") and o.time<HORIZON)
    limits = Counter(o.time for o in orders if o.kind=="limit")
    # x columns 16..22 include 5 own ladder fractions, outside-ladder and inactive.
    outstanding = np.rint((1-x[:,22])*d["volume_before"]).astype(int)
    for k,t in enumerate(clock):
        switched = int(k>0 and d["expert"][k]!=d["expert"][k-1])
        eligible = outstanding[k]>0
        if eligible:
            v=out["cancellation_stats"][switched]
            v[0]+=1
            v[1]+=cancels[t]>0
            v[2]+=cancels[t]>0 and limits[t]>0
            v[3]+=cancels[t]
            v[4]+=outstanding[k]
    for k,t in enumerate(turns):
        if t in clock:
            # Priorities give the actual pre-turn outstanding partly only if no
            # execution requests are made at the tied boundary.
            if not any(o.time==t for o in orders):
                out["pre_turns_outstanding"][k] = outstanding[clock.index(t)]
    min_persistent = sum(f.qty for f in legs if f.category==0
                      and any(t<f.time<min((t//CLOCK+1)*CLOCK,HORIZON) for t in turns))
    out["persistent_lots"] = (min_persistent,math.nan)


def decode_heur(out, summary, tape, audit):
    q,s,p = (summary[x] for x in ("inventory","scenario","policy"))
    end,ref,reward = (summary[x] for x in ("completion_s","reference_bid","native_reward"))
    turns = tuple(k["effective_strategic_event_time"] for k in tape["realized_reversals"])
    init = summary["initial_regime"]=="BUY"
    for k,row in enumerate(tape["realized_reversals"]):
        require(row["requested_switch_time"]==row["effective_strategic_event_time"]
                and (row["direction_before"]=="buy")==(init^(k%2!=0))
                and row["direction_before"]!=row["direction_after"],"External turn timing/label differs.")
    native = tape["fills"]
    require(len({tuple(row[:3]) for row in native})==len(native),"Duplicate external priced leg.")
    legs = [Leg(f[3],f[5],f[4],0 if f[6] else 2 if f[7] else 1,f[8],f[9]=="strategic_agent") for f in native]
    parent_id = {"SL":"sl_agent","TWAP":"linear_sl_agent","Heuristic POV":"pov_agent"}[p]
    require(all(type(f[4]) is int and type(f[5]) is int and (f[10]==parent_id if f[6] else f[9]==parent_id)
                for f in native), "External ownership or integer quantity/price differs.")
    bnd = [b[0] for b in tape["boundaries"] if b[0]<HORIZON and not b[-1]]
    fill_stats(out,q,s,legs,turns,bnd,end,init,ref,reward,summary["reward_ticks"],external=True,policy=p,audit=audit)
    require(summary["natural_completion"]==(end<HORIZON) and
            out["qty"].tolist()==[summary["passive_lots"],summary["regular_aggressive_lots"],
                                  summary["terminal_liquidation_lots"]]
            and summary["executed_lots"]==q and summary["remaining_inventory"]==0
            and summary["realized_turns"]==len(turns)
            and ref*q+int(out["reward_ticks"])==summary["execution_proceeds_ticks"],"External legs do not reconcile.")
    calls = tape["calls"]
    order = [Order(call[0],kind,lots or 0,price if price is not None else math.nan,
                   ident if ident is not None else -1)
             for call in calls for kind,side,price,lots,ident in call[-1]]
    bids = {call[0]:int(call[1]) for call in calls}
    require(bids[0]==ref and len(calls)==len(bids) and all(t%CLOCK==0 for t in bids) and
            (HORIZON not in bids or bids[HORIZON]==out["terminal_best"]),
            "External reference, execution clock or terminal top of book differs.")
    if p in ("SL","TWAP"):
        limits = [o for o in order if o.kind=="limit"]
        require(all(o.time==0 or p=="TWAP" for o in limits) and
                all(o.lots==(q if p=="SL" else q//10) for o in limits)
                and all(o.price==(calls[0][2] if o.time==0 else bids[o.time]+1) for o in limits) and
                all(o.kind=="limit" or o.time==HORIZON for o in order),
                "Heuristic native passive submission changed.")
    else:
        # Published frozen rates are properties of the sealed tape, not fitted here.
        require(summary["pov_total_percent"]==(10 if q==20 else 30) and tape["pov_decisions"][0][5]==0,
                "POV rate or initial no-op differs.")
    requests_stats(out,order,legs,bids)
    require(out["submitted_lots"].tolist()==[summary["submitted_regular_market_lots"],summary["submitted_limit_lots"],
                                             summary["submitted_terminal_market_lots"]],"Heuristic request sizes differ.")
    pers, age, total, identified = compatible_resting_links(order,legs,turns)
    out["persistent_lots"],out["rest_life_lot_seconds"],out["passive_resting_orders"] = pers,age,total
    out["passive_age_identified_lots"] = identified
    out["active_decisions"] = len(bnd)
    for k,t in enumerate(turns):
        if t in bnd and t not in bids:
            boundary = next(b for b in tape["boundaries"] if b[0]==t)
            out["pre_turns_outstanding"][k] = boundary[2]
    return len(bnd)


def initialize():
    bank={ (q,s):np.zeros((N,len(POLICIES if s!="Stationary" else HEUR)),dtype=DT)
           for q,s in (*CELLS,(20,"Stationary"),(60,"Stationary")) }
    for part in bank.values():
        for field in ("target_fracs","persistent_lots","rest_life_lot_seconds","pre_turns_outstanding",
                      "passive_resting_orders","passive_age_identified_lots"):
            part[field].fill(np.nan)
        part["realized_s"].fill(-1)
    return bank


def scan_rl(bank, audit, seeds, known):
    output = DYNAMIC/"episodes/native_episode_summary.csv"
    tail = iter(rows(output))
    treated = 0
    expected_hash = known["receipts"][DYNAMIC.name]["verified_entries"]
    activation_counts = Counter()
    for q,s in CELLS:
        for start in range(0,N,100):
            name = f"decisions/{q}_{s}_{start:05d}.npz"
            require(name in expected_hash,"A raw Dynamic partition has no sealed hash.")
            path = DYNAMIC/name
            meta = archive_meta(path)
            require(meta["inventory"]==q and meta["scenario"]==s and meta["offset"]==start
                    and meta["policies"]==list(RL) and meta["seeds"]==seeds[start:start+100],
                    "Wrong archive partition or seed order.")
            fields = ("episodes","decisions","expert_observations","fills","order_requests",
                      "reference_bid","events","execution_calls","reset_state")
            with np.load(path,allow_pickle=False) as bundle:
                data = {item:bundle[item] for item in fields}
            n=len(data["episodes"])
            require(n==100*len(RL) and np.array_equal(data["reset_state"].reshape(100,len(RL),5),
                         np.repeat(data["reset_state"][::len(RL)][:,None,:],len(RL),axis=1)), "Matched tape reset differs.")
            offsets={name:group_offsets(data[name],n) for name in ("fills","order_requests","events","execution_calls")}
            for i in range(n):
                seedpos, policy = divmod(i,len(RL))
                p = RL[policy]
                slot = bank[q,s][start+seedpos,policy]
                decode_native(data,offsets,i,q,s,p,slot,audit)
                r = next(tail)
                e = data["episodes"][i]
                require(int(r["inventory"])==q and r["scenario"]==s and r["policy"]==p
                        and int(r["seed"])==int(e["seed"])==seeds[start+seedpos] and int(e["policy"])==policy
                        and float(r["native_reward"])==slot["archive_reward"] and float(r["completion_s"])==slot["completion"]
                        and float(r["reference_bid_at_reset"])==slot["reference_bid"] and int(r["liquidated_lots"])==slot["qty"][2]
                        and int(r["observed_turns"])==slot["observed"] and int(r["archive_row"])==i
                        and r["archive"]==name and (r["initial_regime"]=="BUY")==slot["initial_buy"],"RL CSV and raw tape differ.")
                activation_counts[p]+=slot["active_decisions"].item()
            treated += n
        print(f"[tapes] Dynamic RL {q}/{s}, {treated:,} episodes",flush=True)
    require(treated==300000 and next(tail,None) is None,"Dynamic raw episode coverage differs.")
    return dict(activation_counts)


def scan_heur(bank,audit,seed_list,known):
    seen = {key:np.zeros(part.shape,dtype=bool) for key,part in bank.items()}
    inds = {key:{seed:i for i,seed in enumerate(pop)} for key,pop in (
        ("S1",seed_list[0]),("S4",seed_list[0]),("S5",seed_list[0]),
        (20,seed_list[1][20]),(60,seed_list[1][60]))}
    native = read(EXTERNAL/"manifests/native_complete.json")
    count = 0
    for shard,digest in native["worker_archive_sha256"].items():
        name=f"episodes/execution_archives/{shard}"
        require(known["receipts"][EXTERNAL.name]["verified_entries"].get(name)==digest,
                "External SQL worker hashes differ between receipts.")
        with closing(db_read(EXTERNAL/name)) as db:
            for job,q,s,p,seed,status,text,blob,dhash in db.execute(
                "select job_id,inventory,scenario,policy,seed,status,summary_json,trace,trace_sha256 from episodes order by job_id"):
                i=inds[q if s=="Stationary" else s][seed]
                j=HEUR.index(p)+(0 if s=="Stationary" else len(RL))
                require(status=="complete" and not seen[q,s][i,j],"Duplicate or failed external native identity.")
                raw=zlib.decompress(blob)
                require(sha256(raw).hexdigest()==dhash,"External raw trace changed.")
                sumrow=json.loads(text)
                require((q,s,p,seed)==tuple(sumrow[k] for k in ("inventory","scenario","policy","seed")),
                        "Raw external identity changed.")
                out=bank[q,s][i,j]
                decode_heur(out,sumrow,json.loads(raw),audit)
                if s!="Stationary":
                    key=bank[q,s][i,0]
                    require(key["initial_buy"]==out["initial_buy"]
                            and key["reference_bid"]==out["reference_bid"],"Matched Dynamic initialization differs.")
                seen[q,s][i,j]=True
                count+=1
        print(f"[tapes] External {shard}, {count:,} episodes",flush=True)
    require(count==240000 and all(np.all(mask[:,0 if s=="Stationary" else len(RL):])
              for (q,s),mask in seen.items()),"External seeds incomplete.")


def run():
    require(not EXTRACT.exists() and not AUDIT.exists(), "Keep the first completed reconstruction.")
    known = read(SOURCES)
    seeds = cohort()
    bank=initialize()
    audit=Reconstruction()
    activation_counts=scan_rl(bank,audit,seeds[0],known)
    scan_heur(bank,audit,seeds,known)
    for q,s in CELLS:
        source = bank[q,s]
        require(np.all(source["initial_buy"]==source["initial_buy"][:,[0]]) and
                np.all(source["reference_bid"]==source["reference_bid"][:,[0]]),"Same seed initializes differently.")
        require(np.array_equal(source["initial_buy"],bank[20,"S1"]["initial_buy"])
                and np.array_equal(source["reference_bid"],bank[20,"S1"]["reference_bid"]),
                "Authoritative Dynamic seeds did not preserve same cross-inventory initialization.")
    require(all(not row["residual_over_1e_minus_10"] and not row["integer_proceeds_mismatches"]
                and not row["inventory_mismatches"] for row in audit.records.values()),"Accounting gate failed.")
    with EXTRACT.open("xb") as outfile:
        np.savez_compressed(outfile,dynamic_seeds=np.asarray(seeds[0]),stationary_seeds20=np.asarray(seeds[1][20]),
                           stationary_seeds60=np.asarray(seeds[1][60]),
                           **{bank_key(q,s):v for (q,s),v in bank.items()})
    seal(AUDIT,dict(status="PASS", simulator_episodes_started=0,
         dynamic_RL_reconstructed=300000,dynamic_external_reconstructed=180000,
         stationary_external_reconstructed=60000,stationary_RL_priced_fill_legs="not available in original/reproduction tapes",
         exact_formula="R = sum(lots * (fill price - warmed reference bid)) / initial parent lots",
         aggregate_episodes=sum(x["episodes"] for x in audit.records.values()),
         aggregate_priced_legs=sum(x["legs"] for x in audit.records.values()), stats_by_policy_cell=audit.records,
         archived_decisions=activation_counts,matching="all Dynamic initial labels and native reference bids",
         extracted_sha256=sha(EXTRACT)))
    print("[tapes] Full native priced-fill reconstruction passed",flush=True)


if __name__ == "__main__":
    run()
