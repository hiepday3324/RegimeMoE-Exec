
"""Independent reconstruction from the sealed SL/TWAP native observation/order taps."""
from bisect import bisect_left
from dataclasses import asdict
from fractions import Fraction
import math

from sl_twap_trace import check, fingerprint
from validation_checks import warmup


def read_native_matches(tape):
    """Reconstruct price-time legs and cumulative totals from original matcher messages."""
    matches = []
    positions = []
    states = [(0,0)]
    external = execution = 0
    for batch_id,batch in enumerate(tape["order_batches"]):
        event = batch["event_index"]
        positions.append(event)
        for msg_id,msg in enumerate(batch["matched"]):
            if msg[0]!="market":
                continue
            _,order,legs,filled,cash,_ = msg
            _,aggressor,now,side,_,requested,_ = order
            check(now==tape["events"][event][0] and
                  sum(leg[3] for leg in legs)==filled<=requested and
                  sum(leg[2]*leg[3] for leg in legs)==cash, "Native trace is missing a matched leg.")
            # The native returned dictionary groups by rest owner, so sort the
            # independent trace back into native price/FIFO matching order.
            ordered = sorted(legs,key=lambda leg:((-leg[2] if side=="bid" else leg[2]),leg[1]))
            for leg_id,(resting,rest_id,price,qty,_) in enumerate(ordered):
                own = aggressor=="execution" or resting=="execution"
                matches.append(dict(batch_index=batch_id,message_index=msg_id,leg_index=leg_id,
                           time=now,price=price,lots=qty,aggressor=aggressor,resting_owner=resting,
                           resting_order_id=rest_id,execution_participant=own))
                if now>=0:
                    if own:
                        execution += qty
                    else:
                        external += qty
        states.append((external,execution))
    return matches,positions,states


def normalize_ledger(actor):
    output = []
    for trade in actor.ledger.trades():
        row = asdict(trade)
        for key in ("aggressor","resting_owner"):
            if row[key]==actor.agent_id:
                row[key] = "execution"
        output.append(row)
    return output


def reconcile(tape,decisions,ledger,*,total_percent,parent):
    required,ids,cumulative = read_native_matches(tape)
    check(ledger==required and len({(m["batch_index"],m["message_index"],m["leg_index"]) for m in ledger})==len(ledger),
          "Production POV ledger and native matcher aggregates or execution order differ.")
    check(cumulative[-1][1]==parent==tape["filled_lots"] and tape["done"],
          "Ledger and native execution total differ.")
    events = [(i,t,int(remaining)) for i,(t,p,a,_,remaining) in enumerate(tape["events"]) if a=="execution"]
    calls = tape["execution_calls"]
    check(len(events)==len(calls)==len(decisions) and decisions[0]["time"]==0 and
          decisions[0]["requested_lots"]==decisions[0]["external_lots"]==decisions[0]["filled_lots"]==0,
          "Missing POV boundary or initial no-op.")
    fills = tape["priced_parent_fills"]
    check(all(f["mode"]=="market" for f in fills), "Found a passive POV fill.")
    rho = Fraction(total_percent,100-total_percent)
    for (idx,time,remaining),call,decision in zip(events,calls,decisions,strict=True):
        before = bisect_left(ids,idx)
        external,filled = cumulative[before]
        target = min(parent,math.floor(rho*int(external)))
        terminal = time==150
        quantity = remaining if terminal else max(0,min(target-filled,remaining))
        check(filled==parent-remaining and decision==dict(time=time,observed_batches=before,external_lots=external,
               filled_lots=filled,target_lots=target,requested_lots=quantity,terminal=terminal),
              f"POV decision disagrees with the native causal event prefix at {time}.")
        expected = [("market","execution",time,"bid",None,quantity,None)] if quantity else []
        check(call["time"]==time and [tuple(o) for o in call["orders"]]==expected,
              f"Incorrect native market-order request at {time}.")
    check(tape["reference_price_ticks"]==tape["observations"][0]["quote"][0] and
          tape["terminal_lots"]==sum(f["lots"] for f in fills if f["time"]==150),
          "Wrong warmed reference bid or native terminal market quantity.")
    return dict(native_trade_legs=len(required), own_lots=parent, external_lots=cumulative[-1][0],
                decisions=len(decisions), terminal_lots=tape["terminal_lots"])


def check_common_prefix(a,b):
    # Both are still under their original initial regime before the first
    # potential Dynamic reversal at 36s, unless they complete even earlier.
    def prefix(record):
        tape = record["tape"]
        event_end = bisect_left([row[0] for row in tape["events"]],36)
        return dict(events=tape["events"][:event_end],
            batches=[x for x in tape["order_batches"] if x["event_index"]<event_end],
            noise=[x for x in tape["noise_draws"] if x["time"]<36],
            observations=[x for x in tape["observations"] if x["time"]<36],
            decisions=[d for d in record["decisions"] if d["time"]<36],
            matches=[m for m in record["ledger"] if m["time"]<36])
    left,right = prefix(a),prefix(b)
    check(fingerprint(left)==fingerprint(right), "A future regime schedule altered the POV pre-reversal event prefix.")
    return fingerprint(left)


def reset_digest(record):
    return fingerprint(warmup(record["tape"],cross_inventory=True))
