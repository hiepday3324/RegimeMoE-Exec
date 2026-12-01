
"""Predeclared comparisons for identical initialization, orders and market transitions."""
from compatibility_adapter import CLOCK, HORIZON, SCENARIOS
from sl_twap_trace import check, fingerprint


def verify_strategy(policy, lots, tape):
    calls = tape["execution_calls"]
    check(bool(calls) and calls[0]["time"] == 0 and tape["done"], "Missing opening action or native completion.")
    regular = [c for c in calls if c["time"] < HORIZON]
    times = [row["time"] for row in regular]
    scheduled = [0] if policy == "SL" else [t for t in range(0, HORIZON, CLOCK) if t <= tape["settled_t"]]
    check(times == scheduled, "The heuristic submitted on the wrong clock.")
    known = set()
    for row in regular:
        (kind, owner, time, side, price, volume, _), = row["orders"]
        size = lots if policy == "SL" else lots // 10
        check((kind,owner,time,side,volume) == ("limit","execution",row["time"],"ask",size) and
              price == (row["ask"] if time == 0 else row["bid"] + 1),
              "Native heuristic policy orders differ in price, side, clock or quantity.")
        check(known.issuperset(row["outstanding"]), "A resting order was re-keyed or replaced.")
        batch, = [b for b in tape["order_batches"] if tuple(tape["events"][b["event_index"]][0:3]) == (time,0,"execution")]
        known.add(batch["matched"][0][2])
    if tape["settled_t"] == HORIZON:
        row = calls[-1]
        check(row["time"] == HORIZON and row["before"][0] > 0, "Residual liquidation was omitted.")
        check({r[6] for r in row["orders"][:-1]} == set(row["outstanding"]) and
              all(r[0] == "cancellation" for r in row["orders"][:-1]),
              "Liquidation did not cancel exactly the native outstanding orders.")
        check(tuple(row["orders"][-1][:6]) == ("market","execution",HORIZON,"bid",None,row["before"][0]) and
              tape["terminal_lots"] == row["before"][0], "Native market liquidation did not finish the residual.")
    else:
        check(tape["terminal_lots"] == 0 and calls[-1]["time"] <= tape["settled_t"],
              "An early-completed heuristic acted after termination.")


def verify_timing(scenario, tape):
    events = tape["events"]
    expected = SCENARIOS[scenario]
    indices = {row["effective_strategic_event_time"]:row["event_index"] for row in tape["executed_reversals"]}
    expected_seen = [t for t,p,a,_,_ in events if a == "strategic_agent" and t in expected]
    check(expected_seen == list(indices), "Processed reversal events differ from the Scenario plan.")
    check(all(t in expected for t in indices) and
          all(row["requested_switch_time"] == row["effective_strategic_event_time"] for row in tape["executed_reversals"]),
          "A reversal is off the verified native grid.")
    check(all(t in indices or t >= tape["settled_t"] for t in expected),
          "A planned reversal was omitted during active execution.")
    state = events[0][3]
    check(state in ("buy","sell"), "A native starting direction is missing.")
    for i, (time,priority,agent,direction,inventory) in enumerate(events):
        check(direction == state, "The pre-action regime changed before the processed Strategic order event.")
        if indices.get(time) == i:
            turn = next(row for row in tape["executed_reversals"] if row["event_index"] == i)
            check((priority,agent,direction) == (2,"strategic_agent",turn["direction_before"]) and
                  turn["direction_after"] != direction, "Wrong Strategic reversal priority or transition.")
            previous = [k for k,row in enumerate(events[:i]) if row[0] == time and row[2] in ("execution","observation_agent")]
            if time % CLOCK == 0:
                check(any(events[k][2] == "observation_agent" for k in previous),
                      "The tied Strategic event beat its native observation boundary.")
                check(not any(row[0] == time and row[2] == "execution" for row in events[i+1:]),
                      "A tied execution action was processed after the Strategic reversal.")
            check(inventory > 0, "A Strategic reversal was executed after parent completion.")
            state = turn["direction_after"]
    preobs = [row[0] for row in events if row[2] == "observation_agent"]
    end = tape["settled_t"]
    last = min(end,HORIZON-CLOCK)
    check(preobs == list(range(0,int(last)+1,CLOCK)), "Wrong native 15s observation-marker events.")
    if tape["done"]:
        check(events[-1][0] == end and
              tape["observations"][-1]["terminating_event"] == events[-1][2] != "observation_agent",
              "Native terminal observation callback must follow the completion event.")


def comparable(tape, held=False):
    fields = {k:v for k,v in tape.items() if k != "detached_noise"}
    if held:
        fields["steps"] = [{key:val for key,val in row.items() if key != "native_observation"} for row in tape["steps"]]
    return fields


def exact_pair(a, b, label, held=False):
    a, b = comparable(a,held), comparable(b,held)
    unequal = [k for k in a if fingerprint(a[k]) != fingerprint(b[k])]
    if unequal:
        field = unequal[0]
        left, right = a[field], b[field]
        first = None
        if isinstance(left,list) and isinstance(right,list):
            first = next(((i, x, y) for i,(x,y) in enumerate(zip(left,right)) if fingerprint(x)!=fingerprint(y)),None)
            if first is None:
                first = {"lengths":[len(left),len(right)]}
        raise RuntimeError(f"{label}: differing tape fields {unequal}; first {field} record: {str(first)[:1600]}")
    return fingerprint(a)


def warmup(tape, *, cross_inventory=False, omit_depth_effect=False):
    first = tape["observations"][0]
    check(first["time"] == 0 and first["terminating_event"] == "observation_agent", "Reset is not the pre-action boundary.")
    last = next(i for i,row in enumerate(tape["events"]) if tuple(row[0:3]) == (0,-1,"observation_agent"))
    channels = {k:v for k,v in first.items() if k != "mode" and (not omit_depth_effect or k != "depth_after")}
    event_log = tape["events"][:last+1]
    if cross_inventory:
        channels.pop("account")
        event_log = [row[:4] for row in event_log]
    return dict(reset=channels, events=event_log,
                submitted_and_filled=[row for row in tape["order_batches"] if row["event_index"] < last],
                noise_draws=[row for row in tape["noise_draws"] if row["index"] < last])


def negative_pair(adapted, omitted):
    check(fingerprint(warmup(adapted,omit_depth_effect=True)) == fingerprint(warmup(omitted,omit_depth_effect=True)),
          "The negative probe differed before applying the native observation.")
    a,b = adapted["observations"][0],omitted["observations"][0]
    check(a["depth_before"] == b["depth_before"] == b["depth_after"] and a["depth_after"] != b["depth_after"]
          and a["mode"] == "applied" and b["mode"] == "omitted" and len(omitted["observations"]) == 1,
          "The negative omitted callback did not retain the unnormalized market inputs.")
    first, second = adapted["detached_noise"], omitted["detached_noise"]
    check(first["rng_before"] == second["rng_before"] and first["time"] == second["time"],
          "Negative probe shadow draws do not hold the native RNG and sampling time fixed.")
    return dict(depth_before=a["depth_before"], normalized_depth=a["depth_after"], omitted_depth=b["depth_after"],
                same_precondition_sha256=fingerprint(warmup(adapted,omit_depth_effect=True)),
                normalized_noise=first, omitted_noise=second,
                drawn_order_changed=first["orders"] != second["orders"],
                waiting_time_changed=first["waiting_time"] != second["waiting_time"])
