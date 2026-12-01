
"""Reuse the original native workers and exact lot-specific action call."""
import numpy as np

from oracle_io import BENCHMARK, CONTROLS, NEW, SCHEDULES, bind, read, require
from oracle_policy import MAPPING, NativeLabels, Oracle
import reward10k_native as original
from reward10k_protocol import hash_value

EXPERT_ID = original.EXPERT_ID
EVENT = np.dtype([("episode","<u4"),("seed","<u4"),("policy","u1"),
                  ("requested_seconds","<i2"),("effective_seconds","<i2"),
                  ("before_buy","?"),("after_buy","?")])


def models_from_source():
    historical=read(BENCHMARK/"manifests/historical_receipts.json")["historical_receipts"]
    models,fitted,identity=original.load_inputs(historical)
    require(hash_value(identity)==hash_value(read(BENCHMARK/"input_identity.json")),
            "Frozen parameters or deterministic inference runtime differ from the sealed benchmark.")
    return models,fitted,identity


def rollout(pool,models,fitted,jobs,*,inspect=False,cache=True):
    bridge=NativeLabels(pool,[slot for slot,job in enumerate(jobs) if job.source in NEW])
    order=iter(enumerate(jobs))

    def bind_route(lots,policy,models,fitted):
        slot,job=next(order)
        require((lots,policy)==(job.lots,job.source),"Native route slot ordering changed.")
        if policy in CONTROLS:
            return original.policy_route(lots,policy,models,fitted)
        require(policy in NEW,"Unregistered policy.")
        router=Oracle(1 if policy=="Oracle-Immediate" else 2)
        return lambda observation: router.decide(bridge.consume(slot,observation))

    isolated=bind(original.rollout,dict(original.rollout.__globals__,policy_route=bind_route))
    result=isolated(bridge,models,fitted,jobs,inspect=inspect,cache=cache)
    require(not bridge.pending and next(order,None) is None,"Episode routes left unconsumed.")
    return result


def check_row(output):
    job,steps,terminal=(output[k] for k in ("job","steps","terminal"))
    requested=SCHEDULES[job.scenario]
    executions=terminal["transitions"]
    effective=tuple(t["effective_strategic_event_time"] for t in executions)
    require(effective==requested[:len(effective)],"Native executed reversal evidence does not match its valid schedule prefix.")
    init=output["reset"]["initial_regime_label"]
    current=init
    for j,row in enumerate(executions):
        require(row["direction_before"]==current and row["direction_after"]!=current
                and row["direction_after"] in MAPPING,f"{job.key}: impossible native reversal.")
        current=row["direction_after"]
    require(current==terminal["direction"] and len(steps)>0 and terminal["terminal_inventory"]==0,
            f"{job.key}: invalid final direction, inventory or episode length.")
    active,pending=None,None
    for index,step in enumerate(steps):
        frame=step["frame"]
        time=5*index
        truth=original.native5.visible_direction(init,executions,time)
        require(frame["native_time"]==frame["actual_observation_time"]==time
                and frame["current_true_regime_label"]==truth
                and (time<=terminal["terminal_time"]),f"{job.key}/{time}: invalid pre-action timing or label.")
        if job.source not in NEW:
            continue
        nomination=MAPPING[truth]
        if active is None or nomination==pending or job.source=="Oracle-Immediate":
            active,pending=nomination,None
        else:
            pending=nomination if nomination!=active else None
        route=step["decision"]
        require((route["selected_expert"],route["classifier_expert"],route["pending_expert"],route["pending_count"])
                ==(active,nomination,pending,int(pending is not None))
                and "probability_buy" not in route,f"{job.key}/{time}: actual route disagrees with independent rule.")
    return len(steps)


def packed(lots,outputs,seeds,policy_order=NEW):
    def initialized(outcomes,seed_inputs):
        n=len(policy_order)
        require([(o["job"].plan.seed,o["job"].source) for o in outcomes]
                ==[(seed,policy) for seed in seed_inputs for policy in policy_order],"Seed/policy packing order changed.")
        for i in range(0,len(outcomes),n):
            base=outcomes[i]
            for item in outcomes[i:i+n]:
                require(base["job"].plan==item["job"].plan
                        and all(base["reset"][name]==item["reset"][name]
                                for name in ("observation_hash","initial_regime_label")),
                        "Matched Oracle/reset divergence.")
                check_row(item)

    pack=bind(original.packed,dict(original.packed.__globals__,POLICIES=policy_order,match_population=initialized))
    data=pack(lots,outputs,seeds)
    rows=[]
    for index,item in enumerate(outputs):
        job=item["job"]
        for t in item["terminal"]["transitions"]:
            rows.append((index,job.plan.seed,policy_order.index(job.source),t["requested_switch_time"],
                         t["effective_strategic_event_time"],t["direction_before"]=="buy",t["direction_after"]=="buy"))
    data["events"]=np.asarray(rows,dtype=EVENT)
    return data


def replay_fingerprint(output):
    canonical=original.native5.native.trace.canonical_snapshot
    return hash_value(canonical({key:output[key] for key in ("reset","steps","terminal")}))
