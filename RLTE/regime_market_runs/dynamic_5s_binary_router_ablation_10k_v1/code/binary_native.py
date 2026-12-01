
"""The original native rollouts with local action routing and a read-only fill tap."""
import math

import numpy as np

from binary_io import CONTROLS, NEW, ORACLES, bind, read, require
from binary_policy import route_for
from oracle_native import EVENT, original, packed as pack_original, models_from_source
from reward10k_protocol import hash_value

FILL=np.dtype([("episode","<u4"),("decision","u1"),("native_event_seconds","<f8"),("mode","u1"),
               ("quantity","u1"),("execution_price","<f8"),("native_terminal_liquidation","?")])
ROUTE=np.dtype([("predicted_buy","?"),("confirmed_switch","?"),("static_at_reset","?")])


def native_models():
    models,fitted,identity=models_from_source()
    require(hash_value(identity)==hash_value(read(ORACLES/"manifests/model_identity_manifest.json")["identity"]),
            "Frozen inputs or inference runtime differ between the two sealed benchmarks.")
    return models,fitted,identity


def ledger_fills(agent_id,messages,horizon):
    rows=[]
    for m in messages:
        if m.type!="market":
            continue
        t=float(m.order.time)
        if m.order.agent_id==agent_id and m.filled_volume>0:
            qty=0
            gross=0.
            for counterparty in m.passive_fills.values():
                for match in counterparty:
                    q=int(match.filled_volume)
                    price=float(match.order.price)
                    require(q==match.filled_volume and 0<q<=60 and math.isfinite(price),
                            "Unexpected native active match quantity or price.")
                    rows.append((t,0,q,price,t==horizon))
                    qty+=q
                    gross+=q*price
            require(m.order.side=="bid" and qty==m.filled_volume
                    and math.isclose(gross,m.execution_price,rel_tol=0.,abs_tol=1e-9),
                    "Recorded active prices do not reconcile with the native market fill.")
        for m_passive in m.passive_fills.get(agent_id,()):
            q=int(m_passive.filled_volume)
            price=float(m_passive.order.price)
            require(m.order.side=="ask" and q==m_passive.filled_volume and 0<q<=60 and math.isfinite(price),
                    "Unexpected native passive match quantity or price.")
            rows.append((t,1,q,price,False))
    return rows


class PriceEpisode(original.RewardEpisode):
    """Observe already executed fills without changing agents, actions or the matching book."""

    def __init__(self,job,inspect):
        super().__init__(job,inspect)
        self.execution=self.env.agents[self.env.execution_agent_id]
        self.interval_fills=[]
        native_update=self.execution.update_position_from_message_list

        def observe(messages):
            old=self.execution.volume
            result=native_update(messages)
            filled=old-self.execution.volume
            if filled:
                rows=ledger_fills(self.execution.agent_id,messages,self.execution.terminal_time)
                require(sum(r[2] for r in rows)==filled,"Native fill tape does not conserve interval inventory.")
                self.interval_fills.extend(rows)
            return result

        self.execution.update_position_from_message_list=observe

    def reset(self):
        result=super().reset()
        require(not self.interval_fills,"An execution-agent trade occurred before the initial decision.")
        return result

    def step(self,action):
        result=super().step(action)
        frame=result[0]
        frame["settled_native_fills"]=tuple(self.interval_fills)
        self.interval_fills.clear()
        if result[-1]:
            frame["native_reference_bid"]=float(self.execution.reference_bid_price)
        return result


def price_worker(connection,inspect):
    worker=bind(original.worker,dict(original.worker.__globals__,RewardEpisode=PriceEpisode))
    worker(connection,inspect)


class PricePool(original.Pool):
    def __init__(self,workers,inspect):
        initialize=bind(original.Pool.__init__,dict(original.Pool.__init__.__globals__,worker=price_worker))
        initialize(self,workers,inspect)


def binary_rollout(pool,models,fitted,jobs,*,inspect=False,cache=True):
    require(all(job.source in NEW or job.source in CONTROLS for job in jobs),"Unregistered native policy.")

    def routes(lots,policy,providers,frozen):
        if policy in NEW:
            return route_for(lots,policy,frozen)
        return original.policy_route(lots,policy,providers,frozen)

    evaluate=bind(original.rollout,dict(original.rollout.__globals__,policy_route=routes))
    return evaluate(pool,models,fitted,jobs,inspect=inspect,cache=cache)


def packed(lots,outputs,seeds):
    data=pack_original(lots,outputs,seeds,NEW)
    fill_rows=[]
    references=np.empty(len(outputs),dtype="<f8")
    for position,path in enumerate(outputs):
        steps,terminal=path["steps"],path["terminal"]
        references[position]=terminal["native_reference_bid"]
        for j,step in enumerate(steps):
            frame=steps[j+1]["frame"] if j+1<len(steps) else terminal
            fills=frame["settled_native_fills"]
            expected=step["frame"]["inventory"]-step["remaining"]
            require(sum(row[2] for row in fills)==expected,"Recorded fill tape disagrees with the native step.")
            fill_rows.extend((position,j,*row) for row in fills)
    d=data["decisions"]
    route=np.empty(len(d),dtype=ROUTE)
    route["predicted_buy"]=d["probability_buy"]>=.5
    route["static_at_reset"]=d["time"]==0
    route["confirmed_switch"]=~route["static_at_reset"] & (d["expert"]!=np.r_[0,d["expert"][:-1]])
    data.update(fills=np.asarray(fill_rows,dtype=FILL),reference_bid=references,routing=route)
    return data
