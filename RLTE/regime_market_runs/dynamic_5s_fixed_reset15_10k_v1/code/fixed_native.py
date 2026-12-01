
"""Isolated reset-only input and original 5s Temporal, expert, market and price paths."""
from bisect import bisect_left
import sys

import numpy as np

from fixed_io import NEW, ROOT, bind, require
from reset_static_models import features, load_models

sys.path.insert(0,str(ROOT))
from binary_native import PriceEpisode, PricePool, original, packed as price_pack
from binary_policy import nominate as binary_nominate, _binary_immediate
from oracle_native import replay_fingerprint

HYBRID, IMMEDIATE=NEW
frozen5=original.frozen5


def warmup_columns(log):
    """The classifier never receives either the environment or any agent state."""
    return {k:getattr(log,k) for k in ("time_stamps","market_buy","market_sell","best_bid_prices","best_ask_prices")}


def restore_features(history,observation):
    """Use only already processed [−15,0] market-flow rows and the native drift anchor."""
    obs=np.asarray(observation)
    require(obs.ndim==1 and obs.shape[0] in (67,147) and obs.dtype==np.float32
            and obs[0]==obs[3]==0 and obs[1]==1,"Static lookback is only available at the first valid reset.")
    t=tuple(history["time_stamps"])
    require(t and t[0]==-15 and t[-1]<=0 and all(a<=b for a,b in zip(t,t[1:])),"Unexpected warmup coverage or future data in received history.")
    require(all(len(history[k])==len(t) for k in ("market_buy","market_sell","best_bid_prices","best_ask_prices")),
            "Native reset inputs are missing timestamp-matched quotes or requested order flow.")
    first=bisect_left(t,-15)
    buys=np.sum(history["market_buy"][first:])
    sells=np.sum(history["market_sell"][first:])
    flow=(buys-sells)/(buys+sells) if buys+sells else 0.
    bid,ask=history["best_bid_prices"],history["best_ask_prices"]
    drift=np.float32((((bid[-1]+ask[-1])/2)-((bid[first]+ask[first])/2))/10)*np.float32(10)
    return (float(np.float32(flow)),float(drift),float(obs[3]*np.float32(10)))


def pick_expert(policy,probability):
    if policy==IMMEDIATE:
        return binary_nominate(probability)
    require(policy==HYBRID,"Unregistered reset dispatch.")
    return frozen5.nomination(probability)


class FixedRoute:
    """A fresh frozen route per episode. Only the first classification takes the side input."""

    def __init__(self,lots,policy,fitted,static,consume):
        require(policy in NEW and frozen5.p.CONFIRMATIONS==2,"Changed two-step confirmation contract.")
        self.original=frozen5.Hybrid5(lots,*fitted[lots])
        self.later=self.original.decide if policy==HYBRID else _binary_immediate.__get__(self.original)
        self.policy=policy
        self.static=static
        self.consume=consume

    def __call__(self,observation):
        r=self.original
        if r.history.index:
            return self.later(observation)
        raw=self.consume(observation)
        r.history.observe(observation)  # The exact 5s reset observation still starts the Temporal history.
        p=float(self.static.predict(raw)[2])
        r.selected=pick_expert(self.policy,p)
        return dict(selected_expert=r.selected,classifier_expert=r.selected,probability_buy=p,
            pending_expert=None,pending_count=0,classifier_source="Static-Old-15s-Restored",restored_static_features=raw)


class FixedEpisode(PriceEpisode):
    """Expose only the reset feature sidecar while retaining the original native fill tape."""

    def reset(self):
        result=super().reset()
        obs=result["observation"]
        before=obs.tobytes()
        physical=original.native5.native.trace.native_snapshot(self.env) if self.inspect else None
        raw=restore_features(warmup_columns(self.env.lob.data),obs)
        require(self.index==0 and result["native_time"]==0 and obs.tobytes()==before,
                "Reset feature tap changed the native first observation or decision time.")
        if self.inspect:
            require(raw==restore_features(warmup_columns(self.env.lob.data),obs)
                and physical==original.native5.native.trace.native_snapshot(self.env),
                "Repeated lookback extraction changed the state, queue, order history or RNG.")
        result["restore_reset_features"]=raw
        return result


def _worker(connection,inspect):
    worker=bind(original.worker,dict(original.worker.__globals__,RewardEpisode=FixedEpisode))
    worker(connection,inspect)


class FixedPool(PricePool):
    def __init__(self,workers,inspect):
        initialize=bind(original.Pool.__init__,dict(original.Pool.__init__.__globals__,worker=_worker))
        initialize(self,workers,inspect)


class ResetSidecars:
    """Feed each route only its observation and one reset vector, with exact slot binding."""

    def __init__(self,pool):
        self.pool=pool
        self.pending={}

    def exchange(self,command,entries):
        rows=self.pool.exchange(command,entries)
        if command=="start":
            require(not self.pending,"Stale reset vectors in worker exchange.")
            for slot,frame in rows:
                require(frame["native_time"]==frame["decision_index"]==0,"Unexpected worker reset.")
                self.pending[slot]=(frame["observation"],frame.pop("restore_reset_features"))
        else:
            require(not self.pending and all("restore_reset_features" not in row[1] for row in rows),
                    "Non-reset worker frame or unconsumed sidecar.")
        return rows

    def take(self,slot,observation):
        require(slot in self.pending,"Reset features used twice or mismatched slot.")
        native,value=self.pending.pop(slot)
        require(observation is native and type(value) is tuple and len(value)==3,
                "Sidecar and policy's native reset observation were not the same frame.")
        return value


def fixed_rollout(pool,models,fitted,statics,jobs,*,inspect=False,cache=True):
    sidecars=ResetSidecars(pool)
    slots=iter(enumerate(jobs))
    def dispatch(lots,policy,unused,learned):
        slot,job=next(slots)
        require((lots,policy)==(job.lots,job.source) and policy in NEW,"Unregistered policy or slot.")
        return FixedRoute(lots,policy,learned,statics[lots,"Static-Old"],lambda obs: sidecars.take(slot,obs))
    rollout=bind(original.rollout,dict(original.rollout.__globals__,policy_route=dispatch))
    data=rollout(sidecars,models,fitted,jobs,inspect=inspect,cache=cache)
    require(not sidecars.pending and next(slots,None) is None,"Missing native reset consumption.")
    return data


def packed(lots,outputs,seeds):
    data=bind(price_pack,dict(price_pack.__globals__,NEW=NEW))(lots,outputs,seeds)
    data["reset_features"]=np.asarray([out["steps"][0]["decision"]["restored_static_features"] for out in outputs],dtype="<f4")
    return data
