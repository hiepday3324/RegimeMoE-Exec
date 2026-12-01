"""Read-only 5s fields and single/dual-clock frozen classifier adapters."""
from bisect import bisect_left
import math

import numpy as np

from dc_io import B15, B5, DUAL, HORIZON, require, bind
from audit_native import original
from binary_policy import nominate
from fixed_native import FixedRoute, IMMEDIATE, restore_features, warmup_columns
from reset_static_models import features as static_features
from dc_models import history15

frozen5=original.frozen5
OBS_INDICES=(0,1,-4,-1,5,3)
COMPACT_NAMES=("elapsed_fraction","remaining_fraction","mof","short_midpoint_drift_div10",
               "top5_order_book_imbalance","cumulative_midpoint_drift_div10")


def compact_from_native(raw):
    return np.ascontiguousarray(raw[list(OBS_INDICES)])


def compact_observation(log,reference_mid,time,lots,remaining,levels=5):
    """The exact used native 5s fields, observed without touching the live book or account."""
    stamps=log.time_stamps
    require(lots in (20,60) and 0<remaining<=lots and int(time)==time and 0<=time<HORIZON and time%5==0
            and bool(stamps) and stamps[0]<=time-5 and stamps[-1]<=time,
            "5s router tick is not a causal native pre-action snapshot.")
    left=bisect_left(stamps,time-5)
    mid,bid,ask=(log.best_bid_prices[-1]+log.best_ask_prices[-1])/2,log.bid_volumes[-1][:levels],log.ask_volumes[-1][:levels]
    old_mid=(log.best_bid_prices[left]+log.best_ask_prices[left])/2
    a,b=np.sum(log.market_buy[left:]),np.sum(log.market_sell[left:])
    mof=(a-b)/(a+b) if a+b else 0.
    total=np.sum(bid+ask)
    obi=np.sum(bid-ask)/total if total else 0.
    x=np.array((time/HORIZON,remaining/lots,mof,(mid-old_mid)/10,obi,
                0. if time==0 else (mid-reference_mid)/10),dtype=np.float32)
    require(np.isfinite(x).all(),"Nonfinite causal feature at a valid router tick.")
    return x


def compact_signals(row,lots):
    x=np.asarray(row)
    require(lots in (20,60) and x.shape==(6,) and x.dtype==np.float32 and np.isfinite(x).all()
            and 0<x[1]<=1 and abs(x[2])<=1.000001 and abs(x[4])<=1.000001,
            "Malformed compact 5s Temporal input.")
    return np.asarray((x[2],x[3]*np.float32(10),x[4],x[5]*np.float32(10)),dtype=float)


class CompactHistory(frozen5.History):
    """Use exactly the fitted 5s history kernel on its sufficient observed fields."""
    observe=bind(frozen5.History.observe,dict(frozen5.History.observe.__globals__,signals=compact_signals))


class ProbeClock:
    """Observe virtual 5/10s offsets before popping the native event at/after the tick."""
    def __init__(self):
        self.next=5
    def before_event(self,event_time,callback):
        while self.next<=event_time and self.next<HORIZON:
            t=self.next
            self.next+=5 if t%15==5 else 10
            callback(t)


class BinaryRoute:
    """Episode-local inference. No label, reward, order or simulator object enters this class."""
    def __init__(self,lot,kind,models):
        self.lot,self.kind,self.models=lot,kind,models
        self.initial=None
        self.window5=None if kind==B15 else CompactHistory(lot)
        self.window15=history15(lot) if kind==B15 else None
        self.latest=None
        self._reset_sidecar=None
        self._fixed=FixedRoute(lot,IMMEDIATE,models.fitted,models.static[lot],self._consume_reset) if kind==B5 else None

    def _consume_reset(self,observation):
        x=self._reset_sidecar
        self._reset_sidecar=None
        require(type(x) is tuple and len(x)==3,"FixedReset sidecar was reused or missing.")
        return x

    def update(self,time,causal_input,*,reset_features=None):
        first=self.latest is None
        require(first==(time==0) and (not first or reset_features is not None),"Reset and Temporal inputs mixed.")
        if self.kind==B15:
            values=self.window15.observe(causal_input)
            temporal=self.models.temporal15[self.lot]
        else:
            series=compact_from_native(causal_input) if self.kind==B5 else causal_input
            values=self.window5.observe(series)[self.models.temporal5[self.lot].window]
            temporal=self.models.temporal5[self.lot]
        if first:
            self.initial=tuple(map(float,reset_features))
        if self._fixed is not None:
            if first:
                self._reset_sidecar=self.initial
            actual=self._fixed(causal_input)  # exact historical FixedRoute and 5s raw expert observation
            probability=actual["probability_buy"]
            require(actual["selected_expert"]==nominate(probability) and self._reset_sidecar is None,
                    "Binary5-FixedReset dispatch or history differs.")
        else:
            probability=float(self.models.static[self.lot].predict(self.initial)[2] if first else temporal.probability(values))
        require(math.isfinite(probability) and 0<=probability<=1,"Frozen binary predictor returned an invalid probability.")
        self.latest=(time,float(probability),nominate(probability),values.copy())
        return self.latest

