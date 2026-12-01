
"""Observation-only binary nominations inside the frozen Hybrid state machine."""
import math
from types import SimpleNamespace

from binary_io import NEW, bind, require
from reward10k_native import frozen5

CUTOFF=.5


def nominate(p_buy):
    require(math.isfinite(p_buy) and 0.<=p_buy<=1.,"Expected the frozen classifier's P(BUY).")
    return "F" if p_buy>=CUTOFF else "A"


_decide=frozen5.Hybrid5.decide
_binary_hysteresis=bind(_decide,dict(_decide.__globals__,nomination=nominate))
_binary_immediate=bind(_decide,dict(_decide.__globals__,nomination=nominate,p=SimpleNamespace(CONFIRMATIONS=1)))


def route_for(lots,policy,fitted):
    require(policy in NEW and frozen5.p.CONFIRMATIONS==2,"Unregistered binary rule or changed frozen confirmations.")
    episode=frozen5.Hybrid5(lots,*fitted[lots])
    rule=_binary_immediate if policy==NEW[1] else _binary_hysteresis
    return rule.__get__(episode)
