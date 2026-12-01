
"""Frozen-feature and two-confirmation semantics with deterministic observations."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from binary_io import NEW, TRAINING, read
from binary_policy import nominate, route_for


class Predictor:
    def __init__(self,lots,window,values):
        self.lots,self.kind,self.window=lots,"static" if window==0 else "temporal",window
        self.values=iter(values)

    def probability(self,features):
        return next(self.values)


def decisions(values,policy,lots=20):
    pots=(Predictor(lots,0,values[:1]),Predictor(lots,3,values[1:]))
    route=route_for(lots,policy,{lots:pots})
    frames=[]
    for i in range(len(values)):
        obs=np.zeros({20:67,60:147}[lots],dtype=np.float32)
        obs[:2]=(i/30,1.)
        frames.append(route(obs))
    return frames


def selected(values,policy):
    return [x["selected_expert"] for x in decisions(values,policy)]


class BinaryTests(unittest.TestCase):
    def test_frozen_positive_class(self):
        for lot in (20,60):
            for kind in ("static","temporal"):
                c=read(TRAINING/"models"/f"{kind}{lot}"/"classifier.json")
                self.assertEqual(c["classes"],{"sell":0,"buy":1})

    def test_equal_cutoff_is_buy(self):
        self.assertEqual(nominate(.5),"F")
        self.assertEqual(nominate(math.nextafter(.5,0.)),"A")

    def test_initial_buy(self):
        for policy in NEW:
            self.assertEqual(selected([.51],policy),["F"])

    def test_initial_sell(self):
        for policy in NEW:
            self.assertEqual(selected([.49],policy),["A"])

    def test_temporal_buy_and_sell_nominations(self):
        rows=decisions([.4,.5,.4999],NEW[0])
        self.assertEqual([r["classifier_expert"] for r in rows],["A","F","A"])

    def test_static_then_temporal_for_both_inventories(self):
        for lot in (20,60):
            d=decisions([.5,.4,.7],NEW[1],lot)
            self.assertEqual([r["classifier_source"] for r in d],["Static-5s","Temporal-5s","Temporal-5s"])
            self.assertEqual([r["probability_buy"] for r in d],[.5,.4,.7])

    def test_stable_buy(self):
        for policy in NEW:
            self.assertEqual(selected([.9]*6,policy),["F"]*6)

    def test_stable_sell(self):
        for policy in NEW:
            self.assertEqual(selected([.1]*6,policy),["A"]*6)

    def test_immediate_changes_both_directions(self):
        self.assertEqual(selected([.7,.4,.6,.48,.5],NEW[1]),["F","A","F","A","F"])

    def test_hysteresis_confirms_contiguous_nominees(self):
        self.assertEqual(selected([.7,.4,.3,.6,.8,.4,.3],NEW[0]),["F","F","A","A","F","F","A"])

    def test_pending_clears_at_active_nomination(self):
        d=decisions([.3,.6,.4,.6,.7],NEW[0])
        self.assertEqual([r["pending_count"] for r in d],[0,1,0,1,0])

    def test_reset_clears_state(self):
        selected([.1,.9],NEW[0])
        self.assertEqual(selected([.9],NEW[0]),["F"])

    def test_no_future_nomination(self):
        for p in NEW:
            self.assertEqual(decisions([.55,.1,.2,.3],p)[:3],decisions([.55,.1,.2,.99],p)[:3])

    def test_only_observation_input(self):
        from inspect import signature
        models={20:(Predictor(20,0,[.51]),Predictor(20,3,[.64]))}
        route=route_for(20,NEW[0],models)
        self.assertEqual(tuple(signature(route).parameters),("observation",))

    def test_invalid_probability_rejected(self):
        for value in (float("nan"),float("inf"),-.001,1.001):
            with self.assertRaises(RuntimeError):
                nominate(value)


if __name__=="__main__":
    unittest.main(verbosity=2)
