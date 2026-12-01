"""Six small semantic guards for the new isolated binding."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from df_io import A,CLOCK,DUAL,F,G,O,P,SCENARIOS
from dc_features import BinaryRoute,ProbeClock
from dc_io import DUAL as PILOT_DUAL
from df_native import BoundaryRoute,Episode,Job,environment
from df_store import labels


class Static:
    @staticmethod
    def predict(x):
        return np.zeros(3),0.,.5


class Temporal:
    window=3
    def __init__(self):
        self.calls=0
    def probability(self,x):
        self.calls+=1
        return .8 if x[0]+x[4]>0 else .3


def models():
    a=Temporal()
    return SimpleNamespace(static={20:Static()},temporal5={20:a},fitted={})


def x(t):
    return np.asarray((t/150,1,t/150,-.5,0,0),dtype=np.float32)


class FinalSpec(unittest.TestCase):
    def test_15s_adapter_matches_pilot_at_boundaries_without_extra_scoring(self):
        a,b=models(),models()
        old=BinaryRoute(20,PILOT_DUAL,a)
        fast=BoundaryRoute(20,DUAL,b)
        for t in range(0,100,5):
            initial=(.2,.3,0.) if t==0 else None
            p=old.update(t,x(t),reset_features=initial)
            q=fast.update(t,x(t),reset_features=initial)
            self.assertEqual(p[3].tobytes(),q[3].tobytes())
            if t%15==0:
                self.assertEqual(p[:3],q[:3])
            else:
                self.assertTrue(np.isnan(q[1]))
                self.assertIsNone(q[2])
        self.assertEqual(a.temporal5[20].calls,19)
        self.assertEqual(b.temporal5[20].calls,6)

    def test_static_tie_preserves_original_buy_threshold(self):
        a=BoundaryRoute(20,DUAL,models())
        self.assertEqual(a.update(0,x(0),reset_features=(0.,0.,0.))[:3],(0,.5,"F"))

    def test_unobserved_history_cannot_be_inferred(self):
        a=BoundaryRoute(20,DUAL,models())
        a.update(0,x(0),reset_features=(0.,0.,0.))
        with self.assertRaises(RuntimeError):
            a.update(10,x(10))

    def test_only_five_frozen_policies_and_native_15_clock(self):
        self.assertEqual(P,(G,F,A,DUAL,O))
        for p in P:
            env=environment(Job(60,"S5",4255710000,p))
            try:
                self.assertEqual(env.agents["rl_agent"].time_delta,CLOCK)
                self.assertEqual(env.agents["strategic_agent"].start_time,-15)
            finally:
                env.close()
        for p,z in ((G,"G"),(F,"F"),(A,"A")):
            self.assertEqual(Episode.boundary_choice(SimpleNamespace(job=SimpleNamespace(source=p)),"A"),z)

    def test_exact_tie_uses_regime_before_the_strategic_event(self):
        y,u=labels(np.array([[36,75,114]]),np.zeros(4,dtype=int),np.array([35,45,75,90]),np.array([True]))
        np.testing.assert_array_equal(y,[True,False,False,True])
        np.testing.assert_array_equal(u,[-1,36,36,75])

    def test_intermediate_grid_does_not_include_an_execution_or_terminal_tick(self):
        clock=ProbeClock()
        y=[]
        for t in (4,5,11,15,18,25,149,150):
            clock.before_event(t,y.append)
        self.assertEqual(y,[t for t in range(5,150,5) if t%15])
        self.assertEqual(len(y),20)


if __name__=="__main__":
    unittest.main()

