
"""Isolated tests for pure reset inputs and both unchanged Temporal-5s routes."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from fixed_native import HYBRID, IMMEDIATE, FixedRoute, _binary_immediate, frozen5, pick_expert, restore_features
from reset_static_models import load_models


def observe(lots=20,t=0):
    x=np.zeros({20:67,60:147}[lots],dtype=np.float32)
    x[0]=np.float32(t/150)
    x[1]=1
    x[-4]=-.75 if not t else .20
    x[-1]=-.1 if not t else .05
    x[5]=.1
    return x


def market_history():
    return dict(time_stamps=[-15,-12,-9,-6,-3,-1],
          market_buy=[2,3,1,0,0,1],market_sell=[0,0,0,0,2,2],
          best_bid_prices=[100,100,101,101,100,100],best_ask_prices=[101,101,102,102,102,103])


class FixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=load_models()
        cls.fitted={lot:tuple(frozen5.load_model(lot,kind) for kind in ("static","temporal")) for lot in (20,60)}

    def test_native_feature_formula_and_units(self):
        v=restore_features(market_history(),observe())
        self.assertEqual(v,(float(np.float32(3/11)),1.,0.))

    def test_extraction_is_pure_and_repeatable(self):
        history,x=market_history(),observe()
        baseline=copy.deepcopy(history)
        b=x.tobytes()
        first=restore_features(history,x)
        self.assertEqual(first,restore_features(history,x))
        self.assertEqual(history,baseline)
        self.assertEqual(x.tobytes(),b)

    def test_future_timestamp_is_rejected(self):
        h=market_history()
        h["time_stamps"][-1]=1.
        with self.assertRaises(RuntimeError):
            restore_features(h,observe())

    def test_later_observation_cannot_receive_reset_window(self):
        with self.assertRaises(RuntimeError):
            restore_features(market_history(),observe(t=5))

    def test_labels_and_other_metadata_have_no_effect(self):
        h=market_history()
        obs=observe()
        a=restore_features(h,obs)
        h.update(true_regime="BUY",future_reversals=[30,66,102],reward=5.3)
        self.assertEqual(restore_features(h,obs),a)
        h.update(true_regime="SELL",future_reversals=[75],reward=-9.2)
        self.assertEqual(restore_features(h,obs),a)

    def test_native_zero_requested_flow_fallback(self):
        h=market_history()
        h["market_buy"]=h["market_sell"]=[0]*6
        self.assertEqual(restore_features(h,observe())[0],0.)

    def test_thresholds_and_meaning(self):
        self.assertEqual([pick_expert(HYBRID,p) for p in (.2,np.nextafter(.2,1),.5,np.nextafter(.6,0),.6)],["A","G","G","G","F"])
        self.assertEqual([pick_expert(IMMEDIATE,p) for p in (np.nextafter(.5,0),.5,.8)],["A","F","F"])

    def test_original_static_normalization(self):
        for lots in (20,60):
            old=self.old[lots,"Static-Old"]
            raw=np.asarray(restore_features(market_history(),observe(lots)),np.float32)
            z,score,p=old.predict(raw)
            expect=(raw-np.asarray(old.mean,np.float32))/np.asarray(old.scale,np.float32)
            self.assertTrue(np.array_equal(z,expect))
            self.assertEqual(score,float(expect.astype(float)@np.asarray(old.coefficient)+old.intercept))
            self.assertEqual(p,float(np.exp(-np.logaddexp(0.,-score))))

    def test_static_sidecar_does_not_initialize_temporal_history(self):
        for lots in (20,60):
            x=observe(lots)
            raw=restore_features(market_history(),x)
            f=FixedRoute(lots,HYBRID,self.fitted,self.old[lots,"Static-Old"],lambda obs: raw)
            first=f(x)
            self.assertEqual(first["restored_static_features"],raw)
            expected=frozen5.signals(x,lots)
            self.assertTrue(np.array_equal(np.asarray(f.original.history.recent)[0],expected[:2]))
            self.assertNotEqual(raw[0],expected[0])
            self.assertEqual(f.original.history.index,1)
            self.assertEqual(first["pending_count"],0)

    def check_unchanged_later_route(self,policy):
        for lots in (20,60):
            x=observe(lots)
            raw=restore_features(market_history(),x)
            calls=[]
            def once(obs):
                calls.append(obs.tobytes())
                return raw
            target=FixedRoute(lots,policy,self.fitted,self.old[lots,"Static-Old"],once)
            first=target(x)
            control=frozen5.Hybrid5(lots,*self.fitted[lots])
            method=control.decide if policy==HYBRID else _binary_immediate.__get__(control)
            method(x)
            control.selected=first["selected_expert"]
            self.assertEqual(first["selected_expert"],pick_expert(policy,first["probability_buy"]))
            for t in (5,10,15,20,25,30,35):
                later=observe(lots,t=t)
                before=later.tobytes()
                self.assertEqual(target(later),method(later))
                self.assertEqual(later.tobytes(),before)
                self.assertEqual(target.original.history.index,t//5+1)
                if policy==IMMEDIATE:
                    self.assertIn(target.original.selected,("F","A"))
            self.assertEqual(calls,[x.tobytes()])

    def test_temporal_hybrid_is_same_frozen_state_machine(self):
        self.check_unchanged_later_route(HYBRID)

    def test_temporal_binary_is_same_frozen_state_machine(self):
        self.check_unchanged_later_route(IMMEDIATE)


if __name__=="__main__":
    unittest.main(verbosity=2)
