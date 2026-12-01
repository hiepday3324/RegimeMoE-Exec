"""Deterministic unit checks for observation isolation, schedule and pure inference."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from dc_features import CompactHistory, ProbeClock, compact_from_native, compact_observation, compact_signals, frozen5, nominate
from dc_io import CLOCK, DUAL, G15, G5, HORIZON, O15, SCENARIOS
from dc_native import Job, environment
from native5 import visible_direction


class TestVirtualTiming(unittest.TestCase):
    def test_tick_precedes_native_event_at_same_time(self):
        c=ProbeClock()
        order=[]
        for t in (4,5,5,10,11,15,15,20,24,25,30):
            c.before_event(t,lambda virtual:order.append((virtual,"router")))
            order.append((t,"native"))
        self.assertEqual([x for x in order if x[1]=="router"],[(5,"router"),(10,"router"),(20,"router"),(25,"router")])
        self.assertLess(order.index((5,"router")),order.index((5,"native")))

    def test_sparse_market_gaps_still_observe_all_router_ticks(self):
        c=ProbeClock()
        seen=[]
        c.before_event(30,seen.append)
        self.assertEqual(seen,[5,10,20,25])

    def test_no_callback_at_horizon_or_after_an_early_stop(self):
        c=ProbeClock()
        out=[]
        c.before_event(9.88,out.append)
        self.assertEqual(out,[5])
        tail=ProbeClock()
        result=[]
        tail.before_event(HORIZON,result.append)
        self.assertEqual(result[-1],145)
        self.assertTrue(all(x%15 for x in result))

    def test_exact_reversal_boundary_keeps_pre_action_regime(self):
        turn=dict(effective_strategic_event_time=75,direction_before="buy",direction_after="sell")
        self.assertEqual(visible_direction("buy",[turn],75),"buy")
        self.assertEqual(visible_direction("buy",[turn],80),"sell")

    def test_original_market_uses_two_action_clocks_and_one_warmup(self):
        for key in (G15,G5,DUAL):
            for sc in SCENARIOS:
                job=Job(20,sc,4255610000,key)
                env=environment(job)
                try:
                    st,ex=env.agents["strategic_agent"],env.agents["rl_agent"]
                    self.assertEqual((st.market_order_volume,st.limit_order_volume,st.time_delta,st.start_time),(1,2,3,-15))
                    self.assertEqual((ex.start_time,ex.time_delta,ex.terminal_time),(0,CLOCK[key],150))
                    self.assertEqual(job.plan.effective_times,SCENARIOS[sc])
                finally:
                    env.close()


def market_log():
    stamps=[-15,-5,-1,0,2,4]
    best_bid=[1000.,1001.,1002.,1002.,1002.,1003.]
    best_ask=[1002.,1003.,1004.,1004.,1004.,1005.]
    return SimpleNamespace(time_stamps=stamps,best_bid_prices=best_bid,best_ask_prices=best_ask,
        bid_volumes=[np.array([2.,3.,4.,1.,0.])],ask_volumes=[np.array([1.,2.,3.,0.,0.])],
        market_buy=[3,0,0,1,0,3],market_sell=[0,0,3,0,0,0])


class TestReadOnlyObservation(unittest.TestCase):
    def test_compact_market_only_observation_retains_native_values_and_no_mutation(self):
        log=market_log()
        bid=log.bid_volumes[-1].tobytes()
        ask=log.ask_volumes[-1].tobytes()
        actual=compact_observation(log,1003.,5,20,20)
        np.testing.assert_array_equal(actual,np.array((5/150,1,1,.1,.25,.1),dtype=np.float32))
        np.testing.assert_array_equal(actual,compact_observation(log,1003.,5,20,20))
        # At native reset there is no account reference before the actual getter.
        for name in ("time_stamps","best_bid_prices","best_ask_prices","market_buy","market_sell"):
            setattr(log,name,getattr(log,name)[:4])
        self.assertEqual(compact_observation(log,None,0,20,20)[5],0.)
        self.assertEqual(log.bid_volumes[-1].tobytes(),bid)
        self.assertEqual(log.ask_volumes[-1].tobytes(),ask)

    def test_reject_future_native_history(self):
        x=market_log()
        x.time_stamps[-1]=6
        with self.assertRaises(RuntimeError):
            compact_observation(x,1003.,5,20,20)

    def test_compact_history_matches_original_frozen_feature_order_and_windows(self):
        native=frozen5.History(20)
        compact=CompactHistory(20)
        for i in range(9):
            row=np.zeros(67,dtype=np.float32)
            row[0],row[1],row[-4],row[-1],row[5],row[3]=i/30,.5,i/10,i/50,0.3,-i/30
            f,g=native.observe(row),compact.observe(compact_from_native(row))
            self.assertEqual(set(f),set(g))
            for window in f:
                self.assertEqual(f[window].tobytes(),g[window].tobytes())

    def test_frozen_binary_mapping(self):
        self.assertEqual(nominate(.5),"F")
        self.assertEqual(nominate(np.nextafter(.5,0.)),"A")
        self.assertEqual(nominate(1.),"F")
        self.assertEqual(nominate(0.),"A")


if __name__=="__main__":
    unittest.main()

