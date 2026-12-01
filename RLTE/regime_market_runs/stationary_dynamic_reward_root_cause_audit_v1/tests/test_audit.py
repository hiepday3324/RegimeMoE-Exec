"""Isolated semantic and timing gates for the stationary–dynamic diagnostic."""
from copy import copy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from audit_io import CONDITIONS, EFFECTS, REVERSAL
from audit_native import Job, environment, project, window
from audit_data import ticks
from oracle_policy import Oracle


def fixture():
    return SimpleNamespace(time_stamps=[-15,-10,-5,-2,0],
        best_bid_prices=[1000.,1001.,1004.,1003.,1002.],
        best_ask_prices=[1002.,1003.,1006.,1005.,1004.],
        market_buy=[4,0,1,0,0],market_sell=[0,0,0,0,3],
        limit_buy=[0,5,1,0,0],limit_sell=[0,0,1,1,0],
        cancellation_limit_buy=[0,0,0,0,2],cancellation_limit_sell=[3,0,0,0,0])


class TestCausalExpertObservation(unittest.TestCase):
    def test_windows_exact_for_each_feature(self):
        x=fixture()
        np.testing.assert_array_equal(window(x,0,5),np.array([-.5,-1/3,-1.,-.2],dtype="f4"))
        np.testing.assert_array_equal(window(x,0,15),np.array([.25,.5,.2,.2],dtype="f4"))

    def test_projection_copies_and_changes_only_four_clock_coordinates(self):
        native=np.arange(67,dtype="f4")
        before=native.tobytes()
        x=fixture()
        data=copy(x.__dict__)
        out=project(x,0,native,15)
        self.assertFalse(np.shares_memory(native,out))
        self.assertEqual(before,native.tobytes())
        self.assertEqual(data,x.__dict__)
        self.assertEqual(out[:-4].tobytes(),native[:-4].tobytes())

    def test_future_data_or_missing_history_cannot_enter_input(self):
        x=fixture()
        with self.assertRaises(RuntimeError):
            window(x,-1,15)
        with self.assertRaises(RuntimeError):
            window(x,0,30)

    def test_empty_flow_falls_back_to_zero_like_native(self):
        x=fixture()
        x.market_buy=x.market_sell=[0]*5
        self.assertEqual(window(x,0,15)[0],0)


class TestConditionsAndAccounting(unittest.TestCase):
    def test_market_unchanged_adapters_do_not_change_clock(self):
        self.assertEqual(CONDITIONS["E5"][:2],CONDITIONS["E2"][:2])
        self.assertEqual(CONDITIONS["E6"][:2],CONDITIONS["E4"][:2])
        for name in CONDITIONS:
            job=Job(20,name,4255510000,"G")
            env=environment(job)
            try:
                self.assertEqual(env.agents["rl_agent"].time_delta,CONDITIONS[name][0])
                self.assertEqual(env.agents["strategic_agent"].start_time,-15)
                self.assertEqual(env.agents["initial_agent"].start_time,-15)
                self.assertEqual(env.agents["noise_agent"].start_time,-15)
                self.assertEqual(env.agents["rl_agent"].start_time,0)
                self.assertEqual(job.plan.effective_times,(REVERSAL,) if CONDITIONS[name][1] else ())
            finally:
                env.close()

    def test_reversal_is_not_in_the_label_of_the_equal_time_decision(self):
        from native5 import visible_direction
        event=dict(effective_strategic_event_time=75,direction_before="buy",direction_after="sell")
        self.assertEqual(visible_direction("buy",[event],75),"buy")
        self.assertEqual(visible_direction("buy",[event],80),"sell")

    def test_oracle_immediate_uses_only_current_regime(self):
        oracle=Oracle(1)
        for state,expert in (("buy","F"),("sell","A"),("sell","A"),("buy","F")):
            result=oracle.decide(state)
            self.assertEqual(result["selected_expert"],expert)
            self.assertIsNone(result["pending_expert"])
            self.assertEqual(result["pending_count"],0)

    def test_factorial_bridge_in_native_integer_tick_lots(self):
        y=ticks(np.array([3/60, -11/60, -35/60,4/60,15/60,-19/60]),60)
        effect=lambda tag: y @ np.asarray(EFFECTS[tag],dtype=int)
        self.assertEqual(effect("E4−E1"),effect("E2−E1")+effect("E4−E2"))
        self.assertEqual(effect("E4−E1"),effect("E3−E1")+effect("E4−E3"))
        self.assertEqual(effect("interaction"),effect("E4−E3")-effect("E2−E1"))


if __name__=="__main__":
    unittest.main()

