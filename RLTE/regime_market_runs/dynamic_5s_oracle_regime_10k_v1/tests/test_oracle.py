
"""Unit-level tests for the two rules and the pre-action label boundary."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from oracle_policy import NativeLabels, Oracle


class OracleTests(unittest.TestCase):
    def test_initial_buy(self):
        for confirmations in (1,2):
            self.assertEqual(Oracle(confirmations).decide("buy")["selected_expert"],"F")

    def test_initial_sell(self):
        for confirmations in (1,2):
            self.assertEqual(Oracle(confirmations).decide("sell")["selected_expert"],"A")

    def test_immediate_buy_to_sell(self):
        o=Oracle(1)
        self.assertEqual([o.decide(x)["selected_expert"] for x in ("buy","sell")],["F","A"])

    def test_immediate_sell_to_buy(self):
        o=Oracle(1)
        self.assertEqual([o.decide(x)["selected_expert"] for x in ("sell","buy")],["A","F"])

    def test_hysteresis(self):
        o=Oracle(2)
        self.assertEqual([o.decide(x)["selected_expert"] for x in ("buy","sell","sell","buy","buy")],
                         ["F","F","A","A","F"])

    def test_interrupted_confirmation(self):
        o=Oracle(2)
        route=[o.decide(x) for x in ("buy","sell","buy","sell","sell")]
        self.assertEqual([x["pending_count"] for x in route],[0,1,0,1,0])

    def test_no_reversal(self):
        o=Oracle(2)
        self.assertTrue(all(o.decide("buy")["pending_count"]==0 for _ in range(30)))

    def test_no_cross_episode_state(self):
        one=Oracle(2)
        one.decide("buy")
        one.decide("sell")
        self.assertEqual(Oracle(2).decide("sell")["selected_expert"],"A")

    def test_no_anticipation(self):
        prefix=("sell","buy","buy","sell")
        outputs=[]
        for suffix in (("sell","sell"),("buy","sell","buy")):
            o=Oracle(2)
            outputs.append([o.decide(x) for x in prefix+suffix][:len(prefix)])
        self.assertEqual(*outputs)

    def test_label_channel_does_not_pass_trading_metadata(self):
        class Pool:
            def exchange(self,command,entries):
                return entries
        obs=object()
        bridge=NativeLabels(Pool(),[0])
        for future, reward in (([5],1e10),([120],-1e10)):
            bridge.exchange("start",[(0,dict(observation=obs,current_true_regime_label="buy",
                                         future_reversals=future,terminal_reward=reward))])
            self.assertEqual(Oracle(1).decide(bridge.consume(0,obs))["selected_expert"],"F")
        self.assertFalse(bridge.pending)

    def test_termination_has_no_action_label(self):
        class Pool:
            def exchange(self,command,entries):
                return entries
        bridge=NativeLabels(Pool(),[0])
        bridge.exchange("step",[(0,{"terminal_inventory":0},0.,0.,5.,True)])
        self.assertFalse(bridge.pending)

    def test_swapped_observation_detected(self):
        class Pool:
            def exchange(self,command,entries):
                return entries
        bridge=NativeLabels(Pool(),[0])
        bridge.exchange("start",[(0,dict(observation=object(),current_true_regime_label="buy"))])
        with self.assertRaisesRegex(RuntimeError,"Mismatched"):
            bridge.consume(0,object())


if __name__=="__main__":
    unittest.main(verbosity=2)
