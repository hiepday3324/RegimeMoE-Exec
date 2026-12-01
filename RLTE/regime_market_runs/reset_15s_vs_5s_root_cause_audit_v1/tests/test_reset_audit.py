
"""Audit fixtures and independent read-back checks; this test file never initializes a market."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from analyze_reset_probes import physical_window
from audit_reset_io import DIAG, MANIFESTS, TABLES, read, sha
from reset_static_models import classify, metrics


class ResetAuditTests(unittest.TestCase):
    def test_auc_orientation_and_ties(self):
        observed = np.array([0,1,0,1])
        m,bins = metrics(observed,np.array([.2,.2,.4,.8]))
        self.assertEqual(m["auc"],.625)
        self.assertEqual(m["accuracy"],.75)
        self.assertEqual(len(bins),10)
        self.assertEqual(sum(r["seeds"] for r in bins),4)

    def test_binary_accuracy_is_separate_from_ternary_routing(self):
        exact=np.array([.2,np.nextafter(.2,1),.5,np.nextafter(.6,0),.6])
        self.assertEqual(classify(exact).tolist(),["A","G","G","G","F"])
        m,_=metrics([False,False,True,False,True],exact)
        self.assertEqual(m["correct_specialist"],2)
        self.assertEqual(m["wrong_specialist"],0)
        self.assertEqual(m["abstain"],3)
        self.assertEqual(m["sell_as_buy"],1)

    def test_native_window_uses_native_times_and_first_on_or_after_start(self):
        hist=dict(time_stamps=[-15,-9,-6,-5,-3,-1.5],
                  best_bid_prices=[100,101,102,103,104,105],best_ask_prices=[101,102,103,104,105,106],
                  market_buy=[1,2,3,3,1,0],market_sell=[0,0,0,0,0,2],
                  limit_buy=[0]*6,limit_sell=[0]*6,cancellation_limit_sell=[0,0,1,3,0,0],
                  cancellation_limit_buy=[0,0,1,0,1,0])
        long,first,last=physical_window(hist,15)
        short,begin,tail=physical_window(hist,5)
        self.assertEqual((first,last,begin,tail),(-15,-1.5,-5,-1.5))
        self.assertTrue(np.array_equal(long,np.asarray([8/12,0,1/3,.5],np.float32)))
        self.assertTrue(np.array_equal(short,np.asarray([2/6,0,.5,.2],np.float32)))

    def test_independent_four_way_state_coverage(self):
        source=read(MANIFESTS/"matched_seed_manifest.json")
        recorded={int(x["seed"]):str(x["inventory"]) for x in source["records"]}
        f=TABLES/"reset_native_state_comparison.csv"
        seen={}
        with f.open(encoding="utf-8",newline="") as stream:
            for r in csv.DictReader(stream):
                seed=int(r["seed"])
                k=(r["baseline"],r["candidate"])
                self.assertEqual(r["inventory"],recorded[seed])
                self.assertEqual(r["same_market_state"],"True")
                self.assertEqual(r["native_time"],"0")
                self.assertEqual(r["elapsed_from_initial_book_seconds"],"15")
                self.assertEqual(r["active_order_lots"],"0")
                self.assertEqual(r["remaining_lots"],r["inventory"])
                self.assertNotIn(k,seen.setdefault(seed,set()))
                seen[seed].add(k)
                outside={int(a) for a in r["mismatched_observation_indices"].split("|") if a}
                if k in (("stationary15","dynamic15"),("stationary5","dynamic5")):
                    self.assertEqual(r["observation_bits_equal"],"True")
                    self.assertFalse(outside)
                else:
                    start=63 if r["inventory"]=="20" else 143
                    self.assertTrue(outside <= set(range(start,start+4)))
        self.assertEqual(set(seen),set(recorded))
        self.assertEqual(len(seen),512)
        self.assertTrue(all(len(v)==4 for v in seen.values()))

    def test_frozen_probability_bridges_and_outputs(self):
        state=read(DIAG/"root_cause_evidence.json")
        for name,digest in state["tables_sha256"].items():
            self.assertEqual(sha(TABLES/name),digest)
        no_hist=0
        with (TABLES/"probability_divergence.csv").open(encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                self.assertAlmostEqual(float(r["mof_probability_component"])+float(r["drift_probability_component"]),
                                       float(r["probability_difference"]),places=14)
                self.assertEqual(float(r["cumulative_logit_component"]),0)
                no_hist+=1
        self.assertEqual(no_hist,1024)
        scope=read(DIAG/"probe_complete.json")
        self.assertEqual(scope["native_reset_only_initializations"],2048)
        self.assertEqual(scope["execution_agent_orders"],0)
        self.assertEqual(scope["execution_agent_steps"],0)
        self.assertEqual(scope["new_native_episodes"],0)


if __name__=="__main__":
    unittest.main(verbosity=2)
