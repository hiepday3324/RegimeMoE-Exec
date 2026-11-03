"""CPU/native verification for the standalone BUY/SELL environment audit."""
from __future__ import annotations
import argparse
import copy
import importlib.util
import io
import json
import random
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('strategic_regime_audit',ROOT/'diagnostics/audit_strategic_regimes.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
import numpy as np
import torch
OUTPUT=None


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.base=a.d.t.v6.load_backend(ROOT)
        plan=dict(a.blocks(True),parity=dict(start=2320000000,capacity=1000))
        # Functional replay is restricted to this new verification owner.
        report=a.d.history.audit_seed_history([ROOT],plan,exclude=[OUTPUT.parent])
        a.d.history.require_clean_audit(report)
        a.write_new(OUTPUT/'private_seed_preflight.json',report)

    def test_01_seeds_and_fixed_policy(self):
        a.check_blocks(a.blocks());bad=a.blocks();bad['controlled']=bad['natural']
        with self.assertRaises(ValueError):a.check_blocks(bad)
        np.testing.assert_array_equal(a.d.INACTIVE,[0,0,0,0,0,0,1])
        self.assertEqual(vars(a.SETTINGS),dict(num_lots=20,terminal_time=150,time_delta=15,drop_feature=None))

    def test_02_bootstrap_episode_pairing_and_effects(self):
        x=np.arange(20,dtype=float);r=a.bootstrap(x+2,x,True,500)
        self.assertEqual((r['ci_low'],r['ci_high'],r['mean_difference']),(2.,2.,2.))
        with self.assertRaises(ValueError):a.bootstrap(x,x[:-1],True,100)
        self.assertEqual(a.bootstrap(x,x,False,100),a.bootstrap(x,x,False,100))

    def test_03_auc_orientation_and_ties(self):
        self.assertEqual(a.auc([2,3],[0,1]),1.)
        self.assertEqual(a.auc([-2,-3],[0,1]),0.)
        self.assertEqual(a.auc([0,0],[0,0]),.5)
        self.assertEqual(a.discrimination([0,0],[0,0],False,20)['sign_balanced_accuracy'],.5)

    def test_04_native_instrumentation_parity_no_extra_rng_observations(self):
        before=a.d.digest(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))
        report=a.parity_suite(self.base)
        after=a.d.digest(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state()))
        self.assertEqual(before,after);self.assertTrue(report['passed'])
        for case in report['cases']:
            self.assertEqual(case['baseline'],case['instrumented'])
            self.assertEqual(case['instrumented']['observation_calls'],11)
        a.write_new(OUTPUT/'native_parity.json',report)

    def test_05_direction_vs_forcing_rng_and_agent_attribution(self):
        seed=2320000010
        natural=a.finish_episode(a.prepare_episode(self.base,seed,None),self.base,'verification')
        forced=a.finish_episode(a.prepare_episode(self.base,seed,natural['direction']),self.base,'verification')
        self.assertEqual(natural['signature']['observations'],forced['signature']['observations'])
        self.assertEqual(natural['signature']['event_logs'],forced['signature']['event_logs'])
        self.assertEqual(natural['reward'],forced['reward'])
        self.assertNotEqual(natural['reset_rng']['strategic_agent'],forced['reset_rng']['strategic_agent'])
        for row in natural['decisions']:
            self.assertEqual(row['rl_agent_buy_requested'],0);self.assertEqual(row['rl_agent_sell_requested'],0)
            self.assertEqual(row['mof_external'],row['mof_total'])
            self.assertAlmostEqual(row['obi'],row['physical_obi5'],places=6)
            self.assertAlmostEqual(row['native_mof'],row['mof_total'],places=6)
        self.assertEqual(natural['episode']['passive_fill_share'],0)
        self.assertAlmostEqual(natural['episode']['reward'],natural['episode']['rl_sell_vwap']-natural['episode']['reference_bid_start'])
        orders=[e for e in natural['events'] if e['agent_id']=='strategic_agent']
        self.assertTrue(all(e['direction']==natural['direction'] for e in orders))

    def test_06_physical_inspection_does_not_mutate_book_or_logs(self):
        p=a.prepare_episode(self.base,2320000011,None)
        before=a.d.digest({k:v for k,v in vars(p.env.lob.data).items() if k!='orders'});rng=a.rng_states(p.env)
        a.book(p.env);a.book(p.env)
        self.assertEqual(before,a.d.digest({k:v for k,v in vars(p.env.lob.data).items() if k!='orders'}))
        self.assertEqual(rng,a.rng_states(p.env));p.env.close()

    def test_07_no_model_loading_or_training_inside_trajectory(self):
        with patch.object(torch,'load',side_effect=AssertionError('model/checkpoint load forbidden')):
            result=a.finish_episode(a.prepare_episode(self.base,2320000012,'sell'),self.base,'verification')
        self.assertEqual(result['direction'],'sell');self.assertEqual(result['terminal_inventory'],0)

    def test_08_preflight_failure_before_output(self):
        target=OUTPUT/'blocked'
        args=SimpleNamespace(output_dir=target,smoke_test=True)
        with patch.object(a,'preflight',side_effect=ValueError('collision')),patch.object(a,'parity_suite') as parity:
            with redirect_stdout(io.StringIO()),self.assertRaisesRegex(ValueError,'collision'):a.execute(args)
            parity.assert_not_called()
        self.assertFalse(target.exists())

    def test_09_native_cpu_smoke_complete_outputs(self):
        target=OUTPUT/'smoke'
        args=SimpleNamespace(output_dir=target,smoke_test=True,pilot_per_direction=2,max_per_direction=2,
                             runtime_budget_seconds=1200,bootstrap_replicates=100)
        log=io.StringIO()
        with redirect_stdout(log):a.execute(args)
        with (OUTPUT/'smoke.log').open('x') as stream:stream.write(log.getvalue())
        record=a.d.read_json(target/'complete.json')
        self.assertTrue(record['passed']);self.assertEqual(record['trajectories'],8)
        self.assertEqual(record['natural_per_direction'],dict(buy=2,sell=2))
        import csv
        with (target/'market_events.csv').open() as stream:events=list(csv.DictReader(stream))
        self.assertTrue(all(e['direction'] in ('buy','sell') and e['native_strategic_direction'] in ('buy','sell') for e in events))
        self.assertIn('limit_order_book/limit_order_book.py',a.d.read_json(target/'experiment_config.json')['source']['source_sha256'])
        a.finalize_report(target,'PARTIAL','Functional smoke only; sample size cannot support research conclusions.',
            {'Q'+str(i):'Functional export check; no inferential conclusion from N=2.' for i in range(1,9)},
            'Chưa kết luận nghiên cứu từ functional smoke.')
        for name in ('experiment_config.json','seed_manifest.json','episode_metrics.csv','decision_metrics.csv',
                     'statistical_comparison.csv','STRATEGIC_REGIME_AUDIT.md','plots/episode_distributions.png','plots/decision_time_signals.png'):
            self.assertTrue((target/name).is_file(),name)

    def test_10_all_original_artifacts_unchanged(self):
        baseline=a.d.read_json(OUTPUT.parent/'immutable_before.json')
        for item in baseline['files']:
            self.assertEqual(a.d.t.hash_file(ROOT/item['path']),item['sha256'],item['path'])


def main():
    global OUTPUT
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();OUTPUT=args.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    report=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    a.write_new(OUTPUT/'test_report.json',dict(audit_schema='strategic_regime_audit_tests',tests_run=report.testsRun,passed=report.wasSuccessful(),
        failures=[dict(test=str(t),detail=m) for t,m in report.errors+report.failures],model_training=False,BO=False))
    if not report.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
