"""Native simulator tests for non-intrusive pressure diagnostics. No training."""
from __future__ import annotations

import argparse
import copy
import csv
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
import numpy as np
import torch
import diagnose_pressure_regimes as d

OUTPUT=None


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.inputs=d.load_inputs();cls.parity=None

    def test_inactive_native_seven_dimensional_action(self):
        self.assertEqual(d.INACTIVE.shape,(7,));self.assertEqual(d.INACTIVE[-1],1.)
        self.assertEqual(d.INACTIVE[:-1].sum(),0.)
        np.testing.assert_array_equal(d.policy_action('inactive',None,20),d.INACTIVE)
        action=d.policy_action('twap',None,20);self.assertAlmostEqual(action[0],.1);self.assertAlmostEqual(action[-1],.9)

    def test_scenario_config_and_paired_strategic_seeds(self):
        self.assertEqual(len(d.SCENARIOS),5)
        self.assertEqual([s[2] for s in d.SCENARIOS[-3:]],[None,'buy','sell'])
        self.assertEqual(vars(d.SETTINGS),dict(num_lots=20,terminal_time=150,time_delta=15,drop_feature=None))
        blocks=d.seed_blocks((320000000,330000000,340000000));self.assertEqual(blocks['strategic']['capacity'],10000)
        with self.assertRaises(ValueError):d.seed_blocks((320000000,320000001,340000000))
        with self.assertRaises(ValueError):d.seed_blocks((280000000,330000000,340000000))

    def test_buy_sell_conventions_and_agent_attribution(self):
        events=[dict(agent_id='noise_agent',direction='buy',time=0.,volume=4.,filled_volume=3.),
                dict(agent_id='strategic_agent',direction='sell',time=1.,volume=2.,filled_volume=2.),
                dict(agent_id='rl_agent',direction='sell',time=2.,volume=20.,filled_volume=20.)]
        w=d.flow_window(events,2.)
        self.assertEqual(w['external_buy_requested'],4);self.assertEqual(w['external_sell_requested'],2)
        self.assertAlmostEqual(w['external_mof_requested'],1/3)
        self.assertAlmostEqual(w['total_mof_requested'],(4-22)/26)
        self.assertAlmostEqual(w['external_mof_executed'],(3-2)/5)
        self.assertEqual(w['rl_agent_sell_count'],1)

    def test_generator_formula_spread_damping_noise_and_copying(self):
        bid=np.array([0.,4.,2.]);ask=np.array([0.,2.,1.]);weights=np.exp(-.65*np.arange(3))
        lob=SimpleNamespace(data=SimpleNamespace(best_bid_prices=[1000.],best_ask_prices=[1002.],bid_volumes=[bid],ask_volumes=[ask]))
        agent=SimpleNamespace(damping_weights=weights,start_imbalance_at_best=True,imbalance_factor=2.,imbalance_reaction=True,
            market_intensity=.1237,cancel_intensities=np.ones(3)*.1,limit_intensities=np.ones(3),damping_factor=.65)
        before=(bid.copy(),ask.copy())
        out=d.generator_pressure(agent,lob);self.assertAlmostEqual(out['imbalance'],1/3)
        self.assertAlmostEqual(out['q_lambda'],out['imbalance']/(1+abs(out['imbalance'])))
        self.assertAlmostEqual(out['lambda_buy'],.1237*(1+2/3));self.assertEqual(out['lambda_sell'],.1237)
        np.testing.assert_array_equal(bid,before[0]);np.testing.assert_array_equal(ask,before[1])
        agent.imbalance_reaction=False;self.assertEqual(d.generator_pressure(agent,lob)['q_lambda'],0.)

    def test_sign_transitions_runs_and_censoring(self):
        out=d.transitions_and_runs([1,1,0,-1,-1,1],[0,15,30,45,60,75],90)
        self.assertEqual(out['sign_changes_including_neutral'],3)
        self.assertEqual(out['direct_sign_reversals'],1);self.assertEqual(out['nonzero_sign_reversals'],2)
        self.assertEqual([r['duration_seconds'] for r in out['runs']],[30.,15.,30.,15.])
        self.assertTrue(out['runs'][0]['left_censored']);self.assertTrue(out['runs'][-1]['right_censored'])

    def test_early_termination_missing_windows_not_zero(self):
        rows=[dict(time=0.,legacy_pressure=1.,forward_seconds=15.,next_mid_change=.5),
              dict(time=15.,legacy_pressure=-1.,forward_seconds=5.,next_mid_change=0.)]
        result=dict(scenario='fake',market='flow',seed=1980000000,policy='fake',forced_direction=None,direction=None,reward=0.,termination_time=20.,decisions=rows)
        m=d.episode_metrics(result,'legacy_pressure')
        self.assertFalse(m['complete_horizon']);self.assertEqual(m['valid_samples'],2)
        self.assertEqual(m['cumulative_pressure'],10.);self.assertEqual(m['future_matching_fraction'],0.)
        self.assertIsNone(m['autocorrelation']['1']);self.assertIsNone(m['forward_midprice_correlation'])
        result['decisions'][1]['legacy_pressure']=None;m=d.episode_metrics(result,'legacy_pressure')
        self.assertEqual(m['missing_samples'],1);self.assertIsNone(m['cumulative_pressure'])

    def test_summary_reproducible_and_constant_correlations_are_null(self):
        self.assertEqual(d.distribution([1,2,3]),d.distribution([1,2,3]))
        self.assertIsNone(d.correlation([1,1,1],[1,2,3]));self.assertEqual(d.distribution([])['n'],0)
        self.assertEqual(d.digest(dict(a=np.array([1.,2.]))),d.digest(dict(a=np.array([1.,2.]))))
        self.assertEqual(d.safe(dict(count=np.array(512000))),dict(count=512000))

    def test_first_divergence_not_suppressed(self):
        self.assertEqual(d.first_difference(dict(obs=['a']),dict(obs=['b'])),'signature/obs/0')
        self.assertIsNone(d.first_difference(dict(a=1),dict(a=1)))

    def test_cross_market_flow_checkpoint_guard(self):
        with self.assertRaisesRegex(ValueError,'Flow-trained experts'):
            d.rollout(self.inputs,'invalid','noise',1980000000,policy='G')

    def test_native_baseline_instrumented_parity_all_five_scenarios(self):
        before=d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        result=d.parity_suite(self.inputs)
        after=d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        self.assertEqual(before,after);self.assertTrue(result['passed']);self.assertEqual(len(result['cases']),5)
        for case in result['cases']:
            self.assertEqual(case['baseline'],case['instrumented'])
            self.assertEqual(case['instrumented']['observation_calls'],11)
            self.assertEqual(case['instrumented']['terminal_inventory'],0.)
            self.assertEqual(case['instrumented']['terminal_time'],150.)
            self.assertEqual(case['instrumented']['market_counts']['rl_agent'],dict(bid=1,ask=0))
        d.write_json(OUTPUT/'native_parity.json',result)

    def test_native_strategic_driver_and_pressure_are_separate(self):
        result=d.rollout(self.inputs,'strategic_forced_buy','strategic',1950000010,'buy')
        self.assertEqual(result['direction'],'buy')
        strategic=[e for e in result['events'] if e['agent_id']=='strategic_agent']
        self.assertTrue(strategic);self.assertTrue(all(e['direction']=='buy' and e['side']=='ask' for e in strategic))
        self.assertTrue(all(row['rl_agent_sell_requested']==0 for row in result['decisions']))
        self.assertEqual(result['terminal_snapshot']['rl_agent_sell_requested'],20.)
        self.assertIsNotNone(result['terminal_pre_liquidation'])
        self.assertTrue(all(event['native_lambda_buy']==event['lambda_buy'] for event in result['generator_events'] if event['available']))

    def test_seed_collision_fails_before_any_rollout_or_output(self):
        output=OUTPUT/'must_not_exist'
        args=SimpleNamespace(output_dir=output,noise_seed_start=1900000000,flow_seed_start=1910000000,strategic_seed_start=1920000000,
            run_interaction=False,reference_dir=None,smoke_test=True)
        with patch.object(d,'load_inputs',return_value=self.inputs),patch.object(d,'preflight',side_effect=ValueError('collision')), \
             patch.object(d,'parity_suite') as parity,redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'collision'):d.execute(args)
            parity.assert_not_called()
        self.assertFalse(output.exists())

    def test_native_cpu_smoke_outputs(self):
        output=OUTPUT/'smoke'
        argv=['diagnose','--smoke-test','--noise-seed-start','1960000000','--flow-seed-start','1970000000',
              '--strategic-seed-start','1980000000','--output-dir',str(output)]
        log=io.StringIO()
        with patch.object(sys,'argv',argv),redirect_stdout(log):
            summary=d.execute(d.parse_args())
        with (OUTPUT/'smoke.log').open('x') as stream:stream.write(log.getvalue())
        self.assertEqual(set(summary['scenarios']),{s[0] for s in d.SCENARIOS})
        self.assertTrue(all(v['episodes']==2 for v in summary['scenarios'].values()))
        complete=d.read_json(output/'complete.json');self.assertTrue(complete['passed']);self.assertEqual(complete['episodes'],10)
        self.assertFalse(complete['interaction_run'])
        with (output/'decision_signals.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),110);self.assertEqual(sum(r['row_kind']=='decision' for r in rows),100)
        with (output/'episode_metrics.csv').open(newline='') as stream:metrics=list(csv.DictReader(stream))
        self.assertEqual(len(metrics),70)
        for metric in metrics:self.assertEqual(metric['valid_samples'],'10')
        self.assertTrue((output/'pressure_diagnostic_report.md').is_file())
        d.t.original.check_unchanged(self.inputs.hashes)

    def test_z_preexisting_artifacts_unchanged(self):
        before=d.read_json(OUTPUT.parent/'immutable_before.json')
        for record in before['files']:
            self.assertEqual(d.t.hash_file(ROOT/record['path']),record['sha256'],record['path'])


def main():
    global OUTPUT
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();OUTPUT=args.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticTests))
    d.write_json(OUTPUT/'test_report.json',dict(audit_schema='pressure_diagnostic_test_report',tests_run=result.testsRun,passed=result.wasSuccessful(),
        failures=[dict(test=str(test),detail=message) for test,message in result.errors+result.failures],
        expert_training_run=False,bo_run=False,reference250_run=False,interaction_run=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
