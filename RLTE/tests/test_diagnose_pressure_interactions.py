"""Native tests for the separate immutable-source policy interaction adapter."""
from __future__ import annotations
import argparse
import copy
import csv
import io
import itertools
import json
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import diagnose_pressure_interactions as x

OUTPUT=None


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.inputs=x.d.load_inputs()
        cls.frozen=x.frozen_loader.load_frozen(x.frozen_loader.DEFAULT_TRAIN,'cpu')

    def test_strict_frozen_checkpoint_updates_and_normalizer(self):
        self.assertEqual({k:v['selected_update'] for k,v in self.frozen.provenance.items()},
                         dict(generalist=400,favorable=280,adverse=200))
        x.frozen_loader.guard(self.frozen.model,self.frozen.identity,self.frozen.hashes)
        self.assertFalse(any(p.requires_grad for p in self.frozen.model.parameters()))

    def test_rounding_ties_sequential_caps_and_inactive_leftovers(self):
        self.assertEqual(x.native_targets([.025,.025,.025,.025,.025,.025,.85],20),[0,0,0,0,0,0,20])
        self.assertEqual(x.native_targets([.5,.5,0,0,0,0,0],3),[2,1,0,0,0,0,0])
        self.assertEqual(x.native_targets([.1,.1,.1,.1,.1,.1,.4],3),[0,0,0,0,0,0,3])
        with self.assertRaises(ValueError):x.native_targets([1,0],20)

    def test_same_state_query_does_not_use_rng_or_mutate_observation(self):
        env=self.inputs.base.environment(x.d.SETTINGS,'flow',1940000012,None)
        obs,info=env.reset();saved=obs.copy()
        before=x.d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        a=x.queries(self.frozen.model,obs,info['volume']);b=x.queries(self.frozen.model,obs,info['volume'])
        after=x.d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        self.assertEqual(before,after);self.assertEqual(a,b)
        np.testing.assert_array_equal(obs,saved)
        self.assertEqual(set(a),set(x.NAMES))
        env.close()

    def test_native_active_parity_all_policies_and_markets(self):
        before=x.d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        result=x.parity(self.inputs,self.frozen)
        after=x.d.digest(dict(numpy=np.random.get_state(),python=random.getstate(),torch=torch.get_rng_state()))
        self.assertEqual(before,after)
        self.assertTrue(result['passed']);self.assertEqual(len(result['cases']),5)
        for case in result['cases']:
            self.assertEqual(case['baseline'],case['instrumented'])
            self.assertEqual(case['instrumented']['observation_calls'],case['instrumented']['observation_count'])
            self.assertEqual(case['instrumented']['terminal_inventory'],0.)
        x.d.write_json(OUTPUT/'native_parity.json',result)

    def test_native_fill_reward_targets_and_observation_capture(self):
        r=x.interaction_rollout(self.inputs,'flow_native','flow',1940000013,'G',self.frozen.model)
        self.assertEqual(r['passive_lots']+r['aggressive_lots'],20)
        self.assertEqual(sum(f['lots'] for f in r['fill_trace']),20)
        self.assertAlmostEqual(sum(f['native_reward'] for f in r['fill_trace']),r['reward'])
        self.assertEqual(len(r['action_trace']),len(r['decisions']))
        for a in r['action_trace']:
            self.assertEqual(a['native_targets'],a['predicted_targets'])
            self.assertEqual(sum(a['native_targets']),a['inventory_before'])
            self.assertEqual(a['action'],a['counterqueries']['G']['action'])
        for fill in r['fill_trace']:
            self.assertLessEqual(fill['decision_time'],fill['time'])
        path=OUTPUT/'captured_actions.csv';writer=x.d.TableWriter(path);writer.add(r['action_trace']);writer.close()
        rows=x.read_rows(path)
        self.assertEqual(len(rows),len(r['action_trace']))
        self.assertEqual(json.loads(rows[0]['counterqueries']),r['action_trace'][0]['counterqueries'])

    def test_bootstrap_pairing_reproducibility_and_rng_isolation(self):
        before=x.d.digest(dict(numpy=np.random.get_state(),torch=torch.get_rng_state()))
        a=x.paired_difference({1:1.,2:2.,3:3.},{1:0.,2:1.,3:2.})
        b=x.paired_difference({1:1.,2:2.,3:3.},{1:0.,2:1.,3:2.})
        self.assertEqual(a,b);self.assertEqual(a['ci95'],[1.,1.]);self.assertEqual(a['mean'],1.)
        self.assertEqual(before,x.d.digest(dict(numpy=np.random.get_state(),torch=torch.get_rng_state())))
        with self.assertRaises(ValueError):x.paired_difference({1:1.},{2:1.})

    def test_preflight_collision_before_output_or_rollout(self):
        output=OUTPUT/'collision_must_not_exist'
        with patch.object(x.d,'preflight',side_effect=ValueError('unapproved collision')),patch.object(x,'parity') as parity:
            with self.assertRaisesRegex(ValueError,'unapproved collision'):
                x.execute(type('Args',(),dict(output_dir=output,reference_dir=x.REFERENCE,smoke_test=True))())
            parity.assert_not_called()
        self.assertFalse(output.exists())

    def test_reference_pairing_seed_audit(self):
        cfg=x.d.read_json(x.REFERENCE/'diagnostic_config.json')
        audit=x.d.preflight(self.inputs,cfg['seed_blocks'],x.REFERENCE)
        self.assertTrue(audit['accepted_paired_reference_evidence'])
        self.assertEqual(audit['global_history'],'unverified')
        self.assertTrue(all(not v['overlaps'] for v in audit['candidates'].values()))
        x.d.write_json(OUTPUT/'seed_preflight.json',audit)

    def test_z_all_original_artifacts_unchanged(self):
        before=x.d.read_json(OUTPUT.parent/'immutable_before.json')
        for item in before['files']:
            self.assertEqual(x.d.t.hash_file(ROOT/item['path']),item['sha256'],item['path'])
        x.frozen_loader.guard(self.frozen.model,self.frozen.identity,self.frozen.hashes)


def main():
    global OUTPUT
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();OUTPUT=args.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    results=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InteractionTests))
    x.d.write_json(OUTPUT/'test_report.json',dict(audit_schema='pressure_interaction_tests',tests_run=results.testsRun,
        passed=results.wasSuccessful(),failures=[dict(test=str(test),detail=message) for test,message in results.errors+results.failures],
        training=False,BO=False,reference250_rerun=False))
    if not results.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
