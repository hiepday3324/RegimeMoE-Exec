"""Frozen-router/BO tests. Tiny real Flow20 runs only; no expert training."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import sys
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
import optimize_regime_moe_router as o
import evaluate_regime_moe_router as e

OUTPUT = None


def args_for(path, device='cpu', resume=False, stop=None):
    command = ['router', '--check-pipeline', '--device', device, '--workers', '1', '--output-dir', str(path)]
    if device == 'cuda':
        command += ['--validation-seed-start', '1540000000', '--test-seed-start', '1550000000']
    if resume:
        command += ['--resume']
    if stop is not None:
        command += ['--stop-after-trials', str(stop)]
    with patch.object(sys, 'argv', command):
        return o.parse_args()


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.inputs = o.load_frozen(o.DEFAULT_TRAIN, 'cpu')

    def test_strict_frozen_best_experts_and_original_normalizer(self):
        inputs = self.inputs
        o.guard(inputs.model, inputs.identity, inputs.hashes)
        self.assertEqual(tuple(inputs.model.experts), o.ORDER)
        self.assertTrue(all(inputs.provenance[n]['checkpoint'].endswith('best_checkpoint.pt') for n in ('favorable', 'adverse')))
        self.assertEqual(inputs.provenance['generalist']['selected_update'], 400)
        for name, tensor in inputs.g_info['router_normalizer_state'].items():
            self.assertTrue(torch.equal(tensor.cpu(), inputs.model.normalizer.state_dict()[name].cpu()))
        base = o.v6.load_backend(ROOT)
        with self.assertRaises(ValueError):
            o.t.load_specialist(o.DEFAULT_TRAIN/'adverse/best_checkpoint.pt', inputs.config, 'favorable', 'validation_best', base)

    def test_default_router_exact_native_parity_and_simplex(self):
        model = copy.deepcopy(self.inputs.model)
        base = o.v6.load_backend(ROOT)
        reference = base.RegimeMoE({name: copy.deepcopy(model.experts[name]) for name in o.ORDER}, copy.deepcopy(model.normalizer)).eval()
        x = torch.linspace(-1, 1, 8*67).reshape(8, 67)
        raw = torch.linspace(-.4, .4, 8*3).reshape(8, 3)
        with torch.no_grad():
            actual, details = model(x, raw, deterministic=True)
            expected, oracle = reference(x, raw, deterministic=True)
        self.assertTrue(torch.equal(actual, expected)); self.assertTrue(torch.equal(details['weights'], oracle['weights']))
        self.assertTrue(torch.equal(actual, (details['weights'].unsqueeze(-1)*details['expert_actions']).sum(1)))
        self.assertTrue(bool((actual >= 0).all())); torch.testing.assert_close(actual.sum(1), torch.ones(8), atol=1e-6, rtol=0)
        np.testing.assert_array_equal(model.router.parameter_vector(), [0.,0.,0.,.5,.5,.5,.5,.5,.5])

    def test_no_normalizer_refit(self):
        base = o.v6.load_backend(ROOT)
        with patch.object(base.SignalNormalizer, 'fit', side_effect=AssertionError('must not fit')):
            inputs = o.load_frozen(o.DEFAULT_TRAIN, 'cpu')
        self.assertEqual(inputs.identity['normalizer'], self.inputs.identity['normalizer'])

    def test_seed_blocks_and_analyzed_heldout_rejected(self):
        blocks = o.seed_blocks(300000000, 310000000)
        self.assertEqual(blocks['router_validation']['capacity'], 1000000)
        with self.assertRaises(ValueError):o.seed_blocks(300000000, 300999999)
        with self.assertRaises(ValueError):o.seed_blocks(280000000, 310000000)
        with self.assertRaises(ValueError):o.seed_blocks(300000000, 290000000)

    def test_audit_rejects_reward_and_reservation_evidence(self):
        path = OUTPUT/'collision_fixture';path.mkdir()
        first = 1600000000
        o.write_json(path/'reservation.json', dict(block=dict(start=first, capacity=1000000)))
        o.write_csv(path/'episodes.csv', [dict(seed=first+2, reward=1.)])
        report = o.seed_tools.audit_seed_history([path], dict(test=dict(start=first, capacity=1000000)))
        self.assertEqual({h['evidence_type'] for h in report['candidates']['test']['overlaps']}, {'reserved_configured', 'executed_episode_reward'})
        with self.assertRaises(o.seed_tools.SeedCollisionError):o.seed_tools.require_clean_audit(report)

    def test_final_own_reservation_exception_never_allows_reward_evidence(self):
        owner = OUTPUT/'owner_fixture';owner.mkdir()
        cfg = dict(seed_blocks=o.seed_blocks(1620000000, 1630000000), validation_episodes=4)
        first = cfg['seed_blocks']['final_test']['start']
        hits = [dict(source=str((owner/'run_config.json').resolve()), evidence_type='reserved_configured',
                     seed_start=first, seed_end=first+999999, context='root/config/seed_blocks/final_test')]
        report = dict(candidates=dict(final_test=dict(overlaps=hits.copy())))
        with patch.object(o.seed_tools, 'audit_seed_history', return_value=copy.deepcopy(report)):
            actual = o.audit(self.inputs, {}, owner=owner, owner_config=cfg, phase='final')
            self.assertEqual(len(actual['accepted_same_run_evidence']), 1)
        report['candidates']['final_test']['overlaps'].append(dict(source=str(owner/'unexpected.csv'), evidence_type='executed_episode_reward',
            seed_start=first, seed_end=first, context='reward'))
        with patch.object(o.seed_tools, 'audit_seed_history', return_value=report):
            with self.assertRaises(o.seed_tools.SeedCollisionError):o.audit(self.inputs, {}, owner=owner, owner_config=cfg, phase='final')

    def test_bo_resume_deterministic_including_gp_ei_and_state(self):
        cfg = dict(bo_rng_seed=700000, trials=4, bo_initial_points=2, bo_candidates=16, gp_random_state=0, expected_improvement_xi=.01)
        default = [0.,0.,0.,.5,.5,.5,.5,.5,.5]
        def advance(records, state, count):
            for _ in range(count):
                params, optimizer = o.propose(records, state, cfg, default)
                # Synthetic objective tests optimizer mechanics only, not MoE reward.
                score = -float(np.square(np.asarray(params, dtype=np.float32)-.25).sum())
                records.append(dict(parameters=params, optimizer_state=optimizer, summary=dict(mean_reward=score)))
                state = optimizer['bo_rng_state_after']
            return records, state
        direct, state = advance([], o.initial_rng(cfg), 4)
        split, split_state = advance([], o.initial_rng(cfg), 2)
        restored = o.unseal(json.loads(json.dumps(o.sealed(dict(records=split, state=split_state)))))
        split, split_state = advance(restored['records'], restored['state'], 2)
        self.assertEqual(direct, split); self.assertEqual(state, split_state)
        o.replay_proposals(direct, cfg, default)
        self.assertEqual([r['optimizer_state']['origin'] for r in direct], ['default','warmup','GP_expected_improvement','GP_expected_improvement'])

    def test_reward_statistics_and_seed_pairing_unchanged(self):
        left = [dict(seed=1650000000+i, reward=float(i)) for i in range(4)]
        right = [dict(seed=r['seed'], reward=r['reward']+2) for r in left]
        stats, rows = o.seed_tools.legacy.compare(left, right, 'G', 'MoE_BO', 3, 200)
        self.assertEqual(stats['mean_difference'], 2.); self.assertEqual(stats['paired_bootstrap_ci95'], [2.,2.])
        with self.assertRaises(ValueError):o.seed_tools.legacy.compare(left, right[::-1], 'G', 'MoE_BO', 3, 200)

    def test_weight_distributions_fixed_bins_and_collapse(self):
        rows = [dict(steps=2, t0_regime='favorable', router_decisions=[dict(weights=[.95,.03,.02], normalized_signals=[-2,0,2]),
                  dict(weights=[.1,.8,.1], normalized_signals=[0,2,-2])])]
        summary = e.router_summary(rows)
        self.assertEqual(summary['overall']['collapse']['0.9']['any_expert_fraction'], .5)
        self.assertEqual(summary['by_t0_regime']['favorable']['decisions'], 2)
        self.assertEqual(summary['by_t0_regime']['adverse']['decisions'], 0)
        self.assertEqual(summary['by_instantaneous_G_standardized_signal']['OBI']['<-1']['decisions'], 1)

    def test_flow_only_unconditioned_and_control_parity(self):
        pool = o.v6.CpuMarketPool(ROOT, 20, 1, allowed_market='flow')
        try:
            with self.assertRaises(AssertionError):pool.exchange('start', [(0,'noise',1660000000,None)])
            jobs = [('flow', 1660000000+i, None) for i in range(4)]
            with patch.object(o.v6, 'matches_regime', side_effect=AssertionError('must not filter regimes')):
                rows, summary = o.evaluate_policy(pool, self.inputs, 'G', jobs, 'cpu')
            native = o.t.evaluate_jobs(pool, self.inputs.model.experts['generalist'], jobs, 'cpu')
            self.assertEqual([{k:v for k,v in r.items() if k not in ('t0_pressure','t0_regime','router_decisions')} for r in rows], native)
            self.assertEqual(summary['mean_reward'], o.t.original.reward_summary(native)['mean_reward'])
        finally:pool.close()

    def test_scientific_config_and_resume_payload_corruption_rejected(self):
        self.assertEqual(o.unseal(o.sealed(dict(a=1))), dict(a=1))
        bad = o.sealed(dict(a=1));bad['a']=2
        with self.assertRaises(ValueError):o.unseal(bad)
        cfg = o.settings(args_for(OUTPUT/'unused'), self.inputs)
        self.assertFalse(cfg['test_used_for_selection']); self.assertEqual(cfg['validation_population'], 'unconditioned Flow20; no regime filtering')
        self.assertEqual(cfg['frozen_identity'], self.inputs.identity)

    def test_smoke_cpu_bo_resume_then_final_evaluation(self):
        directory = OUTPUT/'cpu_bo'
        with (OUTPUT/'cpu_stop.log').open('x') as log, redirect_stdout(log):o.run_optimization(args_for(directory, stop=2))
        cfg = o.read_json(directory/'run_config.json')['config']
        records = o.read_records(directory, cfg);self.assertEqual(len(records), 2)
        prior = {str(p): (o.t.hash_file(p), p.stat().st_mtime_ns) for p in directory.glob('trials/trial_*/result.json')}
        prior.update({str(directory/r['episode_csv']): (r['episode_csv_sha256'], (directory/r['episode_csv']).stat().st_mtime_ns) for r in records})
        with (OUTPUT/'cpu_resume.log').open('x') as log, redirect_stdout(log):o.run_optimization(args_for(directory, resume=True))
        for name, value in prior.items():self.assertEqual((o.t.hash_file(name), Path(name).stat().st_mtime_ns), value)
        completed = o.read_records(directory, cfg);self.assertEqual(len(completed), 4)
        o.replay_proposals(completed, cfg, type(self.inputs.model.router)().parameter_vector().tolist())
        self.assertEqual(len(o.read_json(directory/'complete.json')['validation_controls']), 4)
        with (OUTPUT/'cpu_evaluation.log').open('x') as log, redirect_stdout(log):
            report = e.run_evaluation(directory, OUTPUT/'cpu_eval', 'cpu', 1, check_pipeline=True, bootstrap_replicates=200)
        self.check_final(OUTPUT/'cpu_eval', report)
        o.guard(self.inputs.model, self.inputs.identity, self.inputs.hashes)

    def check_final(self, path, report):
        manifest = o.read_json(path/'test_seed_manifest.json')['seeds']
        self.assertEqual(set(report['policies']), {'G','F_best','A_best','MoE_default','MoE_BO'})
        for label in report['policies']:
            with (path/(label+'_episodes.csv')).open(newline='') as stream:rows=list(csv.DictReader(stream))
            self.assertEqual([int(r['seed']) for r in rows], manifest)
            self.assertIn('passive_fill_rate_mean', report['policies'][label])
        for label in ('MoE_default','MoE_BO'):
            self.assertIn('by_t0_regime', report['router_weights'][label])
        self.assertEqual(set(report['comparisons']), {'MoE_BO_minus_'+n for n in ('G','F_best','A_best','MoE_default')})
        self.assertEqual(o.read_json(path/'complete.json')['policy_episode_count'], 20)
        self.assertFalse(report['test_used_for_selection'])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_smoke_cuda_bo_and_final_evaluation(self):
        directory = OUTPUT/'cuda_bo'
        with (OUTPUT/'cuda_bo.log').open('x') as log, redirect_stdout(log):o.run_optimization(args_for(directory, 'cuda'))
        with (OUTPUT/'cuda_evaluation.log').open('x') as log, redirect_stdout(log):
            report=e.run_evaluation(directory, OUTPUT/'cuda_eval', 'cuda', 1, check_pipeline=True, bootstrap_replicates=200)
        self.check_final(OUTPUT/'cuda_eval', report)

    def test_z_all_preexisting_files_unchanged(self):
        before=o.read_json(OUTPUT.parent/'immutable_before.json')
        for record in before['files']:
            self.assertEqual(o.t.hash_file(ROOT/record['path']), record['sha256'], record['path'])


def main():
    global OUTPUT
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();OUTPUT=args.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RouterTests))
    o.write_json(OUTPUT/'test_report.json',dict(audit_schema='router_test_report',tests_run=result.testsRun,passed=result.wasSuccessful(),
        skipped=[str(test) for test,reason in result.skipped], failures=[dict(test=str(test),detail=message) for test,message in result.errors+result.failures],
        expert_training_run=False,full_bo_run=False,full_test_run=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
