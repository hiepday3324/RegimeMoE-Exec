"""Seed provenance, strict loading and tiny CPU/CUDA evaluations; no training."""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from experiments.stationary import evaluate_regime_moe_specialists_v2 as e

OUTPUT = None
FAKE = 1400000000  # Synthetic audit fixtures, separate from every smoke/final block.


def equal(case, a, b):
    if isinstance(a, torch.Tensor):
        case.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        case.assertEqual(set(a), set(b))
        for key in a:
            equal(case, a[key], b[key])
    elif isinstance(a, (tuple, list)):
        case.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            equal(case, x, y)
    else:
        case.assertEqual(a, b)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config, cls.g_info, cls.models, cls.provenance, cls.hashes = e.load_inputs(e.DEFAULT_TRAIN, 'cpu')

    def fixture(self, name):
        path = OUTPUT / name
        path.mkdir()
        return path

    def audit(self, path, first=FAKE, capacity=100):
        return e.audit_seed_history([path], {'fixture': dict(start=first, capacity=capacity)})

    def test_manifest_is_selection_not_executed_and_still_blocks_reuse(self):
        path = self.fixture('manifest')
        e.write_json(path / 'favorable_seed_manifest.json', dict(seeds=[FAKE, FAKE+2], candidate_block=dict(start=FAKE, capacity=100)))
        audit = self.audit(path)
        kinds = {hit['evidence_type'] for hit in audit['candidates']['fixture']['overlaps']}
        self.assertEqual(kinds, {'selected_manifest', 'reserved_configured'})
        self.assertNotIn('executed_episode_reward', audit['evidence_interval_counts'])
        with self.assertRaises(e.SeedCollisionError):
            e.require_clean_audit(audit)

    def test_actual_csv_and_json_reward_evidence(self):
        path = self.fixture('reward')
        e.write_csv(path / 'episodes.csv', [dict(seed=FAKE, reward=0.), dict(seed=FAKE+1, reward=.5)])
        e.write_json(path / 'batch.json', dict(rows=[dict(seed=FAKE+4, reward=-1.)]))
        audit = self.audit(path)
        self.assertEqual(sum(s['evidence_seed_counts'].get('executed_episode_reward', 0) for s in audit['source_evidence']), 3)
        self.assertEqual({h['evidence_type'] for h in audit['candidates']['fixture']['overlaps']}, {'executed_episode_reward'})

    def test_seed_without_finite_reward_is_not_execution_evidence(self):
        path = self.fixture('no_reward')
        e.write_csv(path / 'rows.csv', [dict(seed=FAKE, reward=''), dict(seed=FAKE+1, reward='nan')])
        self.assertNotIn('executed_episode_reward', self.audit(path)['evidence_interval_counts'])

    def test_sparse_manifest_does_not_fill_seed_gaps(self):
        path = self.fixture('sparse')
        e.write_json(path / 'seed_manifest.json', dict(seeds=[FAKE, FAKE+2]))
        e.require_clean_audit(self.audit(path, FAKE+1, 1))

    def test_configured_reservations_and_capacity_endpoint_block(self):
        path = self.fixture('reserved')
        e.write_json(path / 'run_config.json', dict(config=dict(seed_plan=dict(train=dict(start=FAKE, capacity=9000000)))))
        report = self.audit(path, FAKE+8999999, 1)
        self.assertEqual(report['candidates']['fixture']['overlaps'][0]['evidence_type'], 'reserved_configured')
        with self.assertRaises(e.SeedCollisionError):
            e.require_clean_audit(report)

    def test_incomplete_run_remains_unknown(self):
        path = self.fixture('incomplete')
        e.write_json(path / 'evaluation_config.json', dict(candidate_seed_blocks=dict(favorable=dict(start=FAKE, capacity=100))))
        e.write_json(path / 'favorable_seed_manifest.json', dict(seeds=[FAKE]))
        report = self.audit(path)
        self.assertEqual(report['incomplete_runs'][0]['execution_history'], 'incomplete_or_unknown')
        self.assertEqual(report['incomplete_runs'][0]['reward_files'], [])
        self.assertEqual(report['global_history'], 'unverified')

    def test_archives_npz_and_derived_audits(self):
        path = self.fixture('archive')
        with zipfile.ZipFile(path / 'old.zip', 'w') as archive:
            archive.writestr('seed_manifest.json', json.dumps(dict(seeds=[FAKE])))
            archive.writestr('episodes.csv', 'seed,reward\n%d,0.2\n' % (FAKE+2))
        np.savez(path / 'seeds_only.npz', seeds=np.array([FAKE+4]))
        np.savez(path / 'seed_rewards.npz', seeds=np.array([FAKE+6]), rewards=np.array([.3]))
        e.write_json(path / 'derived.json', dict(audit_schema='fixture_audit', seeds=[FAKE+8], rewards=[1.]))
        report = self.audit(path)
        kinds = {h['evidence_type'] for h in report['candidates']['fixture']['overlaps']}
        self.assertEqual(kinds, {'selected_manifest', 'executed_episode_reward', 'selected_or_unknown_seed_array'})
        self.assertFalse(any(h['source'].endswith('derived.json') for h in report['candidates']['fixture']['overlaps']))

    def test_candidate_blocks_disjoint_full_capacity_and_uint32(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            e.candidate_blocks(self.config, FAKE, FAKE+999999)
        blocks = e.candidate_blocks(self.config, FAKE, FAKE+1000000)
        self.assertEqual(blocks['favorable']['capacity'], 1000000)
        with self.assertRaises(ValueError):
            e.candidate_blocks(self.config, -1, FAKE)
        with self.assertRaises(ValueError):
            e.candidate_blocks(self.config, 2**32-10, FAKE)

    def test_collision_rejected_before_output_and_before_simulator(self):
        path = self.fixture('blocked_fixture')
        e.write_json(path / 'seeds.json', dict(seeds=[FAKE]))
        audit = self.audit(path)
        output = OUTPUT / 'must_not_exist'
        with patch.object(e, 'load_inputs', return_value=(self.config, self.g_info, self.models, self.provenance, self.hashes)), \
             patch.object(e, 'preflight', return_value=audit), \
             patch.object(e.training.v6, 'CpuMarketPool') as pool, redirect_stdout(io.StringIO()):
            with self.assertRaises(e.SeedCollisionError):
                e.run_evaluation(e.DEFAULT_TRAIN, output, 'cpu', 1, check_pipeline=True)
            pool.assert_not_called()
        self.assertFalse(output.exists())

    def test_checkpoint_integrity_frozen_and_exact_update_provenance(self):
        self.assertEqual(set(self.models), {'G', 'F_best', 'F_final300', 'A_best', 'A_final300'})
        e.training.original.check_unchanged(self.hashes)
        for label, model in self.models.items():
            e.training.original.freeze_check(model, self.provenance[label]['state_sha256'])
        self.assertEqual(self.provenance['G']['selected_update'], 400)
        self.assertEqual(self.provenance['F_final300']['selected_update'], 300)
        self.assertEqual(self.provenance['A_final300']['selected_update'], 300)
        base = e.training.v6.load_backend(ROOT)
        with self.assertRaises(ValueError):
            e.training.load_specialist(e.DEFAULT_TRAIN/'favorable/best_checkpoint.pt', self.config, 'adverse', 'validation_best', base)

    def test_pairing_and_original_statistics(self):
        left = [dict(seed=FAKE+i, reward=float(i)) for i in range(4)]
        right = [dict(seed=FAKE+i, reward=float(i)+2) for i in range(4)]
        stats, rows = e.legacy.compare(left, right, 'G', 'F_best', 199, 200)
        self.assertEqual(stats['mean_difference'], 2.)
        self.assertEqual(stats['paired_bootstrap_ci95'], [2., 2.])
        self.assertEqual(stats['candidate_win_rate'], 1.)
        with self.assertRaises(ValueError):
            e.legacy.compare(left, right[::-1], 'G', 'F_best', 199, 200)

    def test_logging_batches_and_rng_are_unchanged(self):
        jobs = [('flow', FAKE+i, None) for i in range(2500)]
        calls = []
        def oracle(pool, model, chunk, *args):
            calls.append([j[1] for j in chunk])
            with e.training.isolated_rng():
                random.random(); np.random.random(); torch.randn(1)
            return [dict(seed=j[1], reward=.5) for j in chunk]
        before = e.training.tree_hash(e.training.capture_rng())
        with patch.object(e.legacy, 'diagnostic_evaluate', side_effect=oracle), patch('builtins.print') as log:
            result = e.diagnostic_evaluate(None, None, jobs, 'cpu', 'favorable', None, None, policy_label='G')
        self.assertEqual(e.training.tree_hash(e.training.capture_rng()), before)
        self.assertEqual([r['seed'] for r in result], [j[1] for j in jobs])
        self.assertEqual([len(c) for c in calls], [128]*19+[68])
        self.assertEqual([c.args[0] for c in log.call_args_list], [
            '[evaluation] favorable G: 1024/2500', '[evaluation] favorable G: 2048/2500', '[evaluation] favorable G: 2500/2500'])
        self.assertTrue(all(c.kwargs['flush'] for c in log.call_args_list))

    def test_reward_journal_identical_to_original_csv(self):
        path = self.fixture('journal')
        rows = [dict(seed=FAKE+i, reward=.5, mean_action=[.1,.9], routing_mismatch=dict(a=1)) for i in range(4)]
        e.write_csv(path / 'reference.csv', rows)
        with e.EpisodeJournal(path / 'journal.csv') as journal:
            journal.add(rows[:2]); journal.add(rows[2:])
        self.assertEqual((path/'reference.csv').read_bytes(), (path/'journal.csv').read_bytes())

    def test_real_v1_manifest_is_not_executed_reward_evidence(self):
        path = ROOT/'regime_market_runs/flow20_FA300_heldout_eval_v1'
        audit = e.audit_seed_history([path], {'retired': dict(start=260000000, capacity=1000000)})
        source = str((path/'favorable_seed_manifest.json').resolve())
        record = next(item for item in audit['source_evidence'] if item['source'] == source)
        self.assertEqual(record['evidence_seed_counts']['selected_manifest'], 10000)
        self.assertNotIn('executed_episode_reward', record['evidence_seed_counts'])
        self.assertEqual(audit['incomplete_runs'][0]['reward_files'], [])
        e.write_json(OUTPUT/'v1_manifest_reclassification.json', audit)

    def test_real_cpu_parity_with_pinned_evaluator(self):
        pool = e.training.v6.CpuMarketPool(ROOT, 20, 1, allowed_market='flow')
        try:
            for regime, first in zip(e.training.REGIMES, (1320000000, 1330000000)):
                jobs = e.training.selected_jobs(pool, regime, 4, dict(start=first, capacity=10000), self.config['calibration'])
                for label in ('G', 'F_final300'):
                    args = (pool, self.models[label], jobs, 'cpu', regime, self.config['calibration'], self.g_info['router_normalizer_state'])
                    old = e.legacy.diagnostic_evaluate(*args)
                    with redirect_stdout(io.StringIO()):
                        new = e.diagnostic_evaluate(*args, policy_label=label)
                    equal(self, old, new)
                    equal(self, e.legacy.policy_summary(old), e.legacy.policy_summary(new))
        finally:
            pool.close()
        e.write_json(OUTPUT/'native_evaluator_parity.json', dict(passed=True, unchanged_rewards_actions_diagnostics_statistics=True))

    def smoke(self, device, starts):
        output = OUTPUT/(device+'_smoke')
        with (OUTPUT/(device+'_smoke.log')).open('x', encoding='utf-8') as log, redirect_stdout(log):
            report = e.run_evaluation(e.DEFAULT_TRAIN, output, device, 1 if device == 'cpu' else 2,
                favorable_start=starts[0], adverse_start=starts[1], check_pipeline=True, replicates=200)
        for regime in e.training.REGIMES:
            manifest = e.read_json(output/(regime+'_seed_manifest.json'))
            for label in self.models:
                with (output/(regime+'_'+label+'_episodes.csv')).open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([int(r['seed']) for r in rows], manifest['seeds'])
                self.assertEqual(report['scenarios'][regime][label]['episodes'], 4)
                self.assertIn('passive_fill_rate_mean', report['scenarios'][regime][label])
                self.assertIn('action_allocations', report['scenarios'][regime][label])
            self.assertIn('F', report['best_vs_final'][regime]); self.assertIn('A', report['best_vs_final'][regime])
        self.assertIn('delta_F', report['primary_comparisons']); self.assertIn('delta_A', report['primary_comparisons'])
        self.assertEqual(e.read_json(output/'complete.json')['policy_episode_count'], 40)
        e.training.original.check_unchanged(self.hashes)

    def test_smoke_cpu(self):
        self.smoke('cpu', (1280000000, 1290000000))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_smoke_cuda(self):
        self.smoke('cuda', (1300000000, 1310000000))

    def test_z_existing_artifacts_unchanged(self):
        snapshot = e.read_json(OUTPUT.parent/'immutable_before.json')
        for record in snapshot['files']:
            path = ROOT/record['path']
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(e.training.hash_file(path), record['sha256'], str(path))


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    OUTPUT = args.output_dir.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationTests))
    e.write_json(OUTPUT/'test_report.json', dict(audit_schema='specialist_evaluator_v2_test_report',
        tests_run=result.testsRun, passed=result.wasSuccessful(), skipped=[str(test) for test, reason in result.skipped],
        failures=[dict(test=str(test), detail=message) for test, message in result.errors+result.failures],
        any_training_run=False, full_evaluation_run=False))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    main()
