"""Comparison orchestration tests; no simulated performance is asserted."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('moe_g_comparison', ROOT / 'compare_moe_generalist.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def row(seed, mode='moe', reward=2, remaining=1):
    return dict(seed=seed, mode=mode, market_profile='xu2025', reward=reward,
                slippage_reward=reward+remaining, terminal_penalty=-remaining,
                executed=1000-remaining, remaining=remaining, fill_count=20,
                fill_quantity=1000-remaining, realized_fill_pnl=1000*(reward+remaining), steps=78)


class ComparisonTests(unittest.TestCase):
    def test_execution_cost_is_retained_and_compared_with_paired_seeds(self):
        definition = comparison.provenance._cost['DEFINITION']
        moe = [comparison.validate_row(dict(row(seed, remaining=0), execution_cost=cost,
                    execution_cost_definition=definition), 'moe')
               for seed, cost in ((23, 3.), (31, 5.))]
        generalist = [comparison.validate_row(dict(row(seed, mode='single', remaining=0),
                    execution_cost=cost, execution_cost_definition=definition), 'single')
                      for seed, cost in ((23, 4.), (31, 7.))]
        metrics, pairs = comparison.compare(moe, generalist)
        measured = next(item for item in metrics if item['metric'] == 'execution_cost')
        self.assertEqual(measured['moe_mean'], 4.)
        self.assertEqual(measured['g_mean'], 5.5)
        self.assertEqual(measured['paired_delta_moe_minus_g_mean'], -1.5)
        self.assertEqual([p['execution_cost_delta_moe_minus_g'] for p in pairs], [-1., -2.])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        self.metadata = dict(trained=True, market_profile='xu2025', training_seeds=[7, 8],
                             validation_seeds=[19, 20], test_seeds=[21, 22],
                             format_version=2, router_formula=comparison.provenance.ROUTER_FORMULA,
                             action_dim=4, hidden_size=8, gaussian_std=.5,
                             observation_mean=[0.] * 11, observation_scale=[1.] * 11,
                             router=dict(normalizer=dict(source='training_only', sample_count=2)),
                             updates=[dict(stage='G'), dict(stage='F'), dict(stage='A')],
                             router_trials=[{}, {}], test_results=[{}, {}])
        comparison.write_json(self.checkpoint / 'manifest.json', self.metadata)
        for name in ('F.pt', 'G.pt', 'A.pt'):
            (self.checkpoint / name).write_bytes(b'unit-test fixture; never loaded as torch data')
        self.moe_csv = self.root / 'moe.csv'
        self.moe_rows = [row(23, reward=2), row(31, reward=6, remaining=0)]
        comparison.write_csv(self.moe_csv, self.moe_rows)
        self.summary = dict(checkpoint=str(self.checkpoint), market_profile='xu2025',
                            trajectory_count=2, seeds=[23, 31])
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        self.output = self.root / 'comparison'
        self.seen = []

    def legacy_evaluate(self, experts, seeds, router, mode, profile):
        self.assertEqual(mode, 'single')
        self.assertEqual(profile, 'xu2025')
        self.assertEqual(len(seeds), 1)
        seed = seeds[0]
        self.seen.append(seed)
        return [row(seed, mode='single', reward=1 if seed == 23 else 5)]

    def run_comparison(self, evaluate=None, resume=False):
        with patch.object(comparison, '_load_execution', return_value=(
                evaluate or self.legacy_evaluate, lambda path, **kwargs: (
                    [SimpleNamespace(compute={'policy_device': 'cpu'})], None, self.metadata))):
            with contextlib.redirect_stdout(io.StringIO()):
                return comparison.run_comparison(self.checkpoint, self.moe_csv, self.output,
                                                 expected_trajectories=2, resume=resume,
                                                 heartbeat_seconds=0)

    def test_legacy_evaluator_exact_seeds_and_paired_statistics(self):
        initial = {str(p): comparison.digest(p) for p in [self.moe_csv, *self.checkpoint.iterdir()]}
        result = self.run_comparison()
        self.assertEqual(self.seen, [23, 31])
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['inputs']['source_generation_provenance'], 'legacy_unverified')
        self.assertEqual(result['fill_ledger_status'], 'legacy_evaluator_unavailable')
        self.assertIn('LEGACY UNVERIFIED', result['provenance_note'])
        for identity in result['outputs'].values():
            self.assertEqual(identity, comparison.provenance.output_identity(identity['path']))
        reward = next(r for r in result['metrics'] if r['metric'] == 'reward')
        self.assertEqual(reward['paired_delta_moe_minus_g_mean'], 1)
        self.assertEqual(reward['paired_delta_moe_minus_g_standard_error'], 0)
        self.assertGreater(reward['moe_standard_error'], 0)
        completed = next(r for r in result['metrics'] if r['metric'] == 'completion_rate')
        filled = next(r for r in result['metrics'] if r['metric'] == 'fill_rate')
        self.assertEqual(completed['moe_mean'], 0.5)
        self.assertAlmostEqual(filled['moe_mean'], 0.9995)
        for path, sha in initial.items():
            self.assertEqual(comparison.digest(path), sha)
        for name in ('generalist.csv', 'comparison.csv', 'paired.csv', 'summary.json', 'progress.jsonl'):
            self.assertTrue((self.output / name).is_file())

    def test_progress_enabled_evaluator(self):
        def evaluate(experts, seeds, router, mode, profile, progress, progress_every):
            self.assertEqual(progress_every, 10)
            progress(dict(event='evaluation_step', seed=seeds[0], step=10, simulation_time=100))
            return self.legacy_evaluate(experts, seeds, router, mode, profile)
        self.run_comparison(evaluate)
        records = [json.loads(line) for line in (self.output / 'progress.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['event'] == 'evaluation_step' for r in records), 2)
        self.assertEqual(records[-1]['event'], 'comparison_complete')

    def interrupt_second(self):
        def evaluate(experts, seeds, router, mode, profile):
            if seeds == [31]:
                raise KeyboardInterrupt()
            return self.legacy_evaluate(experts, seeds, router, mode, profile)
        with self.assertRaises(KeyboardInterrupt):
            self.run_comparison(evaluate)

    def test_interrupt_preserves_first_row_and_resume_runs_only_pending_seed(self):
        self.interrupt_second()
        state = comparison.read_json(self.output / 'summary.json')
        self.assertEqual((state['status'], state['trajectory_count']), ('interrupted', 1))
        for identity in state['outputs'].values():
            self.assertEqual(identity, comparison.provenance.output_identity(identity['path']))
        self.assertEqual([r['seed'] for r in comparison.read_rows(self.output / 'generalist.csv', 'single')], [23])
        self.seen.clear()
        result = self.run_comparison(resume=True)
        self.assertEqual(self.seen, [31])
        self.assertEqual(result['trajectory_count'], 2)
        self.assertNotIn('error', result)

    def test_resume_refuses_changed_checkpoint_before_loading(self):
        self.interrupt_second()
        (self.checkpoint / 'G.pt').write_bytes(b'changed model')
        with patch.object(comparison, '_load_execution') as loader:
            with self.assertRaisesRegex(ValueError, 'resume inputs changed'):
                comparison.run_comparison(self.checkpoint, self.moe_csv, self.output,
                                          expected_trajectories=2, resume=True, heartbeat_seconds=0)
            loader.assert_not_called()

    def test_repeated_run_refuses_to_overwrite_results(self):
        self.run_comparison()
        sha = comparison.digest(self.output / 'generalist.csv')
        with self.assertRaises(FileExistsError):
            self.run_comparison()
        self.assertEqual(comparison.digest(self.output / 'generalist.csv'), sha)

    def test_completed_resume_needs_no_simulator(self):
        self.run_comparison()
        with patch.object(comparison, '_load_execution') as loader:
            with contextlib.redirect_stdout(io.StringIO()):
                comparison.run_comparison(self.checkpoint, self.moe_csv, self.output,
                                          expected_trajectories=2, resume=True, heartbeat_seconds=0)
            loader.assert_not_called()

    def test_duplicate_seeds_and_holdout_overlap_rejected(self):
        comparison.write_csv(self.moe_csv, [row(23), row(23)])
        with self.assertRaisesRegex(ValueError, 'duplicate seeds'):
            self.run_comparison()
        comparison.write_csv(self.moe_csv, [row(7), row(31)])
        self.summary['seeds'] = [7, 31]
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'overlap checkpoint'):
            self.run_comparison()
        self.assertFalse(self.output.exists())

    def test_incomplete_or_mismatched_moe_summary_rejected(self):
        self.summary['status'] = 'running'
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'not complete'):
            self.run_comparison()
        self.summary.update(status='complete', seeds=[23, 24])
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'seeds do not match'):
            self.run_comparison()

    def test_bad_metric_and_wrong_checkpoint_rejected(self):
        bad = row(23)
        bad['reward'] = float('nan')
        comparison.write_csv(self.moe_csv, [bad, row(31)])
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.run_comparison()
        comparison.write_csv(self.moe_csv, self.moe_rows)
        self.summary['checkpoint'] = str(self.root / 'different')
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'checkpoint path differs'):
            self.run_comparison()

    def test_cpu_and_cuda_results_are_not_silently_paired(self):
        self.summary['compute'] = {'policy_device': 'cuda:0'}
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'MoE used cuda:0 but G selected cpu'):
            self.run_comparison()
        self.assertEqual(self.seen, [])

    def records_for(self, aggregate):
        quantity = aggregate['executed']
        records = []
        for index in range(1, 21):
            size = 50 if index < 20 else quantity - 950
            price = 100 + aggregate['realized_fill_pnl'] / quantity
            records.append(dict(seed=aggregate['seed'], fill_id=index, order_id=index,
                                side='SELL', execution_time_ns=index * 100,
                                receipt_time_ns=index * 100 + 1, quantity=size,
                                price_cents=price, entry_price_cents=100,
                                pnl_cents=size * (price - 100)))
        return records

    def add_generation_provenance(self):
        ledgers = {}
        fill_dir = self.root / 'moe.fills'
        fill_dir.mkdir()
        for aggregate in self.moe_rows:
            path = fill_dir / ('seed_{}.csv'.format(aggregate['seed']))
            with path.open('x', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=comparison.provenance.FILL_COLUMNS)
                writer.writeheader()
                writer.writerows(self.records_for(aggregate))
            ledgers[str(aggregate['seed'])] = comparison.provenance.output_identity(path)
        generation = comparison.provenance.generation_provenance(
            self.metadata, dict(test_fixture=True), checkpoint=self.checkpoint)
        generation['seed_partitions'] = comparison.provenance.seed_partitions(self.metadata, [23, 31])
        self.summary.update(status='complete', provenance=generation, fill_ledgers=ledgers,
                            outputs=dict(csv=comparison.provenance.output_identity(self.moe_csv)))
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)

    def test_generation_provenance_and_both_policy_ledgers_are_verified(self):
        self.add_generation_provenance()

        def evaluate(experts, seeds, router, mode, profile, fill_callback):
            rows = self.legacy_evaluate(experts, seeds, router, mode, profile)
            fill_callback(seeds[0], self.records_for(rows[0]), rows[0])
            return rows

        result = self.run_comparison(evaluate)
        self.assertEqual(result['inputs']['source_generation_provenance'], 'verified')
        self.assertEqual(result['fill_ledger_status'], 'recorded')
        self.assertEqual(set(result['fill_ledgers']), {'23', '31'})
        for aggregate in comparison.read_rows(self.output / 'generalist.csv', 'single'):
            comparison.validate_fill_ledger(result['fill_ledgers'][str(aggregate['seed'])]['path'], aggregate)

    def test_new_moe_source_or_fill_tampering_rejected_before_output(self):
        self.add_generation_provenance()
        original = json.loads(json.dumps(self.summary))
        self.summary['provenance']['runtime']['source_tree_sha256'] = 'changed'
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        with self.assertRaisesRegex(ValueError, 'source_tree_sha256 differs'):
            self.run_comparison()
        self.summary = original
        comparison.write_json(self.moe_csv.with_suffix('.summary.json'), self.summary)
        path = Path(self.summary['fill_ledgers']['23']['path'])
        path.write_text(path.read_text().replace('SELL', 'BUY'))
        with self.assertRaisesRegex(ValueError, 'fill ledger changed'):
            self.run_comparison()
        self.assertFalse(self.output.exists())

    def test_ledger_with_inconsistent_reference_rejected(self):
        aggregate = self.moe_rows[0]
        records = self.records_for(aggregate)
        records[-1]['entry_price_cents'] = 101
        with self.assertRaisesRegex(ValueError, 'reference changed'):
            comparison.provenance.validate_fill_records(records, aggregate)


if __name__ == '__main__':
    unittest.main()
