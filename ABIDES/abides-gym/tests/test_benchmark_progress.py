"""Progress, partial result retention, and unchanged evaluation sampling."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import threading
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / name))
spec = importlib.util.spec_from_file_location('benchmark_progress_script', ROOT / 'benchmark_xu2025_baseline.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
from abides_gym.execution import learning
from abides_gym.execution.fills import ExecutionFill
from abides_markets.order_book import InvalidLimitPriceWarning
from abides_markets.agents.exchange_agent import ExchangeAgent
from abides_markets.orders import LimitOrder, Side


def result_row(seed, mode='moe'):
    return dict(seed=seed, mode=mode, market_profile='xu2025', reward=2.,
                slippage_reward=2., terminal_penalty=0., executed=1000, remaining=0,
                fill_count=2, fill_quantity=1000, realized_fill_pnl=2000., steps=2)


class BenchmarkProgressTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        self.metadata = dict(market_profile='xu2025', training_seeds=[7, 8],
                             validation_seeds=[19, 20], test_seeds=[21, 22],
                             trained=True, format_version=2,
                             router_formula=benchmark.provenance.ROUTER_FORMULA,
                             action_dim=4, hidden_size=8, gaussian_std=.5,
                             observation_mean=[0.] * 11, observation_scale=[1.] * 11,
                             router=dict(normalizer=dict(source='training_only', sample_count=2)))
        (self.checkpoint / 'manifest.json').write_text(json.dumps(self.metadata))
        for name in ('F', 'G', 'A'):
            (self.checkpoint / (name + '.pt')).write_bytes(b'test fixture; no torch loading')
        self.output = self.root / 'results.csv'
        self.stdout = io.StringIO()

    def run_fake(self, evaluate, trajectories=2):
        def ledger_evaluate(experts, seeds, router, profile, progress, progress_every, fill_callback, mode='moe'):
            rows = evaluate(experts, seeds, router, profile=profile, progress=progress,
                            progress_every=progress_every)
            records = [dict(seed=seeds[0], fill_id=index, order_id=index, side='SELL',
                            execution_time_ns=100 * index, receipt_time_ns=100 * index + 1,
                            quantity=500, price_cents=102, entry_price_cents=100, pnl_cents=1000)
                       for index in (1, 2)]
            fill_callback(seeds[0], records, rows[0])
            return rows

        with patch.object(benchmark, '_load_execution', return_value=(ledger_evaluate, lambda path, **kwargs: (
                [SimpleNamespace(compute={'policy_device': 'cpu'})], None, self.metadata))):
            with contextlib.redirect_stdout(self.stdout):
                return benchmark.run_benchmark(self.checkpoint, self.output, trajectories,
                                               heartbeat_seconds=0)

    def records(self):
        return [json.loads(line) for line in self.output.with_suffix('.progress.jsonl').read_text().splitlines()]

    def test_csv_and_partial_summary_exist_before_next_seed(self):
        seen = []

        def evaluate(experts, seeds, router, profile, progress, progress_every):
            seed = seeds[0]
            seen.append(seed)
            if seed == 24:
                with self.output.open() as stream:
                    self.assertEqual([int(row['seed']) for row in csv.DictReader(stream)], [23])
                summary = json.loads(self.output.with_suffix('.summary.json').read_text())
                self.assertEqual((summary['status'], summary['trajectory_count']), ('running', 1))
            progress(dict(event='evaluation_step', seed=seed, step=2, simulation_time=200))
            return [result_row(seed)]

        summary = self.run_fake(evaluate)
        self.assertEqual(seen, [23, 24])
        self.assertEqual((summary['status'], summary['trajectory_count'], summary['seeds']), ('complete', 2, [23, 24]))
        self.assertEqual(summary['metrics']['reward']['mean'], 2.)
        self.assertEqual(self.records()[-1]['event'], 'benchmark_complete')
        self.assertIn('"event": "trajectory_complete"', self.stdout.getvalue())
        self.assertEqual(set(summary['fill_ledgers']), {'23', '24'})
        for identity in list(summary['outputs'].values()) + list(summary['fill_ledgers'].values()):
            self.assertEqual(identity, benchmark.provenance.output_identity(identity['path']))
        self.assertEqual(summary['provenance']['seed_partitions']['evaluation_seeds'], [23, 24])
        self.assertEqual(summary['provenance']['checkpoint_training_provenance'], 'legacy_missing')

    def test_failure_keeps_completed_csv_rows(self):
        def evaluate(experts, seeds, router, **kwargs):
            if seeds == [24]:
                raise RuntimeError('fixture simulation failure')
            return [result_row(seeds[0])]

        original = warnings.showwarning
        with self.assertRaisesRegex(RuntimeError, 'simulation failure'):
            self.run_fake(evaluate)
        self.assertIs(warnings.showwarning, original)
        summary = json.loads(self.output.with_suffix('.summary.json').read_text())
        self.assertEqual((summary['status'], summary['seeds'], summary['error']['seed']), ('error', [23], 24))
        for identity in summary['outputs'].values():
            self.assertEqual(identity, benchmark.provenance.output_identity(identity['path']))
        with self.output.open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_interrupt_is_not_reported_as_complete(self):
        def evaluate(experts, seeds, router, **kwargs):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_fake(evaluate)
        summary = json.loads(self.output.with_suffix('.summary.json').read_text())
        self.assertEqual((summary['status'], summary['trajectory_count'], summary['metrics']), ('interrupted', 0, {}))

    def test_warnings_and_heartbeat_keep_seed_and_step_context(self):
        def evaluate(experts, seeds, router, profile, progress, progress_every):
            progress(dict(event='evaluation_step', seed=seeds[0], step=10, simulation_time=12345))
            progress.heartbeat()
            with warnings.catch_warnings():
                warnings.simplefilter('always')
                order = LimitOrder(42, 12345, 'ABM', 1, Side.BID, -20)
                warnings.warn(InvalidLimitPriceWarning(order, 12345))
            return [result_row(seeds[0])]

        summary = self.run_fake(evaluate, trajectories=1)
        records = self.records()
        heartbeat = next(row for row in records if row['event'] == 'heartbeat')
        warning = next(row for row in records if row['event'] == 'warning')
        self.assertEqual((heartbeat['seed'], heartbeat['step'], heartbeat['simulation_time']), (23, 10, 12345))
        self.assertEqual((warning['seed'], warning['step']), (23, 10))
        self.assertEqual(warning['order_context']['agent_id'], 42)
        self.assertEqual(warning['order_context']['simulation_time'], 12345)
        self.assertEqual(summary['invalid_limit_price_warning_records_by_seed'], {'23': 1})

    def test_background_heartbeat_stops_when_reporter_closes(self):
        seen = threading.Event()
        with contextlib.redirect_stdout(self.stdout):
            with benchmark.ProgressLog(self.root / 'heartbeat.jsonl', interval=.01) as progress:
                write = progress._write

                def capture(record):
                    write(record)
                    if record['event'] == 'heartbeat':
                        seen.set()

                with patch.object(progress, '_write', side_effect=capture):
                    self.assertTrue(seen.wait(2), 'heartbeat did not run')
            self.assertFalse(progress.thread.is_alive())

    def test_missing_checkpoint_fails_before_importing_training_dependencies(self):
        (self.checkpoint / 'A.pt').unlink()
        with patch.object(benchmark, '_load_execution') as loader:
            with self.assertRaisesRegex(benchmark.BenchmarkSetupError, 'A.pt'):
                benchmark.run_benchmark(self.checkpoint, self.output)
            loader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_results_are_not_overwritten(self):
        self.output.write_text('preserve this result\n')
        with self.assertRaises(FileExistsError):
            benchmark.run_benchmark(self.checkpoint, self.output)
        self.assertEqual(self.output.read_text(), 'preserve this result\n')

    def test_explicit_holdout_overlap_fails_before_import_or_outputs(self):
        with patch.object(benchmark, '_load_execution') as loader:
            with self.assertRaisesRegex(benchmark.BenchmarkSetupError, 'overlap checkpoint'):
                benchmark.run_benchmark(self.checkpoint, self.output, trajectories=2, seed_start=7)
            loader.assert_not_called()
        self.assertFalse(any(self.root.glob('results*')))

    def test_invalid_partitions_and_untrained_checkpoint_fail_before_outputs(self):
        for update in ({'training_seeds': [7, 7]}, {'test_seeds': [7]},
                       {'validation_seeds': []}, {'training_seeds': [7.0]},
                       {'test_seeds': [True]}, {'trained': False}, {'format_version': 1},
                       {'gaussian_std': 0}, {'router_formula': 'legacy'}):
            with self.subTest(update=update):
                (self.checkpoint / 'manifest.json').write_text(json.dumps(dict(self.metadata, **update)))
                with patch.object(benchmark, '_load_execution') as loader:
                    with self.assertRaises(benchmark.BenchmarkSetupError):
                        benchmark.run_benchmark(self.checkpoint, self.output, trajectories=1)
                    loader.assert_not_called()
                self.assertFalse(any(self.root.glob('results*')))

    def test_existing_fill_directory_is_preserved(self):
        directory = self.output.with_suffix('.fills')
        directory.mkdir()
        sentinel = directory / 'existing.csv'
        sentinel.write_text('historic fill records')
        with self.assertRaises(FileExistsError):
            benchmark.run_benchmark(self.checkpoint, self.output, trajectories=1)
        self.assertEqual(sentinel.read_text(), 'historic fill records')
        self.assertFalse(self.output.exists())

    def test_rejected_price_context_preserves_warning_deduplication(self):
        exchange = ExchangeAgent(0, 0, 1000, ['X'], book_logging=False)
        exchange.current_time = 100
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('default')
            for agent_id in (42, 43):
                order = LimitOrder(agent_id, 100, 'X', 1, Side.BID, -20)
                exchange.order_books['X'].handle_limit_order(order)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].message.order_context['agent_id'], 42)
        self.assertEqual(exchange.order_books['X'].get_l2_bid_data(), [])


class FakeExpert:
    action_dim = 4

    def act(self, obs, rng):
        return rng.dirichlet(np.ones(4))


class FakeMoE:
    def __init__(self, experts, router, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, signals):
        return self.rng.dirichlet(np.ones(4)), {}


class FakeEnv:
    def __init__(self):
        self.closed = False
        self.actions = []
        self.entry_price = 100
        self.parent_order_size = 3
        self.direction = 'SELL'
        self.kernel = SimpleNamespace(current_time=0)
        self.gym_agent = SimpleNamespace(episode_executed_orders=[], execution_fills=[])

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        return np.zeros(11)

    def step(self, action):
        self.actions.append(action.tolist())
        step = len(self.actions)
        self.kernel.current_time = step * 100
        self.gym_agent.episode_executed_orders.append(SimpleNamespace(quantity=1, fill_price=100+step))
        self.gym_agent.execution_fills.append(ExecutionFill(
            step, 7, 'SELL', 1, 100+step, step*100-10, step*100))
        reward = step / self.parent_order_size
        info = dict(executed_quantity=step, remaining_quantity=3-step,
                    outstanding_quantity=0, slippage_reward=reward, late_penalty_reward=0.,
                    allocation=dict(phase='submit', note=''))
        return np.zeros(11), reward, step == 3, info

    def close(self):
        self.closed = True


class EvaluationProgressTests(unittest.TestCase):
    def test_progress_preserves_both_policy_modes_results_and_sampling(self):
        for mode in ('moe', 'single'):
            with self.subTest(mode=mode):
                environments = []

                def make_env(*args):
                    env = FakeEnv()
                    environments.append(env)
                    return env

                signals = lambda: SimpleNamespace(observe=lambda agent: None)
                with patch.object(learning, 'make_env', side_effect=make_env), \
                        patch.object(learning, 'RegimeMoEPolicy', FakeMoE), \
                        patch.object(learning, 'ObservableSignals', signals):
                    experts = [FakeExpert()] * 3
                    original = learning.evaluate(experts, [23, 24], mode=mode)
                    events = []
                    instrumented = learning.evaluate(experts, [23, 24], mode=mode, progress=events.append, progress_every=2)
                    split = []
                    for seed in (23, 24):
                        split.extend(learning.evaluate(experts, [seed], mode=mode))
                self.assertEqual(original, instrumented)
                self.assertEqual(original, split)
                for index in (0, 1):
                    self.assertEqual(environments[index].actions, environments[index+2].actions)
                    self.assertEqual(environments[index].actions, environments[index+4].actions)
                self.assertTrue(all(env.closed for env in environments))
                self.assertEqual([event['event'] for event in events[:3]],
                                 ['evaluation_start', 'reset_start', 'reset_complete'])
                self.assertEqual([event['step'] for event in events if event['event'] == 'evaluation_step'], [1, 2, 3, 1, 2, 3])

    def test_reset_failure_reports_location_and_closes_environment(self):
        env = FakeEnv()
        events = []
        with patch.object(learning, 'make_env', return_value=env), \
                patch.object(learning, 'RegimeMoEPolicy', FakeMoE), \
                patch.object(env, 'reset', side_effect=RuntimeError('reset failed')):
            with self.assertRaisesRegex(RuntimeError, 'reset failed'):
                learning.evaluate([FakeExpert()] * 3, [23], progress=events.append)
        self.assertEqual(events[-1]['event'], 'reset_start')
        self.assertTrue(env.closed)


if __name__ == '__main__':
    unittest.main()
