"""Regression: a limit-order-only background still supplies aggressive flow."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))

from abides_core.utils import str_to_ns
from abides_markets.agents.exchange_agent import ExchangeAgent
from abides_markets.agents.background_v2.core_background_agent import CoreBackgroundAgent
from abides_markets.orders import LimitOrder, MarketOrder, Side
from abides_gym.execution.moe import observed_flow_volumes, ObservableSignals
from abides_gym.execution.seed_screening import summarize_flow_bins, select_fa_pools


def exchange_flow(buy=30, sell=10):
    """Use the real matcher, subscription builder and receiving-agent parser."""
    exchange = ExchangeAgent(0, 0, str_to_ns('1h'), ['ABM'], book_logging=False,
                             random_state=np.random.RandomState(0))
    exchange.current_time = str_to_ns('1s')
    # Only transport is mocked: direct calls below exercise the real data path.
    exchange.send_message = Mock()
    book = exchange.order_books['ABM']
    book.last_trade = 100
    now = exchange.current_time
    book.handle_limit_order(LimitOrder(1, now, 'ABM', 1000, Side.BID, 99))
    book.handle_limit_order(LimitOrder(1, now, 'ABM', 1000, Side.ASK, 101))
    book.handle_limit_order(LimitOrder(2, now, 'ABM', buy, Side.BID, 101))
    book.handle_limit_order(LimitOrder(3, now, 'ABM', sell, Side.ASK, 99))
    # Both types of subscriber-initiated execution must be excluded.
    book.handle_market_order(MarketOrder(42, now, 'ABM', 5, Side.BID))
    book.handle_limit_order(LimitOrder(42, now, 'ABM', 7, Side.ASK, 99))
    # Large resting liquidity must not inflate executed-volume counters.
    book.handle_limit_order(LimitOrder(4, now, 'ABM', 10000, Side.BID, 98))
    subscription = ExchangeAgent.TransactedVolDataSubscription(42, 0, 0, '5min')
    messages = exchange.handle_frequency_based_data_subscription('ABM', subscription)
    receiver = CoreBackgroundAgent(42, 'ABM', 100000)
    return receiver.get_parsed_volume_data(messages[0])


class FlowRegressionTests(unittest.TestCase):
    def test_limit_executions_reach_screening_through_subscription(self):
        flow = exchange_flow()
        self.assertEqual((flow['bid_volume'], flow['ask_volume']), (35, 17))
        self.assertEqual((flow['bid_market_order_volume_excluding_agent'],
                          flow['ask_market_order_volume_excluding_agent']), (0, 0))
        buy, sell, excluded = observed_flow_volumes(flow)
        self.assertEqual((buy, sell, excluded), (30, 10, True))
        summary = summarize_flow_bins([[buy, sell]])
        self.assertEqual(summary['active_bins'], 1)
        self.assertAlmostEqual(summary['pressure'], .5)

    def test_same_definition_when_strict_market_volume_is_positive(self):
        flow = exchange_flow()
        flow.update(bid_market_order_volume_excluding_agent=3,
                    ask_market_order_volume_excluding_agent=1)
        self.assertEqual(observed_flow_volumes(flow), (30, 10, True))

    def test_self_excluded_zero_is_not_replaced_by_inclusive_volume(self):
        flow = exchange_flow()
        flow.update(bid_volume_excluding_agent=0, ask_volume_excluding_agent=0)
        self.assertEqual(observed_flow_volumes(flow), (0, 0, True))
        with self.assertRaisesRegex(ValueError, 'no training seed'):
            select_fa_pools([dict(seed=7, **summarize_flow_bins([[0, 0]]))])

    def test_legacy_volume_reports_missing_self_exclusion(self):
        flow = dict(bid_volume=8, ask_volume=2,
                    bid_volume_excluding_agent=None, ask_volume_excluding_agent=None)
        self.assertEqual(observed_flow_volumes(flow), (8, 2, False))

    def test_directional_pools_from_limit_executions(self):
        rows = []
        for seed, flow in enumerate([exchange_flow(80, 20), exchange_flow(20, 80)]):
            buy, sell, _ = observed_flow_volumes(flow)
            rows.append(dict(seed=seed, **summarize_flow_bins([[buy, sell]] * 3)))
        pools = select_fa_pools(rows)
        self.assertEqual(pools['favorable_seeds'], [0])
        self.assertEqual(pools['adverse_seeds'], [1])

    def test_router_receives_same_nonzero_flow_as_screening(self):
        flow = exchange_flow()
        now = flow['exchange_ts']
        agent = SimpleNamespace(current_time=now, parsed_volume_data=flow,
                                parsed_mkt_data=dict(bids=[(99, 30)], asks=[(101, 10)],
                                                     exchange_ts=now))
        signals = ObservableSignals()
        self.assertIsNone(signals.observe(agent))
        agent.current_time += 1
        agent.parsed_mkt_data.update(bids=[(100, 30)], asks=[(102, 10)])
        np.testing.assert_allclose(signals.observe(agent), [.5, .5, 1])
        self.assertTrue(signals.flow_excludes_agent)


class ScreeningRegressionTests(unittest.TestCase):
    def run_screen(self, snapshots, seeds=(7,), expect_error=None, screen_only=False):
        from abides_gym.execution import learning

        class FakeEnv:
            timestep_duration = str_to_ns('5min')

            def seed(self, seed):
                self.seed_value = seed

            def reset(self):
                self.index = 0
                self.gym_agent = SimpleNamespace(current_time=1000000000000,
                                                 parsed_volume_data=snapshots[0])
                return np.zeros((11, 1), dtype=np.float32)

            def step(self, action):
                np.testing.assert_array_equal(action, [0, 0, 0, 1])
                self.index += 1
                self.gym_agent.current_time += self.timestep_duration
                if self.index < len(snapshots):
                    self.gym_agent.parsed_volume_data = snapshots[self.index]
                return np.zeros((11, 1)), 0, self.index == len(snapshots), {}

            def close(self):
                self.closed = True

        envs = []

        def make_env(*args):
            env = FakeEnv()
            envs.append(env)
            return env

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'screening.jsonl'
            with patch.object(learning, 'make_env', make_env), patch('builtins.print'):
                if screen_only:
                    result = learning.run_training(tmp, seed=seeds[0], train_seeds=len(seeds),
                                                   screen_only=True)
                    self.assertEqual(json.loads((Path(tmp) / 'screening_summary.json').read_text()), result)
                    self.assertFalse((Path(tmp) / 'manifest.json').exists())
                    self.assertEqual(list(Path(tmp).glob('*.pt')), [])
                elif expect_error:
                    with self.assertRaisesRegex(expect_error, 'no training seed'):
                        learning.screen_training_seeds(seeds, diagnostics_path=path)
                    result = None
                else:
                    result = learning.screen_training_seeds(seeds, diagnostics_path=path)
            events = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertTrue(all(env.closed for env in envs))
        return result, events

    def test_each_seed_has_progress_before_pool_selection(self):
        flow = exchange_flow()
        flow['exchange_ts'] = 1000000000000
        result, events = self.run_screen([flow], seeds=(7, 8))
        self.assertEqual([row['active_bins'] for row in result[0]], [1, 1])
        names = [event['event'] for event in events]
        self.assertLess(names.index('screen_seed_complete'),
                        names.index('training_pool_selection'))
        self.assertEqual(names.count('screen_seed_progress'), 2)

    def test_screen_only_saves_one_seed_without_requiring_both_specialists(self):
        flow = exchange_flow()
        flow['exchange_ts'] = 1000000000000
        summary, events = self.run_screen([flow], screen_only=True)
        self.assertFalse(summary['trained'])
        self.assertEqual(summary['training_seeds'], [7])
        self.assertEqual(summary['training_pool_selection']['adverse_seeds'], [])
        self.assertEqual(events[-1]['event'], 'training_pool_selection')

    def test_missing_data_is_logged_before_selection_failure(self):
        _, events = self.run_screen([{}], expect_error=ValueError)
        completed = next(event for event in events if event['event'] == 'screen_seed_complete')
        self.assertEqual(completed['sampled_bins'], 0)
        self.assertEqual(completed['missing_snapshots'], 1)
        self.assertEqual(events[-1]['event'], 'screening_error')

    def test_stale_and_duplicate_snapshots_are_not_counted_again(self):
        flow = exchange_flow()
        flow['exchange_ts'] = 1000000000000
        stale = dict(flow, exchange_ts=1)
        result, _ = self.run_screen([flow, flow, stale])
        row = result[0][0]
        self.assertEqual(row['sampled_bins'], 1)
        self.assertEqual(row['duplicate_snapshots'], 1)
        self.assertEqual(row['stale_snapshots'], 1)


if __name__ == '__main__':
    unittest.main()
