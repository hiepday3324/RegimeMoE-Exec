"""Exchange fill times, immutable episode records, and export reconciliation."""
from collections import deque
from copy import deepcopy
import csv
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / name))

from abides_gym.execution import learning
from abides_gym.execution.config import ExecutionConfig
from abides_gym.execution.fills import (
    ExecutionFill, FILL_COLUMNS, reconcile_fills, write_fill_ledger,
)
from abides_gym.execution.fixture import fixture_config
from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
from abides_gym.envs.markets_execution_environment_v0 import SubGymMarketsExecutionEnv_v0
from abides_gym.experimental_agents.financial_gym_agent import FinancialGymAgent
from abides_markets.messages.orderbook import OrderExecutedMsg
from abides_markets.order_book import OrderBook
from abides_markets.orders import LimitOrder, MarketOrder, Side


class BookOwner:
    current_time = 0
    mkt_open = 0
    book_logging = False
    stream_history = 10

    def __init__(self):
        self.messages = []

    def send_message(self, recipient, message):
        self.messages.append((recipient, message))

    def logEvent(self, *args, **kwargs):
        pass


class RecordingAgent(FinancialGymAgent):
    def update_raw_state(self):
        pass

    def get_raw_state(self):
        return deque()


class MarketExpert:
    action_dim = 4

    def act(self, obs, rng):
        return np.array([1., 0., 0., 0.])


class ExecutionFillTests(unittest.TestCase):
    def test_environment_cost_nets_fills_per_step_and_keeps_reward_sign(self):
        for direction in ('SELL', 'BUY'):
            env = object.__new__(SubGymMarketsExecutionEnv_v0)
            env.entry_price, env.parent_order_size, env.direction = 100, 1000, direction
            env.custom_metrics_tracker = env.CustomMetricsTracker()
            rewards = []
            for prices in ((102, 98), (104,), (96,), ()):
                orders = [SimpleNamespace(quantity=250, fill_price=p) for p in prices]
                raw = [dict(parsed_mkt_data=[], internal_data=dict(inter_wakeup_executed_orders=orders))]
                rewards.append(env.raw_state_to_reward(raw))
            sign = 1 if direction == 'SELL' else -1
            self.assertEqual(rewards, [0, sign, -sign, 0])
            self.assertEqual(env.custom_metrics_tracker.execution_cost, 2.)
            self.assertEqual(env.custom_metrics_tracker.step_execution_cost, 0.)

    def fixture_env(self):
        env = OriginalGymAllocationEnv()
        config = ExecutionConfig(initial_inventory=1000, horizon_steps=10)
        env.background_config_pair = (
            lambda seed, **unused: fixture_config(seed, config, 30), {})
        return env

    def test_matcher_timestamps_each_side_at_actual_multilevel_execution(self):
        owner = BookOwner()
        book = OrderBook(owner, 'X')
        owner.current_time = 50
        for price, quantity in ((100, 20), (99, 14)):
            book.handle_limit_order(LimitOrder(1, 10, 'X', quantity, Side.BID, price))
        owner.messages.clear()
        owner.current_time = 200
        book.handle_market_order(MarketOrder(2, 100, 'X', 34, Side.ASK))
        messages = [message for _, message in owner.messages
                    if isinstance(message, OrderExecutedMsg)]
        self.assertEqual(len(messages), 4)
        self.assertEqual([m.execution_time for m in messages], [200] * 4)
        incoming = [m for recipient, m in owner.messages if recipient == 2]
        self.assertEqual([m.order.quantity for m in incoming], [20, 14])
        self.assertEqual([m.order.fill_price for m in incoming], [100, 99])
        self.assertTrue(all(m.execution_time != m.order.time_placed for m in messages))

    def test_delivery_time_is_separate_and_order_mutations_do_not_edit_records(self):
        agent = RecordingAgent(0, 'X', 100000)
        agent.kernel = SimpleNamespace()
        agent.mkt_open, agent.mkt_close = 0, 1000
        order = MarketOrder(0, 10, 'X', 34, Side.ASK)
        order.fill_price = 99
        agent.orders[order.order_id] = deepcopy(order)
        agent.receive_message(300, 1, OrderExecutedMsg(order, execution_time=200))
        fill = agent.execution_fills[0]
        self.assertEqual((fill.execution_time_ns, fill.receipt_time_ns), (200, 300))
        self.assertEqual((fill.side, fill.quantity, fill.price_cents), ('SELL', 34, 99))
        order.quantity, order.fill_price = 1, 1
        self.assertEqual((fill.quantity, fill.price_cents), (34, 99))
        with self.assertRaises(FrozenInstanceError):
            fill.quantity = 1
        other = RecordingAgent(0, 'X', 100000)
        self.assertEqual(other.execution_fills, [])

    def test_legacy_execution_messages_remain_constructible(self):
        order = MarketOrder(0, 10, 'X', 34, Side.ASK)
        self.assertIsNone(OrderExecutedMsg(order).execution_time)

    def test_reconciliation_catches_missing_time_inventory_and_reward_mismatches(self):
        fills = (ExecutionFill(1, 7, 'SELL', 20, 101, 200, 300),
                 ExecutionFill(2, 7, 'SELL', 14, 99, 201, 300))
        kwargs = dict(seed=23, entry_price_cents=100.5, parent_order_size=1000,
                      executed=34, remaining=966, slippage_reward=-.011,
                      terminal_penalty=-.966, reward=-.977)
        rows, pnl = reconcile_fills(fills, **kwargs)
        self.assertEqual((len(rows), pnl), (2, -11))
        self.assertEqual(rows[0]['entry_price_cents'], 100.5)
        cases = [
            ((replace(fills[0], execution_time_ns=None), fills[1]), {}, 'timestamp'),
            ((replace(fills[0], execution_time_ns=301), fills[1]), {}, 'receipt'),
            (fills, dict(executed=35, remaining=965), 'quantity'),
            (fills, dict(remaining=967), 'inventory'),
            (fills, dict(slippage_reward=0.), 'PnL'),
            (fills, dict(reward=0.), 'reward'),
        ]
        for events, changes, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                reconcile_fills(events, **dict(kwargs, **changes))

    def test_export_empty_episode_headers_and_existing_file_protection(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'seed-23.csv'
            write_fill_ledger(path, ())
            with path.open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), FILL_COLUMNS)
                self.assertEqual(list(reader), [])
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_fill_ledger(path, ())
            self.assertEqual(path.read_bytes(), before)

    def test_real_kernel_episode_export_reconciles_and_reset_clears_ledger(self):
        env = self.fixture_env()
        callbacks = []
        with patch.object(learning, 'make_env', return_value=env):
            rows = learning.evaluate(
                [MarketExpert()] * 3, [23], mode='single',
                fill_callback=lambda seed, records, result: callbacks.append((seed, records, result)))
        seed, records, result = callbacks[0]
        self.assertEqual((seed, result['executed'], result['remaining']), (23, 1000, 0))
        self.assertEqual(rows, [result])
        self.assertEqual(sum(row['quantity'] for row in records), 1000)
        self.assertEqual(sum(row['pnl_cents'] for row in records), result['realized_fill_pnl'])
        self.assertTrue(all(row['execution_time_ns'] < row['receipt_time_ns'] for row in records))
        self.assertEqual(result['reward'], result['slippage_reward'] + result['terminal_penalty'])
        from abides_gym.execution.execution_cost import cost_from_ledger
        self.assertAlmostEqual(result['execution_cost'], cost_from_ledger(records, 1000, result['steps']))
        self.assertAlmostEqual(result['execution_cost'], env.custom_metrics_tracker.execution_cost)
        self.assertTrue(all(1 <= row['decision_step'] <= result['steps'] for row in records))
        try:
            env.seed(23)
            env.reset()
            self.assertEqual(env.gym_agent.execution_fills, [])
            self.assertEqual(env.custom_metrics_tracker.execution_cost, 0.)
            self.assertEqual(env.custom_metrics_tracker.step_execution_cost, 0.)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
