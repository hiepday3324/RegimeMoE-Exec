"""Market IOC regression with real messages, matcher, agents and kernel queue.

Delivery is controlled here to exercise acknowledgement permutations. This is
not a full Gym environment or a replay of a trained checkpoint.
"""
from itertools import permutations
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))

from abides_core import Kernel
from abides_markets.agents.exchange_agent import ExchangeAgent
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.agents.background_v2.core_background_agent import CoreBackgroundAgent
from abides_markets.messages.order import MarketOrderMsg
from abides_markets.messages.orderbook import OrderCancelledMsg, OrderExecutedMsg
from abides_markets.orders import MarketOrder, Side
from abides_gym.execution.bridge import dispatch_sell_allocation
from abides_gym.execution.config import ExecutionConfig


class MarketFixture:
    def __init__(self, agent_class=CoreBackgroundAgent):
        self.exchange = ExchangeAgent(0, 0, 10**12, ['X'], book_logging=False,
                                     random_state=np.random.RandomState(0))
        self.maker = TradingAgent(1, random_state=np.random.RandomState(1))
        if agent_class is CoreBackgroundAgent:
            self.agent = agent_class(2, 'X', 100000, random_state=np.random.RandomState(2))
        else:
            self.agent = agent_class(2, random_state=np.random.RandomState(2))
        self.kernel = Kernel([self.exchange, self.maker, self.agent], start_time=1,
                             stop_time=10**12, default_latency=7,
                             random_state=np.random.RandomState(3))
        for agent in self.kernel.agents:
            agent.kernel = self.kernel
            agent.current_time = 1
        self.maker.exchange_id = self.agent.exchange_id = 0
        self.agent.symbol = 'X'
        self.agent.parsed_mkt_data = {'bids': [(100, 1000)]}
        self.book = self.exchange.order_books['X']

    def deliver(self, event):
        timestamp, (sender, recipient, message) = event
        self.kernel.current_time = max(timestamp, self.kernel.current_time)
        self.kernel.agents[recipient].receive_message(self.kernel.current_time, sender, message)

    def pump(self):
        while not self.kernel.messages.empty():
            self.deliver(self.kernel.messages.get_nowait())

    def liquidity(self, incoming_side, quantities):
        for level, quantity in enumerate(quantities):
            side = Side.ASK if incoming_side == Side.BID else Side.BID
            price = 100 + level if side == Side.ASK else 100 - level
            self.maker.place_limit_order('X', quantity, side, price)
        self.pump()

    def market(self, quantity, side):
        self.agent.place_market_order('X', quantity, side)
        request = self.kernel.messages.get_nowait()
        assert isinstance(request[1][2], MarketOrderMsg)
        self.deliver(request)
        acknowledgements = []
        while not self.kernel.messages.empty():
            event = self.kernel.messages.get_nowait()
            if event[1][1] == self.agent.id:
                acknowledgements.append(event)
            else:
                self.deliver(event)
        return request, acknowledgements


class MarketOrderLifecycleTests(unittest.TestCase):
    def test_empty_book_acknowledges_entire_remainder(self):
        for side in Side:
            with self.subTest(side=side):
                f = MarketFixture()
                _, events = f.market(181, side)
                self.assertEqual(len(events), 1)
                message = events[0][1][2]
                self.assertIsInstance(message, OrderCancelledMsg)
                self.assertIsInstance(message.order, MarketOrder)
                self.assertEqual(message.order.quantity, 181)
                f.deliver(events[0])
                self.assertEqual(f.agent.orders, {})
                self.assertEqual(f.agent.get_holdings('X'), 0)
                self.assertEqual(f.agent.holdings['CASH'], 100000)
                self.assertEqual(f.book.get_transacted_volume(), (0, 0))

    def test_partial_fill_cancels_only_unmatched_quantity(self):
        for side in Side:
            with self.subTest(side=side):
                f = MarketFixture()
                f.liquidity(side, [34])
                request, events = f.market(181, side)
                messages = [event[1][2] for event in events]
                self.assertEqual([type(m) for m in messages], [OrderExecutedMsg, OrderCancelledMsg])
                self.assertEqual([m.order.quantity for m in messages], [34, 147])
                self.assertEqual(request[1][2].order.quantity, 181)
                self.assertIsNone(messages[1].order.fill_price)
                # Expiry must use the same exchange pipeline as fills.
                self.assertEqual(events[0][0], events[1][0])
                self.assertEqual(events[0][0] - request[0], f.exchange.pipeline_delay + 1 + 7)
                for event in events:
                    f.deliver(event)
                self.assertEqual(f.agent.orders, {})
                self.assertEqual(f.book.get_transacted_volume(),
                                 (34, 0) if side == Side.BID else (0, 34))

    def test_full_multilevel_fill_needs_no_cancel(self):
        for side in Side:
            with self.subTest(side=side):
                f = MarketFixture()
                f.liquidity(side, [20, 14])
                _, events = f.market(34, side)
                self.assertEqual(len(events), 2)
                for event in events:
                    self.assertIsInstance(event[1][2], OrderExecutedMsg)
                    f.deliver(event)
                self.assertEqual(f.agent.orders, {})
                status = next(iter(f.agent.order_status.values()))
                self.assertEqual((status['active_qty'], status['executed_qty'], status['cancelled_qty']), (0, 34, 0))

    def test_all_ack_orders_preserve_pending_fills_and_accounting(self):
        for agent_class in (TradingAgent, CoreBackgroundAgent):
            for side in Side:
                for sequence in permutations(range(3)):
                    with self.subTest(agent=agent_class.__name__, side=side, sequence=sequence):
                        f = MarketFixture(agent_class)
                        f.liquidity(side, [20, 14])
                        _, events = f.market(181, side)
                        self.assertEqual(len(events), 3)
                        filled = cancelled = value = 0
                        with warnings.catch_warnings():
                            warnings.simplefilter('error')
                            for index in sequence:
                                message = events[index][1][2]
                                if isinstance(message, OrderExecutedMsg):
                                    filled += message.order.quantity
                                    value += message.order.quantity * message.order.fill_price
                                else:
                                    cancelled += message.order.quantity
                                f.deliver(events[index])
                                unresolved = sum(o.quantity for o in f.agent.orders.values())
                                self.assertEqual(unresolved + filled + cancelled, 181)
                                sign = 1 if side == Side.BID else -1
                                self.assertEqual(f.agent.get_holdings('X'), sign * filled)
                                self.assertEqual(f.agent.holdings['CASH'], 100000 - sign * value)
                                if agent_class is CoreBackgroundAgent:
                                    status = f.agent.order_status[message.order.order_id]
                                    self.assertEqual((status['active_qty'], status['executed_qty'], status['cancelled_qty']),
                                                     (unresolved, filled, cancelled))
                        self.assertEqual(f.agent.orders, {})

    def test_bridge_waits_for_delayed_fills_after_cancel(self):
        f = MarketFixture()
        f.liquidity(Side.ASK, [20, 14])
        _, events = f.market(181, Side.ASK)
        self.assertEqual(len(events), 3)
        for index, expected in ((2, 'wait'), (0, 'wait'), (1, 'hold')):
            f.deliver(events[index])
            plan = dispatch_sell_allocation(f.agent, [0., 0., 0., 1.],
                                            ExecutionConfig(), set(), Side.ASK)
            self.assertEqual(plan.phase, expected)
            if expected == 'wait':
                self.assertEqual(plan.note, 'Market order is still unresolved')

    def test_bridge_can_submit_again_after_partial_market_fill(self):
        f = MarketFixture()
        f.liquidity(Side.ASK, [458])
        config = ExecutionConfig()
        plan = dispatch_sell_allocation(f.agent, [1., 0., 0., 0.], config, set(), Side.ASK)
        self.assertEqual(plan.phase, 'submit')
        f.pump()
        self.assertEqual(-f.agent.get_holdings('X'), 458)
        self.assertEqual(f.agent.orders, {})
        f.liquidity(Side.ASK, [542])
        plan = dispatch_sell_allocation(f.agent, [1., 0., 0., 0.], config, set(), Side.ASK)
        self.assertEqual(plan.phase, 'submit')
        self.assertEqual(sum(o.quantity for o in f.agent.orders.values()), 542)
        f.pump()
        self.assertEqual(-f.agent.get_holdings('X'), 1000)
        self.assertEqual(f.agent.orders, {})

    def test_regular_limit_cancel_still_removes_live_order(self):
        f = MarketFixture()
        f.agent.place_limit_order('X', 100, Side.ASK, 101)
        f.pump()
        order = next(iter(f.agent.orders.values()))
        f.agent.cancel_order(order)
        f.pump()
        self.assertEqual(f.agent.orders, {})
        self.assertEqual(f.book.get_l2_ask_data(), [])
        self.assertEqual(f.agent.get_holdings('X'), 0)

    def test_partial_limit_cancel_reserves_unacknowledged_fills(self):
        for agent_class in (TradingAgent, CoreBackgroundAgent):
            for sequence in permutations(range(2)):
                with self.subTest(agent=agent_class.__name__, sequence=sequence):
                    f = MarketFixture(agent_class)
                    f.agent.place_limit_order('X', 181, Side.ASK, 100)
                    f.pump()
                    original = next(iter(f.agent.orders.values()))
                    order_id = original.order_id
                    events = []

                    def collect_notifications():
                        while not f.kernel.messages.empty():
                            event = f.kernel.messages.get_nowait()
                            if event[1][1] == f.agent.id:
                                events.append(event)
                            else:
                                f.deliver(event)

                    f.maker.place_market_order('X', 34, Side.BID)
                    collect_notifications()
                    self.assertEqual(len(events), 1)
                    self.assertIsInstance(events[0][1][2], OrderExecutedMsg)
                    f.agent.cancel_order(original)
                    collect_notifications()
                    self.assertEqual(len(events), 2)
                    self.assertIsInstance(events[1][1][2], OrderCancelledMsg)
                    self.assertEqual(events[1][1][2].order.quantity, 147)

                    filled = cancelled = 0
                    pending = {order_id}
                    with warnings.catch_warnings():
                        warnings.simplefilter('error')
                        for index in sequence:
                            message = events[index][1][2]
                            if isinstance(message, OrderExecutedMsg):
                                filled += message.order.quantity
                            else:
                                cancelled += message.order.quantity
                            f.deliver(events[index])
                            unresolved = sum(o.quantity for o in f.agent.orders.values())
                            self.assertEqual(unresolved + filled + cancelled, 181)
                            self.assertEqual(f.agent.get_holdings('X'), -filled)
                            self.assertEqual(f.agent.holdings['CASH'], 100000 + 100*filled)
                            if agent_class is CoreBackgroundAgent:
                                status = f.agent.order_status[order_id]
                                self.assertEqual((status['active_qty'], status['executed_qty'],
                                                  status['cancelled_qty']),
                                                 (unresolved, filled, cancelled))
                            if filled + cancelled < 181:
                                plan = dispatch_sell_allocation(
                                    f.agent, [1., 0., 0., 0.], ExecutionConfig(),
                                    pending, Side.ASK)
                                self.assertEqual(plan.phase, 'wait')
                                self.assertFalse(plan.submissions)
                    self.assertEqual(f.agent.orders, {})


if __name__ == '__main__':
    unittest.main()
