"""Offline fixtures. Market event processing is forbidden in this suite."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from limit_order_book.limit_order_book import LimitOrder, LimitOrderBook, MarketOrder
from regimemoe.baselines.execution import POLICIES, POV, EpisodeSpec, ExecutionRecord, build_market
from regimemoe.baselines.market import CONFIG_NAMES, SCENARIOS, NATIVE_STRATEGIES
from regimemoe.baselines.pov import POVAgent
from regimemoe.baselines.pov_ledger import TradeLedger
from simulation.market_gym import Market


ROOT = Path(__file__).resolve().parents[1]


def forbidden(*args, **kwargs):
    raise AssertionError("This fixture must never execute a native market episode.")


def book_fixture(owner):
    book = LimitOrderBook(["maker", "taker", owner], level=30)
    book.process_order_list([
        LimitOrder("maker", "bid", 10000, 200, -15),
        LimitOrder("maker", "ask", 10010, 2, -15),
    ])
    return book


def request(order):
    return (order.type, getattr(order, "side", None), getattr(order, "price", None),
            getattr(order, "volume", None), order.time)


class BaselineFixtures(unittest.TestCase):
    def setUp(self):
        for method in ("reset", "step", "transition"):
            self.enterContext(patch.object(Market, method, forbidden))

    def test_construct_unreset_markets_and_keep_native_priorities(self):
        native = Market.__init__.__globals__
        original = {name: deepcopy(native[name]) for name in CONFIG_NAMES}
        market_cells = product((20, 60), SCENARIOS, POLICIES)
        for inventory, scenario, policy in market_cells:
            with self.subTest(inventory=inventory, scenario=scenario, policy=policy):
                market = build_market(EpisodeSpec(inventory, scenario, policy, 0))
                self.addCleanup(market.close)
                actor = market.agents[market.execution_agent_id]
                initial, noise, strategic, observer = (
                    market.agents[name] for name in
                    ("initial_agent", "noise_agent", "strategic_agent", "observation_agent")
                )
                self.assertFalse(hasattr(market, "pq"))
                self.assertFalse(hasattr(market, "lob"))
                self.assertEqual((actor.start_time, actor.terminal_time, actor.initial_volume), (0, 150, inventory))
                self.assertEqual((observer.start_time, observer.terminal_time, observer.time_delta), (0, 135, 15))
                self.assertEqual((initial.start_time, noise.start_time, strategic.start_time), (-15, -15, -15))
                self.assertEqual((initial.priority, observer.priority, actor.priority, noise.priority,
                                  strategic.priority), (-2, -1, 0, 1, 2))
                self.assertEqual((strategic.time_delta, strategic.market_order_volume, strategic.limit_order_volume,
                                  strategic.forced_direction), (3, 1, 2, None))
                self.assertEqual(getattr(getattr(strategic, "plan", None), "effective_times", ()), SCENARIOS[scenario])
                self.assertIsNot(noise.np_random, strategic.rng)
                self.assertEqual(noise.np_random.bit_generator.state, strategic.rng.bit_generator.state)
                if policy == POV:
                    self.assertIs(type(actor), POVAgent)
                    self.assertEqual(actor.rho, Fraction(1, 9) if inventory == 20 else Fraction(3, 7))
                else:
                    self.assertIs(type(actor), NATIVE_STRATEGIES[policy][1])
        for name, config in original.items():
            self.assertEqual(config.keys(), native[name].keys())
            for key, value in config.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, native[name][key])
                elif isinstance(value, np.random.Generator):
                    self.assertEqual(value.bit_generator.state, native[name][key].bit_generator.state)
                else:
                    self.assertEqual(value, native[name][key])

    def test_sl_partial_fill_and_native_liquidation(self):
        for inventory in (20, 60):
            job = EpisodeSpec(inventory, "Stationary", "SL", 0)
            market = build_market(job)
            self.addCleanup(market.close)
            actor = market.agents[market.execution_agent_id]
            record = ExecutionRecord(job)
            record.attach(actor)
            book = book_fixture(actor.agent_id)
            opening = actor.generate_order(book, 0)
            self.assertEqual([request(o) for o in opening], [("limit", "ask", 10010, inventory, 0)])
            actor.update_position_from_message_list(book.process_order_list(opening))
            self.assertEqual(actor.new_event(0, actor.agent_id), (150, 0, actor.agent_id))
            fill = MarketOrder("taker", "ask", 5, 5)
            reward, done = actor.update_position_from_message_list(book.process_order_list([fill]))
            order_id = opening[0].order_id
            self.assertEqual((reward, done), (3 * 10 / inventory, False))
            self.assertEqual((actor.volume, actor.active_volume), (inventory - 3, inventory - 3))
            self.assertEqual(book.order_map_by_agent[actor.agent_id], {order_id})
            close = actor.generate_order(book, 150)
            self.assertEqual(close[0].order_id, order_id)
            self.assertEqual([request(o) for o in close],
                             [("cancellation", None, None, None, 150), ("market", "bid", None, inventory - 3, 150)])
            self.assertEqual(actor.update_position_from_message_list(book.process_order_list(close)), (0, True))
            self.assertEqual((record.quantity, record.passive, [f[7] for f in record.fills]),
                             (inventory, 3, [False, True]))

    def test_twap_equal_slices_keep_the_resting_order(self):
        for inventory in (20, 60):
            market = build_market(EpisodeSpec(inventory, "Stationary", "TWAP", 0))
            self.addCleanup(market.close)
            actor = market.agents[market.execution_agent_id]
            book = book_fixture(actor.agent_id)
            slice_size = inventory // 10
            opening = actor.generate_order(book, 0)
            self.assertEqual([request(o) for o in opening], [("limit", "ask", 10010, slice_size, 0)])
            actor.update_position_from_message_list(book.process_order_list(opening))
            actor.update_position_from_message_list(book.process_order_list([MarketOrder("taker", "ask", 3, 5)]))
            first_id = opening[0].order_id
            for time in range(15, 150, 15):
                self.assertEqual(actor.new_event(time - 15, actor.agent_id), (time, 0, actor.agent_id))
                orders = actor.generate_order(book, time)
                self.assertEqual([request(o) for o in orders], [("limit", "ask", 10001, slice_size, time)])
                actor.update_position_from_message_list(book.process_order_list(orders))
                self.assertEqual(book.order_map[first_id].volume, slice_size - 1)
            close = actor.generate_order(book, 150)
            self.assertEqual({o.order_id for o in close[:-1]}, book.order_map_by_agent[actor.agent_id])
            self.assertTrue(all(o.type == "cancellation" for o in close[:-1]))
            self.assertEqual(request(close[-1]), ("market", "bid", None, inventory - 1, 150))
            self.assertEqual(actor.update_position_from_message_list(book.process_order_list(close)), (0, True))

    def test_pov_counts_only_realized_native_matches_and_excludes_self_fills(self):
        market = build_market(EpisodeSpec(20, "Stationary", POV, 0))
        self.addCleanup(market.close)
        actor = market.agents[market.execution_agent_id]
        book = book_fixture(actor.agent_id)
        actor.update_position_from_message_list(book.process_order_list([
            MarketOrder("taker", "bid", 27, -3),  # Warmup.
        ]))
        self.assertEqual(actor.generate_order(book, 0), [])
        self.assertEqual(actor.reference_bid_price, 10000)
        actor.update_position_from_message_list(book.process_order_list([MarketOrder("taker", "bid", 8, 3)]))
        self.assertEqual(actor.generate_order(book, 15), [])
        actor.update_position_from_message_list(book.process_order_list([MarketOrder("taker", "bid", 1, 18)]))
        first = actor.generate_order(book, 30)
        self.assertEqual([request(o) for o in first], [("market", "bid", None, 1, 30)])
        actor.update_position_from_message_list(book.process_order_list(first))
        self.assertEqual((actor.ledger.external_lots, actor.ledger.execution_lots), (9, 1))
        self.assertEqual(actor.generate_order(book, 45), [])
        close = actor.generate_order(book, 150)
        self.assertEqual([request(o) for o in close], [("market", "bid", None, 19, 150)])
        actor.update_position_from_message_list(book.process_order_list(close))
        self.assertEqual((actor.ledger.external_lots, actor.ledger.execution_lots), (9, 20))

        # Inspect one native sweep with multiple owners and a partial execution.
        ledger = TradeLedger("execution")
        multi = LimitOrderBook(["maker", "taker", "execution"], level=30)
        multi.process_order_list([
            LimitOrder("execution", "ask", 10011, 2, 0),
            LimitOrder("maker", "ask", 10010, 3, 0),
        ])
        matches = multi.process_order_list([MarketOrder("taker", "ask", 7, 15)])
        ledger.record_batch(0, matches)
        ledger.record_batch(0, matches)
        self.assertEqual((ledger.external_as_of(15), ledger.execution_lots), (3, 2))
        self.assertEqual([(row.price, row.lots) for row in ledger.trades()], [(10010, 3), (10011, 2)])
        with self.assertRaises(ValueError):
            ledger.external_as_of(14)
        with self.assertRaises(ValueError):
            ledger.record_batch(1, matches)

    def test_depth_write_follows_one_native_call_even_at_terminal(self):
        market = build_market(EpisodeSpec(20, "S1", "SL", 0))
        self.addCleanup(market.close)
        for time in (0, 15, 22, 150):
            bid, ask = np.arange(2., 32.), np.arange(12., 42.)
            market.lob = SimpleNamespace(data=SimpleNamespace(best_bid_prices=[10000], best_ask_prices=[10020],
                                                               bid_volumes=[bid], ask_volumes=[ask]))
            expected_bid, expected_ask = bid.copy(), ask.copy()
            snapshot = (None, 0, time in (22, 150), {"time": time})

            def native_boundary(instance, action):
                self.assertIs(instance, market)
                self.assertIsNone(action)
                np.testing.assert_array_equal(bid, expected_bid)
                np.testing.assert_array_equal(ask, expected_ask)
                return snapshot

            with patch.object(Market, "transition", autospec=True, side_effect=native_boundary) as transition:
                with self.assertRaises(ValueError):
                    market.transition([0])
                self.assertIs(market.transition(), snapshot)
                transition.assert_called_once_with(market, None)
            denom = market.depth_effect.initial_shape[1:6]
            expected_bid[:5] /= denom
            expected_ask[:5] /= denom
            self.assertIs(market.lob.data.bid_volumes[-1], bid)
            self.assertIs(market.lob.data.ask_volumes[-1], ask)
            self.assertEqual(bid.tobytes(), expected_bid.tobytes())
            self.assertEqual(ask.tobytes(), expected_ask.tobytes())


    def test_entry_point_and_initialization_without_archives(self):
        files = (
            "experiments/__init__.py",
            "experiments/baselines/evaluate_baselines.py",
            "regimemoe/__init__.py",
            "regimemoe/common/__init__.py",
            "regimemoe/common/frozen_models.py",
            "regimemoe/environments/__init__.py",
            "regimemoe/environments/dynamic/__init__.py",
            "regimemoe/environments/dynamic/dual_clock.py",
            "regimemoe/environments/dynamic/dynamic_strategic.py",
            "regimemoe/routing/__init__.py",
            "regimemoe/routing/temporal/__init__.py",
            "regimemoe/routing/temporal/dual_clock.py",
            "simulation/market_gym.py",
            "simulation/agents.py",
            "limit_order_book/limit_order_book.py",
            "config/config.py",
            "initial_shape/noise_flow_65.npz",
            "models/manifest.json",
            "models/baselines/pov_strategic20.json",
            "models/baselines/pov_strategic60.json",
        )
        source = """
import os
from pathlib import Path
import sys

root = Path.cwd()
assert not (root / "regime_market_runs").exists() and not (root / ".git").exists()

def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        assert not {".git", "regime_market_runs"} & set(Path(os.fsdecode(args[0])).parts), args[0]
    if event == "subprocess.Popen" and args[0]:
        assert Path(args[0]).name not in ("git", "git.exe"), args[0]

sys.addaudithook(guard)
from experiments.baselines import evaluate_baselines
from regimemoe.baselines.execution import POLICIES, EpisodeSpec, build_market
from regimemoe.baselines.market import SCENARIOS
from simulation.market_gym import Market

def forbidden(*args, **kwargs):
    raise AssertionError("Native event processing is forbidden in this test")

Market.reset = Market.step = Market.transition = forbidden
assert Path(evaluate_baselines.__file__).is_relative_to(root)
for inventory in (20, 60):
    for scenario in SCENARIOS:
        for policy in POLICIES:
            market = build_market(EpisodeSpec(inventory, scenario, policy, 0))
            assert market.agents[market.execution_agent_id].initial_volume == inventory
            assert not hasattr(market, "pq")
            market.close()
evaluate_baselines.main(["--help"])
"""
        with TemporaryDirectory(prefix="isolated-baselines-") as directory:
            target = Path(directory)
            for name in files:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, path)
            shutil.copytree(ROOT / "regimemoe/baselines", target / "regimemoe/baselines", ignore=shutil.ignore_patterns(
                "__pycache__"))
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-B", "-c", source], cwd=target, env=env,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Heuristic POV", result.stdout)


if __name__ == "__main__":
    unittest.main()
