
"""Deterministic native order/account tests using LOB fixtures only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import math
import sys
import unittest
import warnings

import numpy as np

OWNER = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(OWNER / "src"), str(OWNER.parent.parent)]
from compatibility_adapter import (CONFIG_NAMES, LOTS, NATIVE_STRATEGIES, SCENARIOS,
                                    CompatibleMarket, make_market)
from sl_twap_trace import fingerprint, order_record, reference_market
from limit_order_book.limit_order_book import LimitOrder, LimitOrderBook, MarketOrder
from simulation.market_gym import Market, RLAgent


def globals_state():
    namespace = Market.__init__.__globals__
    return [(name, id(namespace[name]), fingerprint(namespace[name])) for name in CONFIG_NAMES]


def seed_book(owner, *, asks=True, bid_lots=400):
    lob = LimitOrderBook(["venue", owner], level=30)
    orders = [LimitOrder("venue", "bid", 1000, float(bid_lots), -1)]
    if asks:
        orders.append(LimitOrder("venue", "ask", 1004, 1.0, -1))
    lob.process_order_list(orders)
    return lob


def match(actor, lob, orders):
    messages = lob.process_order_list(orders)
    result = actor.update_position_from_message_list(messages)
    assert actor.active_volume == sum(lob.order_map[i].volume for i in lob.order_map_by_agent[actor.agent_id])
    return result, messages


class NativeStrategyFixture(unittest.TestCase):
    def pair(self, policy, lots, scenario="Stationary"):
        agent_id, actor_type = NATIVE_STRATEGIES[policy]
        arguments = dict(volume=lots, start_time=0, terminal_time=150, priority=0)
        if policy == "TWAP":
            arguments["time_delta"] = 15
        # Constructor-only seed. No environment reset or full simulator episode.
        candidate = make_market(policy, lots, scenario, 0).agents[agent_id]
        self.assertIs(type(candidate), actor_type)
        self.assertIs(candidate.generate_order.__func__, actor_type.generate_order)
        return actor_type(**arguments), candidate

    def test_native_order_placement_resting_partial_and_terminal(self):
        for lots in LOTS:
            for name in NATIVE_STRATEGIES:
                with self.subTest(lots=lots, policy=name):
                    tapes = []
                    for actor in self.pair(name, lots):
                        owner = actor.agent_id
                        lob = seed_book(owner)
                        quantity = lots if name == "SL" else lots//10
                        first = actor.generate_order(lob, 0)
                        self.assertEqual(len(first), 1)
                        self.assertEqual((first[0].side, first[0].time, first[0].price, first[0].volume),
                                         ("ask",0,1004,quantity))
                        self.assertEqual(actor.reference_bid_price, 1000)
                        match(actor,lob,first)
                        original = first[0].order_id
                        self.assertEqual(actor.new_event(0,owner)[:2], (150 if name=="SL" else 15,0))
                        result, messages = match(actor,lob,[MarketOrder("venue","ask",2,1)])
                        self.assertEqual(result[1],False)
                        self.assertEqual([(fill.filled_volume, fill.partial_fill) for fill in
                                          messages[0].passive_fills[owner]],[(1,True)])
                        self.assertEqual(lob.order_map[original].volume, quantity-1)
                        schedule = [] if name=="SL" else list(range(15,150,15))
                        later = []
                        for t in schedule:
                            order, = actor.generate_order(lob,t)
                            later.append(order_record(order,str))
                            self.assertEqual((order.side,order.price,order.volume,order.time),("ask",1001,quantity,t))
                            match(actor,lob,[order])
                            self.assertIn(original,lob.order_map_by_agent[owner])
                        expected = 1 if name=="SL" else 10
                        self.assertEqual(len(lob.order_map_by_agent[owner]),expected)
                        terminal = actor.generate_order(lob,150)
                        self.assertEqual({order.order_id for order in terminal[:-1]}, lob.order_map_by_agent[owner])
                        self.assertTrue(all(order.type=="cancellation" for order in terminal[:-1]))
                        self.assertEqual((terminal[-1].type,terminal[-1].side,terminal[-1].volume,terminal[-1].time),
                                         ("market","bid",lots-1,150))
                        end, messages = match(actor,lob,terminal)
                        self.assertEqual((end[1],actor.active_volume,actor.volume,actor.limit_sells,actor.market_sells),
                                         (True,0,0,1,lots-1))
                        self.assertAlmostEqual(actor.cummulative_reward,4/lots)
                        tapes.append((later,[order_record(order,str) for order in terminal],actor.cummulative_reward))
                    self.assertEqual(tapes[0],tapes[1])

    def test_native_sl_can_finish_naturally(self):
        for actor in self.pair("SL",20):
            lob = seed_book(actor.agent_id)
            match(actor,lob,actor.generate_order(lob,0))
            (reward,done),_ = match(actor,lob,[MarketOrder("venue","ask",21,8)])
            self.assertEqual((done,actor.volume,actor.active_volume,actor.market_sells),(True,0,0,0))
            self.assertEqual(reward,4.)

    def test_native_empty_ask_behavior_is_retained(self):
        for actor in self.pair("SL",20):
            # SL asks for the native best ask (NaN here). The native LOB rejects
            # a non-priced ask on a populated bid side. The adapter adds no fallback.
            lob = seed_book(actor.agent_id,asks=False)
            order, = actor.generate_order(lob,0)
            self.assertTrue(math.isnan(order.price))
            with self.assertRaises(AssertionError):
                match(actor,lob,[order])
        for actor in self.pair("TWAP",20):
            lob = seed_book(actor.agent_id,asks=False)
            order, = actor.generate_order(lob,0)
            self.assertEqual(order.price,1001)
            match(actor,lob,[order])

    def test_native_insufficient_liquidation_is_not_repaired(self):
        for name in NATIVE_STRATEGIES:
            for actor in self.pair(name,20):
                lob = seed_book(actor.agent_id,bid_lots=3)
                match(actor,lob,actor.generate_order(lob,0))
                with warnings.catch_warnings(record=True) as emitted:
                    warnings.simplefilter("always")
                    (reward,done),messages = match(actor,lob,actor.generate_order(lob,150))
                self.assertEqual((done,actor.volume,actor.active_volume,actor.market_sells),(False,17,0,3))
                self.assertEqual(messages[-1].filled_volume,3)
                self.assertTrue(any("not fully executed" in str(item.message) for item in emitted))

    def test_private_configuration_in_interleaved_constructors(self):
        baseline = globals_state()
        records = [(p,l,s) for p in NATIVE_STRATEGIES for l in LOTS for s in SCENARIOS]
        for order in (records, list(reversed(records)), records[::2] + records[1::2]):
            with ThreadPoolExecutor(max_workers=4) as pool:
                instances = list(pool.map(lambda r: make_market(*r,seed=0),order))
            for (name,lots,sc),env in zip(order,instances):
                actor = env.agents[env.execution_agent_id]
                strategic = env.agents["strategic_agent"]
                self.assertEqual(actor.initial_volume,lots)
                self.assertEqual(getattr(getattr(strategic,"plan",None),"effective_times",()),SCENARIOS[sc])
                self.assertEqual(len(env.agents),5)
            for i,first in enumerate(instances):
                noise = first.agents["noise_agent"]
                for other in instances[i+1:]:
                    alternative = other.agents["noise_agent"]
                    self.assertIsNot(noise.np_random,alternative.np_random)
                    for field in ("limit_intensities","cancel_intensities","damping_weights"):
                        self.assertFalse(np.shares_memory(getattr(noise,field),getattr(alternative,field)))
                    self.assertFalse(np.shares_memory(first.depth_effect.initial_shape,other.depth_effect.initial_shape))
            self.assertEqual(globals_state(),baseline)

    def test_legacy_depth_scale_matches_a_real_rl_callback(self):
        for lots in LOTS:
            heuristic = make_market("SL",lots,"Stationary",0)
            rl = reference_market(lots,"Stationary",0)
            actor = rl.agents[rl.execution_agent_id]
            self.assertIs(type(actor),RLAgent)
            books = [seed_book(a) for a in ("sl_agent","rl_agent")]
            data = books[0].data
            rows = (data.bid_volumes[-1],data.ask_volumes[-1])
            old = [row.copy() for row in rows]
            heuristic.depth_effect.apply(books[0])
            actor.get_observation(0,books[1])
            np.testing.assert_array_equal(actor.initial_shape,heuristic.depth_effect.initial_shape)
            for idx,(hand,native) in enumerate(zip(rows,(books[1].data.bid_volumes[-1],books[1].data.ask_volumes[-1]))):
                self.assertTrue(np.shares_memory(hand[:5],hand))
                np.testing.assert_array_equal(native,hand)
                np.testing.assert_array_equal(old[idx][5:],hand[5:])
            self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(old,rows)))

    def test_heuristic_refuses_to_receive_an_external_action(self):
        market = make_market("SL",20,"Stationary",0)
        self.assertIsInstance(market,CompatibleMarket)
        with self.assertRaises(ValueError):
            market.transition(np.array([1.]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
