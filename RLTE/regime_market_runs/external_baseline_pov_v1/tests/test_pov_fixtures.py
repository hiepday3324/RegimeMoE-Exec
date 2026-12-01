
"""Native matcher and policy fixtures. This module starts no simulator episodes."""
from pathlib import Path
import sys
import unittest
import warnings

OWNER = Path(__file__).resolve().parents[1]
ROOT = OWNER.parent.parent
sys.path[0:0] = [str(OWNER/"src"),str(ROOT)]

from pov_environment import make_pov_market
from pov_agent import POVAgent, POV_ID, child_quantities, external_coefficient
from pov_ledger import TradeLedger
from limit_order_book.limit_order_book import Cancellation, LimitOrder, LimitOrderBook, MarketOrder


def venue():
    return LimitOrderBook(["a","b",POV_ID],level=30)


def message(book, order):
    return book.process_order_list([order])


class LedgerFixtures(unittest.TestCase):
    def test_single_trade_and_zero_volume_updates(self):
        ledger,book = TradeLedger(POV_ID),venue()
        resting = LimitOrder("a","ask",1010,4,0)
        ledger.record_batch(0,message(book,resting))
        self.assertEqual(ledger.external_as_of(10),0)
        ledger.record_batch(1,[])
        ledger.record_batch(2,message(book,MarketOrder("b","ask",3,11)))
        trade, = list(ledger.trades())
        self.assertEqual((trade.time,trade.resting_owner,trade.aggressor,trade.price,trade.lots,trade.resting_order_id),
                         (11,"a","b",1010,3,resting.order_id))
        self.assertEqual(ledger.external_lots,3)
        ledger.record_batch(3,message(book,Cancellation("a",resting.order_id,12)))
        self.assertEqual(ledger.external_as_of(15),3)

    def test_multilevel_and_fifo_across_grouped_counterparties(self):
        ledger,book = TradeLedger(POV_ID),venue()
        orders = [LimitOrder(owner,"bid",price,qty,0) for owner,price,qty in
                  [("a",1000,2),("b",1000,1),("a",1000,3),("b",999,4)]]
        ledger.record_batch(0,book.process_order_list(orders))
        native = message(book,MarketOrder("b","bid",7,2))
        self.assertTrue(native[0].passive_fills["b"][-1].partial_fill)
        ledger.record_batch(1,native)
        rows = list(ledger.trades())
        self.assertEqual([r.resting_order_id for r in rows],[o.order_id for o in orders])
        self.assertEqual([(r.price,r.lots) for r in rows],[(1000,2),(1000,1),(1000,3),(999,1)])
        self.assertEqual(ledger.external_lots,7)
        self.assertEqual(sum(r.price*r.lots for r in rows),native[0].execution_price)

    def test_excludes_aggressive_and_passive_own_legs(self):
        ledger,book = TradeLedger(POV_ID),venue()
        message(book,LimitOrder(POV_ID,"ask",1010,2,0))
        message(book,LimitOrder("b","ask",1010,4,0))
        ledger.record_batch(0,message(book,MarketOrder("a","ask",5,10)))
        self.assertEqual((ledger.external_lots,ledger.execution_lots),(3,2))
        ledger.record_batch(1,message(book,MarketOrder(POV_ID,"ask",1,11)))
        self.assertEqual((ledger.external_lots,ledger.execution_lots),(3,3))

    def test_idempotent_redelivery_and_conflicting_duplicate(self):
        ledger,book = TradeLedger(POV_ID),venue()
        message(book,LimitOrder("a","bid",1000,4,0))
        first = message(book,MarketOrder("b","bid",1,5))
        second = message(book,MarketOrder("b","bid",2,5))
        ledger.record_batch(0,first)
        ledger.record_batch(0,first)
        self.assertEqual(ledger.external_lots,1)
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            ledger.record_batch(0,second)
        with self.assertRaisesRegex(ValueError,"two batch identities"):
            ledger.record_batch(1,first)
        with self.assertRaisesRegex(ValueError,"appears twice"):
            ledger.record_batch(1,second + second)
        ledger.record_batch(1,second)
        self.assertEqual(ledger.external_lots,3)
        self.assertEqual([r.identity for r in ledger.trades()],[(0,0,0),(1,0,0)])

    def test_rejects_unmatched_proceeds_and_out_of_order_batches(self):
        ledger,book = TradeLedger(POV_ID),venue()
        message(book,LimitOrder("a","bid",1000,4,0))
        got = message(book,MarketOrder("b","bid",1,5))
        with self.assertRaisesRegex(ValueError,"Nonconsecutive"):
            ledger.record_batch(1,got)
        got[0].execution_price = 999.
        with self.assertRaisesRegex(ValueError,"proceeds"):
            ledger.record_batch(0,got)
        self.assertEqual(ledger.batch_count,0)

    def test_causality_same_timestamp_warmup_and_episode_reset(self):
        ledger,book = TradeLedger(POV_ID),venue()
        message(book,LimitOrder("a","bid",1000,5,-3))
        ledger.record_batch(0,message(book,MarketOrder("b","bid",1,-2)))
        opening = ledger.external_as_of(0)
        decision = ledger.external_as_of(15)
        at_tie = message(book,MarketOrder("b","bid",2,15))
        ledger.record_batch(1,at_tie)
        self.assertEqual((opening,decision,ledger.external_as_of(15)),(0,0,2))
        ledger.record_batch(2,message(book,MarketOrder("b","bid",1,16)))
        with self.assertRaisesRegex(ValueError,"after this decision"):
            ledger.external_as_of(15)
        self.assertEqual(len(list(ledger.trades())),3)
        ledger.reset()
        self.assertEqual((list(ledger.trades()),ledger.external_lots,ledger.execution_lots,ledger.batch_count),
                         ([],0,0,0))
        ledger.record_batch(0,at_tie)
        self.assertEqual(ledger.external_lots,2)


class PolicyFixtures(unittest.TestCase):
    def settled(self,actor,book,orders):
        return actor.update_position_from_message_list(book.process_order_list(orders))

    def test_integer_fractional_entitlement_and_filled_inventory_clipping(self):
        rho = external_coefficient(10)
        points = [child_quantities(20,rho,x,0) for x in (0,1,8,9,17,18,999)]
        self.assertEqual(points,[(0,0),(0,0),(0,0),(1,1),(1,1),(2,2),(20,20)])
        self.assertEqual(child_quantities(20,rho,999,19),(20,1))
        self.assertEqual(child_quantities(20,rho,90,12),(10,0))
        self.assertEqual([str(external_coefficient(x)) for x in (5,10,15,20,30,40)],
                         ["1/19","1/9","3/17","1/4","3/7","2/3"])

    def test_opening_no_op_and_partial_fill_preserves_execution_deficit(self):
        actor,book = POVAgent(20,40),venue()
        self.settled(actor,book,[LimitOrder("a","bid",1000,20,-3),LimitOrder("a","ask",1002,10,-3)])
        self.settled(actor,book,[MarketOrder("b","bid",5,-2)])
        self.assertEqual(actor.generate_order(book,0),[])
        self.assertEqual(actor.reference_bid_price,1000)
        self.settled(actor,book,[MarketOrder("b","bid",15,2),LimitOrder("a","bid",1000,3,2)])
        first = actor.generate_order(book,15)
        self.assertEqual(first[0].volume,10)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            _,done = self.settled(actor,book,first)
        self.assertTrue(any("not fully executed" in str(w.message) for w in emitted))
        self.assertEqual((done,actor.volume,actor.ledger.external_lots,actor.ledger.execution_lots),(False,17,15,3))
        self.settled(actor,book,[LimitOrder("a","bid",999,30,16)])
        retry = actor.generate_order(book,30)
        self.assertEqual(retry[0].volume,7)
        self.settled(actor,book,retry)
        self.assertEqual((actor.volume,actor.ledger.external_lots,actor.ledger.execution_lots),(10,15,10))
        self.assertEqual(actor.generate_order(book,45),[])
        terminal = actor.generate_order(book,150)
        self.assertEqual([(o.type,o.side,o.volume) for o in terminal],[("market","bid",10)])
        _,done = self.settled(actor,book,terminal)
        self.assertTrue(done)
        self.assertEqual((actor.volume,actor.ledger.external_lots,actor.ledger.execution_lots),(0,15,20))
        self.assertAlmostEqual(actor.cummulative_reward,-17/20)

    def test_natural_completion_and_duplicate_execution_blocked(self):
        actor,book = POVAgent(20,40),venue()
        self.settled(actor,book,[LimitOrder("a","bid",1000,100,-1),LimitOrder("a","ask",1002,2,-1)])
        self.assertEqual(actor.generate_order(book,0),[])
        with self.assertRaisesRegex(RuntimeError,"duplicated"):
            actor.generate_order(book,0)
        self.settled(actor,book,[MarketOrder("b","bid",60,1)])
        order, = actor.generate_order(book,15)
        self.assertEqual(order.volume,20)
        _,done = self.settled(actor,book,[order])
        self.assertTrue(done)
        with self.assertRaisesRegex(RuntimeError,"post-completion"):
            actor.generate_order(book,30)

    def test_isolated_construction_and_actor_reset(self):
        first = make_pov_market(20,"Stationary",0,5)
        second = make_pov_market(60,"S5",0,40)
        a,b = (env.agents[env.execution_agent_id] for env in (first,second))
        self.assertEqual((a.initial_volume,b.initial_volume),(20,60))
        self.assertIsNot(a.ledger,b.ledger)
        self.assertIsNot(first.depth_effect.initial_shape,second.depth_effect.initial_shape)
        a.ledger.record_batch(0,[])
        a.reset()
        self.assertEqual((a.ledger.batch_count,a.decisions,a.volume,b.ledger.batch_count),(0,[],20,0))
        self.assertEqual(set(vars(a)),{"initial_volume","agent_id","priority","start_time","time_delta","terminal_time",
            "rho","ledger","decisions","volume","active_volume","cummulative_reward","reference_bid_price",
            "market_buys","market_sells","limit_buys","limit_sells"})
        self.assertIsNone(getattr(first.agents["strategic_agent"],"plan",None))
        self.assertEqual(second.agents["strategic_agent"].plan.effective_times,(36,75,114))


if __name__=="__main__":
    unittest.main(verbosity=2)
