"""Book mutation timestamps must allow causal frequency subscriptions to advance."""
import pytest

from abides_markets.agents.exchange_agent import ExchangeAgent
from abides_markets.messages.marketdata import L2DataMsg
from abides_markets.orders import LimitOrder, MarketOrder, Side

from . import setup_book_with_orders, SYMBOL


@pytest.mark.parametrize('side', list(Side))
def test_successful_add_and_partial_full_matches_advance_timestamp(side):
    book, owner, _ = setup_book_with_orders()
    owner.current_time = 100
    price = 100 if side == Side.BID else 101
    book.handle_limit_order(LimitOrder(1, 10, SYMBOL, 30, side, price))
    assert book.last_update_ts == 100
    owner.current_time = 200
    incoming_side = Side.ASK if side == Side.BID else Side.BID
    book.handle_market_order(MarketOrder(2, 20, SYMBOL, 10, incoming_side))
    assert book.last_update_ts == 200
    owner.current_time = 300
    book.handle_market_order(MarketOrder(2, 30, SYMBOL, 20, incoming_side))
    assert book.last_update_ts == 300


def test_no_match_or_rejected_order_does_not_advance_timestamp():
    book, owner, _ = setup_book_with_orders(bids=[(100, [30])])
    before = book.last_update_ts
    owner.current_time = 200
    assert book.execute_order(LimitOrder(2, 10, SYMBOL, 10, Side.ASK, 101)) is None
    assert book.last_update_ts == before
    with pytest.warns(UserWarning):
        book.handle_limit_order(LimitOrder(2, 10, SYMBOL, 10, Side.ASK, -1))
    assert book.last_update_ts == before


def test_frequency_subscriber_receives_add_and_fill_updates_at_exchange_time():
    exchange = ExchangeAgent(0, 0, 1000, [SYMBOL], book_logging=False)
    messages = []
    exchange.send_message = lambda recipient, message: messages.append(message)
    subscriber = ExchangeAgent.L2DataSubscription(
        agent_id=9, last_update_ts=0, freq=100, depth=5)
    exchange.data_subscriptions[SYMBOL] = [subscriber]
    book = exchange.order_books[SYMBOL]

    exchange.current_time = 200
    book.handle_limit_order(LimitOrder(1, 10, SYMBOL, 30, Side.BID, 100))
    exchange.publish_order_book_data()
    exchange.current_time = 400
    book.handle_limit_order(LimitOrder(1, 10, SYMBOL, 30, Side.ASK, 101))
    exchange.publish_order_book_data()
    exchange.current_time = 600
    book.handle_market_order(MarketOrder(2, 20, SYMBOL, 10, Side.ASK))
    exchange.publish_order_book_data()

    snapshots = [message for message in messages if isinstance(message, L2DataMsg)]
    assert [message.exchange_ts for message in snapshots] == [200, 400, 600]
    assert snapshots[0].asks == []
    assert snapshots[1].bids == [(100, 30)]
    assert snapshots[1].asks == [(101, 30)]
    assert snapshots[2].bids == [(100, 20)]
    assert snapshots[2].asks == [(101, 30)]
    assert subscriber.last_update_ts == 600
