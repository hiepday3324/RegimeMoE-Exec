from types import SimpleNamespace
from abides_ln.bridge import dispatch_sell_allocation
from abides_ln.config import ExecutionConfig


class FakeAgent:
    symbol = "ABM"

    def __init__(self):
        self.orders = {
            1: SimpleNamespace(
                quantity=100, limit_price=1001, time_placed=0, symbol="ABM", side="SELL"
            )
        }
        self.holdings = 0
        self.parsed_mkt_data = {"bids": [(1000, 1000)]}
        self.cancels = []
        self.submissions = []

    def get_holdings(self, symbol):
        return self.holdings

    def cancel_order(self, order):
        self.cancels.append(order)
        # Deliberately no deletion: exchange acknowledgement has not arrived.

    def place_market_order(self, symbol, quantity, side):
        self.submissions.append((quantity, None))

    def place_limit_order(self, symbol, quantity, side, price):
        self.submissions.append((quantity, price))


def test_racing_fill_and_cancellation_does_not_allow_oversell():
    agent = FakeAgent()
    pending = set()
    config = ExecutionConfig(limit_levels=1)
    first = dispatch_sell_allocation(agent, [1, 0, 0], config, pending, "SELL")
    assert first.phase == "cancel"
    assert len(agent.orders) == 1 and not agent.submissions
    # Forty shares fill while cancellation is in flight.
    agent.holdings = -40
    agent.orders[1].quantity = 60
    waiting = dispatch_sell_allocation(agent, [1, 0, 0], config, pending, "SELL")
    assert waiting.phase == "wait"
    assert len(agent.cancels) == 1 and not agent.submissions
    # The remaining order is cancelled and the acknowledgement arrives.
    del agent.orders[1]
    final = dispatch_sell_allocation(agent, [1, 0, 0], config, pending, "SELL")
    assert final.phase == "submit"
    assert agent.submissions == [(60, None)]
    assert not pending
