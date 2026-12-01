
"""Episode-local ledger of realized native matches, in native processing order."""
from dataclasses import dataclass
import math
from weakref import WeakSet


def lots(value):
    """Native volumes can be float64 even when the quantities are integer lots."""
    if not math.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError(f"Expected a nonnegative integer lot count, received {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class Trade:
    batch_index: int
    message_index: int
    leg_index: int
    time: float
    price: float
    lots: int
    aggressor: str
    resting_owner: str
    resting_order_id: int
    execution_participant: bool

    @property
    def identity(self):
        return (self.batch_index, self.message_index, self.leg_index)


class TradeLedger:
    def __init__(self, execution_owner, start=0):
        self.execution_owner = execution_owner
        self.start = start
        self.reset()

    def reset(self):
        self.external_lots = 0
        self.execution_lots = 0
        self.last_trade_time = -math.inf
        self._batches = []
        self._market_messages = WeakSet()

    @property
    def batch_count(self):
        return len(self._batches)

    def trades(self):
        for batch in self._batches:
            yield from batch

    def external_as_of(self, time):
        if self.last_trade_time > time:
            raise ValueError("The ledger already contains a trade after this decision time.")
        return self.external_lots

    def record_batch(self, batch_index, messages):
        """Accept one post-match notification for each original execution-account update.

        Its episode-local batch index is stable on redelivery. Distinct market
        orders at the same timestamp each keep their own event/message identity.
        """
        if type(batch_index) is not int or not 0 <= batch_index <= self.batch_count:
            raise ValueError("Nonconsecutive native match batch.")
        market = [msg for msg in messages if msg.type=="market"]
        if len(set(market)) != len(market):
            raise ValueError("A native market-fill message appears twice in one batch.")
        batch = tuple(trade for index,message in enumerate(messages) if message.type=="market"
                      for trade in self._market_legs(batch_index,index,message))
        if batch_index < self.batch_count:
            if self._batches[batch_index] != batch:
                raise ValueError("Conflicting notification for the same native match batch.")
            return
        if any(msg in self._market_messages for msg in market):
            raise ValueError("One native market-fill message was delivered under two batch identities.")
        clock = self.last_trade_time
        own = external = 0
        for trade in batch:
            if trade.time < clock:
                raise ValueError("Out-of-order native trade timestamp.")
            clock = trade.time
            if trade.time >= self.start:
                if trade.execution_participant:
                    own += trade.lots
                else:
                    external += trade.lots
        self._batches.append(batch)
        self._market_messages.update(market)
        self.last_trade_time = clock
        self.external_lots += external
        self.execution_lots += own

    def _market_legs(self, batch, index, message):
        order = message.order
        aggressor, side, time = order.agent_id, order.side, float(order.time)
        if not isinstance(aggressor, str) or not aggressor or side not in ("bid","ask") or not math.isfinite(time):
            raise ValueError("Invalid native market trade identity.")
        legs = []
        for resting_owner,orders in message.passive_fills.items():
            for fill in orders:
                resting = fill.order
                if (not isinstance(resting_owner,str) or not resting_owner or resting.agent_id!=resting_owner or
                    resting.side!=side or resting.order_id is None or not math.isfinite(resting.price)):
                    raise ValueError("A priced native passive fill lacks matching owner or order identity.")
                quantity = lots(fill.filled_volume)
                if quantity==0:
                    raise ValueError("A native priced leg has no actual volume.")
                legs.append((float(resting.price),int(resting.order_id),quantity,resting_owner))
        if len({leg[1] for leg in legs})!=len(legs):
            raise ValueError("A resting order occurs twice in one sweep.")
        realized = sum(leg[2] for leg in legs)
        if (realized!=lots(message.filled_volume) or realized>lots(order.volume) or
            sum(price*qty for price,_,qty,_ in legs)!=message.execution_price):
            raise ValueError("Native realized volume or proceeds disagree with the priced legs.")
        # Native returns legs grouped by owner. Apply its actual price/FIFO
        # ordering across owners: descending bid or ascending ask, then order ID.
        direction = -1 if side=="bid" else 1
        legs.sort(key=lambda leg:(direction*leg[0],leg[1]))
        for j,(price,order_id,quantity,owner) in enumerate(legs):
            yield Trade(batch,index,j,time,price,quantity,aggressor,owner,order_id,
                        self.execution_owner in (aggressor,owner))
