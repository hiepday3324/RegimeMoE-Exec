from abc import ABC
from dataclasses import dataclass
from typing import Optional

from abides_core import Message, NanosecondTime

from ..orders import LimitOrder, Order


@dataclass
class OrderBookMsg(Message, ABC):
    pass


@dataclass
class OrderAcceptedMsg(OrderBookMsg):
    order: LimitOrder


@dataclass
class OrderExecutedMsg(OrderBookMsg):
    order: Order
    # The exchange match time, independent of order placement and delivery time.
    # None preserves compatibility with callers constructing historic messages.
    execution_time: Optional[NanosecondTime] = None


@dataclass
class OrderCancelledMsg(OrderBookMsg):
    # For a market order, quantity is only its unmatched IOC remainder.
    order: Order


@dataclass
class OrderPartialCancelledMsg(OrderBookMsg):
    new_order: LimitOrder


@dataclass
class OrderModifiedMsg(OrderBookMsg):
    new_order: LimitOrder


@dataclass
class OrderReplacedMsg(OrderBookMsg):
    old_order: LimitOrder
    new_order: LimitOrder
