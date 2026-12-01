
"""Causal native market-order POV execution."""
from dataclasses import dataclass
from fractions import Fraction
import math

from limit_order_book.limit_order_book import MarketOrder
from simulation.agents import ExecutionAgent

from pov_ledger import TradeLedger, lots

POV_ID = "pov_agent"
RATES = (5,10,15,20,30,40)


def external_coefficient(total_percent):
    if type(total_percent) is not int or total_percent not in RATES:
        raise ValueError("Use one of the six registered total-volume participation rates.")
    return Fraction(total_percent,100-total_percent)


@dataclass(frozen=True, slots=True)
class Decision:
    time: int
    observed_batches: int
    external_lots: int
    filled_lots: int
    target_lots: int
    requested_lots: int
    terminal: bool


def child_quantities(parent, rho, external, filled):
    target = min(parent,(rho.numerator*external)//rho.denominator)
    return target, min(parent-filled,max(0,target-filled))


class POVAgent(ExecutionAgent):
    """The policy uses aggregate volume and executed inventory at native decisions."""
    def __init__(self,parent,total_percent,start_time=0,time_delta=15,terminal_time=150):
        self.rho = external_coefficient(total_percent)
        self.ledger = TradeLedger(POV_ID,start_time)
        self.start_time = start_time
        self.time_delta = time_delta
        self.terminal_time = terminal_time
        super().__init__(parent,POV_ID,0)

    def reset(self):
        super().reset()
        self.ledger.reset()
        self.decisions = []

    def initial_event(self):
        return self.start_time,self.priority,self.agent_id

    def new_event(self,time,event):
        if event!=self.agent_id or not self.start_time<=time<=self.terminal_time:
            raise RuntimeError("Unexpected native POV event.")
        if time < self.terminal_time:
            return time+self.time_delta,self.priority,self.agent_id
        return None

    def update_position_from_message_list(self,messages):
        self.ledger.record_batch(self.ledger.batch_count,messages)
        result = super().update_position_from_message_list(messages)
        if (self.ledger.execution_lots!=self.initial_volume-self.volume or
            self.active_volume!=0 or self.limit_sells!=0 or self.limit_buys!=0 or self.market_buys!=0):
            raise RuntimeError("Market-order POV and native execution accounting diverged.")
        return result

    def generate_order(self,lob,time):
        if (not self.start_time<=time<=self.terminal_time or (time-self.start_time)%self.time_delta or
            self.volume<=0 or (self.decisions and time<=self.decisions[-1].time)):
            raise RuntimeError("Unexpected, duplicated or post-completion POV decision.")
        if time==self.start_time:
            self.reference_bid_price = lob.get_best_price("bid")
            if not math.isfinite(self.reference_bid_price):
                raise RuntimeError("The native warmed reference bid is unavailable.")
        if self.reference_bid_price is None:
            raise RuntimeError("The initial native execution boundary was missed.")

        external = self.ledger.external_as_of(time)
        remaining = lots(self.volume)
        filled = self.initial_volume-remaining
        target,requested = child_quantities(self.initial_volume,self.rho,external,filled)
        terminal = time==self.terminal_time
        if time==self.start_time and (external or filled or requested):
            raise RuntimeError("The initial POV decision must exclude warmup and be a no-op.")
        if terminal:
            requested = remaining
        self.decisions.append(Decision(int(time),self.ledger.batch_count,external,filled,target,requested,terminal))
        if terminal:
            return self.sell_remaining_position(lob,time)
        return [MarketOrder(self.agent_id,"bid",requested,time)] if requested else []
