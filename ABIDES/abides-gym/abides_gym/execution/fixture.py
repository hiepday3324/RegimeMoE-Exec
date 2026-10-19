"""Static liquidity integration fixture using the real ABIDES exchange."""
import numpy as np

def fixture_config(seed, config, warmup_seconds, market_close_ns=None):
    """Real exchange/kernel with static liquidity; NOT a reference market model."""
    from abides_core.utils import str_to_ns
    from abides_markets.agents import ExchangeAgent, TradingAgent
    from abides_markets.orders import Side

    market_open = str_to_ns("09:30:00")
    market_close = market_close_ns if market_close_ns is not None else market_open + int(
        (warmup_seconds + config.step_seconds * (config.horizon_steps + 2))
        * 1_000_000_000
    )
    bid = 10_000 * config.tick_size

    class ConstantOracle:
        def get_daily_open_price(self, symbol, mkt_open, cents=True):
            return bid

    class StaticLiquidityAgent(TradingAgent):
        def __init__(self):
            super().__init__(
                1,
                starting_cash=100_000_000,
                random_state=np.random.RandomState(seed + 1),
            )
            self.placed = False
            self.last_trade["ABM"] = bid

        def get_wake_frequency(self):
            return str_to_ns("1s")

        def wakeup(self, current_time):
            ready = super().wakeup(current_time)
            if ready and not self.placed:
                self.placed = True
                quantity = 100 * config.initial_inventory
                self.place_limit_order("ABM", quantity, Side.BID, bid)
                self.place_limit_order(
                    "ABM", quantity, Side.ASK, bid + config.tick_size
                )
            # Returning TradingAgent's bool would incorrectly pause the kernel.
            return None

    exchange = ExchangeAgent(
        0,
        market_open,
        market_close,
        ["ABM"],
        book_logging=False,
        log_orders=False,
        pipeline_delay=0,
        computation_delay=1,
        random_state=np.random.RandomState(seed),
    )
    return {
        "agents": [exchange, StaticLiquidityAgent()],
        "start_time": market_open - str_to_ns("1s"),
        "stop_time": market_close,
        "default_computation_delay": 1,
        "default_latency": 100,
        "custom_properties": {"oracle": ConstantOracle()},
    }
