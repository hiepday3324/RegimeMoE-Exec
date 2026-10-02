"""Lazy loading and a kernel-recognized agent for the supplied ABIDES snapshot.

Uses abides-core/abides-markets directly: importing legacy abides_gym would also
import its old Gym and Ray dependencies. No original source is patched.
"""

from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path
import importlib
import sys
import numpy as np
from .bridge import dispatch_sell_allocation


def load_abides(repo_root=None):
    if repo_root is not None:
        root = Path(repo_root).expanduser().resolve()
        abides = root / "ABIDES" if (root / "ABIDES").is_dir() else root
        for folder, module in (
            ("abides-core", "abides_core"),
            ("abides-markets", "abides_markets"),
        ):
            source = abides / folder
            if not (source / module / "__init__.py").is_file():
                raise ValueError(f"missing ABIDES source directory: {source}")
            if module in sys.modules:
                imported = Path(sys.modules[module].__file__).resolve()
                try:
                    imported.relative_to(source.resolve())
                except ValueError:
                    raise RuntimeError(f"{module} was already imported from {imported}")
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
    try:
        core = importlib.import_module("abides_core")
        importlib.import_module("abides_markets.agents")
    except ImportError as error:
        raise RuntimeError(
            "ABIDES could not be imported. Supply --repo-root and install the "
            "documented adapter dependencies; the toy backend needs neither."
        ) from error
    return core


def agent_class():
    from abides_core import Agent
    from abides_markets.agents.background_v2.core_background_agent import (
        CoreBackgroundAgent,
    )
    from abides_markets.orders import Side

    class CoreGymAgent(Agent, ABC):
        """Compatibility contract: this snapshot detects this DIRECT base name.

        The two abstract methods match the original CoreGymAgent interface.
        Keep this class name and direct inheritance until that kernel is upgraded.
        """

        @abstractmethod
        def update_raw_state(self):
            raise NotImplementedError

        @abstractmethod
        def get_raw_state(self):
            raise NotImplementedError

    class LogisticNormalGymAgent(CoreBackgroundAgent, CoreGymAgent):
        def __init__(self, *args, execution_config, **kwargs):
            super().__init__(*args, **kwargs)
            self.execution_config = execution_config
            self.pending_cancels = set()
            self.last_plan = None

        def apply_actions(self, actions):
            if len(actions) != 1 or actions[0].get("type") != "ALLOCATION":
                raise ValueError("expected one ALLOCATION command")
            self.last_plan = dispatch_sell_allocation(
                self,
                actions[0]["weights"],
                self.execution_config,
                self.pending_cancels,
                Side.ASK,
            )

        def act_on_wakeup(self):
            self.set_wakeup(self.current_time + self.wakeup_interval_generator.next())
            self.update_raw_state()
            raw = deepcopy(self.get_raw_state())
            self.new_step_reset()
            return raw

    return LogisticNormalGymAgent


def fixture_config(seed, config, warmup_seconds):
    """Real exchange/kernel with static liquidity; NOT a reference market model."""
    from abides_core.utils import str_to_ns
    from abides_markets.agents import ExchangeAgent, TradingAgent
    from abides_markets.orders import Side

    market_open = str_to_ns("09:30:00")
    market_close = market_open + int(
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
