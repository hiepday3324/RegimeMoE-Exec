"""Native heuristic orders in the sealed 15-second market transition loop."""

from copy import deepcopy
from pathlib import Path
from types import FunctionType

import numpy as np

from regimemoe.environments.dynamic.dual_clock import SCENARIOS as DYNAMIC_SCENARIOS
from regimemoe.environments.dynamic.dynamic_strategic import (
    DECISION_INTERVAL as CLOCK,
    HORIZON,
    LOTS,
    DynamicStrategicAgent,
    RegimeConfig,
    materialize_schedule,
)
from simulation.market_gym import Market, ObservationAgent, SubmitAndLeaveAgent, LinearSubmitLeaveAgent

ROOT = Path(__file__).resolve().parents[2]
SHAPE = ROOT / "initial_shape/noise_flow_65.npz"
SCENARIOS = {"Stationary": (), **DYNAMIC_SCENARIOS}
NATIVE_STRATEGIES = {
    "SL": ("sl_agent", SubmitAndLeaveAgent),
    "TWAP": ("linear_sl_agent", LinearSubmitLeaveAgent),
}
CONFIG_NAMES = (
    "initial_agent_config", "noise_agent_config", "strategic_agent_config", "observation_agent_config",
    "market_agent_config", "sl_agent_config", "linear_sl_agent_config", "rl_agent_config",
)


def native_configuration():
    """Each native constructor receives its own dictionaries, arrays and generator objects."""
    namespace = Market.__init__.__globals__
    local = dict(namespace)
    local.update({name: deepcopy(namespace[name]) for name in CONFIG_NAMES})
    local["observation_agent_config"].update(start_time=0, terminal_time=HORIZON - CLOCK, time_delta=CLOCK)
    return local


def _construct_native(market, lots, scenario, seed, agent_id):
    if type(lots) is not int or lots not in LOTS or scenario not in SCENARIOS:
        raise ValueError("Use one of the sealed Strategic20/60 market configurations.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("A uint32 episode seed is required.")

    local = native_configuration()
    # Execute the original constructor in a private namespace. Nothing is temporarily
    # reassigned on the imported module, so concurrent constructors cannot see each other.
    ctor = FunctionType(Market.__init__.__code__, local)
    ctor(market, dict(market_env="strategic", execution_agent=agent_id, volume=lots, seed=seed,
                      terminal_time=HORIZON, time_delta=CLOCK, drop_feature=None, forced_direction=None))
    times = SCENARIOS[scenario]
    if times:
        plan = materialize_schedule(seed, RegimeConfig(mode="fixed", switch_times_seconds=times))
        if plan.effective_times != times:
            raise ValueError("A registered reversal moved off the native StrategicAgent grid.")
        market.agents["strategic_agent"] = DynamicStrategicAgent(market.agents["strategic_agent"], plan)

    return local


class NativeDepthEffect:
    """The market-facing operation of RLAgent.get_observation for the sealed full inputs.

    Reproduce its writes to the live history row. Prices, order maps, RNG and all
    other inputs are untouched. The heuristic account sets its own reference bid.
    """
    def __init__(self, levels):
        if levels != 5:
            raise ValueError("The sealed observer uses five depth levels.")
        self.levels = levels
        with np.load(SHAPE, allow_pickle=False) as shape:
            self.initial_shape = (shape["bidv"] + shape["askv"]) / 2
        self.initial_shape.flags.writeable = False

    def apply(self, lob):
        data = lob.data
        spread = (data.best_ask_prices[-1] - data.best_bid_prices[-1]) / 10
        offset = int(spread - 1)
        denominator = self.initial_shape[offset:offset + self.levels]
        # Exactly the native start_at_best_price=True branch. Both slices alias
        # the current rows later read by NoiseAgent, which is the required effect.
        data.bid_volumes[-1][:self.levels] /= denominator
        data.ask_volumes[-1][:self.levels] /= denominator


class CompatibleMarket(Market):
    def __init__(self, lots, scenario, seed, agent_id):
        if agent_id not in ("sl_agent", "linear_sl_agent"):
            raise ValueError("Expected a native heuristic account.")
        local = _construct_native(self, lots, scenario, seed, agent_id)
        observer = ObservationAgent(**local["observation_agent_config"])
        self.agents[observer.agent_id] = observer
        self.depth_effect = NativeDepthEffect(local["rl_agent_config"]["observation_book_levels"])

    def transition(self, action=None):
        if action is not None:
            raise ValueError("A native heuristic does not accept an external execution action.")
        result = super().transition(action)
        # Match the native callback position, including natural completion and
        # liquidation. A terminal callback does not schedule another event.
        self.depth_effect.apply(self.lob)
        return result


def make_market(policy, lots, scenario, seed):
    """Return an unreset market for SL or limit-order TWAP."""
    agent_id, strategy = NATIVE_STRATEGIES[policy]
    market = CompatibleMarket(lots, scenario, seed, agent_id)
    if type(market.agents[agent_id]) is not strategy:
        raise RuntimeError("The execution strategy must be the unmodified native class.")
    return market
