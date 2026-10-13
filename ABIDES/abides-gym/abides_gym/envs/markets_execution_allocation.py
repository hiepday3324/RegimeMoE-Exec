"""Original execution MDP with sell-side simplex allocation actions."""
from dataclasses import asdict
import numpy as np
import gym
from abides_gym.execution.allocation import validate_simplex
from abides_gym.execution.bridge import dispatch_sell_allocation
from abides_gym.execution.config import ExecutionConfig
from abides_gym.envs.markets_execution_environment_v0 import SubGymMarketsExecutionEnv_v0
from abides_gym.experimental_agents.financial_gym_agent import FinancialGymAgent
from abides_markets.orders import Side

class AllocationAgent(FinancialGymAgent):
    def __init__(self, *args, allocation_config, **agent_kwargs):
        super().__init__(*args, **agent_kwargs)
        self.allocation_config = allocation_config
        self.pending_cancels = set()
        self.last_plan = None

    def apply_actions(self, actions):
        if len(actions) != 1 or actions[0].get("type") != "ALLOCATION":
            raise ValueError("expected one ALLOCATION instruction")
        self.last_plan = dispatch_sell_allocation(
            self, actions[0]["weights"], self.allocation_config,
            self.pending_cancels, Side.ASK,
        )

class OriginalGymAllocationEnv(SubGymMarketsExecutionEnv_v0):
    def __init__(self, limit_levels=2, tick_size=1, **env_kwargs):
        env_kwargs.setdefault("direction", "SELL")
        if env_kwargs["direction"] != "SELL":
            raise ValueError("the draft allocation adapter currently supports SELL only")
        super().__init__(**env_kwargs)
        # Only quantity / level / tick fields are used by the bridge. The
        # MDP's duration, reward and observations remain inherited above.
        self.allocation_config = ExecutionConfig(
            initial_inventory=self.parent_order_size,
            limit_levels=limit_levels,
            tick_size=tick_size,
        )
        self.action_space = gym.spaces.Box(
            0.0, 1.0, shape=(limit_levels + 2,), dtype=np.float64
        )
        self.num_actions = limit_levels + 2
        self.gymAgentConstructor = AllocationAgent
        self.extra_gym_agent_kvargs["allocation_config"] = self.allocation_config
        self.custom_metrics_tracker.action_counter = {"allocation": 0}

    def _map_action_space_to_ABIDES_SIMULATOR_SPACE(self, action):
        weights = validate_simplex(action, self.num_actions)
        self.custom_metrics_tracker.action_counter["allocation"] += 1
        return [{"type": "ALLOCATION", "weights": weights.copy()}]

    def step(self, action):
        if self.state is None or not hasattr(self, "kernel"):
            raise RuntimeError("call reset before step")
        if self.done:
            raise RuntimeError("episode has ended; call reset before step")
        action = validate_simplex(action, self.num_actions)
        state, reward, done, info = super().step(action)
        plan = self.gym_agent.last_plan
        info = dict(info)
        info["allocation"] = asdict(plan) if plan is not None else None
        info["requested_allocation"] = action.tolist()
        info["outstanding_quantity"] = sum(
            int(order.quantity) for order in self.gym_agent.orders.values()
        )
        info["executed_quantity"] = -int(self.gym_agent.get_holdings(self.gym_agent.symbol))
        info["remaining_quantity"] = self.parent_order_size - info["executed_quantity"]
        if not 0 <= info["outstanding_quantity"] <= info["remaining_quantity"]:
            raise RuntimeError("execution inventory invariant violated")
        self.info = info
        return state, reward, done, info

