"""Original execution MDP with sell-side simplex allocation actions."""
from dataclasses import asdict
from copy import deepcopy
import numpy as np
import gym
from abides_gym.execution.allocation import validate_simplex
from abides_gym.execution.bridge import dispatch_sell_allocation
from abides_gym.execution.config import ExecutionConfig
from abides_gym.envs.markets_execution_environment_v0 import SubGymMarketsExecutionEnv_v0
from abides_gym.experimental_agents.financial_gym_agent import FinancialGymAgent
from abides_markets.orders import Side

class AllocationAgent(FinancialGymAgent):
    def __init__(self, *args, allocation_config, execution_window_ns,
                 decision_interval_ns, **agent_kwargs):
        super().__init__(*args, **agent_kwargs)
        self.allocation_config = allocation_config
        self.execution_window_ns = int(execution_window_ns)
        self.decision_interval_ns = int(decision_interval_ns)
        self.pending_cancels = set()
        self.last_plan = None

    def act_on_wakeup(self):
        # Use the intended absolute grid, not a possibly delayed event's time.
        # Preserve the configured opening delay; proving a valid 09:30 state is
        # a separate requirement. The final interval may therefore be shorter.
        start = self.mkt_open + self.first_interval
        deadline = min(self.mkt_close, start + self.execution_window_ns)
        if self.current_time < deadline:
            index = (self.current_time - start) // self.decision_interval_ns + 1
            self.set_wakeup(min(start + index * self.decision_interval_ns, deadline))
        self.update_raw_state()
        raw_state = deepcopy(self.get_raw_state())
        self.new_step_reset()
        return raw_state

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
        # base supplies observations/rewards; this adapter bounds scheduling.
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
        self.extra_gym_agent_kvargs["execution_window_ns"] = self.execution_window
        self.extra_gym_agent_kvargs["decision_interval_ns"] = self.timestep_duration
        self.custom_metrics_tracker.action_counter = {"allocation": 0}

    def _map_action_space_to_ABIDES_SIMULATOR_SPACE(self, action):
        weights = validate_simplex(action, self.num_actions)
        self.custom_metrics_tracker.action_counter["allocation"] += 1
        return [{"type": "ALLOCATION", "weights": weights.copy()}]

    def raw_state_to_done(self, raw_state):
        # The market can close before the requested execution window ends.
        # Use CoreEnv's normal terminal reward path at that earlier boundary.
        return bool(super().raw_state_to_done(raw_state) or
                    self.gym_agent.current_time >= self.gym_agent.mkt_close)

    def step(self, action):
        if self.state is None or not hasattr(self, "kernel"):
            raise RuntimeError("call reset before step")
        if self.done:
            raise RuntimeError("episode has ended; call reset before step")
        action = validate_simplex(action, self.num_actions)
        decision_time = int(self.gym_agent.current_time)
        decision_kernel_time = int(self.kernel.current_time)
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
        deadline = min(
            self.gym_agent.mkt_close,
            self.gym_agent.mkt_open + self.first_interval + self.execution_window,
        )
        info["timing"] = {
            "decision_time_ns": decision_time,
            "decision_kernel_time_ns": decision_kernel_time,
            "transition_time_ns": int(self.gym_agent.current_time),
            "transition_kernel_time_ns": int(self.kernel.current_time),
            "period_duration_ns": int(self.gym_agent.current_time) - decision_time,
            "execution_deadline_ns": int(deadline),
            "market_close_ns": int(self.gym_agent.mkt_close),
            "termination_reason": (
                "parent_complete" if done and info["remaining_quantity"] == 0
                else "deadline" if done and self.gym_agent.current_time >= deadline
                else "kernel_stop" if done else None
            ),
        }
        if not 0 <= info["outstanding_quantity"] <= info["remaining_quantity"]:
            raise RuntimeError("execution inventory invariant violated")
        self.info = info
        return state, reward, done, info

