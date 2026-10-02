"""Synthetic test fixture. This is NOT ABIDES and NOT a realistic LOB model."""

from __future__ import annotations

from dataclasses import replace
import gymnasium as gym
import numpy as np
from .allocation import OrderView, plan_rebalance, validate_simplex
from .config import ExecutionConfig
from .observations import observation, sell_reward, residual_penalty
from .spaces import SimplexSpace


class ToyExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: ExecutionConfig | None = None):
        self.config = config or ExecutionConfig()
        self.action_space = SimplexSpace(self.config.action_dim)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.config.observation_dim,), np.float32
        )
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.remaining = self.config.initial_inventory
        self.reference_bid = 100 * self.config.tick_size
        self.bid = self.reference_bid
        self.previous_mid = self.bid + self.config.tick_size / 2
        self.orders: list[OrderView] = []
        self.step_count = 0
        self.next_id = 0
        self.finished = False
        self.cash = 0.0
        self.total_reward = 0.0
        return self._observation(), self._info("reset")

    def _observation(self):
        c = self.config
        depth = c.initial_inventory
        bids = [(self.bid - i * c.tick_size, depth) for i in range(c.limit_levels)]
        asks = [
            (self.bid + (i + 1) * c.tick_size, depth) for i in range(c.limit_levels)
        ]
        return observation(
            c,
            self.remaining,
            self.step_count / c.horizon_steps,
            bids,
            asks,
            self.orders,
            self.reference_bid,
            self.previous_mid,
        )

    def _info(self, phase):
        return {
            "backend": "toy-not-abides",
            "phase": phase,
            "remaining_inventory": self.remaining,
            "filled_quantity": self.config.initial_inventory - self.remaining,
            "cash_received": self.cash,
            "episode_return": self.total_reward,
            "terminal_mode": "residual_penalty",
            "steps": self.step_count,
        }

    def step(self, action):
        if self.finished:
            raise RuntimeError("reset before stepping a completed episode")
        c = self.config
        action = validate_simplex(action, c.action_dim)
        plan = plan_rebalance(
            action, self.remaining, self.bid, c.tick_size, c.limit_levels, self.orders
        )
        # Confirm toy cancellations immediately, but this remains a cancel-only step.
        cancel_ids = {request.order_id for request in plan.cancellations}
        self.orders = [o for o in self.orders if o.order_id not in cancel_ids]
        fills = []
        for request in plan.submissions:
            if request.price is None:
                fills.append((request.quantity, self.bid))
                self.remaining -= request.quantity
            else:
                self.orders.append(
                    OrderView(
                        self.next_id, request.quantity, request.price, self.step_count
                    )
                )
                self.next_id += 1
        surviving = []
        # This fill law is solely a deterministic-under-seed testing fixture.
        for order in self.orders:
            distance = max(1, (order.price - self.bid) / c.tick_size)
            probability = 0.35 / distance
            quantity = int(self.np_random.binomial(order.quantity, probability))
            if quantity:
                fills.append((quantity, order.price))
                self.remaining -= quantity
            if quantity < order.quantity:
                surviving.append(replace(order, quantity=order.quantity - quantity))
        self.orders = surviving
        self.cash += sum(q * p for q, p in fills)
        reward = sell_reward(fills, self.reference_bid, c.initial_inventory)
        self.previous_mid = self.bid + c.tick_size / 2
        self.bid = max(
            c.tick_size, self.bid + int(self.np_random.integers(-1, 2)) * c.tick_size
        )
        self.step_count += 1
        self.finished = self.remaining == 0 or self.step_count >= c.horizon_steps
        penalty = residual_penalty(self.remaining, c) if self.finished else 0.0
        reward += penalty
        self.total_reward += reward
        if not 0 <= sum(o.quantity for o in self.orders) <= self.remaining:
            raise RuntimeError("inventory invariant violated")
        info = self._info(plan.phase)
        info["terminal_penalty"] = penalty
        return self._observation(), float(reward), self.finished, False, info
