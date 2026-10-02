"""Gymnasium SELL environment over the supplied ABIDES event kernel.

The fixture market is only an integration test. RMSC-4 is an optional, unvalidated
configuration path with additional legacy dependencies. No exchange internals
are used in observations, and simulation prices remain integer native units.
"""

import importlib
import gymnasium as gym
import numpy as np
from .abides_runtime import load_abides, agent_class, fixture_config
from .allocation import validate_simplex
from .bridge import agent_orders
from .config import ExecutionConfig
from .observations import observation, sell_reward, residual_penalty
from .spaces import SimplexSpace


class AbidesLogisticNormalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config=None,
        repo_root=None,
        market="fixture",
        warmup_seconds=None,
        background_overrides=None,
    ):
        self.config = config or ExecutionConfig()
        if market not in ("fixture", "rmsc04"):
            raise ValueError("market must be fixture or rmsc04")
        self.market = market
        self.repo_root = repo_root
        self.warmup_seconds = (
            warmup_seconds
            if warmup_seconds is not None
            else (5 if market == "fixture" else 300)
        )
        if self.warmup_seconds <= 1:
            raise ValueError("allow more than one second for initial liquidity")
        self.background_overrides = dict(background_overrides or {})
        if "seed" in self.background_overrides or "ticker" in self.background_overrides:
            raise ValueError("seed and ABM ticker are controlled by the environment")
        self.action_space = SimplexSpace(self.config.action_dim)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.config.observation_dim,), np.float32
        )
        self.kernel = None
        self.finished = True

    def reset(self, *, seed=None, options=None):
        self.close()
        super().reset(seed=seed)
        core = load_abides(self.repo_root)
        from abides_core.generators import ConstantTimeGenerator
        from abides_markets.utils import config_add_agents

        simulation_seed = int(self.np_random.integers(0, 2**31 - 1))
        c = self.config
        if self.market == "fixture":
            state = fixture_config(simulation_seed, c, self.warmup_seconds)
        else:
            try:
                builder = importlib.import_module("abides_markets.configs.rmsc04")
                state = builder.build_config(
                    seed=simulation_seed,
                    ticker="ABM",
                    **{
                        "log_orders": False,
                        "book_logging": False,
                        **self.background_overrides,
                    },
                )
            except ImportError as error:
                raise RuntimeError(
                    "RMSC-4 needs the supplied snapshot's legacy dependencies, "
                    "including its pomegranate GeneralMixtureModel API. "
                    "See README; do not assume modern pomegranate is compatible."
                ) from error
        self.agent = agent_class()(
            len(state["agents"]),
            "ABM",
            starting_cash=10_000_000,
            first_interval=int(self.warmup_seconds * 1_000_000_000),
            wakeup_interval_generator=ConstantTimeGenerator(
                step_duration=c.step_seconds * 1_000_000_000
            ),
            # Zero requests every publication. In this source snapshot, plain
            # limit insertion does not consistently advance book.last_update_ts.
            subscribe_num_levels=max(c.limit_levels, 10),
            subscribe_freq=0,
            state_buffer_length=2,
            market_data_buffer_length=2,
            random_state=np.random.RandomState(simulation_seed + 1),
            execution_config=c,
        )
        if self.market == "fixture":
            state["agents"].append(self.agent)
        else:
            # Matches the uploaded Gym wrapper: expands/rebuilds its latency model.
            state = config_add_agents(state, [self.agent])
        keys = (
            "start_time",
            "stop_time",
            "agents",
            "agent_latency_model",
            "default_computation_delay",
            "default_latency",
            "custom_properties",
        )
        self.kernel = core.Kernel(
            **{key: state[key] for key in keys if key in state},
            random_state=np.random.RandomState(simulation_seed),
            skip_log=True,
        )
        if len(self.kernel.gym_agents) != 1:
            raise RuntimeError("ABIDES kernel did not recognize the execution agent")
        self.kernel.initialize()
        result = self.kernel.runner()
        if result["done"]:
            raise RuntimeError("ABIDES ended before the first execution decision")
        self.start_time = self.agent.current_time
        self.deadline = (
            self.start_time + c.horizon_steps * c.step_seconds * 1_000_000_000
        )
        if self.deadline >= min(self.agent.mkt_close, self.kernel.stop_time):
            raise ValueError(
                "execution deadline must precede market close and kernel stop"
            )
        bids, asks = self._book()
        self.reference_bid = int(bids[0][0])
        self.previous_mid = (bids[0][0] + asks[0][0]) / 2
        self.fill_cursor = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.finished = False
        self.initial_cash = self.agent.get_holdings("CASH")
        if self.agent.get_holdings("ABM") != 0:
            raise RuntimeError(
                "execution agent must start with zero simulated holdings"
            )
        return self._observation(), self._info("reset")

    def _book(self):
        data = self.agent.parsed_mkt_data
        bids, asks = data.get("bids", []), data.get("asks", [])
        if not bids or not asks or bids[0][0] >= asks[0][0]:
            raise RuntimeError(
                "valid two-sided observed book required; no oracle fallback"
            )
        return bids, asks

    @property
    def remaining(self):
        # ABIDES records cumulative SELL executions as negative holdings.
        remaining = self.config.initial_inventory + int(self.agent.get_holdings("ABM"))
        if not 0 <= remaining <= self.config.initial_inventory:
            raise RuntimeError("sell inventory is outside [0, initial_inventory]")
        return remaining

    def _observation(self):
        bids, asks = self._book()
        fraction = (self.agent.current_time - self.start_time) / (
            self.deadline - self.start_time
        )
        return observation(
            self.config,
            self.remaining,
            fraction,
            bids,
            asks,
            agent_orders(self.agent),
            self.reference_bid,
            self.previous_mid,
        )

    def _info(self, phase):
        return {
            "backend": "abides-" + self.market,
            "phase": phase,
            "remaining_inventory": self.remaining,
            "filled_quantity": self.config.initial_inventory - self.remaining,
            "cash_received": self.agent.get_holdings("CASH") - self.initial_cash,
            "episode_return": self.total_reward,
            "steps": self.step_count,
            "terminal_mode": "residual_penalty",
            "outstanding_quantity": sum(o.quantity for o in self.agent.orders.values()),
            "pending_cancellations": len(
                self.agent.pending_cancels.intersection(self.agent.orders)
            ),
            "sim_time_ns": int(self.agent.current_time),
        }

    def step(self, action):
        if self.finished or self.kernel is None:
            raise RuntimeError("reset before stepping a completed episode")
        weights = validate_simplex(action, self.config.action_dim)
        bids, asks = self._book()
        self.previous_mid = (bids[0][0] + asks[0][0]) / 2
        result = self.kernel.runner(
            (self.agent, [{"type": "ALLOCATION", "weights": weights}])
        )
        fills = self.agent.parsed_episode_executed_orders[self.fill_cursor :]
        self.fill_cursor += len(fills)
        reward = sell_reward(fills, self.reference_bid, self.config.initial_inventory)
        self.step_count += 1
        terminated = self.remaining == 0 or self.agent.current_time >= self.deadline
        truncated = bool(result["done"]) and not terminated
        penalty = residual_penalty(self.remaining, self.config) if terminated else 0.0
        reward += penalty
        self.total_reward += reward
        self.finished = bool(terminated or truncated)
        info = self._info(self.agent.last_plan.phase)
        info["terminal_penalty"] = penalty
        info["kernel_ended"] = bool(result["done"])
        return self._observation(), float(reward), bool(terminated), truncated, info

    def close(self):
        if self.kernel is not None:
            kernel, self.kernel = self.kernel, None
            if kernel.has_run:
                kernel.terminate()
        self.finished = True
