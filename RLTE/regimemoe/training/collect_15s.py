"""Collect pre-action data using the isolated Stationary policies."""

from contextlib import closing
import math

import numpy as np

from experiments.stationary.evaluate_stationary import build_market, evaluate_episode
from regimemoe.common.frozen_models import MODELS_ROOT, FrozenRegimeClassifier
from regimemoe.common.publication import cohort_seeds
from regimemoe.routing.stationary import HYBRID, STATIC, HORIZON, INTERVAL, StationaryPolicy
from regimemoe.routing.static.strategic60_selector_common import array_hash, require
from regimemoe.training import temporal15


def capture(policy, seed, *, reset_only=False):
    with closing(build_market(policy.inventory, seed)) as market:
        policy.reset()
        x, info = market.reset()
        strategic = market.agents["strategic_agent"]
        direction = str(strategic.direction)
        require(direction in ("buy", "sell") and info["reward"] == 0 and info["volume"] == policy.inventory,
                "Invalid native training reset.")
        observations = []
        for step in range(HORIZON // INTERVAL):
            require(info["time"] == step * INTERVAL and info["volume"] > 0
                    and x.dtype == np.float32 and x.shape == (27 + 2 * policy.inventory,)
                    and np.isfinite(x).all() and str(strategic.direction) == direction,
                    "Invalid pre-action data or Stationary regime.")
            observations.append(x.copy())
            if reset_only:
                return observations, direction
            _, action = policy.decide(x)
            x, reward, done, truncated, info = market.step(action)
            require(not truncated and math.isfinite(reward), "Unexpected native trajectory truncation or reward.")
            if done:
                require(info["volume"] == 0, "Terminal inventory did not settle.")
                return observations, direction
        raise RuntimeError("Incomplete native training trajectory.")


def collect(inventory, family, role, spec, device, *, models_root=MODELS_ROOT):
    data = {key: [] for key in temporal15.RAW_FIELDS}
    seeds = cohort_seeds(spec["partitions"][role])
    if family == "static_15s":
        inputs = [("G", seed) for seed in seeds]
        names = {"G": "G"}
    else:
        names = dict(zip(spec["sources"], ("G", "F", "A", STATIC), strict=True))
        if inventory == 20:
            inputs = [(name, seed) for seed in seeds for name in names]
        else:
            # Preserve the order of the original NumPy reductions.
            inputs = [(name, seed) for index in range(0, len(seeds), 8)
                      for name in names for seed in seeds[index:index + 8]]
    policies = {name: StationaryPolicy(inventory, policy, device=device, models_root=models_root)
                for name, policy in names.items()}
    for name, seed in inputs:
        observations, label = capture(policies[name], seed, reset_only=family == "static_15s" and inventory == 20)
        for step, obs in enumerate(observations):
            values = (seed, f"{name}:{seed}", name, step, label, step * INTERVAL, obs, array_hash(obs))
            for key, value in zip(data, values, strict=True):
                data[key].append(value)
    return {key: np.asarray(values) for key, values in data.items()}


class _TemporalAtReset(StationaryPolicy):
    """Original Temporal60 development policy used to choose confirmations."""

    def __init__(self, fitted, confirmations, device, models_root):
        super().__init__(60, HYBRID, device=device, models_root=models_root)
        temporal = FrozenRegimeClassifier("temporal_15s", temporal15.FEATURE_NAMES, 3,
                                          fitted.mean, fitted.scale, fitted.coefficient, fitted.intercept)
        self.static = self.temporal = temporal
        self.config["confirmations"] = confirmations
        self.reset()

    def reset(self):
        super().reset()
        self.training_history = temporal15.CausalHistory(60)

    def _features(self, observation):
        return self.training_history.observe(observation)


def select_confirmations(candidate_rewards):
    return max(candidate_rewards, key=lambda k: (float(np.mean(candidate_rewards[k])), -k))


def collect_confirmation_rewards(fitted, seeds, candidates, device, *, models_root=MODELS_ROOT):
    rewards = {}
    for confirmations in candidates:
        policy = _TemporalAtReset(fitted, confirmations, device, models_root)
        rewards[confirmations] = [evaluate_episode(policy, seed)["reward"] for seed in seeds]
    return rewards
