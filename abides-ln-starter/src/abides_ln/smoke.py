"""Short, reproducible rollouts. Results are diagnostics, not research benchmarks."""

import argparse
import json
import numpy as np
from .config import ExecutionConfig
from .distributions import logistic_transform
from .factory import make_env, add_environment_arguments


def baseline_action(name, config, rng, observation):
    weights = np.zeros(config.action_dim)
    if name == "random":
        return logistic_transform(rng.normal(-1, 1, config.latent_dim))
    if name == "market":
        weights[0] = 1
    elif name == "inactive":
        weights[-1] = 1
    elif name == "twap":
        # Simple remaining/time market baseline, NOT a reproduction of RLTE TWAP.
        steps_left = max(1, round(float(observation[0]) * config.horizon_steps))
        weights[0] = 1 / steps_left
        weights[-1] = 1 - weights[0]
    else:
        raise ValueError(f"unknown baseline: {name}")
    return weights


def rollout(env, policy="random", seed=7):
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    phases = []
    total = 0.0
    for _ in range(env.config.horizon_steps + 1):
        action = baseline_action(policy, env.config, rng, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        phases.append(info["phase"])
        if terminated or truncated:
            return {
                **info,
                "seed": seed,
                "policy": policy,
                "terminated": terminated,
                "truncated": truncated,
                "summed_reward": total,
                "phases": phases,
            }
    raise RuntimeError("environment did not finish within its configured horizon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument(
        "--policy", choices=("random", "market", "inactive", "twap"), default="random"
    )
    args = parser.parse_args()
    config = (
        ExecutionConfig.from_json(args.config) if args.config else ExecutionConfig()
    )
    env = make_env(args.backend, config, args.repo_root)
    try:
        print(
            json.dumps(rollout(env, args.policy, args.seed), indent=2, allow_nan=False)
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
