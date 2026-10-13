"""Run the original ABIDES-Gym execution MDP with allocations and no optimizer."""

import argparse
import json
import numpy as np

from .distributions import logistic_transform
from .original_gym import make_original_gym_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default="..")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-levels", type=int, default=2)
    parser.add_argument("--tick-size", type=int, default=1)
    parser.add_argument("--policy", choices=["logistic-normal", "market", "inactive"], default="logistic-normal")
    parser.add_argument("--fixture", action="store_true", help="static liquidity on the real exchange; otherwise original rmsc04 defaults")
    parser.add_argument("--max-steps", type=int, default=100, help="safety limit; exceeding it is an error, not a successful episode")
    args = parser.parse_args()
    env = make_original_gym_env(args.repo_root, limit_levels=args.limit_levels, tick_size=args.tick_size)
    if args.fixture:
        from .abides_runtime import fixture_config
        from .config import ExecutionConfig
        config = ExecutionConfig(initial_inventory=env.parent_order_size,
                                 limit_levels=args.limit_levels, tick_size=args.tick_size,
                                 horizon_steps=10, step_seconds=60)
        # Keep the real Gym execution class and its defaults; replace only the
        # market population for an explicitly labelled integration fixture.
        env.background_config_pair = (
            lambda seed, **unused: fixture_config(seed, config, 30), {}
        )
    env.seed(args.seed)
    rng = np.random.RandomState(args.seed)
    state = env.reset()
    total = 0.0
    for index in range(args.max_steps):
        if args.policy == "logistic-normal":
            # Fixed mu=0, Sigma=I. Deliberately no learned actor or update.
            action = logistic_transform(rng.normal(size=args.limit_levels + 1))
        else:
            action = np.zeros(args.limit_levels + 2)
            action[0 if args.policy == "market" else -1] = 1.0
        state, reward, done, info = env.step(action)
        total += float(reward)
        print(json.dumps({"step": index + 1, "reward": float(reward),
                          "done": bool(done), "action": action.tolist(),
                          "phase": info["allocation"]["phase"],
                          "executed": info["executed_quantity"],
                          "remaining": info["remaining_quantity"],
                          "outstanding": info["outstanding_quantity"]}))
        if done:
            print(json.dumps({"backend": "original-gym-fixture" if args.fixture else "original-gym-rmsc04",
                              "seed": args.seed, "steps": index + 1,
                              "total_reward": total, "observation_shape": list(state.shape)}))
            env.close()
            return
    env.close()
    raise RuntimeError("max-steps reached before environment termination")


if __name__ == "__main__":
    main()
