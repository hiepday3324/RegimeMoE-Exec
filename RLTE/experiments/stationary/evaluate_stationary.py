"""Evaluate frozen Stationary policies with an explicit seed list and new JSONL output."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path

from regimemoe.common.frozen_models import MODELS_ROOT
from regimemoe.routing.stationary import HORIZON, INTERVAL, POLICIES, StationaryPolicy
from rl_files.MOE import make_market


def build_market(inventory, seed):
    """Construct the native Strategic market before reset or event processing."""
    if type(inventory) is not int or inventory not in (20, 60) or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected inventory 20 or 60 and a uint32 episode seed.")
    env = make_market(market_type="strategic", num_lots=inventory, terminal_time=HORIZON,
                      time_delta=INTERVAL, drop_feature=None, seed=seed, forced_direction=None)
    execution = env.agents["rl_agent"]
    initial = env.agents["initial_agent"]
    observer = env.agents["observation_agent"]
    strategic = env.agents["strategic_agent"]
    if (env.execution_agent_id != "rl_agent" or execution.initial_volume != inventory
            or (execution.start_time, execution.terminal_time, execution.time_delta, execution.drop_feature)
            != (0, HORIZON, INTERVAL, None)
            or env.action_space.shape != (7,) or env.observation_space.shape != (27 + 2 * inventory,)
            or (initial.initial_bid, initial.initial_ask) != (1000, 1001)
            or (initial.start_time, env.agents["noise_agent"].start_time, strategic.start_time) != (-INTERVAL,) * 3
            or (observer.start_time, observer.terminal_time, observer.time_delta) != (0, HORIZON - INTERVAL, INTERVAL)
            or strategic.forced_direction is not None
            or (strategic.time_delta, strategic.market_order_volume, strategic.limit_order_volume) != (3, 1, 2)):
        env.close()
        raise ValueError("Native market configuration differs from the Stationary benchmark.")
    return env


def evaluate_episode(policy, seed):
    """Use only native reset and step for quote transitions, fills and reward."""
    with closing(build_market(policy.inventory, seed)) as env:
        policy.reset()
        observation, info = env.reset()
        if (info["time"], info["volume"], info["reward"]) != (0, policy.inventory, 0):
            raise RuntimeError("Unexpected native reset time, inventory or reward.")
        direction = str(env.agents["strategic_agent"].direction)
        if direction not in ("buy", "sell"):
            raise RuntimeError("Unexpected initialized strategic direction.")
        steps = []
        for step in range(HORIZON // INTERVAL):
            time, volume = float(info["time"]), float(info["volume"])
            if time != step * INTERVAL:
                raise RuntimeError("Native action is outside the Stationary 15s decision clock.")
            route, action = policy.decide(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps.append(dict(timestep=step, time_before=time, inventory_before=volume, **route,
                              action=action.tolist(), time_after=float(info["time"]),
                              inventory_after=float(info["volume"]), step_reward=float(reward),
                              cumulative_reward=float(info["reward"]), done=done))
            if done:
                break
        if not done or info["volume"] != 0 or not math.isclose(
                sum(row["step_reward"] for row in steps), float(info["reward"]), abs_tol=1e-6):
            raise RuntimeError("Native termination, inventory or reward did not reconcile.")
        return dict(seed=seed, inventory=policy.inventory, policy=policy.policy, native_direction=direction,
                    reward=float(info["reward"]), completion_time=float(info["time"]),
                    remaining_inventory=float(info["volume"]), passive_fill_share=float(info["passive_fill_rate"]),
                    completed_before_horizon=bool(info["time"] < HORIZON), decisions=len(steps),
                    expert_switches=sum(row["switched"] for row in steps), steps=steps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=int, required=True, choices=(20, 60))
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--seeds", type=Path, required=True, help="JSON array of unique uint32 episode seeds")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file, one record per episode")
    args = parser.parse_args(argv)

    seeds = json.loads(args.seeds.read_bytes())
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        parser.error("--seeds must contain a nonempty JSON array of unique uint32 seeds.")

    policy = StationaryPolicy(args.inventory, args.policy, device=args.device, models_root=args.models_root)
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in seeds:
            result = evaluate_episode(policy, seed)
            stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
