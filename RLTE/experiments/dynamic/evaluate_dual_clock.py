"""Evaluate registered Dynamic policies from an explicit seed list into a new JSONL file."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path

from regimemoe.common.frozen_models import MODELS_ROOT
from regimemoe.environments.dynamic.dual_clock import SCENARIOS, DualClockObserver, build_market
from regimemoe.environments.dynamic.dynamic_strategic import DECISION_INTERVAL, HORIZON, STRATEGIC_ID
from regimemoe.routing.temporal.dual_clock import ORACLE, POLICIES, DynamicPolicy


def evaluate_episode(policy, scenario, seed):
    """Delegate orders, fills, rewards and terminal liquidation to native RLTE."""
    with closing(build_market(policy.inventory, scenario, seed)) as market:
        observer = DualClockObserver(market, policy.router) if policy.router is not None else None
        observation, info = observer.reset() if observer is not None else market.reset()
        strategic = market.agents[STRATEGIC_ID]
        initial_direction = str(strategic.direction)
        if ((info["time"], info["volume"], info["reward"]) != (0, policy.inventory, 0)
                or initial_direction not in ("buy", "sell") or strategic.transitions or observation[3] != 0):
            raise RuntimeError("Unexpected native Dynamic reset state.")

        steps = []
        for index in range(HORIZON // DECISION_INTERVAL):
            time, volume = int(info["time"]), int(info["volume"])
            prior_reversals = tuple(turn.effective_strategic_event_time for turn in strategic.transitions)
            expected = tuple(turn for turn in SCENARIOS[scenario] if turn < time)
            if (info["time"] != time or time != index * DECISION_INTERVAL
                    or not market.pq.queue or market.pq.queue[0] != (time, 0, "rl_agent")
                    or prior_reversals != expected):
                raise RuntimeError("Invalid Dynamic pre-action boundary or native reversal ordering.")
            direction = str(strategic.direction)
            expert, action = policy.decide(time, observation,
                                           oracle_direction=direction if policy.policy == ORACLE else None)
            observation, reward, done, truncated, info = market.step(action)
            if truncated or bool(info["terminated"]) != bool(done) or not math.isfinite(reward):
                raise RuntimeError("Unexpected native Dynamic truncation or reward.")
            steps.append(dict(time=time, expert=expert, native_direction=direction,
                              last_reversal=prior_reversals[-1] if prior_reversals else None,
                              action=action.tolist(), inventory_before=volume,
                              inventory_after=int(info["volume"]), step_reward=float(reward),
                              cumulative_reward=float(info["reward"]), time_after=float(info["time"]),
                              done=bool(done)))
            if done:
                break
        if (not done or info["volume"] != 0 or not math.isclose(
                sum(step["step_reward"] for step in steps), float(info["reward"]), abs_tol=1e-6)
                or (observer is not None and policy.router.temporal_calls != len(steps) - 1)):
            raise RuntimeError("Dynamic inventory, reward or boundary-only inference did not reconcile.")
        return dict(seed=seed, inventory=policy.inventory, scenario=scenario, policy=policy.policy,
                    initial_direction=initial_direction, final_direction=str(strategic.direction),
                    scheduled_reversals=list(SCENARIOS[scenario]),
                    executed_reversals=[asdict(turn) for turn in strategic.transitions],
                    reward=float(info["reward"]), completion_time=float(info["time"]),
                    passive_fill_share=float(info["passive_fill_rate"]), terminal_inventory=int(info["volume"]),
                    completed_before_horizon=bool(info["time"] < HORIZON), steps=steps,
                    reset_features=None if observer is None else observer.reset_features.tolist(),
                    router_ticks=[] if observer is None else observer.ticks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=int, required=True, choices=(20, 60))
    parser.add_argument("--scenario", required=True, choices=tuple(SCENARIOS))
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
    policy = DynamicPolicy(args.inventory, args.policy, device=args.device, models_root=args.models_root)
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in seeds:
            result = evaluate_episode(policy, args.scenario, seed)
            stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
