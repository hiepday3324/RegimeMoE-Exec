"""Document-aligned RLTE training and checkpoint evaluation.

G trains on noise/flow/strategic; independent copies F/A fine-tune on full
strategic BUY/SELL episodes. Frozen experts feed the existing symbolic router.
Training stops after calibration. --evaluate runs separate benchmark cases.

Install all four document-required files together: simulation/agents.py,
simulation/market_gym.py, rl_files/MOE.py and this file. Fixed strategic
directions pass through make_market and Market to StrategicAgent.__init__.
The default remains the original random BUY/SELL reset. Logistic-Normal
sampling, reward, inventory constraints and the router formula are unchanged.

Quick checks, from the RLTE directory:
    python rl_files/train_regime_moe.py --validate-only
    python rl_files/train_regime_moe.py --smoke-test --num-lots 20
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from MOE import (EXPERT_NAMES, LogisticNormalExpert, RegimeMoE, SignalNormalizer,
                 extract_router_signals, make_market)

PROTOCOL = "strategic_direction_full_episode_native_v3"
MARKETS = ("noise", "flow", "strategic")
PUBLISHED_LN = {
    ("noise", 20): (0.61, 1.03), ("noise", 60): (-0.72, 0.90),
    ("flow", 20): (0.81, 0.64), ("flow", 60): (-0.25, 0.67),
    ("strategic", 20): (1.13, 2.08), ("strategic", 60): (0.23, 2.15),
}


def write_json(path: Path, value: Dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def runtime_metadata():
    versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__}
    for name in ("gymnasium", "scipy", "scikit-learn", "pandas", "sortedcontainers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    commit, dirty = None, None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    sources = {}
    for rel in ("simulation/agents.py", "simulation/market_gym.py", "config/config.py",
                "limit_order_book/limit_order_book.py",
                "rl_files/actor_critic.py", "rl_files/MOE.py", "rl_files/train_regime_moe.py",
                "initial_shape/noise_65.npz", "initial_shape/noise_flow_65.npz"):
        path = PROJECT_ROOT / rel
        if path.is_file():
            sources[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"versions": versions, "git_commit": commit, "tracked_worktree_dirty": dirty,
            "source_sha256": sources, "argv": sys.argv,
            "created_utc": datetime.now(timezone.utc).isoformat()}


def environment(args, market_type: str, seed: int, forced_direction=None):
    """Propagate the scenario through the factory and environment constructors.

    StrategicAgent receives forced_direction before its first reset/warm-up.
    None preserves the original random direction for G, calibration and tests.
    """
    return make_market(market_type, args.num_lots, args.terminal_time,
                       args.time_delta, args.drop_feature, seed,
                       forced_direction=forced_direction)


def verify_environment(env, args, market_type, forced_direction=None):
    execution = env.agents[env.execution_agent_id]
    initial = env.agents["initial_agent"]
    if env.execution_agent_id != "rl_agent" or execution.initial_volume != args.num_lots:
        raise ValueError("Environment execution agent/inventory differs from the protocol.")
    if execution.terminal_time != 150 or execution.time_delta != 15 or execution.drop_feature is not None:
        raise ValueError("Expected horizon=150, interval=15, full observation.")
    if initial.initial_bid != 1000 or initial.initial_ask != 1001:
        raise ValueError("Expected initial bid/ask=1000/1001.")
    if env.action_space.shape != (7,) or env.observation_space.shape != (27 + 2 * args.num_lots,):
        raise ValueError("Environment spaces do not match the five-limit-level RLTE protocol.")
    strategic = env.agents.get("strategic_agent")
    if market_type == "strategic":
        if strategic is None or strategic.forced_direction != forced_direction:
            raise ValueError("Incorrect strategic direction configuration.")
        if (strategic.time_delta, strategic.market_order_volume, strategic.limit_order_volume) != (3, 1, 2):
            raise ValueError("Expected strategic interval/market volume/limit volume=3/1/2.")
    elif strategic is not None or forced_direction is not None:
        raise ValueError("Non-strategic markets cannot have a strategic direction override.")


def training_profile(args, stage: str, episode: int):
    if stage == "generalist":
        return args.market_types[episode % len(args.market_types)], None
    if stage == "favorable":
        return "strategic", "buy"
    if stage == "adverse":
        return "strategic", "sell"
    raise ValueError("Unknown stage: " + stage)


def train_expert(expert: LogisticNormalExpert, args, stage: str, budget: int,
                 seed_start: int, normalizer: Optional[SignalNormalizer], output: Path,
                 writer=None):
    """Keep the existing episode-return actor-critic objective; train every state.

    Each call creates a new optimizer. F/A specialization comes only from the
    episode scenario. 'normalizer' remains in the API for compatibility; it is
    not used to filter training states.
    """
    expert.train().requires_grad_(True)
    optimizer = torch.optim.Adam(expert.parameters(), lr=args.learning_rate, eps=1e-5)
    steps = episode = 0
    market_episodes = {market: 0 for market in MARKETS}
    training_signals, rows = [], []
    torch.manual_seed(seed_start)
    while steps < budget:
        if episode >= 200_000:
            raise RuntimeError("Training seed block exhausted; reduce the budget or define a new schedule.")
        market, direction = training_profile(args, stage, episode)
        env = environment(args, market, seed_start + episode, direction)
        try:
            verify_environment(env, args, market, direction)
            observation, info = env.reset()
            strategic = env.agents.get("strategic_agent")
            observed_direction = strategic.direction if strategic is not None else None
            if direction is not None and observed_direction != direction:
                raise AssertionError("The specialist scenario has the wrong strategic direction.")
            expert.set_std(1.0 + (0.32 - 1.0) * min(1.0, steps / budget))
            log_probs, values, rewards, signals = [], [], [], []
            done = False
            for _ in range(args.terminal_time // args.time_delta):
                raw = extract_router_signals(env, info["time"], observation)
                state = torch.as_tensor(observation, dtype=torch.float32, device=args.device).unsqueeze(0)
                action, log_prob, value = expert.sample(state)
                observation, reward, terminated, truncated, info = env.step(
                    action.squeeze(0).detach().cpu().numpy())
                signals.append(raw)
                log_probs.append(log_prob.squeeze(0))
                values.append(value.squeeze(0))
                rewards.append(float(reward))
                if direction is not None and strategic.direction != direction:
                    raise AssertionError("Strategic direction changed inside a specialist episode.")
                if terminated or truncated:
                    done = True
                    break
            if not done or info["volume"] != 0:
                raise RuntimeError("Training episode failed to complete execution.")
            if not math.isclose(sum(rewards), float(info["reward"]), abs_tol=1e-6):
                raise AssertionError("Step rewards disagree with the execution episode reward.")
        finally:
            env.close()

        returns, total_return = [], 0.0
        for reward in reversed(rewards):
            total_return = reward + args.gamma * total_return
            returns.append(total_return)
        targets = torch.tensor(returns[::-1], dtype=torch.float32, device=args.device)
        predictions, logs = torch.stack(values), torch.stack(log_probs)
        advantage = targets - predictions.detach()
        if len(rewards) >= 2:
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        policy_loss = -(advantage * logs).mean()
        value_loss = 0.5 * (predictions - targets).square().mean()
        loss = policy_loss + args.value_coef * value_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite expert loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if stage == "generalist":
            training_signals.append(np.stack(signals))
        steps += len(rewards)
        market_episodes[market] += 1
        row = {"episode": episode, "market": market, "seed": seed_start + episode,
               "forced_direction": direction, "strategic_direction": observed_direction,
               "steps": steps, "episode_steps": len(rewards), "selected_states": len(rewards),
               "return": sum(rewards), "loss": float(loss.detach().cpu())}
        rows.append(row)
        if writer is not None:
            writer.add_scalar(stage + "/return", row["return"], steps)
            writer.add_scalar(stage + "/loss", row["loss"], steps)
        if episode % 25 == 0 or steps >= budget:
            print(f"[{stage}] episode={episode:04d} steps={steps}/{budget} "
                  f"market={market} direction={observed_direction or 'n/a'} "
                  f"return={row['return']:.4f} all_states={len(rewards)}", flush=True)
        episode += 1
    expert.set_std(0.32)
    expert.eval()
    if stage == "generalist" and any(count == 0 for count in market_episodes.values()):
        raise RuntimeError("Generalist training did not cover all three markets; increase its budget.")
    write_csv(output / (stage + "_training.csv"), rows)
    signals_array = np.concatenate(training_signals) if training_signals else np.empty((0, 3), np.float32)
    return signals_array, {"requested_steps": budget, "actual_steps": steps, "episodes": episode,
                           "selected_states": steps, "optimizer_updates": episode,
                           "episodes_per_market": market_episodes,
                           "seed_start": seed_start, "seed_end": seed_start + episode - 1}


@torch.no_grad()
def evaluate(model: RegimeMoE, args, episodes: int, seed_start: int,
             mode: str = "moe", forced_direction=None) -> Dict:
    rows = []
    for episode in range(episodes):
        market = args.market_types[episode % len(args.market_types)]
        seed = seed_start + episode
        torch.manual_seed(seed)
        env = environment(args, market, seed, forced_direction)
        try:
            verify_environment(env, args, market, forced_direction)
            observation, info = env.reset()
            strategic = env.agents.get("strategic_agent")
            if forced_direction is not None:
                if strategic is None or strategic.direction != forced_direction:
                    raise AssertionError("Held-out specialist scenario has the wrong direction.")
            elif strategic is not None and strategic.forced_direction is not None:
                raise AssertionError("A benchmark/calibration environment has a forced direction.")
            total_reward = discounted_return = 0.0
            routes, actions, inventory_path = [], [], []
            done = False
            for _ in range(args.terminal_time // args.time_delta):
                signals = extract_router_signals(env, info["time"], observation)
                state = torch.as_tensor(observation, dtype=torch.float32, device=args.device).unsqueeze(0)
                inventory_path.append([float(info["time"]), float(info["volume"])])
                if mode in EXPERT_NAMES:
                    action = model.experts[mode].sample(state, args.deterministic)[0]
                    weight = np.zeros(3)
                    weight[EXPERT_NAMES.index(mode)] = 1.0
                elif mode in ("moe", "uniform"):
                    action, detail = model(state, torch.as_tensor(signals, device=args.device).unsqueeze(0),
                                           args.deterministic)
                    if mode == "uniform":
                        action, weight = detail["expert_actions"].mean(dim=1), np.full(3, 1 / 3)
                    else:
                        weight = detail["weights"].squeeze(0).cpu().numpy()
                else:
                    raise ValueError("Unknown evaluation policy.")
                action_np = action.squeeze(0).cpu().numpy()
                if (action_np < 0).any() or not np.isfinite(action_np).all() or not np.isclose(action_np.sum(), 1, atol=1e-6):
                    raise AssertionError("Invalid inventory allocation.")
                routes.append(weight)
                actions.append(action_np)
                observation, reward, terminated, truncated, info = env.step(action_np)
                if not np.isfinite(observation).all() or not np.isfinite(reward):
                    raise FloatingPointError("Non-finite observation or reward.")
                total_reward += float(reward)
                discounted_return += args.gamma ** (len(routes) - 1) * float(reward)
                if terminated or truncated:
                    done = True
                    break
            if not done or info["volume"] != 0:
                raise RuntimeError("Evaluation episode failed to sell the remaining inventory.")
            if not math.isclose(total_reward, float(info["reward"]), abs_tol=1e-6):
                raise AssertionError("Accumulated step rewards differ from the episode reward.")
            inventory_path.append([float(info["time"]), float(info["volume"])])
            rows.append({"market": market, "seed": seed, "reward": total_reward,
                         "discounted_return": discounted_return, "steps": len(routes),
                         "remaining_volume": float(info["volume"]),
                         "strategic_direction": strategic.direction if strategic is not None else None,
                         "mean_weights": np.mean(routes, axis=0).tolist(),
                         "mean_action": np.mean(actions, axis=0).tolist(),
                         "passive_fill_rate": float(info["passive_fill_rate"]),
                         "inventory_path": inventory_path})
        finally:
            env.close()
    returns = np.asarray([row["reward"] for row in rows], dtype=float)
    sd = float(returns.std(ddof=1)) if episodes > 1 else 0.0
    return {"mode": mode, "episodes": episodes, "mean_reward": float(returns.mean()),
            "mean_discounted_return": float(np.mean([r["discounted_return"] for r in rows])),
            "std_reward": sd, "standard_error": sd / math.sqrt(episodes),
            "mean_action": np.mean([r["mean_action"] for r in rows], axis=0).tolist(),
            "mean_passive_fill_rate": float(np.mean([r["passive_fill_rate"] for r in rows])),
            "rows": rows}


def bayesian_optimize_router(model: RegimeMoE, args, output: Path, writer=None) -> Dict:
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    # [beta(3), theta(3), tau(3)]; theta/tau luon duong.
    lower = np.array([-2.0] * 3 + [0.05] * 3 + [0.05] * 3)
    upper = np.array([2.0] * 3 + [2.0] * 3 + [2.0] * 3)
    rng = np.random.default_rng(args.seed + 700_000)
    candidates, scores, records = [], [], []
    initial = min(args.bo_initial_points, args.bo_trials)
    frozen_before = {k: v.detach().cpu().clone() for k, v in model.experts.state_dict().items()}
    best_score = -float("inf")
    best_parameters = model.router.parameter_vector()
    for trial in range(args.bo_trials):
        if trial == 0:
            parameters = model.router.parameter_vector()
            source = "default"
        elif trial < initial:
            parameters = rng.uniform(lower, upper)
            source = "warmup"
        else:
            xs = (np.stack(candidates) - lower) / (upper - lower)
            kernel = ConstantKernel(1.0, (0.01, 100)) * Matern(
                np.ones(9), (0.05, 10.0), nu=2.5) + WhiteKernel(0.01, (1e-6, 1.0))
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                           random_state=args.seed, alpha=1e-6)
            gp.fit(xs, np.asarray(scores))
            pool = rng.uniform(0.0, 1.0, size=(args.bo_candidates, 9))
            means, stds = gp.predict(pool, return_std=True)
            improvement = means - max(scores) - 0.01
            zs = improvement / np.maximum(stds, 1e-12)
            ei = improvement * norm.cdf(zs) + stds * norm.pdf(zs)
            ei[stds < 1e-12] = 0.0
            parameters = lower + pool[int(np.argmax(ei))] * (upper - lower)
            source = "GP_expected_improvement"
        model.router.set_parameters(parameters)
        result = evaluate(model, args, args.validation_episodes, args.seed + 1_000_000)
        score = result["mean_discounted_return"]
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite router validation objective.")
        candidates.append(parameters.copy())
        scores.append(score)
        record = {"trial": trial, "source": source, "validation_objective": score,
                  "parameters": parameters.tolist()}
        records.append(record)
        # Checkpoint router progress in JSON after every completed candidate.
        write_json(output / "router_search.json", {"trials": records})
        if score > best_score:
            best_score, best_parameters = score, parameters.copy()
        if writer is not None:
            writer.add_scalar("router/validation_objective", score, trial)
        print(f"[router BO] trial={trial + 1}/{args.bo_trials} source={source} "
              f"validation_reward={score:.4f}", flush=True)
    model.router.set_parameters(best_parameters)
    for key, before in frozen_before.items():
        if not torch.equal(before, model.experts.state_dict()[key].cpu()):
            raise AssertionError("An expert changed during router calibration.")
    result = {"best_validation_objective": best_score,
              "best_parameters": best_parameters.tolist(), "trials": records}
    write_json(output / "router_search.json", result)
    return result




def specialization_report(model, args, output):
    """Held-out validation diagnostic; these seeds are never used for final tests."""
    selected = copy.copy(args)
    selected.market_types = ["strategic"]
    report = {"purpose": "specialization_validation_diagnostic", "scenarios": {}}
    for direction, offset in (("buy", 600_000), ("sell", 800_000)):
        scenario = {}
        for mode in ("generalist", "favorable", "adverse"):
            result = evaluate(model, selected, args.specialization_episodes, args.seed + offset,
                              mode, forced_direction=direction)
            write_csv(output / f"specialization_{direction}_{mode}.csv", result["rows"])
            scenario[mode] = {k: v for k, v in result.items() if k != "rows"}
        report["scenarios"][direction] = scenario
    report["interpretation"] = (
        "Compare rewards and allocations across experts and directions. Different network "
        "weights or a successful smoke test do not establish specialization.")
    write_json(output / "specialization_report.json", report)
    return report


def verify_checkpoint(config, model, args):
    expected = {"terminal_time": 150, "time_delta": 15, "drop_feature": None, "gamma": 1.0}
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f"Checkpoint {key}={config.get(key)!r}; expected {value!r}.")
    lots = config.get("num_lots")
    if lots not in (20, 60):
        raise ValueError("Benchmark checkpoints must use 20 or 60 lots.")
    if args.num_lots is not None and args.num_lots != lots:
        raise ValueError("--num-lots conflicts with checkpoint metadata.")
    if config.get("specialization") != "full_episode_strategic_direction":
        raise ValueError("This checkpoint was not trained with full-episode BUY/SELL specialization.")
    if sorted(config.get("market_types", [])) != sorted(MARKETS):
        raise ValueError("The generalist checkpoint must have trained on all three market types.")
    if config.get("smoke_test", False) and not args.smoke_test:
        raise ValueError("A smoke-test checkpoint cannot be used for the main benchmark.")
    if bool(config.get("deterministic_calibration", False)) != args.deterministic:
        raise ValueError("Evaluation mode differs from router calibration; use the matching --evaluation-mode.")
    args.num_lots = lots
    for key, value in expected.items():
        setattr(args, key, value)
    if model.experts["generalist"].observation_dim != 27 + 2 * lots:
        raise ValueError("Checkpoint observation dimension does not match full RLTE observations.")


def validate_environments(args, output):
    """Run simulator checks without training, using only this entrypoint."""
    profiles = []
    checks = []

    def rollout(selected, market, direction, seed, inactive):
        env = environment(selected, market, seed, direction)
        try:
            verify_environment(env, selected, market, direction)
            observation, info = env.reset()
            if info["time"] != 0 or info["volume"] != selected.num_lots:
                raise AssertionError("Unexpected starting time or inventory.")
            if not np.isfinite(observation).all():
                raise FloatingPointError("Non-finite initial observation.")
            strategic = env.agents.get("strategic_agent")
            if strategic is not None:
                expected = direction if direction is not None else np.random.default_rng(seed).choice(["buy", "sell"])
                if strategic.direction != expected:
                    raise AssertionError("Strategic reset differs from the selected scenario/original RNG.")
            action = np.full(7, 1 / 7, dtype=np.float32)
            if inactive:
                action[:] = 0
                action[-1] = 1
            if not np.isfinite(action).all() or (action < 0).any() or not np.isclose(action.sum(), 1):
                raise AssertionError("Invalid validation action.")
            total = 0.0
            trajectory = []
            for step in range(1, 11):
                observation, reward, terminated, truncated, info = env.step(action)
                if not np.isfinite(observation).all() or not np.isfinite(reward):
                    raise FloatingPointError("Non-finite observation or reward.")
                if direction is not None and strategic.direction != direction:
                    raise AssertionError("Direction changed during the episode.")
                total += float(reward)
                trajectory.append([float(info["time"]), float(info["volume"]), float(reward)])
                if terminated or truncated:
                    break
            else:
                raise AssertionError("Episode did not terminate within ten decisions.")
            if info["volume"] != 0 or not math.isclose(total, float(info["reward"]), abs_tol=1e-6):
                raise AssertionError("Terminal inventory or accumulated reward is incorrect.")
            if inactive:
                if step != 10 or info["time"] != 150:
                    raise AssertionError("Inactive allocation did not reach terminal liquidation at 150 seconds.")
                if any(row[1] != selected.num_lots for row in trajectory[:-1]):
                    raise AssertionError("Inactive inventory changed before terminal liquidation.")
            return trajectory
        finally:
            env.close()

    for lots in (20, 60):
        selected = copy.copy(args)
        selected.num_lots = lots
        # Forced environments first ensure that overrides cannot leak into defaults.
        cases = [("strategic", "buy"), ("strategic", "sell"),
                 ("noise", None), ("flow", None), ("strategic", None)]
        for market, direction in cases:
            case_name = f"{market}_{lots}" + (f"_{direction}" if direction else "")
            profiles.append({"case": case_name, "market": market, "num_lots": lots,
                             "terminal_time": 150, "time_delta": 15, "drop_feature": None,
                             "forced_direction": direction, "action_dim": 7,
                             "observation_dim": 27 + 2 * lots, "execution_direction": "sell",
                             "initial_bid": 1000, "initial_ask": 1001,
                             "initial_lob_file": ("initial_shape/noise_65.npz" if market == "noise"
                                                  else "initial_shape/noise_flow_65.npz"),
                             "strategic_order_interval": 3 if market == "strategic" else None,
                             "strategic_market_order_volume": 1 if market == "strategic" else None,
                             "strategic_limit_order_volume": 2 if market == "strategic" else None,
                             "terminal": "forced_market_liquidation"})
            for index, inactive in enumerate((True, False)):
                seed = args.seed + 5_000_000 + (len(profiles) - 1) * 100 + index
                first = rollout(selected, market, direction, seed, inactive)
                second = rollout(selected, market, direction, seed, inactive)
                if first != second:
                    raise AssertionError("The same seed/action produced a different trajectory.")
                checks.append({"case": case_name, "seed": seed,
                               "allocation": "inactive" if inactive else "uniform", "passed": True,
                               "trajectory": first})
            print("[validate]", case_name, "PASSED", flush=True)
    write_json(output / "environment_profiles.json", {"profiles": profiles})
    result = {"status": "passed", "checks": checks, "runtime": runtime_metadata()}
    write_json(output / "environment_validation.json", result)
    print("ENVIRONMENT VALIDATION PASSED", flush=True)
    return result


def benchmark(model, args, config, output):
    reports = []
    modes = ["generalist", "favorable", "adverse", "moe"]
    if args.include_uniform:
        modes.append("uniform")
    metadata = {"kind": "smoke_evaluation" if args.smoke_test else "main_benchmark",
                "checkpoint": str(args.evaluate.resolve()),
                "checkpoint_sha256": hashlib.sha256(args.evaluate.read_bytes()).hexdigest(),
                "checkpoint_training_config": config,
                "evaluation_mode": args.evaluation_mode, "episodes_per_case_per_policy": args.test_episodes,
                "market_types": args.market_types, "strategic_direction": "original_random_buy_sell",
                "runtime": runtime_metadata()}
    write_json(output / "benchmark_metadata.json", metadata)
    for market in args.market_types:
        case = f"{market}_{args.num_lots}"
        case_args = copy.copy(args)
        case_args.market_types = [market]
        seed_start = int(config["seed"]) + 2_000_000 + MARKETS.index(market) * 1_000_000
        ln_mean, ln_std = PUBLISHED_LN[(market, args.num_lots)]
        for mode in modes:
            result = evaluate(model, case_args, args.test_episodes, seed_start, mode)
            write_csv(output / f"{case}_{mode}_episodes.csv", result["rows"])
            np.savez(output / f"{case}_{mode}_rewards.npz",
                     rewards=np.asarray([r["reward"] for r in result["rows"]]),
                     seeds=np.asarray([r["seed"] for r in result["rows"]], dtype=np.int64))
            row = {"case": case, "policy": mode, "mean_reward": result["mean_reward"],
                   "std_reward": result["std_reward"], "standard_error": result["standard_error"],
                   "episodes": result["episodes"], "published_ln_mean": ln_mean, "published_ln_std": ln_std,
                   "mean_minus_published_ln": result["mean_reward"] - ln_mean,
                   "absolute_reward_difference": abs(result["mean_reward"] - ln_mean),
                   "seed_start": seed_start, "evaluation_mode": args.evaluation_mode}
            reports.append(row)
            write_csv(output / "benchmark_summary.csv", reports)
            write_json(output / "benchmark_summary.json", {"metadata": metadata, "results": reports})
            print(f"[{case}] {mode}: mean={result['mean_reward']:.6f} "
                  f"std={result['std_reward']:.6f} n={result['episodes']}", flush=True)
    if args.smoke_test:
        write_json(output / "smoke_test_results.json",
                   {"status": "passed", "kind": "checkpoint_evaluation_technical_check",
                    "main_benchmark": False, "results": reports,
                    "note": "Three episodes per case are a technical check, not a research result."})


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--smoke-test", action="store_true", help="Small technical check; not a main experiment.")
    parser.add_argument("--validate-only", action="store_true", help="Check all six environments and fixed-direction scenarios without training.")
    parser.add_argument("--evaluate", type=Path, help="Evaluate a finalized checkpoint; never retrains or tunes it.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--init-generalist", type=Path)
    parser.add_argument("--market-types", nargs="+", choices=MARKETS, default=list(MARKETS))
    parser.add_argument("--num-lots", type=int, choices=(20, 60), default=None)
    parser.add_argument("--terminal-time", type=int, choices=(150,), default=150)
    parser.add_argument("--time-delta", type=int, choices=(15,), default=15)
    parser.add_argument("--drop-feature", choices=("none",), default="none")
    parser.add_argument("--generalist-steps", type=int)
    parser.add_argument("--specialist-steps", type=int)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, choices=(1.0,), default=1.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--bo-trials", type=int, default=15)
    parser.add_argument("--bo-initial-points", type=int, default=5)
    parser.add_argument("--bo-candidates", type=int, default=512)
    parser.add_argument("--validation-episodes", type=int, default=300)
    parser.add_argument("--specialization-episodes", type=int, default=100)
    parser.add_argument("--test-episodes", type=int, default=10_000)
    parser.add_argument("--include-uniform", action="store_true")
    parser.add_argument("--evaluation-mode", choices=("stochastic", "deterministic"), default="stochastic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args(argv)
    args.drop_feature = None
    args.deterministic = args.evaluation_mode == "deterministic"
    if len(set(args.market_types)) != len(args.market_types):
        parser.error("Duplicate market types are not allowed.")
    if args.validate_only and args.evaluate:
        parser.error("--validate-only and --evaluate are separate operations.")
    training = not args.evaluate and not args.validate_only
    if training and set(args.market_types) != set(MARKETS):
        parser.error("G must train on noise, flow, and strategic. Select individual markets only with --evaluate.")
    if args.smoke_test:
        args.generalist_steps = args.specialist_steps = 120
        args.bo_trials, args.bo_initial_points, args.bo_candidates = 4, 2, 64
        args.validation_episodes, args.specialization_episodes, args.test_episodes = 6, 2, 3
    if training:
        if args.generalist_steps is None or args.specialist_steps is None:
            parser.error("Specify --generalist-steps and --specialist-steps. The PDFs do not prescribe these budgets.")
        if args.generalist_steps < 30:
            parser.error("Use at least 30 generalist steps to cover three complete market episodes.")
        if args.num_lots is None:
            args.num_lots = 20
    positive = (args.bo_trials, args.bo_initial_points, args.bo_candidates,
                args.validation_episodes, args.specialization_episodes, args.test_episodes, args.torch_threads)
    if any(v <= 0 for v in positive) or (training and min(args.generalist_steps, args.specialist_steps) <= 0):
        parser.error("Counts and training budgets must be positive.")
    if not 0 <= args.seed < 100_000:
        parser.error("--seed must be in [0, 100000) for this disjoint seed schedule.")
    if args.validation_episodes >= 1_000_000 or args.specialization_episodes >= 200_000:
        parser.error("Episode count exceeds its allocated seed block.")
    if args.evaluate and not args.smoke_test and args.test_episodes != 10_000:
        parser.error("The main benchmark requires exactly 10000 episodes per case. Use --smoke-test for a short check.")
    if args.learning_rate <= 0 or args.value_coef < 0:
        parser.error("Invalid optimizer settings.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu.")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    prefix = "validation_runs" if args.validate_only else ("benchmark_runs" if args.evaluate else "moe_runs")
    output = (args.output_dir or PROJECT_ROOT / prefix / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose another --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    if args.tensorboard and not args.evaluate and not args.validate_only:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / "tensorboard"))
    try:
        if args.validate_only:
            validate_environments(args, output)
        elif args.evaluate:
            model, config = RegimeMoE.load(args.evaluate, args.device)
            verify_checkpoint(config, model, args)
            validate_environments(args, output)
            print("Benchmark uses checkpoint inventory and explicit market selection:",
                  args.num_lots, args.market_types, args.evaluation_mode, flush=True)
            benchmark(model, args, config, output)
        else:
            # Required environment checks precede every expert training run.
            validate_environments(args, output)
            probe = environment(args, "noise", args.seed)
            try:
                observation_dim = int(np.prod(probe.observation_space.shape))
                action_dim = int(np.prod(probe.action_space.shape))
            finally:
                probe.close()
            generalist = LogisticNormalExpert(observation_dim, action_dim).to(args.device)
            if args.init_generalist:
                generalist.load_rlte_checkpoint(args.init_generalist)
            signals, stats_g = train_expert(generalist, args, "generalist", args.generalist_steps,
                                            args.seed, None, output, writer)
            normalizer = SignalNormalizer().to(args.device)
            normalizer.fit(signals)
            torch.save(generalist.state_dict(), str(output / "generalist.pt"))
            experts = {name: copy.deepcopy(generalist) for name in EXPERT_NAMES}
            stats = {"generalist": stats_g}
            for name, offset in (("favorable", 200_000), ("adverse", 400_000)):
                _, stats[name] = train_expert(experts[name], args, name, args.specialist_steps,
                                              args.seed + offset, normalizer, output, writer)
                torch.save(experts[name].state_dict(), str(output / (name + ".pt")))
            model = RegimeMoE(experts, normalizer).to(args.device)
            config = {"protocol": PROTOCOL, "num_lots": args.num_lots,
                      "direction_adapter": "native_constructor_parameter",
                      "source_update_scope": ["simulation/agents.py", "simulation/market_gym.py",
                                              "rl_files/MOE.py", "rl_files/train_regime_moe.py"],
                      "terminal_time": 150, "time_delta": 15, "drop_feature": None,
                      "market_types": args.market_types, "gamma": 1.0, "seed": args.seed,
                      "specialization": "full_episode_strategic_direction",
                      "training_profiles": {
                          "generalist": {"markets": args.market_types, "forced_direction": None},
                          "favorable": {"markets": ["strategic"], "forced_direction": "buy"},
                          "adverse": {"markets": ["strategic"], "forced_direction": "sell"}},
                      "normalizer_source": "generalist_training_states_only",
                      "optimizer": "Adam", "learning_rate": args.learning_rate,
                      "value_coef": args.value_coef, "training_stats": stats,
                      "deterministic_calibration": args.deterministic, "evaluation_mode": args.evaluation_mode,
                      "smoke_test": args.smoke_test, "runtime": runtime_metadata(),
                      "budget_note": "Budgets are implementation choices, not prescribed by the PDFs.",
                      "seed_schedule_offsets": {"G": 0, "F": 200_000, "A": 400_000,
                          "specialization_buy": 600_000, "specialization_sell": 800_000,
                          "router_validation": 1_000_000, "test_noise": 2_000_000,
                          "test_flow": 3_000_000, "test_strategic": 4_000_000}}
            model.save(output / "experts_before_router.pt", config)
            write_json(output / "training_config.json", config)
            specialization_report(model, args, output)
            bo = bayesian_optimize_router(model, args, output, writer)
            config.update(router_best_validation_objective=bo["best_validation_objective"],
                          router_trials=args.bo_trials, router_validation_episodes=args.validation_episodes,
                          router_initial_points=args.bo_initial_points, router_candidates=args.bo_candidates,
                          specialization_episodes_per_direction=args.specialization_episodes)
            model.save(output / "moe_checkpoint.pt", config)
            write_json(output / "training_config.json", config)
            print("Training and router calibration complete. Final test data has not been used.", flush=True)
            if args.smoke_test:
                write_json(output / "smoke_test_results.json",
                           {"status": "passed", "kind": "training_pipeline_technical_check",
                            "main_benchmark": False, "training_stats": stats,
                            "normalizer_training_observations": int(normalizer.count.item()),
                            "router_trials_completed": len(bo["trials"]),
                            "environment_validation": "environment_validation.json",
                            "specialization_diagnostic": "specialization_report.json",
                            "note": "This technical check does not prove convergence or specialization."})
                print("SMOKE TRAINING PASSED. This checkpoint is for technical checks only.", flush=True)
        print("Output:", output, flush=True)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
