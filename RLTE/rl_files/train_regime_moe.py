"""Chay tu thu muc RLTE: python rl_files/train_regime_moe.py --smoke-test.

G -> copy sang F/A -> full-episode specialization by EXOGENOUS strategic BUY/SELL
(training only) -> freeze -> Bayesian Optimize router on unmodified markets.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from MOE import (
    EXPERT_NAMES, LogisticNormalExpert, RegimeMoE, SignalNormalizer,
    extract_router_signals, make_market,
)


def write_json(path: Path, value: Dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def environment(args, market_type: str, seed: int):
    return make_market(market_type, args.num_lots, args.terminal_time,
                       args.time_delta, args.drop_feature, seed)


def specialist_direction(stage: str) -> Optional[str]:
    """Train-only exogenous regime labels, never an input to the router."""
    if stage == "favorable":
        return "buy"
    if stage == "adverse":
        return "sell"
    if stage == "generalist":
        return None
    raise ValueError(f"Unknown expert stage: {stage}")


def train_expert(expert: LogisticNormalExpert, args, stage: str, budget: int,
                 seed_start: int, normalizer: Optional[SignalNormalizer], output: Path,
                 writer=None):
    """Train G across market modes and F/A on complete strategic BUY/SELL episodes.

    The full on-policy trajectory is retained. Unlike state masking, selecting
    episodes does not discard intermediate policy-gradient contributions.
    Expert labels are training-only; evaluation always samples market normally.
    """
    expert.train().requires_grad_(True)
    optimizer = torch.optim.Adam(expert.parameters(), lr=args.learning_rate, eps=1e-5)
    steps = selected_total = updates = episode = 0
    skipped_directions = 0
    expected_direction = specialist_direction(stage)
    all_signals = []
    rows = []
    while steps < budget:
        if episode >= 200_000:
            raise RuntimeError("Training seed block exhausted; choose a new seed schedule.")
        market_type = ("strategic" if expected_direction else
                       args.market_types[episode % len(args.market_types)])
        env = environment(args, market_type, seed_start + episode)
        try:
            observation, info = env.reset()
            if expected_direction is not None:
                actual_direction = env.agents["strategic_agent"].direction
                if actual_direction != expected_direction:
                    skipped_directions += 1
                    episode += 1
                    continue
            progress = min(1.0, steps / max(1, budget))
            expert.set_std(1.0 + (0.32 - 1.0) * progress)
            log_probs, values, rewards, signals = [], [], [], []
            done = False
            for _ in range(args.terminal_time // args.time_delta + 1):
                raw_signals = extract_router_signals(env, info["time"], observation)
                state = torch.as_tensor(observation, dtype=torch.float32,
                                        device=args.device).unsqueeze(0)
                action, log_prob, value = expert.sample(state)
                observation, reward, terminated, truncated, info = env.step(
                    action.squeeze(0).detach().cpu().numpy())
                signals.append(raw_signals)
                log_probs.append(log_prob.squeeze(0))
                values.append(value.squeeze(0))
                rewards.append(float(reward))
                if terminated or truncated:
                    done = True
                    break
            if not done or info["volume"] != 0:
                raise RuntimeError("Episode did not complete execution; check horizon and liquidity.")
        finally:
            env.close()
        target_values = []
        total_return = 0.0
        for reward in reversed(rewards):
            total_return = reward + args.gamma * total_return
            target_values.append(total_return)
        targets = torch.tensor(target_values[::-1], dtype=torch.float32, device=args.device)
        predictions = torch.stack(values)
        logs = torch.stack(log_probs)
        raw = np.stack(signals)
        all_signals.extend(signals)
        # Entire episodes are sampled from the target market regime.
        # Do NOT use router scores or future returns to mask loss terms.
        mask = torch.ones(len(rewards), dtype=torch.bool, device=args.device)
        selected = int(mask.sum().item())
        loss_value = None
        if selected:
            advantage = (targets - predictions.detach())[mask]
            if selected >= 2:
                advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
            policy_loss = -(advantage * logs[mask]).mean()
            value_loss = 0.5 * (predictions[mask] - targets[mask]).square().mean()
            loss = policy_loss + args.value_coef * value_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite expert training loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            updates += 1
            selected_total += selected
        steps += len(rewards)
        row = {"episode": episode, "market": market_type, "seed": seed_start + episode,
               "steps": steps, "return": sum(rewards), "selected_states": selected,
               "loss": loss_value}
        rows.append(row)
        if writer is not None:
            writer.add_scalar(stage + "/return", row["return"], steps)
            writer.add_scalar(stage + "/selected_states", selected, steps)
            if loss_value is not None:
                writer.add_scalar(stage + "/loss", loss_value, steps)
        if episode % 25 == 0 or steps >= budget:
            print(f"[{stage}] episode={episode:04d} steps={steps}/{budget} "
                  f"return={row['return']:.4f} selected={selected}", flush=True)
        episode += 1
    if stage != "generalist" and selected_total == 0:
        raise RuntimeError(f"No {stage} training episodes were accepted.")
    expert.set_std(0.32)
    expert.eval()
    with (output / (stage + "_training.csv")).open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    return np.stack(all_signals), {
        "requested_steps": budget, "actual_steps": steps, "episodes": episode,
        "selected_states": selected_total, "optimizer_updates": updates,
        "skipped_opposite_direction_episodes": skipped_directions,
        "specialist_market": "strategic" if expected_direction else "all_selected",
        "required_strategic_direction": expected_direction,
    }


@torch.no_grad()
def evaluate(model: RegimeMoE, args, episodes: int, seed_start: int,
             mode: str = "moe") -> Dict:
    rows = []
    for episode in range(episodes):
        market_type = args.market_types[episode % len(args.market_types)]
        seed = seed_start + episode
        # Cung seed/market cho moi BO candidate; khong dung lai training/test seeds.
        torch.manual_seed(seed)
        env = environment(args, market_type, seed)
        try:
            observation, info = env.reset()
            total_reward = 0.0
            discounted_return = 0.0
            routes = []
            signals_log = []
            done = False
            for _ in range(args.terminal_time // args.time_delta + 1):
                signals = extract_router_signals(env, info["time"], observation)
                state = torch.as_tensor(observation, dtype=torch.float32, device=args.device).unsqueeze(0)
                if mode in EXPERT_NAMES:
                    action = model.experts[mode].sample(state, args.deterministic)[0]
                    weight = np.zeros(3)
                    weight[EXPERT_NAMES.index(mode)] = 1.0
                else:
                    action, detail = model(state, torch.as_tensor(signals, device=args.device).unsqueeze(0),
                                           args.deterministic)
                    if mode == "uniform":
                        action = detail["expert_actions"].mean(dim=1)
                        weight = np.full(3, 1 / 3)
                    elif mode == "moe":
                        weight = detail["weights"].squeeze(0).cpu().numpy()
                    else:
                        raise ValueError("Unknown evaluation policy.")
                action_np = action.squeeze(0).cpu().numpy()
                if (action_np < 0).any() or not np.isfinite(action_np).all() or not np.isclose(action_np.sum(), 1, atol=1e-6):
                    raise AssertionError("MoE produced an invalid inventory allocation.")
                routes.append(weight)
                signals_log.append(signals)
                observation, reward, terminated, truncated, info = env.step(action_np)
                total_reward += float(reward)
                discounted_return += args.gamma ** (len(routes) - 1) * float(reward)
                if terminated or truncated:
                    done = True
                    break
            if not done or info["volume"] != 0:
                raise RuntimeError("Test episode failed to sell the remaining inventory.")
            if not math.isclose(total_reward, float(info["reward"]), abs_tol=1e-6):
                raise AssertionError("Accumulated step rewards differ from RLTE episode reward.")
            weights = np.mean(routes, axis=0)
            rows.append({"market": market_type, "seed": seed, "reward": total_reward,
                         "discounted_return": discounted_return,
                         "steps": len(routes), "remaining_volume": float(info["volume"]),
                         "w_favorable": float(weights[0]), "w_generalist": float(weights[1]),
                         "w_adverse": float(weights[2]),
                         "mean_signals": np.mean(signals_log, axis=0).tolist()})
        finally:
            env.close()
    returns = np.array([row["reward"] for row in rows])
    sd = float(returns.std(ddof=1)) if episodes > 1 else 0.0
    return {"mode": mode, "episodes": episodes, "mean_reward": float(returns.mean()),
            "mean_discounted_return": float(np.mean([r["discounted_return"] for r in rows])),
            "std_reward": sd, "standard_error": sd / np.sqrt(episodes), "rows": rows}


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


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="RegimeMoE extension for RLTE, three experts + symbolic router.")
    parser.add_argument("--smoke-test", action="store_true", help="Short pipeline test; not a trained research model.")
    parser.add_argument("--evaluate", type=Path, help="Evaluate a previously saved moe_checkpoint.pt.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--init-generalist", type=Path, help="Optional RLTE LogisticNormal bare state_dict.")
    parser.add_argument("--market-types", nargs="+", choices=("noise", "flow", "strategic"),
                        default=["noise", "flow", "strategic"])
    parser.add_argument("--num-lots", type=int, default=20)
    parser.add_argument("--terminal-time", type=int, default=150)
    parser.add_argument("--time-delta", type=int, default=15)
    parser.add_argument("--drop-feature", choices=("none", "drift", "volume", "order_info"), default="drift")
    parser.add_argument("--generalist-steps", type=int, default=5000)
    parser.add_argument("--specialist-steps", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--bo-trials", type=int, default=15)
    parser.add_argument("--bo-initial-points", type=int, default=5)
    parser.add_argument("--bo-candidates", type=int, default=512)
    parser.add_argument("--validation-episodes", type=int, default=30)
    parser.add_argument("--test-episodes", type=int, default=60)
    parser.add_argument("--deterministic", action="store_true", help="Transform latent means instead of sampling; PDF samples by default.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args(argv)
    args.drop_feature = None if args.drop_feature == "none" else args.drop_feature
    if args.smoke_test:
        args.generalist_steps = 120
        args.specialist_steps = 120
        args.bo_trials = 4
        args.bo_initial_points = 2
        args.bo_candidates = 64
        args.validation_episodes = 3
        args.test_episodes = 3
    positive = (args.num_lots, args.terminal_time, args.time_delta, args.generalist_steps,
                args.specialist_steps, args.bo_trials, args.bo_initial_points,
                args.bo_candidates, args.validation_episodes, args.test_episodes, args.torch_threads)
    if any(x <= 0 for x in positive) or args.terminal_time % args.time_delta:
        parser.error("Counts must be positive and terminal-time must be divisible by time-delta.")
    if not 0 <= args.seed < 100_000 or args.validation_episodes >= 1_000_000 or args.test_episodes >= 1_000_000:
        parser.error("Seed or episode count outside the disjoint seed schedule limits.")
    if args.learning_rate <= 0 or not 0 <= args.gamma <= 1 or args.value_coef < 0:
        parser.error("Invalid threshold, learning rate, discount, or value loss coefficient.")
    if not args.evaluate and "strategic" not in args.market_types:
        parser.error("Natural F/A training requires strategic market; include --market-types strategic.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable. Use --device cpu.")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    if not (PROJECT_ROOT / "simulation" / "market_gym.py").exists():
        raise FileNotFoundError("Copy rl_files/MOE.py and train_regime_moe.py into your existing RLTE project first.")
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    output = args.output_dir or PROJECT_ROOT / "moe_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty. Choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / "tensorboard"))
    try:
        if args.evaluate:
            model, config = RegimeMoE.load(args.evaluate, args.device)
            for key in ("num_lots", "terminal_time", "time_delta", "drop_feature", "market_types", "gamma", "seed"):
                setattr(args, key, config[key])
        else:
            probe = environment(args, args.market_types[0], args.seed)
            observation_dim = int(np.prod(probe.observation_space.shape))
            action_dim = int(np.prod(probe.action_space.shape))
            probe.close()
            generalist = LogisticNormalExpert(observation_dim, action_dim).to(args.device)
            if args.init_generalist:
                generalist.load_rlte_checkpoint(args.init_generalist)
            signals, generalist_stats = train_expert(generalist, args, "generalist",
                args.generalist_steps, args.seed, None, output, writer)
            normalizer = SignalNormalizer().to(args.device)
            normalizer.fit(signals)
            torch.save(generalist.state_dict(), str(output / "generalist.pt"))
            experts = {name: copy.deepcopy(generalist) for name in EXPERT_NAMES}
            training_stats = {"generalist": generalist_stats}
            for name, offset in (("favorable", 200_000), ("adverse", 400_000)):
                _, stats = train_expert(experts[name], args, name, args.specialist_steps,
                                        args.seed + offset, normalizer, output, writer)
                training_stats[name] = stats
                torch.save(experts[name].state_dict(), str(output / (name + ".pt")))
            model = RegimeMoE(experts, normalizer).to(args.device)
            config = {
                "num_lots": args.num_lots, "terminal_time": args.terminal_time,
                "time_delta": args.time_delta, "drop_feature": args.drop_feature,
                "market_types": args.market_types, "gamma": args.gamma,
                "seed": args.seed,
                "specialization": "full_strategic_episodes_by_exogenous_trader_direction",
                "F_direction": "buy", "A_direction": "sell",
                "specialists_train_on": "strategic_only",
                "normalizer_source": "generalist_training_states_only",
                "deterministic_calibration": args.deterministic, "smoke_test": args.smoke_test,
                "training_stats": training_stats,
            }
            # Save experts before BO, so a long calibration can be resumed manually.
            model.save(output / "experts_before_router.pt", config)
            bo = bayesian_optimize_router(model, args, output, writer)
            config["router_best_validation_objective"] = bo["best_validation_objective"]
            config["router_trials"] = args.bo_trials
            model.save(output / "moe_checkpoint.pt", config)
            write_json(output / "training_config.json", config)
        results = {}
        for mode in ("generalist", "favorable", "adverse", "uniform", "moe"):
            result = evaluate(model, args, args.test_episodes, args.seed + 2_000_000, mode)
            results[mode] = result
            print(f"[test] {mode:10s} mean_reward={result['mean_reward']:.4f} "
                  f"episodes={result['episodes']}", flush=True)
            np.savez(output / (mode + "_rewards.npz"),
                     rewards=np.array([r["reward"] for r in result["rows"]]),
                     seeds=np.array([r["seed"] for r in result["rows"]]),
                     market_types=np.array([r["market"] for r in result["rows"]]))
        difference = np.array([r["reward"] for r in results["moe"]["rows"]]) - np.array([
            r["reward"] for r in results["generalist"]["rows"]])
        comparison = {"training_config": config, "deterministic_test": args.deterministic,
                      "test_seed_start": args.seed + 2_000_000, "results": results,
                      "paired_moe_minus_generalist_mean": float(difference.mean()),
                      "paired_difference_standard_error": float(difference.std(ddof=1) / np.sqrt(len(difference)))
                      if len(difference) > 1 else 0.0}
        write_json(output / "test_comparison.json", comparison)
        print(f"Output: {output}", flush=True)
        if args.smoke_test:
            print("SMOKE TEST PASSED. Small-run rewards are NOT a performance conclusion.")
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
