"""Minimal on-policy Monte Carlo actor-critic; NOT PPO or a paper reproduction."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from .config import ExecutionConfig
from .distributions import scheduled_std
from .factory import make_env, add_environment_arguments
from .policy import LogisticNormalActorCritic


def discounted_returns(rewards, bootstrap=0.0, gamma=1.0):
    result = []
    value = float(bootstrap)
    for reward in reversed(rewards):
        value = float(reward) + gamma * value
        result.append(value)
    return list(reversed(result))


def collect_episode(env, model, std, seed):
    obs, _ = env.reset(seed=seed)
    observations, latents, rewards = [], [], []
    for _ in range(env.config.horizon_steps + 1):
        tensor = torch.as_tensor(obs, dtype=torch.float32)
        action, latent, _ = model.act(tensor, std)
        observations.append(np.array(obs, copy=True))
        latents.append(latent.cpu())
        obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
        rewards.append(reward)
        if terminated or truncated:
            # An external cutoff is not an intrinsic finite-horizon terminal state.
            with torch.no_grad():
                bootstrap = (
                    0.0
                    if terminated
                    else model.value(torch.as_tensor(obs, dtype=torch.float32)).item()
                )
            returns = discounted_returns(rewards, bootstrap)
            return (
                observations,
                latents,
                returns,
                {
                    "return": float(sum(rewards)),
                    "remaining_inventory": info["remaining_inventory"],
                    "terminated": terminated,
                    "truncated": truncated,
                    "steps": len(rewards),
                },
            )
    raise RuntimeError("rollout exceeded the configured execution horizon")


def train(env, updates=2, episodes_per_update=2, seed=7, learning_rate=3e-4):
    if updates < 1 or episodes_per_update < 1 or learning_rate <= 0:
        raise ValueError("updates, episodes and learning rate must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = LogisticNormalActorCritic(env.config.observation_dim, env.config.action_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    metrics = []
    for update in range(updates):
        std = scheduled_std(update, updates)
        observations, latents, returns, episodes = [], [], [], []
        for episode in range(episodes_per_update):
            rollout = collect_episode(
                env, model, std, seed + update * episodes_per_update + episode
            )
            observations.extend(rollout[0])
            latents.extend(rollout[1])
            returns.extend(rollout[2])
            episodes.append(rollout[3])
        obs = torch.as_tensor(np.stack(observations), dtype=torch.float32)
        latent = torch.stack(latents)
        target = torch.tensor(returns, dtype=torch.float32)
        log_prob, values = model.evaluate_latent(obs, latent, std)
        advantage = (target - values).detach()
        # No entropy bonus: Gaussian entropy is not Logistic-Normal entropy.
        actor_loss = -(log_prob * advantage).mean()
        critic_loss = 0.5 * (values - target).square().mean()
        loss = actor_loss + critic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("nonfinite policy/critic gradient")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        metrics.append(
            {
                "update": update,
                "std": std,
                "variance": std**2,
                "actor_loss": actor_loss.detach().item(),
                "critic_loss": critic_loss.detach().item(),
                "gradient_norm_before_clip": grad_norm.item(),
                "transitions": len(returns),
                "episodes": episodes,
            }
        )
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--episodes-per-update", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--out", default="runs/smoke", help="new output directory; never overwritten"
    )
    args = parser.parse_args()
    config = (
        ExecutionConfig.from_json(args.config) if args.config else ExecutionConfig()
    )
    destination = Path(args.out)
    if destination.exists():
        parser.error(
            f"output directory already exists: {destination}; choose a new --out"
        )
    torch.set_num_threads(1)
    env = make_env(args.backend, config, args.repo_root)
    try:
        model, metrics = train(
            env, args.updates, args.episodes_per_update, args.seed, args.learning_rate
        )
        destination.mkdir(parents=True, exist_ok=False)
        metadata = {
            "schema_version": 1,
            "algorithm": "on-policy-mc-actor-critic",
            "backend": args.backend,
            "seed": args.seed,
            "execution_config": asdict(config),
            "updates": args.updates,
            "episodes_per_update": args.episodes_per_update,
            "learning_rate": args.learning_rate,
            "gamma": 1.0,
            "terminal_mode": "residual_penalty",
            "hidden_size": model.hidden_size,
            "final_std": scheduled_std(args.updates - 1, args.updates),
            "research_benchmark": False,
        }
        (destination / "metrics.json").write_text(
            json.dumps(
                {"metadata": metadata, "updates": metrics}, indent=2, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
        torch.save(
            {"model_state": model.state_dict(), "metadata": metadata},
            destination / "policy.pt",
        )
        print(
            json.dumps(
                {"output": str(destination.resolve()), "last_update": metrics[-1]},
                indent=2,
                allow_nan=False,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
