"""Evaluate a trusted starter checkpoint, without claiming benchmark performance."""

import argparse
import json
import torch
from .config import ExecutionConfig
from .factory import make_env
from .policy import LogisticNormalActorCritic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--repo-root")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="sample actions; default uses transform(mean), not E[action]",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    if meta["schema_version"] != 1:
        raise ValueError("unsupported checkpoint schema")
    config = ExecutionConfig(**meta["execution_config"])
    model = LogisticNormalActorCritic(
        config.observation_dim, config.action_dim, meta["hidden_size"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    env = make_env(meta["backend"], config, args.repo_root)
    episodes = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            torch.manual_seed(seed)
            obs, _ = env.reset(seed=seed)
            total = 0.0
            for _ in range(config.horizon_steps + 1):
                action, _, _ = model.act(
                    torch.as_tensor(obs),
                    meta["final_std"],
                    deterministic=not args.stochastic,
                )
                obs, reward, terminated, truncated, info = env.step(action.numpy())
                total += reward
                if terminated or truncated:
                    episodes.append(
                        {
                            "seed": seed,
                            "return": total,
                            "terminated": terminated,
                            "truncated": truncated,
                            **info,
                        }
                    )
                    break
            else:
                raise RuntimeError("evaluation exceeded execution horizon")
        print(
            json.dumps(
                {
                    "backend": meta["backend"],
                    "research_benchmark": False,
                    "action_mode": "sample" if args.stochastic else "transform-of-mean",
                    "episodes": episodes,
                },
                indent=2,
                allow_nan=False,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
