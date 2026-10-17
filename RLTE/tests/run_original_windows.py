"""Place at RLTE root. Execute the ORIGINAL actor_critic.py via runpy.

Windows adaptation: SyncVectorEnv replaces AsyncVectorEnv at runtime, avoiding
128 spawned Python/PyTorch processes. Full batch and original update loop stay
unchanged. Config dictionaries are copied per environment to isolate objects.
This reproduces the uploaded runner.sh settings, not a verified paper commit.
"""
import argparse
import copy
import hashlib
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_NAMES = ("noise_agent_config", "strategic_agent_config", "sl_agent_config",
                "linear_sl_agent_config", "market_agent_config", "initial_agent_config",
                "observation_agent_config", "rl_agent_config")


def isolated_factory(factory):
    def create():
        from simulation import market_gym
        original = {name: getattr(market_gym, name) for name in CONFIG_NAMES}
        try:
            for name, value in original.items():
                setattr(market_gym, name, copy.deepcopy(value))
            return factory()
        finally:
            for name, value in original.items():
                setattr(market_gym, name, value)
    return create


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("noise", "flow", "strategic"), default="noise")
    parser.add_argument("--lots", type=int, choices=(20, 60), default=20)
    parser.add_argument("--policy", choices=("log_normal", "dirichlet"), default="log_normal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Small compatibility test, not the full reproduction.")
    parser.add_argument("--all", action="store_true", help="Run all 12 uploaded runner.sh combinations sequentially.")
    args = parser.parse_args(argv)
    original_script = ROOT / "rl_files" / "actor_critic.py"
    if not original_script.exists():
        parser.error("Place this file at RLTE root, next to rl_files/config/simulation.")
    if args.all:
        for policy in ("log_normal", "dirichlet"):
            for market in ("noise", "flow", "strategic"):
                for lots in (20, 60):
                    command = [sys.executable, "-u", str(Path(__file__).resolve()),
                               "--market", market, "--lots", str(lots), "--policy", policy,
                               "--seed", str(args.seed), "--eval-seed", str(args.eval_seed)]
                    if args.smoke_test:
                        command.append("--smoke-test")
                    subprocess.run(command, cwd=str(ROOT), check=True)
        return
    # Set thread limits before importing torch. Environment simulation is serial.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import gymnasium as gym
    import torch
    if not gym.__version__.startswith("0.29."):
        raise RuntimeError("This launcher expects gymnasium 0.29.x, matching the tested RLTE vector API. "
                           "Installed version: " + gym.__version__)
    torch.set_num_threads(1)
    num_envs, num_steps, iterations, episodes = (8, 10, 2, 8) if args.smoke_test else (128, 100, 400, 10000)
    batch = num_envs * num_steps
    total = batch * iterations
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = ("windows_sync_smoke_" if args.smoke_test else "windows_sync_full_") + stamp
    command_args = [str(original_script), "--env-type", args.market, "--num-lots", str(args.lots),
                    "--exp-name", args.policy, "--drop-feature", "None",
                    "--num-envs", str(num_envs), "--num-steps", str(num_steps),
                    "--total-timesteps", str(total), "--n-eval-episodes", str(episodes),
                    "--terminal-time", "150", "--time-delta", "15",
                    "--seed", str(args.seed), "--eval-seed", str(args.eval_seed), "--tag", tag]
    for name in ("models", "rewards", "tensorboard_logs", "runs", "original_protocols"):
        (ROOT / name).mkdir(exist_ok=True)
    record = {"source": str(original_script), "source_sha256": hashlib.sha256(original_script.read_bytes()).hexdigest(),
              "argv": command_args, "logical_environments": num_envs, "execution_processes": 1,
              "batch_size": batch, "iterations": iterations, "total_training_steps": total,
              "requested_eval_episodes": episodes, "torch": torch.__version__, "gymnasium": gym.__version__,
              "adaptation": "SyncVectorEnv with isolated per-environment config dictionaries; original update code unchanged.",
              "scope": "Uploaded runner.sh settings; publication/source provenance not independently verified.",
              "smoke_test": args.smoke_test}
    record_path = ROOT / "original_protocols" / (tag + ".json")
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("[ORIGINAL RLTE] policy=%s market=%s lots=%s" % (args.policy, args.market, args.lots), flush=True)
    print("[WINDOWS SYNC] envs=%s batch=%s iterations=%s total_steps=%s" %
          (num_envs, batch, iterations, total), flush=True)
    print("[PROTOCOL] " + str(record_path), flush=True)
    live_vectors = []
    native_async = gym.vector.AsyncVectorEnv

    def sequential_vector(env_fns, *unused, **kwargs):
        if unused or kwargs:
            raise RuntimeError("Unexpected AsyncVectorEnv options; review compatibility with the original source.")
        # actor_critic.py creates training then evaluation vectors. Release the
        # previous training environments before allocating evaluation environments.
        for vector in live_vectors:
            vector.close()
        live_vectors.clear()
        vector = gym.vector.SyncVectorEnv([isolated_factory(factory) for factory in env_fns])
        live_vectors.append(vector)
        return vector

    previous_argv = sys.argv[:]
    previous_cwd = Path.cwd()
    previous_path = sys.path[:]
    gym.vector.AsyncVectorEnv = sequential_vector
    try:
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
        sys.argv = command_args
        runpy.run_path(str(original_script), run_name="__main__")
        print("\nFINISHED ORIGINAL RLTE: " + tag, flush=True)
    finally:
        for vector in live_vectors:
            vector.close()
        gym.vector.AsyncVectorEnv = native_async
        sys.argv = previous_argv
        sys.path[:] = previous_path
        os.chdir(previous_cwd)


if __name__ == "__main__":
    main()
