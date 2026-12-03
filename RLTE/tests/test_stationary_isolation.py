"""Initialize Stationary components in an archive-free directory without a rollout."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class StationaryIsolationTest(unittest.TestCase):
    def test_native_setup_and_policy_inference_without_archives(self):
        files = (
            "experiments/__init__.py",
            "experiments/stationary/__init__.py",
            "experiments/stationary/evaluate_stationary.py",
            "regimemoe/__init__.py",
            "regimemoe/common/__init__.py",
            "regimemoe/common/frozen_models.py",
            "regimemoe/routing/__init__.py",
            "regimemoe/routing/stationary.py",
            "regimemoe/routing/r1/__init__.py",
            "regimemoe/routing/r1/strategic_router_r1_signals.py",
            "rl_files/MOE.py",
            "rl_files/actor_critic.py",
            "simulation/market_gym.py",
            "simulation/agents.py",
            "limit_order_book/limit_order_book.py",
            "config/config.py",
            "initial_shape/noise_flow_65.npz",
        )
        with TemporaryDirectory(prefix="isolated-stationary-") as directory:
            isolated = Path(directory)
            for name in files:
                destination = isolated / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            shutil.copytree(ROOT / "models", isolated / "models")
            program = """
from pathlib import Path
import os
import sys

root = Path.cwd()
assert not (root / "regime_market_runs").exists()
assert not (root / ".git").exists()

def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        parts = Path(os.fsdecode(args[0])).parts
        if ".git" in parts or "regime_market_runs" in parts:
            raise AssertionError(f"Attempted historical read: {args[0]}")
    if event == "subprocess.Popen" and Path(args[0]).name in ("git", "git.exe"):
        raise AssertionError("Git was invoked")

sys.addaudithook(guard)

import numpy as np
from experiments.stationary import evaluate_stationary
from regimemoe.routing import stationary
from simulation.market_gym import Market

assert Path(evaluate_stationary.__file__).is_relative_to(root)
assert Path(stationary.__file__).is_relative_to(root)

def forbid_event_processing(*args, **kwargs):
    raise AssertionError("The isolation test must not process a simulator event")

Market.reset = Market.step = Market.transition = forbid_event_processing
for inventory in (20, 60):
    env = evaluate_stationary.build_market(inventory, seed=0)
    try:
        dimension = 27 + 2 * inventory
        assert env.observation_space.shape == (dimension,)
    finally:
        env.close()
    initial = np.zeros(dimension, dtype=np.float32)
    initial[1] = 1
    later = initial.copy()
    later[0], later[1], later[3] = 0.1, 0.9, 0.25
    for name in stationary.POLICIES:
        policy = stationary.StationaryPolicy(inventory, name, device="cpu")
        first, first_action = policy.decide(initial)
        second, second_action = policy.decide(later)
        assert first_action.shape == second_action.shape == (7,)
        assert first_action.dtype == second_action.dtype == np.float32
        assert np.isfinite(first_action).all() and np.isfinite(second_action).all()
        if name == stationary.STATIC:
            assert first["selected_expert"] == second["selected_expert"]
        elif name == stationary.HYBRID:
            assert len(second["features"]) == 7
        else:
            assert first["selected_expert"] == second["selected_expert"] == name
        policy.reset()
        replay, replay_action = policy.decide(initial)
        assert replay == first and replay_action.tobytes() == first_action.tobytes()
"""
            environment = dict(os.environ)
            environment.pop("PYTHONPATH", None)
            process = subprocess.run([sys.executable, "-B", "-c", program], cwd=isolated,
                                     env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            help_result = subprocess.run(
                [sys.executable, "-B", "-m", "experiments.stationary.evaluate_stationary", "--help"],
                cwd=isolated, env=environment, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(help_result.returncode, 0, help_result.stdout + help_result.stderr)
            self.assertIn("Hybrid-Temporal", help_result.stdout)


if __name__ == "__main__":
    unittest.main()
