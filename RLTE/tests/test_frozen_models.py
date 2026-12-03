"""Isolation and failure tests for the frozen model bundle. No simulator runs."""

from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from regimemoe.common import frozen_models as frozen


class FrozenModelTests(unittest.TestCase):
    def test_isolated_bundle(self):
        modules = (
            "regimemoe/__init__.py",
            "regimemoe/common/__init__.py",
            "regimemoe/common/frozen_models.py",
            "rl_files/MOE.py",
            "rl_files/actor_critic.py",
            "simulation/market_gym.py",
            "simulation/agents.py",
            "limit_order_book/limit_order_book.py",
            "config/config.py",
        )
        with TemporaryDirectory(prefix="frozen-rlte-") as directory:
            isolated = Path(directory)
            for name in modules:
                destination = isolated / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(frozen.MODELS_ROOT.parent / name, destination)
            shutil.copytree(frozen.MODELS_ROOT, isolated / "models")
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
            raise AssertionError(f"Historical file access: {args[0]}")
    if event == "subprocess.Popen" and Path(args[0]).name in ("git", "git.exe"):
        raise AssertionError("Git is required by the isolated loader")

sys.addaudithook(guard)

import numpy as np
from regimemoe.common import frozen_models as frozen
from rl_files import MOE

assert Path(frozen.__file__).is_relative_to(root)
assert Path(MOE.__file__).is_relative_to(root)
for inventory, dimension, rate in ((20, 67, 10), (60, 147, 30)):
    for expert in ("G", "F", "A"):
        model = frozen.load_expert(inventory, expert)
        assert model.observation_dim == dimension and not model.training
        assert all(not parameter.requires_grad for parameter in model.parameters())
        action = frozen.deterministic_expert_action(model, np.zeros(dimension, np.float32))
        assert action.shape == (7,) and action.dtype == np.float32
        assert np.isfinite(action).all() and np.isclose(action.sum(), 1)
    for name, count in (("static_15s", 3), ("temporal_15s", 7), ("temporal_5s", 7)):
        classifier = frozen.load_classifier(inventory, name)
        assert len(classifier.feature_names) == count
        assert 0 < classifier.probability(np.zeros(count)) < 1
    assert frozen.load_routing_configuration(inventory, "stationary_hybrid_temporal")["confirmations"] == 2
    assert frozen.load_routing_configuration(inventory, "dynamic_dual_clock")["p_buy_F_gte"] == 0.5
    assert frozen.load_pov_configuration(inventory)["total_volume_participation_percent"] == rate
"""
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-B", "-c", program], cwd=isolated,
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_each_artifact_rejects_missing_or_corrupted_bytes(self):
        with TemporaryDirectory(prefix="frozen-tamper-") as directory:
            root = Path(directory) / "models"
            shutil.copytree(frozen.MODELS_ROOT, root)
            manifest = json.loads((root / "manifest.json").read_bytes())
            cases = {"manifest.json": partial(frozen.load_classifier, 60, "temporal_5s", models_root=root)}
            for inventory in (20, 60):
                record = manifest["inventories"][str(inventory)]
                for expert, entry in record["experts"].items():
                    cases[entry["file"]["path"]] = partial(frozen.load_expert, inventory, expert, models_root=root)
                for model_id, entry in record["classifiers"].items():
                    loader = partial(frozen.load_classifier, inventory, model_id, models_root=root)
                    for kind in ("model", "normalizer", "moments_source"):
                        if kind in entry:
                            cases[entry[kind]["path"]] = loader
                    if "hysteresis" in entry:
                        cases[entry["hysteresis"]["path"]] = partial(
                            frozen.load_routing_configuration, inventory, "stationary_hybrid_temporal", models_root=root)
                cases[record["pov"]["file"]["path"]] = partial(frozen.load_pov_configuration, inventory, models_root=root)
            self.assertEqual(set(cases), {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()})
            for name, load in cases.items():
                with self.subTest(artifact=name):
                    path = root / name
                    original = path.read_bytes()
                    try:
                        path.unlink()
                        with self.assertRaisesRegex(frozen.FrozenModelError, "Cannot read frozen artifact"):
                            load()
                        path.write_bytes(original + b"\x00")
                        with self.assertRaisesRegex(frozen.FrozenModelError, "SHA-256 mismatch"):
                            load()
                    finally:
                        path.write_bytes(original)

    def test_rejects_invalid_identifiers(self):
        with self.assertRaisesRegex(frozen.FrozenModelError, "inventory"):
            frozen.load_classifier(40, "static_15s")
        with self.assertRaisesRegex(frozen.FrozenModelError, "Expected expert"):
            frozen.load_expert(20, "final_checkpoint")
        with self.assertRaisesRegex(frozen.FrozenModelError, "Expected classifier"):
            frozen.load_classifier(60, "static_5s")


if __name__ == "__main__":
    unittest.main()
