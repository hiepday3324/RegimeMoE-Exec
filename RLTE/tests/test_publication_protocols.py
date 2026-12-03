"""Verify archive-free publication setup without fitting or replaying episodes."""

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.protocols import prepare_evaluation
from regimemoe.common import publication


ROOT = Path(__file__).resolve().parents[1]


class PublicationTests(unittest.TestCase):
    def test_cohorts_and_research_seed_rejection(self):
        manifest = publication.load_protocol("evaluation")
        for study, scenario in (("stationary", "Stationary"), ("dynamic", "S4"), ("baselines", "S4")):
            for q in (20, 60):
                _, block = prepare_evaluation.study_cohort(manifest, study, q, scenario)
                seeds = publication.cohort_seeds(block)
                self.assertEqual(len(set(seeds)), 10_000)
                with self.assertRaisesRegex(ValueError, "overlaps published"):
                    publication.require_unreserved(prepare_evaluation.seed_blocks(seeds))
        for invalid in ([1, 1], [True], [2**32], [-1], [], {"seeds": [1]}):
            with self.assertRaises(ValueError):
                prepare_evaluation.seed_blocks(invalid)
        with self.assertRaisesRegex(ValueError, "Scenario"):
            prepare_evaluation.study_cohort(manifest, "dynamic", 20, "Stationary")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            prepare_evaluation.main(["--study", "stationary", "--inventory", "20", "--scenario", "Stationary",
                                     "--output-dir", "unused"])
        self.assertEqual(error.exception.code, 2)

    def test_config_digest_is_required(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "expert_training.json").write_text("{}", encoding="utf-8")
            with patch.object(publication, "PROTOCOL_DIR", root):
                with self.assertRaisesRegex(ValueError, "has changed"):
                    publication.load_protocol("expert_training")

    def test_initialization_in_archive_free_checkout(self):
        directories = ("experiments", "regimemoe", "simulation", "config", "rl_files", "limit_order_book",
                       "models", "initial_shape")
        offline = """
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

root = Path.cwd()
assert not (root / ".git").exists() and not (root / "regime_market_runs").exists()
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from simulation.market_gym import Market

def forbidden(*args, **kwargs):
    raise AssertionError("A simulator or fit method was invoked")

Market.reset = Market.step = Market.transition = LogisticRegression.fit = torch.optim.Adam.step = forbidden
from experiments.classification import reproduce_classifiers
assert "regimemoe.routing.r2.strategic_router_r2" not in sys.modules
assert "regimemoe.routing.r1.strategic_router_r1_common" not in sys.modules
from experiments.protocols import prepare_evaluation
from experiments.stationary import evaluate_stationary
from experiments.stationary.evaluate_regime_moe_specialists_v2 import SeedCollisionError
from regimemoe.baselines.execution import EpisodeSpec, build_market as baseline_market
from regimemoe.common.frozen_models import load_classifier, load_expert
from regimemoe.environments.dynamic.dual_clock import build_market as dynamic_market
from regimemoe.training import collect_temporal5, temporal5
from regimemoe.training.expert_configuration import load_published_parent, published_generalist_path
from regimemoe.training.strategic20 import strategic_training_common as s20
from regimemoe.training.strategic60 import strategic60_training_common as s60

for inventory, trainer in ((20, s20), (60, s60)):
    args = SimpleNamespace(seed=0, check_pipeline=False, seed_offset=0, device="cpu", workers=8)
    base = trainer.v6.load_backend(root)
    _, g, parent = load_published_parent(inventory, published_generalist_path(inventory), "cpu", base)
    assert trainer.old.state_hash(g) == parent["expert_sha256"]
    config_g = trainer.configuration(args, "generalist")
    config_fa = trainer.configuration(args, "specialists", parent)
    assert (config_g["generalist_updates"], config_g["batch_trajectories"], config_g["learning_rate"],
            config_g["validate_every"], config_g["validation_episodes"]) == (400, 1280, 5e-4, 20, 100)
    assert (config_fa["updates_per_expert"], config_fa["accepted_per_update"], config_fa["learning_rate"],
            config_fa["validation_every"], config_fa["validation_episodes"]) == (300, 1280, 1e-4, 20, 300)
    assert config_g["seed_plan"] == config_fa["seed_plan"]
    trainer.guard_sources(config_g)
    trainer.guard_parent(config_fa, g, parent)
    for model in ("static_15s", "temporal_15s", "temporal_5s"):
        load_classifier(inventory, model)
    for expert in ("F", "A"):
        load_expert(inventory, expert, device="cpu")
    envs = (
        evaluate_stationary.build_market(inventory, 0),
        dynamic_market(inventory, "S1", 0),
        baseline_market(EpisodeSpec(inventory, "Stationary", "Heuristic POV", 0)),
        collect_temporal5.make_environment(inventory, next(temporal5.schedules(inventory, "TRAIN"))[1]),
    )
    for env in envs:
        with closing(env):
            assert not hasattr(env, "lob") and not hasattr(env, "pq")
    for trainer_module, stage in ((trainer, "generalist"), (trainer, "specialists")):
        with patch.object(sys, "argv", ["test", "--device", "cpu", "--workers", "0"]):
            try:
                trainer_module.arguments(stage)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid workers accepted")

assert not (root / "regime_market_runs").exists()
output = root / "regime_market_runs/publication_evaluation_fixture"
prepare_evaluation.main(["--study", "dynamic", "--inventory", "60", "--scenario", "S1",
                         "--reproduce-published", "--output-dir", str(output)])
record = json.loads((output / "registration.json").read_bytes())
assert record["mode"] == "published_reproduction" and record["seed_count"] == 10_000
assert record["seed_file_sha256"] == sha256((output / "seeds.json").read_bytes()).hexdigest()
proposal = root / "proposed_seeds.json"
proposal.write_text("[4294967294]", encoding="utf-8")
research = ["--study", "stationary", "--inventory", "20", "--scenario", "Stationary",
            "--research-seeds", str(proposal)]
first = output.with_name("publication_evaluation_fixture_fresh")
prepare_evaluation.main([*research, "--output-dir", str(first)])
assert json.loads((first / "registration.json").read_bytes())["mode"] == "new_research"
try:
    prepare_evaluation.main([*research, "--output-dir", str(first.with_name("publication_evaluation_fixture_collision"))])
except SeedCollisionError as error:
    overlaps = error.report["candidates"]["research_4294967294"]["overlaps"]
    assert [hit["source"] for hit in overlaps] == [str(first / "registration.json")]
else:
    raise AssertionError("Reuse of a locally registered research seed was accepted")
try:
    reproduce_classifiers.main(["--family", "temporal_5s", "--inventory", "20", "--collect",
                                "--output-dir", str(output)])
except SystemExit as error:
    assert error.code == 2
else:
    raise AssertionError("Implicit classifier seed reuse was accepted")
"""
        with TemporaryDirectory(prefix="regimemoe-publication-") as directory:
            target = Path(directory)
            for name in directories:
                shutil.copytree(ROOT / name, target / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0",
                       GIT_CEILING_DIRECTORIES=str(target.parent))
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-B", "-c", offline], cwd=target, env=env,
                                    capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
