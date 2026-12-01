
"""Focused tests of the preregistered comparison and immutable shard format."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import reward10k_protocol as spec
from reward10k_native import STEP, EPISODE, jobs_for
from reward10k_results import adjustment, paired_bootstrap, tail
from reward10k_storage import batch_header, load_batch, validate, write_batch
from run_reward10k import verify_confirmations


class RewardBenchmarkTests(unittest.TestCase):
    def test_protocol_population_and_disjoint_smoke(self):
        blocks = spec.blocks()
        self.assertEqual(spec.TOTAL, 420_000)
        self.assertEqual(sum(v["capacity"] for k, v in blocks.items() if k.endswith("/evaluation")), 60_000)
        self.assertEqual(sum(v["capacity"] for k, v in blocks.items() if k.endswith("/smoke")), 12)
        ranges = sorted((v["start"], v["start"] + v["capacity"]) for v in blocks.values())
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])))

    def test_bootstrap_preserves_whole_seed_rows_and_fixed_rng(self):
        sample = np.arange(10.)[:, None] + np.arange(4)[None, :]
        draws = paired_bootstrap(sample, 0, 0)
        self.assertEqual(draws.shape, (20_000, 4))
        np.testing.assert_array_equal(draws, paired_bootstrap(sample, 0, 0))
        np.testing.assert_allclose(np.diff(draws, axis=1), 1.)
        self.assertEqual(tail(np.arange(41.)), 1.)

    def test_adjustment_uses_maximum_over_the_full_family(self):
        values = [np.full((20_000, 4), i + 1.) for i in range(6)]
        cells = {str(i): {"ALL": {"contrast": {"mean": 7., "se": 1.}}} for i in range(6)}
        self.assertEqual(adjustment(cells, values), 6.)
        self.assertEqual(cells["0"]["ALL"]["contrast"]["simultaneous_ci95"], [1., 13.])

    def test_hysteresis_tracks_two_consecutive_nominations(self):
        sequence = [
            ("F", "F", None, 0), ("A", "F", "A", 1), ("G", "F", "G", 1),
            ("F", "F", None, 0), ("A", "F", "A", 1), ("A", "A", None, 0),
        ]
        verify_confirmations({"job": SimpleNamespace(key="synthetic"), "steps": [{"decision": dict(classifier_expert=n, selected_expert=s,
                              pending_expert=p, pending_count=c)} for n, s, p, c in sequence]})

    def test_immutable_atomic_shards_and_matched_validation(self):
        seed = spec.EVAL_START
        header = batch_header(20, "single", 0, [seed], "synthetic")
        episodes = np.zeros(7, dtype=EPISODE)
        decisions = np.zeros(7, dtype=STEP)
        observations = np.zeros((7, 67), dtype=np.float32)
        episodes["seed"], episodes["policy"] = seed, np.arange(7)
        episodes["first_decision"], episodes["decisions"] = np.arange(7), 1
        episodes["reward"], episodes["reset_sha256"] = 1.25, b"synthetic"
        episodes["schedule_sha256"] = jobs_for(20, "single", [seed], ("G",))[0].plan.record()["sha256"]
        decisions["reward"], decisions["cumulative_reward"] = 1.25, 1.25
        decisions["volume_before"], decisions["recent_reversal"], observations[:, 1] = 20, -1, 1.
        decisions["action"][:, 0] = 1.
        decisions["expert"] = np.array([0, 1, 2, 0, 0, 0, 0])
        decisions["probability_buy"] = [np.nan] * 3 + [.5] * 4
        data = dict(episodes=episodes, decisions=decisions, observations=observations)
        with TemporaryDirectory(dir=spec.OWNER) as temporary:
            path = Path(temporary) / "synthetic.npz"
            write_batch(path, header, data)
            restored = load_batch(path, header)
            self.assertEqual(data["decisions"].tobytes(), restored["decisions"].tobytes())
            with self.assertRaises(RuntimeError):
                write_batch(path, header, data)
            decisions["buy"][1] = True
            with self.assertRaisesRegex(RuntimeError, "pre-action time"):
                validate(header, data)


if __name__ == "__main__":
    unittest.main()
