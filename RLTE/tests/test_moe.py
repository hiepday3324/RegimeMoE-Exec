"""Run from RLTE: python tests/test_moe.py"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from rl_files.MOE import (
    EXPERT_NAMES, LogisticNormalExpert, RegimeMoE, SignalNormalizer,
    SoftSymbolicRouter, extract_router_signals, make_market,
)


class MoETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def model(self):
        normalizer = SignalNormalizer()
        normalizer.fit(np.array([[-1., -1., -1.], [1., 1., 1.]], dtype=np.float32))
        return RegimeMoE({n: LogisticNormalExpert(61) for n in EXPERT_NAMES}, normalizer)

    def test_v6_backend_checks_the_requested_native_root(self):
        from regimemoe.training.legacy import train_regime_moe_market_v6 as v6

        with tempfile.TemporaryDirectory() as elsewhere:
            with self.assertRaisesRegex(ValueError, 'Native module and --project-root differ'):
                v6.load_backend(elsewhere)
        self.assertEqual(v6.load_backend(ROOT).PROJECT_ROOT, ROOT)

    def test_logistic_action_and_density(self):
        expert = LogisticNormalExpert(61)
        observations = torch.randn(4, 61)
        action, logp, _ = expert.sample(observations)
        self.assertTrue(torch.all(action > 0))
        torch.testing.assert_close(action.sum(-1), torch.ones(4))
        torch.testing.assert_close(logp, expert.log_prob(observations, action), atol=1e-5, rtol=1e-5)
        (-logp.mean()).backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in expert.actor_mean.parameters()), 0)

    def test_reuses_original_rlte_policy(self):
        from rl_files.actor_critic import AgentLogisticNormal
        from types import SimpleNamespace
        spaces = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(61,)),
                                 single_action_space=SimpleNamespace(shape=(7,)))
        original = AgentLogisticNormal(spaces)
        adapter = LogisticNormalExpert(61)
        self.assertIsInstance(adapter, AgentLogisticNormal)
        adapter.load_state_dict(dict(original.state_dict(), action_std=adapter.action_std.clone()))
        original.variance = adapter.variance
        obs = torch.randn(3, 61)
        torch.manual_seed(77)
        expected, expected_logp, _, expected_value = original.get_action_and_value(obs)
        torch.manual_seed(77)
        actual, actual_logp, actual_value = adapter.sample(obs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_logp, expected_logp, rtol=0, atol=0)
        torch.testing.assert_close(actual_value, expected_value.squeeze(-1), rtol=0, atol=0)

    def test_observations_are_not_normalized_again(self):
        from unittest.mock import patch
        model = self.model()
        observation = torch.randn(2, 61)
        expert = model.experts["generalist"]
        with patch.object(expert, "sample", wraps=expert.sample) as call:
            model(observation, torch.zeros(2, 3), deterministic=True)
            self.assertIs(call.call_args.args[0], observation)

    def test_router_reuses_rlte_observation_signals(self):
        env = make_market("noise", 20, 150, 15, None, 0)
        obs, info = env.reset()
        signals = extract_router_signals(env, info["time"], obs)
        np.testing.assert_array_equal(signals, np.array([obs[5], obs[-4], obs[-1]*10], dtype=np.float32))
        env.close()

    def test_router_matches_pdf(self):
        router = SoftSymbolicRouter()
        z = torch.tensor([[1., -0.2, 0.3]])
        weights, _ = router(z)
        mf = torch.sigmoid((z - .5) / .5).mean(-1)
        ma = torch.sigmoid((-z - .5) / .5).mean(-1)
        evidence = torch.stack((mf, 1 - abs(mf - ma), ma), -1)
        torch.testing.assert_close(weights, evidence / evidence.sum(-1, keepdim=True))

    def test_router_extremes_and_neutral(self):
        weights, _ = SoftSymbolicRouter()(torch.tensor([[100., 100., 100.],
                                                       [-100., -100., -100.], [0., 0., 0.]]))
        torch.testing.assert_close(weights.sum(-1), torch.ones(3))
        self.assertEqual(weights.argmax(-1).tolist(), [0, 2, 1])

    def test_reject_invalid_router(self):
        with self.assertRaises(ValueError):
            SoftSymbolicRouter().set_parameters([0] * 9)

    def test_normalizer_constant_feature(self):
        normalizer = SignalNormalizer()
        normalizer.fit(np.ones((5, 3), dtype=np.float32))
        torch.testing.assert_close(normalizer(torch.ones(1, 3)), torch.zeros(1, 3))
        with self.assertRaises(RuntimeError):
            SignalNormalizer()(torch.zeros(1, 3))

    def test_convex_action_and_freezing(self):
        model = self.model()
        action, detail = model(torch.zeros(3, 61), torch.tensor([[1., 1., 1.],
                                                              [0., 0., 0.], [-1., -1., -1.]]))
        expected = (detail["weights"].unsqueeze(-1) * detail["expert_actions"]).sum(1)
        torch.testing.assert_close(action, expected)
        torch.testing.assert_close(action.sum(-1), torch.ones(3))
        self.assertTrue(all(not p.requires_grad for p in model.experts.parameters()))

    def test_checkpoint_roundtrip(self):
        model = self.model()
        observations, signals = torch.randn(2, 61), torch.randn(2, 3)
        model.experts["generalist"].set_std(0.11)
        expected, _ = model(observations, signals, deterministic=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "moe.pt"
            model.save(path, {"num_lots": 20, "drop_feature": "drift"})
            loaded, config = RegimeMoE.load(path)
            actual, _ = loaded(observations, signals, deterministic=True)
            torch.testing.assert_close(expected, actual)
            self.assertEqual(config["num_lots"], 20)
            self.assertAlmostEqual(loaded.experts["generalist"].variance, 0.11, places=6)
            self.assertTrue(all(not p.requires_grad for p in loaded.experts.parameters()))

    def test_legacy_checkpoint(self):
        expert = LogisticNormalExpert(61)
        legacy = {k: v for k, v in expert.state_dict().items() if k != "action_std"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save(legacy, path)
            loaded = LogisticNormalExpert(61)
            loaded.load_rlte_checkpoint(path)
            torch.testing.assert_close(expert.actor_mean(torch.ones(1, 61)),
                                       loaded.actor_mean(torch.ones(1, 61)))
            with self.assertRaises(ValueError):
                LogisticNormalExpert(67).load_rlte_checkpoint(path)

    def test_environment_schedule_and_config_isolation(self):
        from simulation import market_gym
        original = copy.deepcopy(market_gym.observation_agent_config)
        env = make_market("noise", 20, 60, 10, "drift", 9)
        self.assertEqual(market_gym.observation_agent_config, original)
        self.assertEqual(env.agents["observation_agent"].terminal_time, 50)
        observation, info = env.reset()
        self.assertEqual(observation.shape, (61,))
        first = extract_router_signals(env, info["time"])
        # get_observation mutates normalized log volume arrays in original RLTE.
        # Extractor must still read unnormalized book volumes.
        env.agents["rl_agent"].get_observation(info["time"], env.lob)
        np.testing.assert_array_equal(first, extract_router_signals(env, info["time"]))
        env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
