"""Real PyTorch device/training/checkpoint checks with a tiny simulated-env fixture.

Only the environment is replaced: tested learning definitions are compiled
directly from learning.py, so these tests do not require Gym or pomegranate.
CUDA tests run when CUDA is available, otherwise they are explicitly skipped.
"""
import ast
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'abides-gym/abides_gym/execution'
PACKAGE = '_execution_device_tests'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(FOLDER)]
sys.modules[PACKAGE] = package
devices = importlib.import_module(PACKAGE + '.device')
actor = importlib.import_module(PACKAGE + '.actor_critic')
moe = importlib.import_module(PACKAGE + '.moe')
distribution = importlib.import_module(PACKAGE + '.distributions')
provenance = importlib.import_module(PACKAGE + '.provenance')


def load_learning_definitions(source=None):
    source = source or FOLDER / 'learning.py'
    names = {'finite_observation', 'LearnedExpert', 'train_stage', 'save_bundle',
             'load_experts', 'load_bundle', 'run_training', 'evaluate', '_load_router_optimizer'}
    tree = ast.parse(Path(source).read_text())
    body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in names]
    module = types.ModuleType('_learning_device_under_test')
    module.__dict__.update(
        torch=torch, np=np, copy=copy, json=json, Path=Path, monotonic=monotonic,
        LogisticNormalActorCritic=actor.LogisticNormalActorCritic,
        logistic_transform=distribution.logistic_transform,
        SymbolicRouter=moe.SymbolicRouter, SignalNormalizer=moe.SignalNormalizer,
        RegimeMoEPolicy=moe.RegimeMoEPolicy, ObservableSignals=moe.ObservableSignals,
        prepare_device=devices.prepare_device, synchronize=devices.synchronize,
        memory_stats=devices.memory_stats, emit=devices.emit,
        provenance=provenance,
        make_env=Mock(), screen_training_seeds=Mock(),
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), module.__dict__)
    return module


learning = load_learning_definitions()


class TinyEnv:
    def __init__(self):
        self.actions, self.closed = [], False

    def seed(self, seed):
        self.market_seed = seed

    def reset(self):
        return np.linspace(-0.1, 0.1, 11, dtype=np.float32)

    def step(self, action):
        self.actions.append(action.copy())
        step = len(self.actions)
        return (np.full(11, step/10., dtype=np.float32),
                float(10*action[0] + step), step == 3, {'remaining_quantity': 1})

    def close(self):
        self.closed = True


class DeviceSelectionTests(unittest.TestCase):
    def test_cpu_is_default_and_does_not_consume_model_rng(self):
        torch.manual_seed(17)
        before = torch.get_rng_state().clone()
        records = []
        selected, info = devices.prepare_device(report=records.append)
        self.assertEqual(str(selected), 'cpu')
        self.assertEqual(info['simulator_device'], 'cpu')
        self.assertEqual(info['bo_optimizer_device'], 'cpu')
        self.assertFalse(info['cuda_kernel_verified'])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_explicit_cuda_never_silently_falls_back(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA was requested but is unavailable'):
                devices.resolve_device('cuda')
            self.assertEqual(str(devices.resolve_device('auto')), 'cpu')

    def test_invalid_device_or_index_is_rejected(self):
        for name in ('cudaa', 'mps', 'cuda:-1', 'cpu:0'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                devices.resolve_device(name)
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'device_count', return_value=1):
            with self.assertRaisesRegex(ValueError, 'index 2'):
                devices.resolve_device('cuda:2')

    def test_unavailable_cuda_stops_training_before_seed_screening(self):
        with patch.object(learning, '_load_router_optimizer'), \
                patch.object(learning, 'screen_training_seeds') as screening, \
                patch.object(torch.cuda, 'is_available', return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'CUDA was requested'):
                learning.run_training('unused', device='cuda')
            screening.assert_not_called()


class ModelDeviceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def assert_training_on(self, device):
        model = actor.LogisticNormalActorCritic(11, 4, 8).to(device)
        initial = [p.detach().clone() for p in model.parameters()]
        environments = []

        def make_env(*args):
            env = TinyEnv()
            environments.append(env)
            return env

        with patch.object(learning, 'make_env', side_effect=make_env), \
                contextlib.redirect_stdout(io.StringIO()):
            rows, delta = learning.train_stage(model, [7, 8], 2, np.zeros(11), np.ones(11),
                                               .5, 3e-4, 7, 'G')
        self.assertGreater(delta, 0)
        self.assertEqual([r['seed'] for r in rows], [7, 8])
        self.assertTrue(all(r['policy_device'] == str(device) for r in rows))
        self.assertTrue(all(p.device == device for p in model.parameters()))
        self.assertTrue(all(p.grad is not None and p.grad.device == device
                            and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, model.parameters())))
        self.assertTrue(all(env.closed for env in environments))
        for env in environments:
            for action in env.actions:
                self.assertIsInstance(action, np.ndarray)
                self.assertTrue(np.isfinite(action).all())
                self.assertAlmostEqual(float(action.sum()), 1.)
        self.assertTrue(all(r['rollout_seconds'] >= r['policy_seconds'] >= 0 for r in rows))
        self.assertTrue(all(r['update_seconds'] >= 0 for r in rows))

    def test_training_updates_cpu_model(self):
        self.assert_training_on(torch.device('cpu'))

    def test_cpu_inference_preserves_numpy_sampling(self):
        model = actor.LogisticNormalActorCritic(11, 4, 8)
        expert = learning.LearnedExpert(model, np.zeros(11), np.ones(11), .5)
        obs = np.linspace(-1, 1, 11, dtype=np.float32)
        with torch.no_grad():
            mu = model.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        rng = np.random.default_rng(44)
        expected = distribution.logistic_transform(rng.normal(mu, .5))
        np.testing.assert_array_equal(expert.act(obs, np.random.default_rng(44)), expected)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def assert_checkpoint_roundtrip(self, source_device):
        models = [actor.LogisticNormalActorCritic(11, 4, 8).to(source_device) for _ in range(3)]
        normalizer = moe.SignalNormalizer.from_training([[0, 0, 0], [2, 4, 6]])
        router = moe.SymbolicRouter([.1, .2, .3], [.4, .5, .6], [1., 2., 3.], normalizer)
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            learning.save_bundle(folder, models, np.zeros(11), np.ones(11), .5,
                                 {'trained': True, 'market_profile': 'xu2025'}, router)
            for name in ('F.pt', 'G.pt', 'A.pt'):
                state = torch.load(Path(folder) / name, map_location='cpu', weights_only=True)
                self.assertTrue(all(value.device.type == 'cpu' for value in state.values()))
            loaded, _, metadata = learning.load_bundle(folder, device='cpu')
            self.assertTrue(metadata['trained'])
            for original, expert in zip(models, loaded):
                self.assertEqual(expert.device.type, 'cpu')
                self.assertEqual(expert.compute['policy_device'], 'cpu')
                for a, b in zip(original.parameters(), expert.model.parameters()):
                    self.assertTrue(torch.equal(a.detach().cpu(), b))
            self.assertTrue(all(next(model.parameters()).device == source_device for model in models))
            if source_device.type == 'cuda':
                on_gpu, _, _ = learning.load_bundle(folder, device=str(source_device))
                for cpu, gpu in zip(loaded, on_gpu):
                    self.assertEqual(gpu.device, source_device)
                    np.testing.assert_allclose(
                        gpu.act(np.ones(11), np.random.default_rng(9)),
                        cpu.act(np.ones(11), np.random.default_rng(9)), rtol=1e-5, atol=1e-6)

    def test_cpu_checkpoint_roundtrip(self):
        self.assert_checkpoint_roundtrip(torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware unavailable; run on the target GPU')
    def test_cuda_forward_backward_and_training(self):
        selected, info = devices.prepare_device('cuda', report=lambda record: None)
        self.assertTrue(info['cuda_kernel_verified'])
        self.assert_training_on(selected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware unavailable; run on the target GPU')
    def test_cuda_checkpoint_portability_and_inference(self):
        selected, _ = devices.prepare_device('cuda', report=lambda record: None)
        self.assert_checkpoint_roundtrip(selected)


if __name__ == '__main__':
    unittest.main()
