"""Real spawned-process checks for on-policy collection and durable replay."""
import numpy as np
import pytest
import torch

from abides_gym.execution.generalist_parallel import ParallelCollector
from abides_gym.execution.generalist_math import LNGeneralist
from abides_gym.execution.generalist_config import resolve_config
from abides_gym.execution import generalist_training as training
from test_generalist_paper_training import (TinyMarket, CONFIG, FINGERPRINT,
    make_evaluator, snapshot, assert_nested_equal)


class VariableMarket(TinyMarket):
    def seed(self, seed):
        super().seed(seed)
        self.episode_length = 1 + seed % 3


def factory(levels, profile):
    return VariableMarket(levels, [])


class BrokenMarket(VariableMarket):
    def step(self, action):
        raise ValueError('injected simulator failure')


def broken_factory(levels, profile):
    return BrokenMarket(levels, [])


class TruncatedMarket(VariableMarket):
    def step(self, action):
        obs, reward, _, info = super().step(action)
        info['TimeLimit.truncated'] = True
        return obs, reward, True, info


def truncated_factory(levels, profile):
    return TruncatedMarket(levels, [])


def test_worker_count_preserves_episode_noise_and_order():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model = LNGeneralist()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    results = []
    for workers in (1, 2):
        with ParallelCollector(workers, factory, 5, 'rmsc04', timeout=30) as collector:
            results.append(collector.collect(model, [10, 11, 12], np.zeros(11),
                                            np.ones(11), .7, 9, 0))
        assert not any(p.is_alive() for p in collector.processes)
    for first, second in zip(*results):
        assert len(first[2]) == len(second[2])
        for a, b in zip(first[:3], second[:3]):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
        assert first[3] == second[3] == 0
    assert_nested_equal(before, model.state_dict())


@pytest.mark.parametrize('env_factory,match', [
    (broken_factory, 'injected simulator failure'),
    (truncated_factory, 'truncat')])
def test_worker_failure_and_truncation_propagate_and_cleanup(env_factory, match):
    with pytest.raises((RuntimeError, ValueError), match=match):
        with ParallelCollector(2, env_factory, 5, 'rmsc04', timeout=30) as collector:
            collector.collect(LNGeneralist(), [10, 11], np.zeros(11), np.ones(11), 1., 7, 0)
    assert not any(p.is_alive() for p in collector.processes)


def test_parallel_resume_matches_continuous_optimizer_state(tmp_path):
    config = dict(CONFIG, collection='parallel', workers=2)
    full, partial = tmp_path / 'full', tmp_path / 'partial'
    training.run_generalist(full, config, env_factory=factory,
                            evaluator=make_evaluator([]), fingerprint=FINGERPRINT)
    with pytest.raises(RuntimeError, match='injected validation interruption'):
        training.run_generalist(partial, config, env_factory=factory,
                                evaluator=make_evaluator([], fail_validation=2),
                                fingerprint=FINGERPRINT)
    assert snapshot(partial)['update'] == 1
    training.run_generalist(partial, config, resume=True, env_factory=factory,
                            evaluator=make_evaluator([([100], 7)]), fingerprint=FINGERPRINT)
    first, second = snapshot(full), snapshot(partial)
    for key in ('model', 'optimizer', 'sampler_state', 'best_model', 'update',
                'episodes', 'transitions', 'mean', 'scale', 'best_update', 'best_score'):
        assert_nested_equal(first[key], second[key])
    assert first['episodes'] == 4
    assert first['transitions'] == 8


def test_parallel_configuration_is_explicit():
    assert resolve_config({})['collection'] == 'sequential'
    for settings in ({'workers': 2}, {'collection': 'parallel', 'workers': 0},
                     {'collection': 'parallel', 'training_setup': 'rlte-code'},
                     {'collection': 'parallel', 'workers': 3, 'batch_episodes': 2}):
        with pytest.raises(ValueError):
            resolve_config(settings)


class UnevenMarket(VariableMarket):
    def step(self, action):
        import time
        time.sleep(.8 if self.seed_value == 10 else .01)
        return super().step(action)


def uneven_factory(levels, profile):
    return UnevenMarket(levels, [])


def test_fast_worker_refills_before_slow_episode_finishes():
    completed = []
    with ParallelCollector(2, uneven_factory, 5, 'rmsc04', timeout=30) as collector:
        rows = collector.collect(LNGeneralist(), [10, 11, 12, 13],
                                 np.zeros(11), np.ones(11), .7, 9, 0,
                                 progress=lambda index, seed, steps: completed.append(index))
    assert completed.index(2) < completed.index(0)
    assert [len(row[2]) for row in rows] == [2, 3, 1, 2]
    assert not any(p.is_alive() for p in collector.processes)


def test_busy_fast_worker_does_not_hide_slow_worker_timeout():
    with pytest.raises(TimeoutError, match='simulator worker 0 exceeded'):
        with ParallelCollector(2, uneven_factory, 5, 'rmsc04', timeout=30) as collector:
            receive = collector._receive

            def receive_then_shorten_timeout(slot):
                result = receive(slot)
                # Allow process startup; subsequent requests have a short deadline.
                collector.timeout = .15
                return result

            collector._receive = receive_then_shorten_timeout
            collector.collect(LNGeneralist(), list(range(10, 30)),
                              np.zeros(11), np.ones(11), .7, 9, 0)
    assert not any(p.is_alive() for p in collector.processes)
