"""Early liquidation still permits a valid normalized-advantage batch."""
import numpy as np
import pytest
import torch

from abides_gym.execution.generalist_training import run_generalist


CONFIG = dict(training_setup='rlte-code', profile='rmsc04', device='cpu', seed=7, train_start=10,
              train_seeds=8, validation_start=100, validation_seeds=1,
              test_start=200, test_seeds=1, normalizer_seeds=1,
              updates=2, batch_episodes=1, validation_every=1)


class OneStepMarket:
    def __init__(self, records):
        self.records = records

    def seed(self, seed):
        self.market_seed = seed

    def reset(self):
        return np.full(11, self.market_seed / 100.0, dtype=np.float32)

    def step(self, action):
        self.records.append((self.market_seed, np.asarray(action).copy()))
        reward = float(action[0] + self.market_seed / 100.0)
        return np.zeros(11, dtype=np.float32), reward, True, {'remaining_quantity': 0}

    def close(self):
        pass


def factory(records):
    return lambda levels, profile: OneStepMarket(records)


def evaluation(fail_second=False):
    calls = []

    def evaluate(model, seeds, mean, scale, profile, env_factory):
        calls.append(list(seeds))
        if fail_second and calls.count([100]) == 2:
            raise RuntimeError('interrupt second validation')
        return [dict(seed=seed, reward=1.0) for seed in seeds]

    return evaluate


def snapshot(path):
    return torch.load(path / 'training_resume.pt', map_location='cpu', weights_only=True)['state']


def test_one_step_episodes_are_extended_and_resume_replays_sampler(tmp_path):
    full_actions, interrupted_actions = [], []
    fingerprint = {'fixture': 'one-step'}
    full = run_generalist(tmp_path / 'full', CONFIG, env_factory=factory(full_actions),
                          evaluator=evaluation(), fingerprint=fingerprint)
    with pytest.raises(RuntimeError, match='interrupt second validation'):
        run_generalist(tmp_path / 'interrupted', CONFIG, env_factory=factory(interrupted_actions),
                       evaluator=evaluation(fail_second=True), fingerprint=fingerprint)
    partial = snapshot(tmp_path / 'interrupted')
    assert (partial['update'], partial['episodes'], partial['transitions']) == (1, 2, 2)
    resumed = run_generalist(tmp_path / 'interrupted', CONFIG, resume=True,
                             env_factory=factory(interrupted_actions), evaluator=evaluation(),
                             fingerprint=fingerprint)
    assert (full['episodes'], full['transitions']) == (4, 4)
    assert (resumed['episodes'], resumed['transitions']) == (4, 4)
    assert [len(row['episode_results']) for row in resumed['metrics']] == [2, 2]
    assert snapshot(tmp_path / 'full')['sampler_state'] == snapshot(tmp_path / 'interrupted')['sampler_state']
    for key, expected in snapshot(tmp_path / 'full')['model'].items():
        assert torch.equal(expected, snapshot(tmp_path / 'interrupted')['model'][key])
    # One normalizer action, then two actions in each update. The interrupted
    # second batch is replayed with the same market seeds and policy samples.
    for expected, interrupted, replayed in zip(full_actions[3:5], interrupted_actions[3:5],
                                                interrupted_actions[5:7]):
        assert expected[0] == interrupted[0] == replayed[0]
        np.testing.assert_array_equal(expected[1], interrupted[1])
        np.testing.assert_array_equal(expected[1], replayed[1])
