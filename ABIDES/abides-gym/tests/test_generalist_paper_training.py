"""Paper-mode trainer integration and legacy compatibility on a tiny market."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from abides_gym.execution import generalist_training as training
from abides_gym.execution.generalist_storage import load_artifact


CONFIG = dict(profile='rmsc04', device='cpu', seed=7, train_start=10,
              train_seeds=8, validation_start=100, validation_seeds=1,
              test_start=200, test_seeds=1, normalizer_seeds=0,
              updates=2, batch_episodes=2, validation_every=1,
              training_setup='paper', limit_levels=5)
FINGERPRINT = {'test': 'paper-training-fixture'}


class TinyMarket:
    def __init__(self, levels, records, episode_length=2):
        self.levels = levels
        self.records = records
        self.episode_length = episode_length

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.t = 0
        return np.asarray([self.seed_value / 50., self.t / 5.] + [0.] * 9,
                          dtype=np.float32)

    def step(self, action):
        action = np.asarray(action)
        assert action.shape == (self.levels + 2,)
        assert np.isfinite(action).all() and np.isclose(action.sum(), 1.)
        self.records.append((self.seed_value, self.t, action.copy()))
        self.t += 1
        reward = float(action[0] * 2 + action[1] - action[-1] + self.t * .1)
        obs = np.asarray([self.seed_value / 50., self.t / 5.] + [0.] * 9,
                         dtype=np.float32)
        return obs, reward, self.t == self.episode_length, {'remaining_quantity': 0}

    def close(self):
        pass


def market_factory(records, episode_length=2):
    return lambda levels, profile: TinyMarket(levels, records, episode_length)


def make_evaluator(calls, fail_validation=None):
    def evaluate(model, seeds, mean, scale, profile, env_factory):
        seeds = list(seeds)
        calls.append((seeds, model.action_dim))
        visits = sum(s == [100] for s, _ in calls)
        if seeds == [100] and visits == fail_validation:
            raise RuntimeError('injected validation interruption')
        # Decreasing validation makes best-first and final selection distinguishable.
        reward = -float(visits) if seeds == [100] else 0.
        return [dict(seed=seed, reward=reward) for seed in seeds]
    return evaluate


def snapshot(path):
    return torch.load(path / 'training_resume.pt', map_location='cpu', weights_only=True)['state']


def assert_state_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_nested_equal(first, second)
    else:
        assert left == right


def test_paper_run_selects_final_model_and_uses_seven_actions(tmp_path, monkeypatch):
    records, calls, losses = [], [], []
    actual_loss = training.generalist_loss

    def loss_spy(model, observations, latents, returns, std, **kwargs):
        result = actual_loss(model, observations, latents, returns, std, **kwargs)
        losses.append((model.action_dim, std, kwargs.get('objective')))
        return result

    monkeypatch.setattr(training, 'generalist_loss', loss_spy)
    run = tmp_path / 'paper'
    result = training.run_generalist(run, CONFIG, env_factory=market_factory(records),
                                     evaluator=make_evaluator(calls), fingerprint=FINGERPRINT)
    weights, manifest = load_artifact(run)
    checkpoint = snapshot(run)
    assert (result['updates'], result['episodes'], result['transitions']) == (2, 4, 8)
    assert result['action_dim'] == 7
    assert all(record[2].shape == (7,) for record in records)
    assert [row['seed'] for metric in result['metrics'] for row in metric['episode_results']] == [10, 11, 12, 13]
    assert result['partitions']['training_seeds'] == {'start': 10, 'count': 8}
    assert result['observation_normalization']['mode'] == 'fixed-units'
    assert len(records) == 8  # No normalizer episodes.
    assert [s for s, _ in calls] == [[100], [100], [200]]
    assert all(dim == 7 for _, dim in calls)
    assert [kind for _, _, kind in losses] == ['paper', 'paper']
    assert losses[0][1] == pytest.approx(1.)
    assert losses[1][1] == pytest.approx(np.sqrt(.1))
    assert_state_equal(weights, checkpoint['model'])
    assert manifest['metadata']['action_dim'] == 7


def test_paper_interrupted_update_replays_and_matches_continuous(tmp_path):
    full_records, partial_records = [], []
    full = tmp_path / 'full'
    partial = tmp_path / 'partial'
    training.run_generalist(full, CONFIG, env_factory=market_factory(full_records),
                            evaluator=make_evaluator([]), fingerprint=FINGERPRINT)
    with pytest.raises(RuntimeError, match='injected validation interruption'):
        training.run_generalist(partial, CONFIG, env_factory=market_factory(partial_records),
                                evaluator=make_evaluator([], fail_validation=2),
                                fingerprint=FINGERPRINT)
    assert snapshot(partial)['update'] == 1
    # This fixture scores by validation count; retain the one committed visit
    # so its replayed score, like a real deterministic evaluator, is identical.
    training.run_generalist(partial, CONFIG, resume=True, env_factory=market_factory(partial_records),
                            evaluator=make_evaluator([([100], 7)]), fingerprint=FINGERPRINT)
    uninterrupted, resumed = snapshot(full), snapshot(partial)
    for key in ('model', 'optimizer', 'sampler_state', 'best_model', 'update',
                'episodes', 'transitions', 'mean', 'scale', 'best_update', 'best_score'):
        assert_nested_equal(uninterrupted[key], resumed[key])
    # Four first-update actions, then replay
    # the same market seeds and stochastic actions from the second update.
    for expected, interrupted, replayed in zip(full_records[4:8], partial_records[4:8],
                                                partial_records[8:12]):
        assert expected[:2] == interrupted[:2] == replayed[:2]
        np.testing.assert_array_equal(expected[2], interrupted[2])
        np.testing.assert_array_equal(expected[2], replayed[2])


def test_single_step_paper_batch_uses_raw_advantage_without_padding(tmp_path):
    records, calls = [], []
    config = dict(CONFIG, batch_episodes=1)
    result = training.run_generalist(tmp_path / 'one-step', config,
                                     env_factory=market_factory(records, 1),
                                     evaluator=make_evaluator(calls), fingerprint=FINGERPRINT)
    assert (result['episodes'], result['transitions']) == (2, 2)
    assert [len(row['episode_results']) for row in result['metrics']] == [1, 1]


def test_legacy_artifact_still_evaluates_and_paper_artifact_loads(tmp_path):
    records = []
    directory = tmp_path / 'paper'
    training.run_generalist(directory, CONFIG, env_factory=market_factory(records),
                            evaluator=make_evaluator([]), fingerprint=FINGERPRINT)
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('generalist_cli_paper_test', root / 'evaluate_generalist.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def evaluate(model, seeds, mean, scale, profile, fill_callback, progress):
        assert model.action_dim == 7
        assert not model.training
        for seed in seeds:
            fill_callback(seed, [], dict(seed=seed, reward=0.))
        return [dict(seed=seed, reward=0.) for seed in seeds]

    report = cli.run_evaluation(directory, tmp_path / 'holdout.json', [300], evaluator=evaluate)
    assert report['status'] == 'complete'
