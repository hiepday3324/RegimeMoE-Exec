"""End-to-end trainer tests with a small deterministic injected market."""
import numpy as np
import pytest
import torch

from abides_gym.execution.generalist_training import run_generalist, validate_config
from abides_gym.execution.generalist_storage import load_artifact
from abides_gym.execution import generalist_storage


CONFIG = dict(training_setup='rlte-code', profile='rmsc04', device='cpu', seed=7, train_start=10,
              train_seeds=8, validation_start=100, validation_seeds=2,
              test_start=200, test_seeds=2, normalizer_seeds=2,
              updates=3, batch_episodes=2, validation_every=1)
FINGERPRINT = {'test': 'fixed'}


class FixtureMarket:
    def __init__(self, records):
        self.records = records

    def seed(self, seed):
        self.seed_value = seed
        self.records['market_seeds'].append(seed)

    def reset(self):
        self.t = 0
        return self._observation()

    def _observation(self):
        return np.asarray([self.seed_value / 50., self.t / 5.] + [0.] * 9, dtype=np.float32)

    def step(self, action):
        self.records['actions'].append((self.seed_value, self.t, np.asarray(action).copy()))
        self.t += 1
        reward = float(action[0] * 2 + action[1] - action[-1] + self.t * .1)
        return self._observation(), reward, self.t == 3, {'remaining_quantity': 3 - self.t}

    def close(self):
        self.records['closed'] += 1


def market_factory(records):
    def factory(levels, profile):
        assert levels == 2 and profile == 'rmsc04'
        return FixtureMarket(records)
    return factory


def evaluator(calls, fail_on_validation=None):
    def evaluate(model, seeds, mean, scale, profile, env_factory):
        seeds = list(seeds)
        calls.append(seeds)
        if fail_on_validation is not None and calls.count([100, 101]) == fail_on_validation:
            raise RuntimeError('injected validation interruption')
        # A tie deliberately checks that the first best validation is kept.
        return [dict(seed=s, reward=1.0) for s in seeds]
    return evaluate


def _records():
    return {'market_seeds': [], 'actions': [], 'closed': 0}


def _checkpoint(directory):
    return torch.load(directory / 'training_resume.pt', map_location='cpu', weights_only=True)['state']


def _assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_nested_equal(a, b)
    else:
        assert left == right


def test_resume_after_interrupted_update_matches_uninterrupted(tmp_path):
    records_full, calls_full = _records(), []
    metadata_full = run_generalist(
        tmp_path / 'full', CONFIG, env_factory=market_factory(records_full),
        evaluator=evaluator(calls_full), fingerprint=FINGERPRINT)

    records_partial, calls_partial = _records(), []
    with pytest.raises(RuntimeError, match='injected validation interruption'):
        run_generalist(tmp_path / 'resumed', CONFIG, env_factory=market_factory(records_partial),
                       evaluator=evaluator(calls_partial, fail_on_validation=2), fingerprint=FINGERPRINT)
    before = _checkpoint(tmp_path / 'resumed')
    assert (before['update'], before['episodes'], before['transitions']) == (1, 2, 6)
    metadata_resumed = run_generalist(
        tmp_path / 'resumed', CONFIG, resume=True, env_factory=market_factory(records_partial),
        evaluator=evaluator(calls_partial), fingerprint=FINGERPRINT)

    full = _checkpoint(tmp_path / 'full')
    resumed = _checkpoint(tmp_path / 'resumed')
    for key in ('model', 'optimizer', 'sampler_state', 'best_model', 'update',
                'episodes', 'transitions', 'mean', 'scale', 'best_update', 'best_score'):
        _assert_nested_equal(full[key], resumed[key])
    full_weights, _ = load_artifact(tmp_path / 'full')
    resumed_weights, _ = load_artifact(tmp_path / 'resumed')
    _assert_nested_equal(full_weights, resumed_weights)
    assert metadata_full['best_update'] == metadata_resumed['best_update'] == 1
    assert metadata_full['transitions'] == metadata_resumed['transitions'] == 18
    assert calls_full == [[100, 101], [100, 101], [100, 101], [200, 201]]
    assert records_full['market_seeds'][:2] == [10, 11]
    assert all(10 <= seed < 18 for seed in records_full['market_seeds'])
    assert records_full['closed'] == 8
    # The interrupted batch is replayed, including the same sampled latent actions.
    uninterrupted_actions = records_full['actions'][12:18]
    interrupted_actions = records_partial['actions'][12:18]
    replayed_actions = records_partial['actions'][18:24]
    for expected, interrupted, replayed in zip(uninterrupted_actions, interrupted_actions, replayed_actions):
        assert expected[:2] == interrupted[:2] == replayed[:2]
        np.testing.assert_array_equal(expected[2], interrupted[2])
        np.testing.assert_array_equal(expected[2], replayed[2])


def test_rejects_overlapping_partitions_and_resume_config_change(tmp_path):
    config = dict(CONFIG, validation_start=17)
    with pytest.raises(ValueError, match='overlap'):
        validate_config(config)
    records, calls = _records(), []
    with pytest.raises(RuntimeError, match='injected'):
        run_generalist(tmp_path / 'run', CONFIG, env_factory=market_factory(records),
                       evaluator=evaluator(calls, fail_on_validation=1), fingerprint=FINGERPRINT)
    with pytest.raises(ValueError, match='fingerprint differs'):
        run_generalist(tmp_path / 'run', dict(CONFIG, seed=8), resume=True,
                       env_factory=market_factory(records), evaluator=evaluator([]), fingerprint=FINGERPRINT)


def test_resume_after_normalizer_interruption_matches_uninterrupted(tmp_path):
    reference_records, reference_calls = _records(), []
    run_generalist(tmp_path / 'reference', CONFIG, env_factory=market_factory(reference_records),
                   evaluator=evaluator(reference_calls), fingerprint=FINGERPRINT)
    records, calls = _records(), []

    class InterruptedMarket(FixtureMarket):
        def step(self, action):
            raise RuntimeError('injected normalizer interruption')

    def interrupted_factory(levels, profile):
        return InterruptedMarket(records)

    with pytest.raises(RuntimeError, match='injected normalizer interruption'):
        run_generalist(tmp_path / 'interrupted', CONFIG, env_factory=interrupted_factory,
                       evaluator=evaluator(calls), fingerprint=FINGERPRINT)
    snapshot = _checkpoint(tmp_path / 'interrupted')
    assert snapshot['update'] == 0
    assert snapshot['mean'] is None and snapshot['scale'] is None
    assert records['closed'] == 1
    assert calls == []
    run_generalist(tmp_path / 'interrupted', CONFIG, resume=True,
                   env_factory=market_factory(records), evaluator=evaluator(calls),
                   fingerprint=FINGERPRINT)
    complete = _checkpoint(tmp_path / 'interrupted')
    reference = _checkpoint(tmp_path / 'reference')
    for key in ('model', 'optimizer', 'sampler_state', 'best_model', 'update',
                'episodes', 'transitions', 'mean', 'scale', 'best_update', 'best_score'):
        _assert_nested_equal(complete[key], reference[key])
    assert calls == reference_calls


def test_resume_completes_pending_publication_without_new_evaluation(tmp_path, monkeypatch):
    records, calls = _records(), []
    output = tmp_path / 'run'
    original_write_json = generalist_storage._write_json

    def interrupted_write(path, data):
        if path.name == 'manifest.json':
            raise OSError('injected publication interruption')
        return original_write_json(path, data)

    with monkeypatch.context() as context:
        context.setattr(generalist_storage, '_write_json', interrupted_write)
        with pytest.raises(OSError, match='injected publication interruption'):
            run_generalist(output, CONFIG, env_factory=market_factory(records),
                           evaluator=evaluator(calls), fingerprint=FINGERPRINT)
    assert _checkpoint(output)['update'] == CONFIG['updates']
    assert (output / 'artifact_pending.json').is_file()
    assert (output / 'G.pt').is_file()
    assert not (output / 'manifest.json').exists()
    original_calls = list(calls)
    original_market_count = len(records['market_seeds'])
    metadata = run_generalist(output, CONFIG, resume=True, env_factory=market_factory(records),
                               evaluator=evaluator(calls), fingerprint=FINGERPRINT)
    assert calls == original_calls
    assert len(records['market_seeds']) == original_market_count
    assert load_artifact(output)[1]['metadata'] == metadata
    weights_before = (output / 'G.pt').read_bytes()
    manifest_before = (output / 'manifest.json').read_bytes()
    again = run_generalist(output, CONFIG, resume=True, env_factory=market_factory(records),
                           evaluator=evaluator(calls), fingerprint=FINGERPRINT)
    assert again == metadata
    assert calls == original_calls
    assert len(records['market_seeds']) == original_market_count
    assert (output / 'G.pt').read_bytes() == weights_before
    assert (output / 'manifest.json').read_bytes() == manifest_before
