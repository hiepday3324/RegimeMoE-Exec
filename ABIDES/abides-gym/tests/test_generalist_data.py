"""Exercise the resolved paper data protocol through actual optimizer updates."""
import numpy as np
import pytest

from abides_gym.execution import generalist_training as training
from abides_gym.execution.generalist_config import FIXED_SCALES


class Market:
    def __init__(self, seeds):
        self.seeds = seeds

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        return np.zeros(11, dtype=np.float32)

    def step(self, action):
        return np.zeros(11, dtype=np.float32), float(action[0]), True, {'remaining_quantity': 0}

    def close(self):
        pass


def test_api_default_paper_skips_calibration_and_uses_unique_seeds(tmp_path, monkeypatch):
    seeds = []

    def forbidden(*args, **kwargs):
        raise AssertionError('fixed-units must not run calibration')

    def evaluate(model, holdout, mean, scale, **kwargs):
        assert model.action_dim == 7
        np.testing.assert_array_equal(mean, np.zeros(11))
        np.testing.assert_array_equal(scale, FIXED_SCALES)
        return [dict(seed=s, reward=0.) for s in holdout]

    monkeypatch.setattr(training, 'fit_observation_normalizer', forbidden)
    result = training.run_generalist(tmp_path / 'run', dict(updates=2, batch_episodes=2, test_seeds=2),
                                     env_factory=lambda levels, profile: Market(seeds),
                                     evaluator=evaluate, fingerprint={'fixture': 'data-protocol'})
    assert seeds == [7, 8, 9, 10]
    assert result['best_update'] == 2
    assert result['batch_contract']['parallel_environments'] == 1
    assert result['batch_contract']['unit'] == 'complete_episodes'
    assert result['episodes'] == result['transitions'] == 4
    assert [r['batch_transitions'] for r in result['metrics']] == [2, 2]


def test_budget_failure_creates_neither_environment_nor_output(tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('invalid budget must not start an environment')

    output = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='exhausted'):
        training.run_generalist(output, dict(updates=2, batch_episodes=2, train_seeds=3),
                                 env_factory=forbidden)
    assert not output.exists()
