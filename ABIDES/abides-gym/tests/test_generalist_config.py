"""Seed budgets and held-out boundaries are validated before any simulation."""
import json

import numpy as np
import pytest

from abides_gym.execution.generalist_config import (
    resolve_config, config_partitions, seed_partitions, training_seed,
    fixed_observation_normalizer, normalization_metadata,
)


def test_paper_budget_uses_compact_unique_training_range():
    config = resolve_config({})
    assert (config['updates'], config['batch_episodes'], config['train_seeds']) == (400, 1280, 512000)
    parts = config_partitions(config)
    assert parts['training_seeds'] == {'start': 7, 'count': 512000}
    assert len(json.dumps(parts['training_seeds'])) < 100
    assert len(parts['test_seeds']) == 10000
    assert (parts['test_seeds'][0], parts['test_seeds'][-1]) == (2000000, 2009999)
    assert training_seed(config, 0, 0) == 7
    assert training_seed(config, 511999, 0) == 512006
    with pytest.raises(ValueError, match='exhausted'):
        training_seed(config, 512000, 0)


def test_fresh_legacy_reserves_padding_and_separate_calibration_seeds():
    config = resolve_config(dict(training_setup='rlte-code', seed_strategy='fresh',
                                 updates=3, batch_episodes=1, normalizer_seeds=2))
    assert config['train_seeds'] == 8  # 2 calibration + at most 2 episodes/update.
    assert [training_seed(config, 0, i) for i in range(6)] == list(range(9, 15))
    assert normalization_metadata(config)['mode'] == 'training-inactive'


def test_test_episode_defaults_and_explicit_smoke_override():
    assert resolve_config({})['test_seeds'] == 10000
    assert resolve_config({'training_setup': 'rlte-code'})['test_seeds'] == 2
    for mode in ('paper', 'rlte-code'):
        assert resolve_config({'training_setup': mode, 'test_seeds': 1})['test_seeds'] == 1


@pytest.mark.parametrize('changes', [
    {'train_seeds': 1}, {'train_start': 2**32 - 1}, {'seed': 2**32},
    {'updates': 1}, {'updates': True}, {'batch_episodes': 1.5},
    {'limit_levels': 0}, {'normalizer_seeds': 1},
    {'observation_normalization': 'training-inactive', 'normalizer_seeds': 0},
    {'seed_strategy': 'typo'}, {'learning_rate': .01},
    {'validation_start': 7}, {'test_start': 512006},
])
def test_invalid_configuration_rejected(changes):
    with pytest.raises(ValueError):
        resolve_config(changes)


def test_range_boundaries_and_old_list_partitions():
    parts = dict(training_seeds={'start': 10, 'count': 5},
                 validation_seeds=[20], test_seeds=[30])
    assert seed_partitions(parts, evaluation=[9, 15])['evaluation_seeds'] == [9, 15]
    for seeds in ([10], [14], [20], [30], [15, 15]):
        with pytest.raises(ValueError):
            seed_partitions(parts, evaluation=seeds)
    old = dict(training_seeds=[10, 12], validation_seeds=[20], test_seeds=[30])
    assert seed_partitions(old) == old
    assert seed_partitions(old, evaluation=[11])['evaluation_seeds'] == [11]
    with pytest.raises(ValueError, match='overlap'):
        seed_partitions(dict(parts, validation_seeds=[11]))


def test_fixed_feature_units_have_no_fitted_offset_or_calibration():
    mean, scale = fixed_observation_normalizer()
    observation = np.array([.5, .2, .3, .7, .6, .0002, 20., -10., 10., -20., 30.])
    np.testing.assert_allclose((observation - mean) / scale,
                               [.5, .2, .3, .7, .6, 2., 2., -1., 1., -2., 3.])
    metadata = normalization_metadata(resolve_config({}))
    assert metadata['fit_episodes'] == 0
    assert len(metadata['feature_names']) == len(metadata['transformed_units']) == 11
