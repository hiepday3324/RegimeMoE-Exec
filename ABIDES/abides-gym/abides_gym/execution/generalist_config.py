"""Canonical G training configuration and compact, disjoint seed partitions.

This module does not alter the legacy MoE partition format. G artifacts accept
its original seed lists as well as a compact reserved training-seed interval.
"""
import numbers

from . import provenance


UINT32_MAX = 2**32 - 1
FEATURE_NAMES = (
    'holdings_fraction', 'time_fraction', 'holdings_minus_time',
    'book_imbalance', 'five_level_imbalance', 'log_price_impact',
    'spread', 'midprice_minus_last_trade',
    'midprice_change_1', 'midprice_change_2', 'midprice_change_3',
)
FIXED_SCALES = (1., 1., 1., 1., 1., 1e-4, 10., 10., 10., 10., 10.)
FEATURE_UNITS = ('fraction',) * 5 + ('basis_points',) + ('ten_cents',) * 5


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError('{} must be an integer >= {}'.format(name, minimum))
    return int(value)


def _range(start, count, name):
    start = _integer(start, name + ' start')
    count = _integer(count, name + ' count', 1)
    if start + count - 1 > UINT32_MAX:
        raise ValueError(name + ' seed partition exceeds uint32')
    return dict(start=start, count=count)


def _overlap(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return max(left['start'], right['start']) < min(
            left['start'] + left['count'], right['start'] + right['count'])
    if isinstance(right, dict):
        left, right = right, left
    if isinstance(left, dict):
        return any(left['start'] <= seed < left['start'] + left['count'] for seed in right)
    return bool(set(left).intersection(right))


def seed_partitions(metadata, evaluation=None):
    """Validate old list partitions and new compact G training ranges.

    All reserved training seeds are excluded from holdout, even if a run has
    not consumed them. Validation and test remain explicit ordered lists.
    """
    parts = {}
    for key in provenance.PARTITION_KEYS:
        values = metadata.get(key)
        if key == 'training_seeds' and isinstance(values, dict):
            if set(values) != {'start', 'count'}:
                raise ValueError('training seed range requires exactly start and count')
            part = _range(values['start'], values['count'], key)
        else:
            part = provenance.validate_seeds(values, key)
        if any(_overlap(part, previous) for previous in parts.values()):
            raise ValueError('checkpoint train/validation/test partitions overlap')
        parts[key] = part
    if evaluation is not None:
        seeds = provenance.validate_seeds(evaluation, 'evaluation')
        if any(_overlap(seeds, part) for part in parts.values()):
            raise ValueError('evaluation seeds overlap checkpoint train/validation/test seeds')
        parts['evaluation_seeds'] = seeds
    return parts


def config_partitions(config):
    """Build partitions from an already resolved configuration."""
    parts = {}
    for key, start, count in (
            ('training_seeds', config['train_start'], config['train_seeds']),
            ('validation_seeds', config['validation_start'], config['validation_seeds']),
            ('test_seeds', config['test_start'], config['test_seeds'])):
        interval = _range(start, count, key)
        parts[key] = (interval if key == 'training_seeds' and config['seed_strategy'] == 'fresh'
                      else list(range(interval['start'], interval['start'] + interval['count'])))
    return seed_partitions(parts)


def resolve_config(config):
    """Resolve the same defaults for the CLI and direct Python API.

    New calls default to the paper math. Legacy behavior must be requested with
    training_setup='rlte-code'; old saved artifacts remain independently loadable.
    """
    c = dict(config)
    allowed = {'training_setup', 'profile', 'device', 'seed', 'train_start', 'train_seeds',
               'validation_start', 'validation_seeds', 'test_start', 'test_seeds',
               'limit_levels', 'updates', 'batch_episodes', 'validation_every',
               'seed_strategy', 'observation_normalization', 'normalizer_seeds',
               'collection', 'workers'}
    unknown = set(c) - allowed
    if unknown:
        raise ValueError('unknown generalist settings: ' + ', '.join(sorted(unknown)))
    if c.get('training_setup') is None:
        c['training_setup'] = 'paper'
    if c['training_setup'] not in ('paper', 'rlte-code'):
        raise ValueError('training setup must be paper or rlte-code')
    paper = c['training_setup'] == 'paper'
    defaults = dict(profile='xu2025', device='cpu', seed=7, train_start=7,
                    collection='sequential', workers=1,
                    validation_start=1000000, validation_seeds=2,
                    test_start=2000000, test_seeds=10000 if paper else 2,
                    limit_levels=5 if paper else 2,
                    updates=400 if paper else 2, batch_episodes=1280 if paper else 2,
                    seed_strategy='fresh' if paper else 'replay',
                    observation_normalization='fixed-units' if paper else 'training-inactive')
    for name, default in defaults.items():
        if c.get(name) is None:
            c[name] = default
    if c.get('validation_every') is None:
        c['validation_every'] = c['updates'] if paper else 1
    if c.get('normalizer_seeds') is None:
        c['normalizer_seeds'] = 0 if c['observation_normalization'] == 'fixed-units' else 1
    if c['profile'] not in ('xu2025', 'rmsc04'):
        raise ValueError('unsupported market profile')
    c['workers'] = _integer(c['workers'], 'workers', 1)
    if c['collection'] not in ('sequential', 'parallel'):
        raise ValueError('collection must be sequential or parallel')
    if c['collection'] == 'sequential' and c['workers'] != 1:
        raise ValueError('workers > 1 requires parallel collection')
    if c['collection'] == 'parallel' and not paper:
        raise ValueError('parallel collection currently requires paper training setup')
    if c['seed_strategy'] not in ('fresh', 'replay'):
        raise ValueError('seed_strategy must be fresh or replay')
    if c['observation_normalization'] not in ('fixed-units', 'training-inactive'):
        raise ValueError('observation_normalization must be fixed-units or training-inactive')
    for name in ('seed', 'train_start', 'validation_start', 'test_start', 'normalizer_seeds'):
        c[name] = _integer(c[name], name)
    for name in ('limit_levels', 'updates', 'batch_episodes', 'validation_every',
                 'validation_seeds', 'test_seeds'):
        c[name] = _integer(c[name], name, 2 if name == 'updates' else 1)
    if c['workers'] > c['batch_episodes']:
        raise ValueError('workers must not exceed batch_episodes')
    if c['seed'] > UINT32_MAX:
        raise ValueError('seed must be uint32')
    if c['observation_normalization'] == 'fixed-units' and c['normalizer_seeds'] != 0:
        raise ValueError('fixed-units normalization requires normalizer_seeds=0')
    if c['observation_normalization'] == 'training-inactive' and c['normalizer_seeds'] < 1:
        raise ValueError('training-inactive normalization requires at least one normalizer seed')
    # Legacy advantage normalization may need two one-transition episodes.
    max_episodes_per_update = max(c['batch_episodes'], 1 if paper else 2)
    required = c['normalizer_seeds'] + c['updates'] * max_episodes_per_update
    if c.get('train_seeds') is None:
        c['train_seeds'] = required if c['seed_strategy'] == 'fresh' else 1024
    c['train_seeds'] = _integer(c['train_seeds'], 'train_seeds', 1)
    if c['normalizer_seeds'] > c['train_seeds']:
        raise ValueError('normalizer seeds must belong to training partition')
    if c['seed_strategy'] == 'fresh' and c['train_seeds'] < required:
        raise ValueError('fresh seed budget exhausted: train_seeds must be at least {}'.format(required))
    config_partitions(c)  # Fail before output creation or simulator initialization.
    return c


def training_seed(config, committed_episodes, episode_index):
    """Unique seed for a fresh episode, derived only from durable progress."""
    if config['seed_strategy'] != 'fresh':
        raise ValueError('training_seed requires fresh seed strategy')
    offset = (config['normalizer_seeds'] + _integer(committed_episodes, 'committed_episodes')
              + _integer(episode_index, 'episode_index'))
    if offset >= config['train_seeds']:
        raise ValueError('fresh seed budget exhausted')
    return config['train_start'] + offset


def fixed_observation_normalizer():
    """Fixed ABIDES feature units; no empirical fitting or held-out data."""
    import numpy as np
    return np.zeros(11, dtype=np.float64), np.asarray(FIXED_SCALES, dtype=np.float64)


def normalization_metadata(config):
    mode = config['observation_normalization']
    result = dict(mode=mode, feature_names=list(FEATURE_NAMES),
                  fit_episodes=config['normalizer_seeds'], frozen_for_training_and_evaluation=True)
    if mode == 'fixed-units':
        result.update(schema='abides-execution-fixed-units-v1',
                      transformed_units=list(FEATURE_UNITS), mean=[0.] * 11,
                      scale=list(FIXED_SCALES),
                      note='ABIDES feature-unit adaptation; not the RLTE feature vector or tuned scales')
    else:
        result.update(schema='training-inactive-v1', source='training-only inactive rollouts',
                      scale_rule='maximum(population standard deviation, 1)')
    return result
