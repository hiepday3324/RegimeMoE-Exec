"""Focused checks for the additive Strategic60 expert evaluation."""
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
import pytest

from experiments.stationary import evaluate_strategic60_gfa_10k as e


def episode(seed, policy, direction, reward=1.):
    expert = policy[0]
    row = dict(seed=seed, policy=policy, episode_id=f'{policy}:{seed}', native_direction=direction, reward=reward,
               remaining_inventory=0., completion_time=15., passive_fill_share=.25, completed_before_horizon=True,
               decisions=1, expert_switches=0)
    row['steps'] = [dict(row, timestep=0, observation_before_sha256=f'reset:{seed}', selected_expert=expert,
                         probability_buy=None, classifier_expert=None, switched=False, done=True, step_reward=reward,
                         inventory_after=0., time_after=15., cumulative_reward=reward,
                         action=[float(expert == x) for x in 'GFA'] + [0.] * 4)]
    return row


def test_native_batch_calls_existing_rollout_for_only_three_experts():
    pool, provider = Mock(), Mock()
    seeds = [3, 7]
    calls = []

    def rollout(used_pool, used_provider, batch, policy, **kwargs):
        assert (used_pool, used_provider, batch) == (pool, provider, seeds)
        assert kwargs == {'probe_native': True}
        calls.append(policy)
        return [episode(seed, policy, direction) for seed, direction in zip(seeds, ('buy', 'sell'))]

    with patch.object(e.temporal, 'rollout_batch', side_effect=rollout):
        groups = e.native_batch(pool, provider, seeds, probe=True)
    assert calls == list(e.EXPERTS)
    assert [g['G60']['seed'] for g in groups] == seeds


@pytest.mark.parametrize('field,value', [('reward', float('nan')), ('remaining_inventory', 1.), ('expert_switches', 1)])
def test_native_completion_and_reward_fail_closed(field, value):
    record = episode(1, 'G60', 'buy')
    record[field] = value
    with pytest.raises(ValueError, match='Invalid'):
        e.validate_native(record)


def test_native_trajectory_rejects_classifier_use():
    record = episode(1, 'G60', 'buy')
    record['steps'][0]['probability_buy'] = .5
    with pytest.raises(ValueError, match='pure-expert'):
        e.validate_native(record)


def test_alignment_checks_seeded_reset_and_same_expert_outcomes():
    seed = 10
    pure = {p: episode(seed, p, 'buy') for p in e.EXPERTS}
    static = dict(pure['F60'], initial_expert='F', reset_sha256=f'reset:{seed}', initial_action=[0., 1., 0.] + [0.] * 4)
    dynamic = dict(static, expert_switches=1, reward=0.)
    archived = {e.STATIC: static, e.HYBRID: dynamic}
    e.verify_archived_alignment(seed, pure, archived)
    for key, value, error in (('native_direction', 'sell', 'seeded reset'), ('initial_action', [1.], 'initial pure expert'),
                              ('reward', 5., 'unchanged expert')):
        wrong = deepcopy(archived)
        wrong[e.STATIC][key] = value
        with pytest.raises(ValueError, match=error):
            e.verify_archived_alignment(seed, pure, wrong)


def test_paired_contrasts_and_sample_metrics_use_identical_seed_groups():
    groups = {}
    for seed, direction, r in ((10, 'buy', 5.), (20, 'sell', -4.), (30, 'buy', 2.), (40, 'sell', -1.)):
        groups[seed] = {p: episode(seed, p, direction, reward=r) for p in e.EXPERTS}
        groups[seed][e.STATIC] = dict(groups[seed]['G60'], reward=r - .5)
        groups[seed][e.HYBRID] = dict(groups[seed]['G60'], reward=r + 1.)
    stats = e.policy_metrics(groups, e.POLICIES)
    assert stats['ALL']['policies']['G60']['reward']['std'] == np.std([5., -4., 2., -1.], ddof=1)
    assert stats['BUY']['matched_seeds'] == stats['SELL']['matched_seeds'] == 2
    result = e.paired_comparisons(groups)
    assert result == e.paired_comparisons(groups)
    assert result['replicates'] == 20_000 and result['analysis'].startswith('post_hoc')
    for row in result['populations'].values():
        assert row['contrasts'][f'{e.HYBRID} minus G60']['CI95'] == [1., 1.]
        assert row['contrasts'][f'{e.STATIC} minus G60']['loss_rate'] == 1.


def test_published_metrics_mismatch_cannot_be_silently_recomputed():
    groups = {seed: {p: episode(seed, p, direction, reward=float(seed)) for p in e.ARCHIVED}
              for seed, direction in ((1, 'buy'), (2, 'sell'))}
    published = dict(sample_std_ddof=1, native_episodes=4, populations=e.policy_metrics(groups, e.ARCHIVED))
    e.verify_published_metrics(groups, published)
    published['populations']['ALL']['policies'][e.STATIC]['reward']['mean'] += 1
    with pytest.raises(ValueError, match='published ALL values'):
        e.verify_published_metrics(groups, published)


def test_receipt_pin_and_output_collision_fail_before_execution():
    with patch.object(e.c, 'sha', return_value='different'):
        with pytest.raises(ValueError, match='benchmark receipt'):
            e.verify_source_receipt()
    with patch.object(e.prior.os.path, 'lexists', return_value=True):
        with pytest.raises(ValueError, match='Destination already exists'):
            e.run()
