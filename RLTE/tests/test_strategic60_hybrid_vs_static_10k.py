"""Focused integrity tests for the evaluation-only Strategic60 runner."""
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
import pytest

from experiments.stationary import evaluate_strategic60_hybrid_vs_static_10k as e


STATIC, HYBRID = e.NAMES


def trace(seed, direction, policy, reward, *, switch=False):
    expert = 'F' if direction == 'buy' else 'A'
    episode_id = f'{policy}:{seed}'
    steps = []
    for i in range(3):
        switched = switch and i == 2
        step = dict(seed=seed, native_direction=direction, policy=policy, episode_id=episode_id, timestep=i,
                    probability_buy=.8 if expert == 'F' else .1, routing_probability_buy=.8 if expert == 'F' else .1,
                    classifier_expert=expert, selected_expert='G' if switched else expert, features=[0., 0., 0.],
                    observation_before_sha256=f'{seed}:{i}', observation_after_sha256=f'{seed}:{i + 1}',
                    action=([0., 1.] if switched else [1., 0.]) + [0.] * 5, inventory_after=20 * (2 - i),
                    time_after=15 * (i + 1), step_reward=reward if i == 2 else 0., done=i == 2,
                    cumulative_reward=reward if i == 2 else 0., switched=switched, specialist_error=False)
        if policy == HYBRID:
            step.update(classifier_source=STATIC if i == 0 else 'Temporal', pending_expert=None, pending_count=0)
        steps.append(step)
    return dict(seed=seed, native_direction=direction, policy=policy, episode_id=episode_id, steps=steps,
                decisions=3, remaining_inventory=0., reward=reward, completion_time=45., passive_fill_share=.25,
                completed_before_horizon=True, expert_switches=int(switch), specialist_errors=0)


def fixture():
    result = []
    for seed, direction, reward, change in ((1, 'buy', 1., 0.), (2, 'sell', 0., -.5),
                                            (3, 'buy', 3., 1.), (4, 'sell', -1., 0.)):
        result.extend((trace(seed, direction, STATIC, reward),
                       trace(seed, direction, HYBRID, reward + change, switch=bool(change))))
    return result


def audit_fixture():
    return {'candidates': {key: dict(seed_start=b['start'], capacity=b['capacity'],
              seed_end=b['start'] + b['capacity'] - 1, local_status='no_local_collision_found', overlaps=[])
                           for key, b in e.CANDIDATES.items()}}


def test_candidates_use_disjoint_full_blocks_and_skip_collisions():
    audit = audit_fixture()
    blocks = e.choose_blocks(audit)
    assert blocks['evaluation']['count'] == blocks['evaluation']['capacity'] == 10_000
    assert blocks['smoke']['seed_end'] < blocks['evaluation']['start']
    first = audit['candidates']['evaluation_3260000000']
    first.update(local_status='collision', overlaps=[{'evidence_type': 'reserved_configured'}])
    assert e.choose_blocks(audit)['evaluation']['start'] == 3_270_000_000
    audit['candidates']['evaluation_3270000000']['seed_end'] -= 1
    with pytest.raises(ValueError, match='declared extent'):
        e.choose_blocks(audit)


def test_seed_audit_is_bound_to_initial_inventory():
    before = {'files': {'history.csv': 'digest', '__pycache__/cached.pyc': 'excluded'}}
    audit = dict(audit_schema='specialist_seed_preflight_v2', roots=[str(e.c.ROOT)], global_history='unverified',
                 machine_certifies_globally_unseen=False, excluded=[str(p) for p in e.audit_exclusions(e.OUTPUT)],
                 inventory=[{'path': str(e.c.ROOT / 'history.csv'), 'sha256': 'digest'}])
    e.verify_audit(audit, before, e.OUTPUT)
    before['files']['history.csv'] = 'changed'
    with pytest.raises(ValueError, match='differs from the SHA-256 inventory'):
        e.verify_audit(audit, before, e.OUTPUT)


def test_independent_rollout_calls_only_for_the_two_frozen_policies():
    pool, provider, old, model = Mock(), Mock(), Mock(), Mock()
    calls = []

    def simulate(used_pool, used_provider, batch, policy, **kwargs):
        assert used_pool is pool and used_provider is provider
        assert kwargs == dict(frozen_old=old, temporal=model, confirmations=2, probe_native=True)
        calls.append((tuple(batch), policy))
        return [trace(seed, 'buy', policy, 1.) for seed in batch]

    with patch.object(e.temporal, 'rollout_batch', side_effect=simulate), \
         patch.object(e.hybrid, 'hybrid_rollout', side_effect=simulate):
        episodes, groups, pairs = e.native_run(pool, provider, old, model, [1, 2, 3], 2, probe=True)
    assert calls == [((1, 2), STATIC), ((1, 2), HYBRID), ((3,), STATIC), ((3,), HYBRID)]
    assert len(episodes) == 6 and len(groups) == len(pairs) == 3
    assert all(row['hybrid_minus_static_old'] == 0 for row in pairs)


@pytest.mark.parametrize('fault', ['direction', 'initial_probability', 'initial_action', 'duplicate', 'missing', 'terminal'])
def test_pair_and_native_integrity_reject_mismatches(fault):
    rows = fixture()
    static, dynamic = rows[:2]
    if fault == 'direction':
        dynamic['native_direction'] = 'sell'
    elif fault == 'initial_probability':
        dynamic['steps'][0]['probability_buy'] = .9
    elif fault == 'initial_action':
        dynamic['steps'][0]['action'] = [0.] * 6 + [1.]
    elif fault == 'duplicate':
        rows.append(deepcopy(static))
    elif fault == 'missing':
        rows.pop()
    else:
        dynamic['steps'][-1]['done'] = False
    with pytest.raises(ValueError):
        e.validate_groups(rows, [1, 2, 3, 4])


def test_matched_sample_std_bootstrap_and_diagnostics_are_reproducible():
    rows = fixture()[::-1]
    groups, pairs = e.validate_groups(rows, [1, 2, 3, 4])
    assert [row['seed'] for row in pairs] == [1, 2, 3, 4]
    summary = e.summarize(groups, pairs)
    assert summary == e.summarize(groups, pairs)
    overall = summary['populations']['ALL']
    static, dynamic = (overall['policies'][e.NAMES[key]] for key in (STATIC, HYBRID))
    assert static['reward']['std'] == np.std([1., 0., 3., -1.], ddof=1)
    assert overall['paired']['mean'] == .125
    assert overall['paired']['negative_count'] == 1
    assert overall['paired']['largest_observed_degradation'] == -.5
    assert overall['paired']['tie_rate'] == .5
    assert dynamic['switches_per_episode_histogram'] == {0: 2, 1: 2}
    assert summary['populations']['BUY']['paired']['mean'] == .5
    assert summary['populations']['SELL']['paired']['mean'] == -.25
    assert summary['bootstrap_replicates'] == 20_000 and summary['sample_std_ddof'] == 1
    episodes, steps = e.export_rows(rows)
    assert {r['policy'] for r in episodes + steps} == set(e.NAMES.values())
    assert all(row['episode_id'] == f'{row["policy"]}:{row["seed"]}' for row in episodes + steps)


def test_an_existing_destination_is_never_reused():
    with patch.object(e.os.path, 'lexists', return_value=True):
        with pytest.raises(ValueError, match='Destination already exists'):
            e.fresh(e.OUTPUT)
