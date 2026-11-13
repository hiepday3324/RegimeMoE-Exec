"""Focused Temporal20 tests. Native worker/replay parity is gated by the runner."""
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.classification import run_temporal_router20 as run
from regimemoe.routing.temporal import temporal_router20 as t


def observation(step, mof=.5, drift=2.):
    x = np.zeros(67, dtype=np.float32)
    x[0], x[1], x[3], x[5] = step / 10, 1 - step / 10, step / 4, .25
    x[63], x[66] = mof, drift / 10
    return x


def classifier():
    return t.c.FrozenClassifier((4., 0., 0.), 0., (0., 0., 0.), (1., 1., 1.), 'fixture')


def test_native_67d_indices_units_and_causal_window():
    history = t.CausalHistory()
    raw = [(0.5, 2.), (-.25, -1.), (0., 0.), (.25, 4.)]
    for step, (mof, drift) in enumerate(raw):
        x = observation(step, mof, drift)
        expected = x.copy()
        features = history.observe(x)
        recent = np.array(raw[max(0, step - 2):step + 1])
        assert np.array_equal(x, expected)
        assert features[:4].tolist() == [mof, drift, .25, step * 2.5]
        assert features[4:].tolist() == [recent[:, 0].mean(), recent[:, 0].std(ddof=0), recent[:, 1].std(ddof=0)]
    assert t.CausalHistory().observe(observation(0)).tolist() == [.5, 2., .25, 0., .5, 0., 0.]
    with pytest.raises(ValueError, match='Strategic20 decision observation'):
        t.CausalHistory().observe(np.zeros(147))
    with pytest.raises(ValueError, match='out-of-order'):
        t.CausalHistory().observe(observation(1))


@pytest.mark.parametrize('mof,expert', [(.5, 'F'), (0., 'G'), (-.5, 'A')])
def test_hybrid_t0_exact_static_probabilities_expert_and_action(mof, expert):
    frozen = classifier()
    temporal = Mock()
    static = t.EpisodeRoute(t.STATIC, frozen)
    hybrid = t.EpisodeRoute(t.HYBRID, frozen, temporal)
    obs = observation(0, mof)
    choice = frozen.decide(obs)
    a, b = static.decide(obs), hybrid.decide(obs)
    assert a == b and a['probability_buy'] == choice.probability_buy and choice.expert == expert
    assert tuple(a['features']) == choice.raw
    assert hybrid.history.timestep == 1 and b['pending_expert'] is None and b['pending_count'] == 0
    temporal.probability.assert_not_called()

    def expert_action(label, value):
        assert value is obs
        return np.eye(7)[list('GFA').index(label)]

    assert np.array_equal(static.action(obs, expert_action), hybrid.action(obs, expert_action))


def test_two_confirmation_interruptions_reset_and_t0_history():
    model = Mock()
    model.probability.side_effect = [.1, .5, .1, .8, .1, .1, .8, .5, .5]
    hybrid = t.EpisodeRoute(t.HYBRID, classifier(), model)
    routes = [hybrid.decide(observation(step, .5 if step == 0 else -.25)) for step in range(10)]
    assert [r['selected_expert'] for r in routes] == ['F'] * 6 + ['A'] * 3 + ['G']
    assert [r['pending_count'] for r in routes] == [0, 1, 1, 1, 0, 1, 0, 1, 1, 0]
    assert model.probability.call_count == 9
    assert model.probability.call_args_list[0].args[0][4] == .125
    new = t.EpisodeRoute(t.HYBRID, classifier(), model)
    assert new.decide(observation(0, -.5))['selected_expert'] == 'A'
    assert list(new.history.recent) == [(-.5, 2.)] and new.streak == 0 and new.challenger is None


def fixtures():
    episodes = []
    for seed in range(12):
        buy = seed % 2 == 0
        for policy in t.SOURCES:
            steps = []
            for step in range(1 + int(buy) + (seed % 3)):
                obs = observation(step, .5 if buy else -.5)
                steps.append(dict(seed=seed, episode_id=f'{policy}:{seed}', policy=policy, timestep=step,
                                  native_direction='buy' if buy else 'sell', time_before=step * 15.,
                                  observation=obs, observation_before_sha256=t.c.array_hash(obs)))
            episodes.append({'steps': steps})
    return t.pack_observations(episodes)


def test_phase1_weights_and_seed_grouped_five_fold_temporal20():
    rows = t.prepare_dataset(fixtures(), list(range(12)))
    mask = np.ones(len(rows.y), dtype=bool)
    weights = t.training_weights(rows, mask)
    for y in (0, 1):
        for policy in t.SOURCES:
            assert np.isclose(weights[(rows.y == y) & (rows.source == policy)].sum(), 12 / 8)
    model = t.fit_classifier(rows, mask)
    assert len(model.coefficient) == 7
    assert np.allclose(model.mean, np.average(rows.x, weights=weights, axis=0))
    p, folds = t.cross_validate(rows, 5)
    p2, folds2 = t.cross_validate(rows, 5)
    assert np.array_equal(p, p2) and folds == folds2
    assert sorted(seed for f in folds for seed in f['held_out_seeds']) == list(range(12))
    assert all(set(f['held_out_seeds']).isdisjoint(f['fitting_seeds']) for f in folds)
    assert t.classifier_metrics(rows, p)['all']['roc_auc'] == 1.


def test_provenance_rejects_bad_episode_direction_and_future_slot():
    raw = fixtures()
    with pytest.raises(ValueError, match='split or observation'):
        t.prepare_dataset(raw, list(range(1, 13)))
    raw['direction'][0] = 'sell'
    with pytest.raises(ValueError, match='history|reset'):
        t.prepare_dataset(raw, list(range(12)))
    raw = fixtures()
    raw['native_time'][0] = 15.
    with pytest.raises(ValueError, match='pre-action history'):
        t.prepare_dataset(raw, list(range(12)))


def mock_native(seed, policy):
    direction = 'buy' if seed % 2 == 0 else 'sell'
    pool = Mock()
    initial = observation(0)
    terminal = observation(1)
    terminal[1] = 0
    info = dict(time=0., volume=20., reward=0., native_direction=direction, passive_fill_rate=0.)
    pool.exchange.side_effect = [[(0, initial, info, None)],
                                 [(0, terminal, 1., True, dict(info, time=15., volume=0., reward=1.), None)]]
    provider = Mock()
    provider.rng_identity.return_value = 'same'
    provider.action.return_value = np.array([1.] + [0.] * 6, dtype=np.float32)
    return pool, provider


def test_native_loop_checks_rng_before_simulator_step_and_native_terminal_reward():
    pool, provider = mock_native(0, 'G20')
    result = t.rollout_batch(pool, provider, [0], 'G20', None)[0]
    assert result['reward'] == 1. and result['remaining_inventory'] == 0.
    assert result['steps'][0]['selected_expert'] == 'G' and result['steps'][0]['probability_buy'] is None
    assert pool.exchange.call_args_list[0].args == ('start', [(0, 'strategic', 0, None)])
    pool, provider = mock_native(0, 'G20')
    provider.rng_identity.side_effect = ['first', 'consumed']
    with pytest.raises(ValueError, match='consumed RNG'):
        t.rollout_batch(pool, provider, [0], 'G20', None)
    assert pool.exchange.call_count == 1


def test_native_matching_probability_and_direction_checks_and_paired_summary():
    groups = {}
    for seed in range(4):
        episodes = []
        for policy in t.POLICIES:
            pool, provider = mock_native(seed, policy)
            episodes.extend(t.rollout_batch(pool, provider, [seed], policy, classifier(), Mock()))
        groups.update(t.matched_episodes(episodes, [seed], t.POLICIES))
    summary, diagnostics = run.summarize(groups, run.pair_rows(groups))
    assert summary['sample_std_ddof'] == 1 and summary['bootstrap_replicates'] == 20_000
    assert summary['populations']['SELL']['matched_seeds'] == 2
    assert summary['populations']['ALL']['paired'][f'{t.HYBRID} minus {t.STATIC}']['CI95'] == [0., 0.]
    assert diagnostics['ALL']['policies'][t.HYBRID]['initial_expert_counts']['F'] == 4
    mismatch = list(groups[0].values())
    mismatch[-1]['steps'][0]['probability_buy'] = .5
    with pytest.raises(ValueError, match='t=0 mismatch'):
        t.matched_episodes(mismatch, [0], t.POLICIES)
    mismatch[-1]['native_direction'] = 'sell'
    with pytest.raises(ValueError, match='seeded native initialization'):
        t.matched_episodes(mismatch, [0], t.POLICIES)


def test_choose_plan_checks_full_disjoint_capacities_and_collisions():
    audit = {'candidates': {name: dict(seed_start=b['start'], capacity=b['capacity'], seed_end=b['start'] + b['capacity'] - 1,
                   local_status='no_local_collision_found', overlaps=[]) for name, b in run.CANDIDATES.items()}}
    plan = run.choose_plan(audit)
    assert {role: len(run.seeds_for(plan, role)) for role in plan} == run.COUNTS
    assert len({seed for role in plan for seed in run.seeds_for(plan, role)}) == sum(run.COUNTS.values())
    start, alternate = run.STARTS['evaluation']
    audit['candidates'][f'evaluation_{start}'].update(local_status='collision', overlaps=[{'evidence_type': 'reserved_configured'}])
    assert run.choose_plan(audit)['evaluation']['start'] == alternate
    audit['candidates'][f'evaluation_{alternate}']['seed_end'] -= 1
    with pytest.raises(ValueError, match='Invalid audited seed extent'):
        run.choose_plan(audit)
