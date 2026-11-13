"""Hybrid unit tests. The evaluator's smoke stage checks native CPU/CUDA traces."""
import copy
import unittest

import numpy as np

from experiments.stationary import evaluate_hybrid_temporal60 as h
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as t


def observation(step, mof, drift=0.):
    x = np.zeros(147, dtype=np.float32)
    x[0], x[1], x[3], x[5] = step / 10, 1 - step / 10, step / 4, .25
    x[143], x[146] = mof, drift / 10
    return x


class TemporalSpy:
    def __init__(self, probabilities):
        self.inputs = []
        self.probabilities = iter(probabilities)

    def probability(self, features):
        self.inputs.append(features.copy())
        return next(self.probabilities)


def frozen_old():
    normalizer = c.FrozenNormalizer((.125, 0., 0.), (.5, 1., 2.), 'test')
    return c.FrozenClassifier((4., 0., 0.), 0., normalizer, 'test')


def episode(seed, direction, policy, experts, reward):
    target = 'F' if direction == 'buy' else 'A'
    action = {'F': [1., 0.], 'A': [0., 1.], 'G': [.5, .5]}
    switches = sum(a != b for a, b in zip(experts, experts[1:]))
    steps = [dict(seed=seed, timestep=i, native_direction=direction, selected_expert=e, action=action[e],
        probability_buy={'F': .8, 'A': .1, 'G': .5}[e],
        observation_before_sha256=str(i), observation_after_sha256=str(i + 1), time_after=15 * (i + 1),
        inventory_after=30 * (1 - i), step_reward=.05, done=i == len(experts) - 1,
        specialist_error=e not in (target, 'G'), switched=i > 0 and experts[i - 1] != e)
        for i, e in enumerate(experts)]
    return dict(seed=seed, policy=policy, native_direction=direction, reward=reward, steps=steps,
        completion_time=30., passive_fill_share=.5, remaining_inventory=0, completed_before_horizon=True,
        expert_switches=switches, specialist_errors=sum(row['specialist_error'] for row in steps))


class HybridTemporalTests(unittest.TestCase):
    def test_initial_route_reuses_static_old_and_skips_temporal(self):
        classifier = frozen_old()
        for mof, expert in ((.5, 'F'), (-.5, 'A'), (.125, 'G')):
            x = observation(0, mof)
            old = t.EpisodeRouter(h.STATIC, frozen_old=classifier).decide(x)
            temporal = TemporalSpy([])
            hybrid = h.HybridEpisodeRouter(classifier, temporal).decide(x)
            self.assertEqual({key: hybrid[key] for key in old}, old)
            self.assertEqual(hybrid['selected_expert'], expert)
            self.assertEqual(hybrid['classifier_source'], h.STATIC)
            self.assertEqual(hybrid['pending_count'], 0)
            self.assertIsNone(hybrid['pending_expert'])
            self.assertEqual(temporal.inputs, [])

    def test_temporal_starts_at_t1_with_t0_in_rolling_history(self):
        temporal = TemporalSpy([.1, .1, .1])
        router = h.HybridEpisodeRouter(frozen_old(), temporal)
        for i, (mof, drift) in enumerate(((.5, 0.), (-.5, 2.5), (0., 5.), (.25, 7.5))):
            router.decide(observation(i, mof, drift))
        np.testing.assert_array_equal(temporal.inputs[0], [-.5, 2.5, .25, 2.5, 0., .5, 1.25])
        np.testing.assert_allclose(temporal.inputs[2],
            [.25, 7.5, .25, 7.5, np.mean([-.5, 0., .25]), np.std([-.5, 0., .25]), np.std([2.5, 5., 7.5])])

    def test_hysteresis_restarts_on_alternation_and_clears_on_active(self):
        temporal = TemporalSpy([.1, .5, .1, .8, .1, .1, .5, .1, .5])
        router = h.HybridEpisodeRouter(frozen_old(), temporal)
        routes = [router.decide(observation(i, .5 if i == 0 else -.5)) for i in range(10)]
        self.assertEqual([r['selected_expert'] for r in routes], ['F'] * 6 + ['A'] * 4)
        self.assertEqual([r['pending_expert'] for r in routes], [None, 'A', 'G', 'A', None, 'A', None, 'G', None, 'G'])
        self.assertEqual([r['pending_count'] for r in routes], [0, 1, 1, 1, 0, 1, 0, 1, 0, 1])
        self.assertTrue(all(r['classifier_source'] == 'Temporal' for r in routes[1:]))

    def test_fresh_episode_has_no_pending_vote_or_old_observation(self):
        old = frozen_old()
        first = h.HybridEpisodeRouter(old, TemporalSpy([.1]))
        first.decide(observation(0, .5))
        first.decide(observation(1, -.5))
        self.assertEqual(first.streak, 1)
        temporal = TemporalSpy([.7])
        second = h.HybridEpisodeRouter(old, temporal)
        route0 = second.decide(observation(0, -.5))
        route1 = second.decide(observation(1, -.5))
        self.assertEqual((route0['selected_expert'], route0['pending_count']), ('A', 0))
        self.assertEqual((route1['selected_expert'], route1['pending_expert'], route1['pending_count']), ('A', 'F', 1))
        np.testing.assert_array_equal(temporal.inputs[0][4:], [-.5, 0., 0.])

    def test_rollout_reuses_native_code_with_isolated_router_binding(self):
        self.assertIs(t.rollout_batch.__globals__['EpisodeRouter'], t.EpisodeRouter)
        self.assertIs(h.hybrid_rollout.__code__, t.rollout_batch.__code__)
        self.assertIs(h.hybrid_rollout.__globals__['EpisodeRouter'], h.make_hybrid_router)
        self.assertEqual(h.hybrid_rollout.__kwdefaults__, t.rollout_batch.__kwdefaults__)
        self.assertEqual(t.EpisodeRouter('Always-G').decide(observation(0, .5))['selected_expert'], 'G')
        with self.assertRaisesRegex(ValueError, 'Invalid Hybrid'):
            h.make_hybrid_router(h.HYBRID, frozen_old(), TemporalSpy([]), 3)

    def test_exact_initial_gate_rejects_action_mismatch(self):
        base = dict(seed=12, observation_before_sha256='hash', features=[.5, 0., 0.], probability_buy=.9,
                    routing_probability_buy=.9, classifier_expert='F', selected_expert='F', action=[1.])
        group = {h.STATIC: {'steps': [base]}, h.HYBRID: {'steps': [
            dict(base, classifier_source=h.STATIC, pending_count=0, pending_expert=None)]}}
        h.initial_equivalence(group)
        group[h.HYBRID]['steps'][0]['action'] = [.5]
        with self.assertRaisesRegex(ValueError, 't=0 differs'):
            h.initial_equivalence(group)

    def test_seed_selection_protects_full_occupied_capacity(self):
        candidates = {str(seed): dict(seed_start=seed, capacity=10_000, seed_end=seed + 9999,
                      local_status='no_local_collision_found', overlaps=[]) for seed in h.SEED_CANDIDATES}
        candidates[str(h.SEED_CANDIDATES[0])].update(local_status='collision', overlaps=[{'seed_start': h.SEED_CANDIDATES[0]}])
        self.assertEqual(h.select_clean_seed_block({'candidates': candidates}),
                         dict(start=h.SEED_CANDIDATES[1], capacity=10_000, count=512))
        for block in candidates.values():
            block.update(local_status='collision', overlaps=[{}])
        with self.assertRaisesRegex(ValueError, 'All proposed evaluation blocks'):
            h.select_clean_seed_block({'candidates': candidates})

    def test_paired_analysis_separates_recovery_and_correct_departure(self):
        groups = []
        for seed, direction, static_route, hybrid_route, hybrid_reward in (
            (1, 'buy', 'FF', 'FA', 0.), (2, 'sell', 'FF', 'FA', 1.5), (3, 'buy', 'GG', 'GG', 1.)):
            group = {name: episode(seed, direction, name, hybrid_route if name == h.HYBRID else static_route,
                                  hybrid_reward if name == h.HYBRID else 1.) for name in h.POLICIES}
            groups.append(group)
        summary, rows = h.summarize(groups)
        overall = summary['populations']['ALL']
        self.assertAlmostEqual(overall['paired']['mean'], (-1. + .5) / 3)
        self.assertEqual(overall['by_switching']['without_switches']['delta']['mean'], 0.)
        self.assertEqual(overall['left_correct']['delta']['mean'], -1.)
        self.assertEqual(overall['recovered']['delta']['mean'], .5)
        self.assertEqual(overall['policies'][h.HYBRID]['A_on_BUY']['affected_episodes'], 1)
        self.assertEqual(overall['policies'][h.HYBRID]['F_on_SELL']['affected_episodes'], 1)
        self.assertEqual(overall['policies'][h.HYBRID]['expert_transition_matrix']['F']['A'], 2)
        self.assertEqual([r['first_action_divergence'] for r in rows], [1, 1, None])
        self.assertEqual(summary['bootstrap_replicates'], 20_000)
        report = h.render_report(summary, dict(start=1, count=3)).decode()
        self.assertIn('## Interpretation', report)
        self.assertIn('wrong_to_correct', report)
        invalid = copy.deepcopy(groups[-1])
        invalid[h.HYBRID]['reward'] = .75
        with self.assertRaisesRegex(ValueError, 'without a switch'):
            h.paired_row(invalid)
