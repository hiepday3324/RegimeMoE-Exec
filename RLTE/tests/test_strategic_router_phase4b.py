"""Phase4B synthetic tests, authored only. Native integration requires opt-in."""
from __future__ import annotations

import ast
import copy
import inspect
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from regimemoe.routing.static import strategic_router_phase4b as c
from experiments.stationary import evaluate_strategic_router_phase4b as native
from diagnostics import analyze_strategic_router_phase4b as analysis


def toy_classifier():
    return c.FrozenClassifier((3., 0., 0.), 0., (0., 0., 0.), (1., 1., 1.), 'synthetic_classifier')


def initial_observation(mof=0.):
    obs = np.zeros(67, dtype=np.float32); obs[1] = 1.; obs[63] = mof
    return obs


def toy_population():
    seeds = list(range(500000000, 500000006)); directions = ['buy', 'sell'] * 3
    choices = [toy_classifier().decide(initial_observation(x)).record() for x in (1., -1., 0., 1., -1., 0.)]
    rewards = {'G': [1., 0., 2., 1., -1., 2.], 'F': [2., -2., 3., -1., 0., 0.],
               'A': [-3., 1., -2., 2., -4., 3.]}
    rewards['R1'] = [v + .1 for v in rewards['G']]; rewards['R2'] = [v + .2 for v in rewards['G']]
    rows = {p: [] for p in c.NATIVE_POLICIES}
    for p in c.NATIVE_POLICIES:
        for i, seed in enumerate(seeds):
            rows[p].append(dict(seed=seed, policy=p, reward=rewards[p][i], native_direction=directions[i], remaining_inventory=0,
                initial_raw=choices[i]['raw'], initial_normalized=choices[i]['normalized'], classifier_choice=choices[i],
                initial_observation_sha256=choices[i]['initial_observation_sha256'], completion_time=150., passive_fill_share=.1,
                action_market_mean=.5, action_limit_mean=.4, action_inactive_mean=.1))
    return seeds, rows, choices


def toy_config():
    return dict(bootstrap_replicates=100, bootstrap_seed=13, reward_tie_tolerance=1e-12,
        oracle_denominator_floor=1e-8, oracle_ratio_min_positive_bootstrap_fraction=.975)


def composed_toy():
    seeds, rows, choices = toy_population(); rows = analysis.align_population(rows, seeds)
    rows['Selector'] = [analysis.compose_causal_selector({p: rows[p][i] for p in c.NATIVE_POLICIES}, choices[i]) for i in range(len(seeds))]
    rows['Oracle_FA'] = [analysis.compose_privileged_direction_oracle({p: rows[p][i] for p in c.NATIVE_POLICIES}, rows['G'][i]['native_direction']) for i in range(len(seeds))]
    return seeds, rows, choices


def make_seed_receipt(owner):
    seed = 500000000; policy = 'G'
    identity = dict(frozen_experts={'generalist': {'state_sha256': '1' * 64}}, normalizer_state_sha256='2' * 64)
    cfg = dict(identity=identity, plan=dict(confirmation_seeds=[seed], smoke_seeds=[510000000]))
    c.write_json(owner / 'seed_manifest.json', {'synthetic': True}, sealed=True)
    choice = toy_classifier().decide(initial_observation(1.)).record()
    trajectory = dict(seed=seed, policy=policy, config_sha256=c.fingerprint(cfg), choice=choice,
        terminal=dict(volume=0., reward=1.), transitions=[dict(step_reward=1.)])
    row = dict(seed=seed, policy=policy, config_sha256=c.fingerprint(cfg), native_direction='buy', reward=1.,
        remaining_inventory=0., steps=1, completion_time=15., initial_time=0., initial_raw=choice['raw'],
        initial_normalized=choice['normalized'], classifier_choice=choice, trajectory_sha256=c.fingerprint(trajectory))
    spec = dict(schema=c.SCHEMA, config_sha256=c.fingerprint(cfg), role='confirmation', policy=policy, seed=seed,
        seed_manifest_sha256=c.sha(owner / 'seed_manifest.json'), identity_sha256=c.fingerprint(identity))
    directory = c.seed_directory('confirmation', policy, seed); attempt = owner / directory / 'attempt_0000'
    c.write_json(attempt / 'attempt.json', spec, sealed=True); c.write_json(attempt / 'trajectory.json', trajectory)
    state = dict(expert_state_sha256={'generalist': '1' * 64}, normalizer_state_sha256='2' * 64,
        R1_router_state_sha256='3' * 64, R2_router_state_sha256='4' * 64)
    c.write_json(owner / 'runtime_frozen_state_identity.json', dict(config_sha256=c.fingerprint(cfg), identity_sha256=c.fingerprint(identity), state=state), sealed=True)
    receipt = dict(descriptor=spec, summary=row, frozen_before=state, frozen_after=copy.deepcopy(state),
        trajectory=(attempt / 'trajectory.json').relative_to(owner).as_posix(), trajectory_sha256=c.sha(attempt / 'trajectory.json'),
        attempt=(attempt / 'attempt.json').relative_to(owner).as_posix(), attempt_sha256=c.sha(attempt / 'attempt.json'), native_execution_errors=[])
    c.write_json(owner / directory / 'result.json', receipt, sealed=True)
    return cfg, seed, receipt, attempt


class ClassifierTests(unittest.TestCase):
    def test_full_precision_coefficients_including_nonzero_tiny_C(self):
        values = [1.1831861920112927, 2.613748969239981, 6.791908307554337e-9]
        payload = json.loads(json.dumps(dict(coefficient=values, intercept=.6070737408662371)))
        model = c.FrozenClassifier(tuple(payload['coefficient']), payload['intercept'], (0., 0., 0.), (1., 1., 1.), 'synthetic')
        self.assertEqual(list(model.coefficient), values); self.assertNotEqual(model.coefficient[2], 0.)

    def test_class_orientation_sigmoid_is_probability_of_BUY(self):
        classifier = toy_classifier()
        low = classifier.decide(initial_observation(-1.)); high = classifier.decide(initial_observation(1.))
        self.assertLess(low.probability_buy, .2); self.assertGreater(high.probability_buy, .6)
        self.assertAlmostEqual(high.probability_buy, 1 / (1 + np.exp(-3.)))

    def test_frozen_normalizer_reused_with_float32_and_C0_not_standardized_zero(self):
        classifier = c.FrozenClassifier((1., 1., 1.), 0., (.1, .2, .3), (1., 2., 3.), 'synthetic')
        before = (classifier.mean, classifier.std, classifier.coefficient)
        choice = classifier.decide(initial_observation())
        np.testing.assert_allclose(choice.normalized, [-.1, -.1, -.1], atol=1e-7)
        self.assertEqual(before, (classifier.mean, classifier.std, classifier.coefficient))

    def test_t0_feature_order_and_price_scaling_no_mutation(self):
        obs = initial_observation(.25); obs[66] = .15; before = obs.copy()
        choice = toy_classifier().decide(obs)
        np.testing.assert_allclose(choice.raw, [.25, 1.5, 0.]); np.testing.assert_array_equal(obs, before)

    def test_exact_threshold_boundaries(self):
        self.assertEqual(c.choose_probability(.2), 'A'); self.assertEqual(c.choose_probability(.6), 'F')
        self.assertEqual(c.choose_probability(np.nextafter(.2, 1.)), 'G')
        self.assertEqual(c.choose_probability(np.nextafter(.6, 0.)), 'G')

    def test_nonfinite_and_noninitial_inputs_rejected(self):
        for field, value in [(63, np.nan), (66, np.inf), (0, .1), (1, .9), (3, .1)]:
            obs = initial_observation(); obs[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                toy_classifier().decide(obs)

    def test_classifier_tampering_and_missing_artifact_rejected_by_input_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'classifier.json'; path.write_text('{"coefficient":[1,2,3]}')
            digest = c.sha(path); path.write_text('{"coefficient":[3,2,1]}')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                c.InputLedger().add(path, digest)
            with self.assertRaises(FileNotFoundError):
                c.InputLedger().add(Path(d) / 'missing.json')

    def test_normalizer_and_checkpoint_identity_are_pinned(self):
        self.assertEqual(c.PINS['normalizer'], '410ca3044cba0d2a6290e15b41775b18988466b1ab2481c00c305501d35df8f5')
        self.assertNotEqual(c.PINS['R1'], c.PINS['R2'])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'wrong_checkpoint.pt'; p.write_bytes(b'wrong checkpoint')
            with self.assertRaises(ValueError):
                c.InputLedger().add(p, c.PINS['R2'])


class NativeInfoCanonicalizationV2Tests(unittest.TestCase):
    """Regression fixtures only: no reset, native episodes or expert inference."""
    @staticmethod
    def info():
        return dict(time=150., volume=0., reward=1.25, passive_fill_rate=.5)

    @classmethod
    def pair(cls, legacy_direction):
        info = cls.info(); obs = initial_observation(1.).tolist()
        step = dict(action=[1., 0., 0., 0., 0., 0., 0.], observation_before_sha256='before',
            observation_after_sha256='after', time_before=0., inventory_before=20., time_after=150.,
            inventory_after=0., step_reward=1.25, done=True)
        env = SimpleNamespace(agents={'strategic_agent': SimpleNamespace(direction=np.str_('buy'))})
        reference = dict(seed=510000000, choice={'expert': 'F'}, initial_observation=obs,
            transitions=[copy.deepcopy(step)], terminal=native.packed_info(env, info))
        legacy = dict(seed=510000000, expert='F', initial_observation=obs,
            transitions=[copy.deepcopy(step)], terminal=dict(info, native_direction=legacy_direction))
        return reference, legacy

    def test_python_and_numpy_native_labels_canonicalize_to_exact_builtin_str(self):
        for label in ('buy', 'sell', np.str_('buy'), np.str_('sell')):
            result = native.canonical_native_direction(label)
            self.assertIs(type(result), str); self.assertEqual(result, label)

    def test_exact_historical_type_failure_disappears_only_after_boundary_normalization(self):
        reference, legacy = self.pair(np.str_('buy'))
        difference = native.compare_legacy(reference, legacy)
        self.assertEqual(difference['path'], '$.terminal.native_direction')
        self.assertEqual(difference['reference'], difference['selector'])
        # JSON erases NumPy string type, explaining the historical post-reload result.
        self.assertIsNone(native.compare_legacy(json.loads(json.dumps(reference)), json.loads(json.dumps(legacy))))
        legacy['terminal'] = native.canonical_native_info(self.info(), legacy['terminal']['native_direction'])
        self.assertIsNone(native.compare_legacy(reference, legacy))  # now passes before serialization

    def test_different_valid_native_direction_labels_still_fail(self):
        reference, legacy = self.pair('sell')
        legacy['terminal'] = native.canonical_native_info(self.info(), np.str_('sell'))
        difference = native.compare_legacy(reference, legacy)
        self.assertEqual(difference['path'], '$.terminal.native_direction')
        self.assertEqual((difference['reference'], difference['selector']), ('buy', 'sell'))

    def test_invalid_native_labels_and_generic_string_coercion_rejected(self):
        class PretendsBuy:
            def __str__(self):
                return 'buy'
        for label in ('BUY', 'Sell', '', 'unknown', None, True, 1, b'buy', np.bytes_('buy'), np.array('buy'), PretendsBuy()):
            with self.subTest(label=repr(label)), self.assertRaises(ValueError):
                native.canonical_native_direction(label)

    def test_shared_constructor_normalizes_all_terminal_scalar_fields(self):
        info = dict(time=np.float64(150.), volume=np.int64(0), reward=np.float32(1.25), passive_fill_rate=np.float64(.5))
        value = native.canonical_native_info(info, np.str_('buy'))
        self.assertEqual(value, dict(self.info(), native_direction='buy'))
        self.assertIs(type(value['native_direction']), str)
        for key in self.info():
            self.assertIs(type(value[key]), float)

    def test_strict_comparator_and_numerical_equality_requirements_unchanged(self):
        self.assertIsNotNone(c.first_difference(np.str_('buy'), 'buy'))
        self.assertIsNotNone(c.first_difference(np.float64(1.), 1.))
        self.assertIsNotNone(c.first_difference(1., np.nextafter(1., 2.)))
        reference, legacy = self.pair('buy'); legacy['terminal']['reward'] += .000000001
        self.assertIsNotNone(native.compare_legacy(reference, legacy))

    def test_actual_legacy_adapter_normalizes_raw_v6_numpy_label_without_simulation(self):
        observation = initial_observation(1.)
        start_info = dict(time=0., volume=20., reward=0., passive_fill_rate=0., strategic_direction=np.str_('buy'))
        end_info = dict(self.info(), strategic_direction=np.str_('buy'))
        class FakePool:
            def exchange(self, command, entries):
                if command == 'start':
                    return [(0, observation.copy(), np.zeros(3), start_info)]
                return [(0, observation.copy(), 1.25, True, None, end_info)]
            def close(self):
                pass
        module = SimpleNamespace(CpuMarketPool=lambda *args, **kwargs: FakePool())
        provider = SimpleNamespace(action=lambda expert, obs: np.array([1., 0., 0., 0., 0., 0., 0.], dtype=np.float32))
        from regimemoe.training import legacy
        with patch.object(legacy, 'train_regime_moe_market_v6', module, create=True):
            result = native.legacy_reference(510000000, 'F', provider, 1)
        self.assertIs(type(result['terminal']['native_direction']), str)
        self.assertEqual(result['terminal'], dict(self.info(), native_direction='buy'))

    def test_v2_retry_plan_uses_new_owner_and_disjoint_capacities(self):
        self.assertEqual(native.NATIVE_INFO_CONTRACT, 'phase4b_native_info_builtin_types_v2')
        owner = c.ROOT / 'regime_market_runs/strategic20_phase4b_frozen_selector_v2'
        retry = c.proposed_plan(520000000, 530000000, 32, owner)
        old = c.proposed_plan(500000000, 510000000)
        self.assertNotEqual(retry['owner'], old['owner'])
        for a in retry['seed_blocks'].values():
            for b in old['seed_blocks'].values():
                self.assertTrue(a['start'] + a['capacity'] <= b['start'] or b['start'] + b['capacity'] <= a['start'])
        self.assertEqual(retry['status'], 'proposal_requires_explicit_user_approval')
        self.assertEqual(retry['global_history'], 'unverified')


class SelectorTests(unittest.TestCase):
    def test_F_G_A_branches_with_synthetic_observations(self):
        self.assertEqual([toy_classifier().decide(initial_observation(x)).expert for x in (1., 0., -1.)], ['F', 'G', 'A'])

    def test_one_selection_and_no_mid_episode_switch(self):
        session = c.SelectorSession(toy_classifier()); session.begin(initial_observation(1.))
        with self.assertRaisesRegex(ValueError, 'reselection prohibited'):
            session.begin(initial_observation(-1.))
        calls = []
        def provider(label, obs):
            calls.append(label); return np.array([1., 0., 0., 0., 0., 0., 0.])
        later = initial_observation(-1.); later[0] = .1
        session.action(later, provider); self.assertEqual(calls, ['F'])

    def test_native_wrapper_callback_used_without_blending_or_rounding(self):
        session = c.SelectorSession(toy_classifier()); obs = initial_observation(-1.); session.begin(obs)
        action = np.array([.33, .17, .1, .1, .1, .1, .1], dtype=np.float32)
        calls = []
        def pure(label, observation):
            calls.append((label, observation)); return action
        actual = session.action(obs, pure)
        self.assertIs(actual, action); self.assertEqual(calls[0][0], 'A')
        self.assertEqual(len(calls), 1)

    def test_direction_reward_terminal_data_not_in_inference_interface(self):
        self.assertEqual(list(inspect.signature(c.FrozenClassifier.decide).parameters), ['self', 'observation'])
        self.assertEqual(list(inspect.signature(c.SelectorSession.begin).parameters), ['self', 'observation'])
        self.assertEqual(list(inspect.signature(c.SelectorSession.action).parameters), ['self', 'observation', 'pure_expert_action'])

    def test_immutable_choice_and_no_shared_session_state(self):
        a = c.SelectorSession(toy_classifier()); b = c.SelectorSession(toy_classifier())
        a.begin(initial_observation(1.)); b.begin(initial_observation(-1.))
        self.assertEqual(a.choice.expert, 'F'); self.assertEqual(b.choice.expert, 'A')
        with self.assertRaises(Exception):
            a.choice.expert = 'G'

    def test_pure_expert_batch_and_recurrence_contract_are_explicit(self):
        source = inspect.getsource(c.load_native_provider)
        self.assertIn('sample(x, True)', source); self.assertIn('x.shape == (1, 67)', source)
        self.assertIn('Stateful/stochastic architecture', source)

    def test_native_rounding_is_diagnostic_only(self):
        action = np.array([.33, .17, .1, .1, .1, .1, .1], dtype=np.float32)
        before = action.copy(); result = native.target_replica(action, 20)
        self.assertEqual(sum(result), 20); np.testing.assert_array_equal(action, before)

    def test_classifier_parameters_unchanged_across_complete_session(self):
        classifier = toy_classifier(); before = c.fingerprint(vars(classifier))
        session = c.SelectorSession(classifier); session.begin(initial_observation(1.))
        for _ in range(3):
            session.action(initial_observation(-1.), lambda expert, obs: np.array([1., 0., 0., 0., 0., 0., 0.]))
        self.assertEqual(c.fingerprint(vars(classifier)), before)


class PairingCompositionTests(unittest.TestCase):
    def test_seed_pairing_uses_ids_not_row_position(self):
        seeds, rows, _ = toy_population(); expected = rows['F'][0]['reward']; rows['F'].reverse()
        aligned = analysis.align_population(rows, seeds)
        self.assertEqual(aligned['F'][0]['reward'], expected)

    def test_duplicate_and_missing_seed_rejected(self):
        for duplicate in (True, False):
            seeds, rows, _ = toy_population()
            if duplicate:
                rows['F'][-1] = rows['F'][0]
            else:
                rows['F'].pop()
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(ValueError, 'Missing/duplicate'):
                analysis.align_population(rows, seeds)

    def test_direction_and_initial_signal_mismatch_rejected(self):
        for key, value in [('native_direction', 'sell'), ('initial_raw', [-.5, 0., 0.])]:
            seeds, rows, _ = toy_population(); rows['A'][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                analysis.align_population(rows, seeds)

    def test_selector_copies_chosen_pure_expert_actual_reward(self):
        _, rows, choices = toy_population(); source = {p: rows[p][0] for p in c.NATIVE_POLICIES}
        result = analysis.compose_causal_selector(source, choices[0])
        self.assertEqual(result['source_policy'], 'F'); self.assertEqual(result['reward'], source['F']['reward'])
        self.assertNotEqual(result['reward'], np.mean([source[p]['reward'] for p in ('F', 'G', 'A')]))

    def test_oracle_uses_direction_offline_and_is_not_a_universal_bound(self):
        _, rows, _ = toy_population(); source = {p: rows[p][0] for p in c.NATIVE_POLICIES}
        self.assertEqual(analysis.compose_privileged_direction_oracle(source, 'buy')['source_policy'], 'F')
        self.assertEqual(analysis.compose_privileged_direction_oracle(source, 'sell')['source_policy'], 'A')
        self.assertNotIn('direction', inspect.signature(c.SelectorSession.begin).parameters)

    def test_choice_does_not_follow_reward_rank(self):
        _, rows, choices = toy_population(); source = {p: rows[p][0] for p in c.NATIVE_POLICIES}
        source['A']['reward'] = 99999.
        self.assertEqual(analysis.compose_causal_selector(source, choices[0])['source_policy'], 'F')

    def test_bootstrap_resamples_joint_policy_vectors(self):
        matrix = np.column_stack((np.arange(20.), np.arange(20.) + 2.))
        first = analysis.bootstrap_means(matrix, 100, 7); second = analysis.bootstrap_means(matrix, 100, 7)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first[:, 1] - first[:, 0], 2.)

    def test_paired_mean_win_loss_tie_and_tails(self):
        result = analysis.paired_statistics([1., -1., 0., 2.], np.array([.4, .5, .6]))
        self.assertEqual(result['mean'], .5); self.assertEqual(result['win_rate'], .5)
        self.assertEqual(result['loss_rate'], .25); self.assertEqual(result['tie_rate'], .25)
        self.assertEqual(result['worst5pct_mean'], -1.)

    def test_direction_balanced_mean_differs_from_case_mix(self):
        _, rows, choices = composed_toy()
        for policy in rows:
            rows[policy].pop(4)  # remove one BUY: native case mix is now2BUY/3SELL
        choices.pop(4)
        result = analysis.compute_statistics(rows, choices, toy_config())
        lookup = {(r['policy'], r['population']): r for r in result['regime']}
        expected = .5 * lookup['G', 'BUY']['mean'] + .5 * lookup['G', 'SELL']['mean']
        self.assertAlmostEqual(result['balanced']['G']['mean'], expected)
        self.assertEqual(result['BUY_episodes'], 2); self.assertEqual(result['SELL_episodes'], 3)
        self.assertNotAlmostEqual(result['balanced']['G']['mean'], result['performance']['G']['mean'])

    def test_misclassification_groups_and_contributions_sum(self):
        _, rows, choices = composed_toy(); result = analysis.compute_statistics(rows, choices, toy_config())
        self.assertEqual({r['group'] for r in result['outcomes']}, set(analysis.outcome_masks(['buy'], ['F'])))
        self.assertTrue(all(r['episodes'] == 1 for r in result['outcomes']))
        total = sum(r['contribution_to_overall_Selector_minus_G'] for r in result['outcomes'])
        expected = next(r['mean'] for r in result['paired'] if r['candidate'] == 'Selector' and r['reference'] == 'G' and r['population'] == 'ALL')
        self.assertAlmostEqual(total, expected)
        wrong_a = next(r for r in result['outcomes'] if r['group'] == 'wrong_A_on_BUY')
        self.assertLess(wrong_a['mean'], 0.)

    def test_headroom_zero_negative_uncertain_and_above_one(self):
        cfg = toy_config()
        for denominator, boot in [(0., np.zeros(100)), (-1., -np.ones(100)), (.1, np.linspace(-1., 1., 100))]:
            value = analysis.headroom(.2, denominator, np.full(100, .2), boot, cfg)
            self.assertFalse(value['interpretable']); self.assertIsNone(value['H'])
        value = analysis.headroom(2., 1., np.full(100, 2.), np.ones(100), cfg)
        self.assertEqual(value['H'], 2.)

    def test_offline_statistics_never_loads_native_models(self):
        _, rows, choices = composed_toy()
        with patch.object(c, 'load_native_provider', side_effect=AssertionError('No inference in analysis')):
            analysis.compute_statistics(rows, choices, toy_config())


class IntegritySeedAndEquivalenceTests(unittest.TestCase):
    def test_mutually_exclusive_cli_modes_cannot_chain_into_confirmation(self):
        with self.assertRaises(SystemExit):
            native.parse_args(['--preflight-only', '--run-confirmation'])
        args = native.parse_args(['--approve-seed-plan', '--approval-reference', 'synthetic review'])
        self.assertFalse(args.run_confirmation); self.assertFalse(args.smoke_equivalence)

    def test_causal_precommit_contains_choice_but_no_reward_or_direction(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d); cfg = {'synthetic_config': True}; choice = toy_classifier().decide(initial_observation(1.))
            native.precommit(owner, 500000000, choice, cfg)
            value = c.verify_precommit(owner, 500000000, toy_classifier(), cfg)
            self.assertTrue(value['committed_before_first_G_action'])
            self.assertNotIn('reward', value); self.assertNotIn('native_direction', value)

    def test_smoke_confirmation_full_capacities_disjoint(self):
        plan = c.proposed_plan(); self.assertEqual(len(plan['confirmation_seeds']), 512)
        self.assertFalse(set(plan['smoke_seeds']) & set(plan['confirmation_seeds']))
        self.assertEqual(plan['global_history'], 'unverified')
        with self.assertRaises(ValueError):
            c.proposed_plan(500000000, 500000001)

    def test_historical_final_reservations_cannot_execute(self):
        for start in (420000000, 450000000, 430000000, 440000000):
            with self.subTest(start=start), self.assertRaises(ValueError):
                c.proposed_plan(start, 510000000)
        with self.assertRaises(ValueError):
            c.seed_directory('final_test', 'G', 450000000)

    def test_seed_manifest_requires_explicit_user_approval(self):
        plan = c.proposed_plan()
        self.assertEqual(plan['status'], 'proposal_requires_explicit_user_approval')
        with self.assertRaises(ValueError):
            c.register_owner(c.OWNER, {}, plan, 'cpu', 1, '', False)

    def test_migrated_source_paths_do_not_exempt_native_or_run_artifacts(self):
        from regimemoe.common import paths

        destination = 'regimemoe/routing/static/strategic_router_phase4b.py'
        self.assertEqual(paths.source_path('strategic_router_phase4b.py'), paths.ROOT / destination)
        self.assertEqual(paths.project_path('D:/RegimeMoE-Exec/RLTE/' + destination), paths.ROOT / destination)
        self.assertTrue(paths.historical_dependency(destination))
        self.assertFalse(paths.historical_dependency('regime_market_runs/fixture/runner.py'))
        for protected in ('simulation/agents.py', 'regime_market_runs/fixture/checkpoint.pt',
                          'regime_market_runs/fixture/runner.py'):
            with self.subTest(protected=protected), self.assertRaisesRegex(ValueError, 'dependency changed'):
                paths.verify_recorded_files({protected: 'expected'}, lambda path: 'different')
        with self.assertRaises(ValueError):
            paths.project_path('../outside')

    def test_checksum_envelope_unwrapped_only_after_verification(self):
        value = {'spec': {'evaluation': 'frozen'}, 'rng': 2 ** 120 + 5}
        envelope = c.seal(value); self.assertNotEqual(envelope, value); self.assertEqual(c.unseal(envelope), value)
        envelope['spec']['evaluation'] = 'tampered'
        with self.assertRaisesRegex(ValueError, 'checksum'):
            c.unseal(envelope)

    def test_native_seed_receipt_roundtrip_and_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d); cfg, seed, receipt, attempt = make_seed_receipt(owner)
            _, row, _ = c.verify_seed_receipt(owner, 'confirmation', 'G', seed, cfg)
            self.assertEqual(row['reward'], 1.)
            (attempt / 'trajectory.json').write_text('{"tampered":true}')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                c.verify_seed_receipt(owner, 'confirmation', 'G', seed, cfg)

    def test_frozen_state_change_rejected_even_with_resealed_result(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d); cfg, seed, receipt, _ = make_seed_receipt(owner)
            receipt['frozen_after']['normalizer_state_sha256'] = 'f' * 64
            path = owner / c.seed_directory('confirmation', 'G', seed) / 'result.json'
            path.write_text(json.dumps(c.seal(receipt)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'state changed'):
                c.verify_seed_receipt(owner, 'confirmation', 'G', seed, cfg)

    def test_incomplete_policy_is_rejected_before_composition(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d); cfg = dict(identity={}, plan={'confirmation_seeds': list(range(500000000, 500000512))})
            c.write_json(owner / 'confirmation/G/complete.json', dict(config_sha256=c.fingerprint(cfg), policy='G',
                seeds=cfg['plan']['confirmation_seeds'], episodes=511, complete=False), sealed=True)
            with self.assertRaisesRegex(ValueError, 'Incomplete native policy'):
                c.verify_policy_receipt(owner, 'G', cfg)

    def test_equivalence_missing_or_failed_blocks_stitching(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d); cfg = {'plan': {'smoke_seeds': [510000000], 'confirmation_seeds': [500000000]}}
            with self.assertRaises(FileNotFoundError):
                c.verify_equivalence(owner, cfg)
            c.write_json(owner / 'equivalence_failure.json', {'passed': False})
            with self.assertRaisesRegex(ValueError, 'failure blocks'):
                c.verify_equivalence(owner, cfg)

    def test_reward_only_equality_does_not_hide_action_divergence(self):
        a = dict(initial_observation=[0.], choice={'expert': 'F'}, transitions=[{'action': [1., 0.]}], terminal={'reward': 1.})
        b = copy.deepcopy(a); b['transitions'][0]['action'] = [.5, .5]
        self.assertIsNotNone(c.first_difference(c.equality_signature(a), c.equality_signature(b)))

    def test_readonly_native_snapshot_consumes_no_rng_or_observation_calls(self):
        rng = np.random.default_rng(22)
        order = SimpleNamespace(agent_id='rl_agent', type='market', side='bid', time=0., volume=1)
        data = SimpleNamespace(orders=[order], time_stamps=[-1., 0.], bid_volumes=[np.array([2., 3.])])
        lob = SimpleNamespace(data=data, price_volume_map={'bid': {100: 2}, 'ask': {101: 3}},
            order_map={1: order}, order_map_by_agent={'rl_agent': {1}}, price_map={'bid': {100: [1]}, 'ask': {101: []}}, update_n=1)
        account = SimpleNamespace(volume=20, active_volume=0, cummulative_reward=0.)
        env = SimpleNamespace(lob=lob, agents={'noise_agent': SimpleNamespace(np_random=rng),
            'strategic_agent': SimpleNamespace(rng=np.random.default_rng(23)), 'rl_agent': account},
            execution_agent_id='rl_agent', pq=SimpleNamespace(queue=[(15., -1, 'observation_agent')]))
        env.get_observation = lambda: (_ for _ in ()).throw(AssertionError('Extra observation call'))
        state = copy.deepcopy(rng.bit_generator.state); before = data.bid_volumes[0].copy()
        first = native.native_snapshot(env); second = native.native_snapshot(env)
        self.assertEqual(first, second); self.assertEqual(state, rng.bit_generator.state)
        self.assertEqual(first['rng_streams'], ['noise_agent.np_random', 'strategic_agent.rng'])
        np.testing.assert_array_equal(before, data.bid_volumes[0])

    def test_output_overwrite_and_cross_owner_paths_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); target = root / 'new.json'; c.write_json(target, {'a': 1})
            with self.assertRaises(FileExistsError):
                c.write_json(target, {'a': 2})
            self.assertEqual(c.read_json(target), {'a': 1})
            with self.assertRaises(ValueError):
                c.inside(root, '../old_checkpoint.pt')

    def test_deterministic_report_and_no_historical_reward_substitution(self):
        _, rows, choices = composed_toy(); cfg = toy_config(); result = analysis.compute_statistics(rows, choices, cfg)
        first = analysis.markdown_report(result, cfg, {}); second = analysis.markdown_report(result, cfg, {})
        self.assertEqual(first, second); self.assertIn('Matched policy comparison', first)
        self.assertNotIn('1.168164', first)

    def test_no_confirmation_tuning_or_simulator_import_in_offline_module(self):
        tree = ast.parse(inspect.getsource(analysis))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or '')
        self.assertFalse([n for n in imports if n.startswith(('torch', 'sklearn', 'simulation', 'optimize_', 'evaluate_strategic'))])
        self.assertNotIn('.fit(', inspect.getsource(analysis))

    @unittest.skipUnless(os.environ.get('PHASE4B_INPUT_PREFLIGHT') == '1', 'Optional input hashes only; no native inference.')
    def test_actual_frozen_input_receipts_opt_in(self):
        inputs = c.load_static_inputs(); model = c.read_json(c.PHASE4A / 'classifier_development_only.json')['models']['logistic_3']
        self.assertEqual(list(inputs['classifier'].coefficient), model['coefficient'])
        inputs['ledger'].unchanged()

    @unittest.skipUnless(os.environ.get('PHASE4B_NATIVE_INTEGRATION') == '1', 'Explicitly authorized native smoke only; never default unit workload.')
    def test_actual_native_equivalence_opt_in(self):
        owner = Path(os.environ['PHASE4B_APPROVED_OWNER']); inputs = c.load_static_inputs()
        cfg, _ = c.verify_owner(owner, inputs)
        with c.OwnerLock(owner):
            provider = c.load_native_provider(cfg)
            native.run_smoke(owner, cfg, inputs, provider, resume=True)


if __name__ == '__main__':
    unittest.main()
