"""Synthetic Phase4A tests. Authored only; execution is explicitly user-owned.

No simulator, frozen-expert inference, BO or new market data. The optional
artifact preflight is enabled only by PHASE4A_RUN_ARTIFACT_PREFLIGHT=1.
"""
from __future__ import annotations

import ast
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.classification import analyze_strategic_router_phase4a as study


def moments():
    return study.FrozenMoments((.10, .20, .30), (1., 2., 3.))


def native_fixture():
    episodes = {}; decisions = []
    for i, seed in enumerate(study.expected_seeds(study.DEV)):
        direction = 'buy' if i % 2 else 'sell'
        raw = [float(2 * (i % 2) - 1) * .5, float(i % 3) * .5, 0.]
        episodes[seed] = {'native_direction': direction}
        decisions.append(dict(seed=str(seed), time='0.0', native_direction=direction,
            inventory_before='20.0', raw_signals=json.dumps(raw),
            normalized_signals=json.dumps(moments().normalize(raw).tolist()),
            reward='PRIVATE_DO_NOT_PARSE', action='PRIVATE_DO_NOT_PARSE'))
    return episodes, decisions


def development_rows(n=60):
    rng = np.random.default_rng(125)
    y = np.arange(n) % 2
    x = np.column_stack((2 * y - 1 + rng.normal(0, .4, n),
                         .8 * (2 * y - 1) + rng.normal(0, .5, n), np.full(n, -.5)))
    return [dict(seed=430000000 + i, population=study.DEV, source='synthetic_trial0',
        native_direction='buy' if y[i] else 'sell', y=int(y[i]), raw_signals=[float(x[i, 0]), float(x[i, 1]), 0.],
        normalized_signals=x[i].tolist(), initial_time=0., provenance_reference='synthetic') for i in range(n)]


def diagnostic_rows(rows):
    result = copy.deepcopy(rows)
    for i, row in enumerate(result):
        row.update(seed=440000000 + i, population=study.DIAGNOSTIC, source='synthetic_selected_R2')
    return result


def phase3_attempt_fixture(kind='r2_bo_validation_result', control='G', attempt_number=0):
    """Writer-shaped fixture: proposal.json is sealed; embedded spec is not."""
    neutral = [0.] * 8 + [1.]
    r1 = [0.] * 3 + [.5] * 6
    config = dict(schema='strategic_r2_independent_scoring_total_v1', n_initial=16,
        parameter_spec=dict(lower=[-4.] * 2 + [-3.] * 6 + [.25],
            upper=[4.] * 2 + [3.] * 6 + [3.], neutral=neutral),
        frozen_identity={'normalizer_file_sha256': '1' * 64, 'experts': {'generalist': {'file_sha256': '2' * 64}}},
        r1_reference={'selected_trial': 64, 'selected_checkpoint_sha256': '3' * 64},
        r1_reference_parameters=dict(requested_parameters=r1, applied_parameters=r1))
    evaluation = dict(policy='R2_candidate', schema=config['schema'], requested_parameters=neutral, applied_parameters=neutral)
    if kind == 'r2_bo_validation_result':
        descriptor = dict(kind=kind, role='bo_validation', trial=0, manifest_sha256='4' * 64,
                          previous_result_sha256=study.fingerprint(config))
        result_ref = 'trials/trial_0000/result.json'
    elif kind == 'r2_confirmation_result':
        descriptor = dict(kind=kind, role='bo_confirmation', rank=0, trial=71, manifest_sha256='5' * 64)
        result_ref = 'confirmation/rank_00/result.json'
    else:
        descriptor = dict(kind=kind, role='bo_confirmation', control=control, manifest_sha256='5' * 64)
        result_ref = f'controls/{control}/result.json'
        if control == 'G':
            evaluation = dict(policy=control, schema='frozen_selected_generalist', requested_parameters=None, applied_parameters=None)
        elif control == 'R1_optimized':
            evaluation = dict(policy=control, schema='strategic_r1_total_v1', **copy.deepcopy(config['r1_reference_parameters']))
        else:
            evaluation = dict(evaluation, policy=control)
    # Python JSON preserves these integers exactly; no float coercion of PCG state.
    rng = dict(bit_generator='PCG64', state={'state': 2 ** 120 + 12345, 'inc': 2 ** 121 + 7}, has_uint32=0, uinteger=0)
    proposal = dict(evaluation=copy.deepcopy(evaluation), origin='neutral_reference',
        bo_rng_before=copy.deepcopy(rng), bo_rng_after=copy.deepcopy(rng), fitted_gp=None, gp_warnings=[])
    if kind != 'r2_bo_validation_result':
        proposal = None
    spec = dict(descriptor=copy.deepcopy(descriptor), config_sha256=study.fingerprint(config),
        frozen_identity=copy.deepcopy(config['frozen_identity']), r1_reference=copy.deepcopy(config['r1_reference']),
        evaluation=copy.deepcopy(evaluation), proposal=copy.deepcopy(proposal))
    envelope = dict(copy.deepcopy(spec), payload_sha256=study.fingerprint(spec))
    record = dict(copy.deepcopy(descriptor), config_sha256=study.fingerprint(config),
        frozen_identity=copy.deepcopy(config['frozen_identity']), r1_reference=copy.deepcopy(config['r1_reference']),
        evaluation=copy.deepcopy(evaluation), attempt_spec=copy.deepcopy(spec))
    if proposal is not None:
        record['proposal'] = copy.deepcopy(proposal)
    directory = Path(result_ref).parent.as_posix() + f'/attempt_{attempt_number:04d}'
    for key, name in study.RESULT_FILES.items():
        record[key] = directory + '/' + name
    return config, descriptor, record, envelope, result_ref


def reseal_attempt(payload):
    return dict(copy.deepcopy(payload), payload_sha256=study.fingerprint(payload))


class Phase3AttemptMetadataTests(unittest.TestCase):
    def test_valid_phase3_attempt_payload_matches_embedded_spec(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        payload = study.verify_phase3_attempt(envelope, record, config, expected, relative)
        self.assertEqual(payload, record['attempt_spec'])
        self.assertNotIn('payload_sha256', payload)
        self.assertIn('payload_sha256', envelope)  # verifier must not mutate the file representation

    def test_exact_reported_mismatch_is_only_verified_envelope_checksum(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        self.assertNotEqual(envelope, record['attempt_spec'])  # former Phase4A comparison always failed
        self.assertEqual(set(envelope) - set(record['attempt_spec']), {'payload_sha256'})
        self.assertEqual(envelope['evaluation'], record['evaluation'])
        study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_changed_envelope_requires_valid_checksum_before_comparison(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        envelope['evaluation']['requested_parameters'][0] = 1.
        with self.assertRaisesRegex(ValueError, 'Payload checksum mismatch'):
            study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_resealed_but_different_attempt_payload_rejected(self):
        config, expected, record, _, relative = phase3_attempt_fixture()
        changed = copy.deepcopy(record['attempt_spec']); changed['evaluation']['requested_parameters'][0] = 1.
        with self.assertRaisesRegex(ValueError, 'differs from embedded'):
            study.verify_phase3_attempt(reseal_attempt(changed), record, config, expected, relative)

    def test_tampered_committed_evaluation_rejected(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        record['evaluation']['applied_parameters'][0] = 1.
        with self.assertRaisesRegex(ValueError, 'evaluation differs'):
            study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_trial_identifier_cannot_change_even_in_both_metadata_copies(self):
        config, expected, record, _, relative = phase3_attempt_fixture()
        record['trial'] = 1; record['attempt_spec']['descriptor']['trial'] = 1
        with self.assertRaisesRegex(ValueError, 'trial/role/seed descriptor'):
            study.verify_phase3_attempt(reseal_attempt(record['attempt_spec']), record, config, expected, relative)

    def test_result_path_trial_identifier_must_match_descriptor(self):
        config, expected, record, envelope, _ = phase3_attempt_fixture()
        with self.assertRaisesRegex(ValueError, 'identifier differs from result path'):
            study.verify_phase3_attempt(envelope, record, config, expected, 'trials/trial_0001/result.json')

    def test_artifacts_cannot_mix_attempt_identifiers(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        record['decisions_csv'] = record['decisions_csv'].replace('attempt_0000', 'attempt_0001')
        with self.assertRaisesRegex(ValueError, 'mix different attempt identifiers'):
            study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_valid_retry_attempt_identifier_is_not_forced_to_zero(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture(attempt_number=1)
        study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_modified_proposal_or_rng_identity_rejected(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        record['proposal']['bo_rng_after']['state']['state'] += 1
        with self.assertRaisesRegex(ValueError, 'proposal identity'):
            study.verify_phase3_attempt(envelope, record, config, expected, relative)

    def test_seed_manifest_or_previous_commit_cannot_be_changed(self):
        for key in ('manifest_sha256', 'previous_result_sha256'):
            config, expected, record, _, relative = phase3_attempt_fixture()
            record[key] = '6' * 64; record['attempt_spec']['descriptor'][key] = '6' * 64
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'trial/role/seed descriptor'):
                study.verify_phase3_attempt(reseal_attempt(record['attempt_spec']), record, config, expected, relative)

    def test_each_required_attempt_field_is_mandatory(self):
        for key in ('descriptor', 'config_sha256', 'frozen_identity', 'r1_reference', 'evaluation', 'proposal'):
            config, expected, record, _, relative = phase3_attempt_fixture()
            del record['attempt_spec'][key]
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'Missing or unknown'):
                study.verify_phase3_attempt(reseal_attempt(record['attempt_spec']), record, config, expected, relative)

    def test_unknown_payload_fields_are_not_silently_dropped(self):
        config, expected, record, _, relative = phase3_attempt_fixture()
        record['attempt_spec']['attempt_id'] = 0  # not a field in the authoritative writer schema
        with self.assertRaisesRegex(ValueError, 'unknown Phase3 attempt fields'):
            study.verify_phase3_attempt(reseal_attempt(record['attempt_spec']), record, config, expected, relative)

    def test_missing_evaluation_and_proposal_fields_rejected(self):
        for section, key in [('evaluation', 'applied_parameters'), ('proposal', 'bo_rng_after')]:
            config, expected, record, _, relative = phase3_attempt_fixture()
            del record['attempt_spec'][section][key]
            record[section] = copy.deepcopy(record['attempt_spec'][section])
            if section == 'evaluation':
                record['proposal']['evaluation'] = copy.deepcopy(record['evaluation'])
                record['attempt_spec']['proposal']['evaluation'] = copy.deepcopy(record['evaluation'])
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, 'Missing or unknown'):
                study.verify_phase3_attempt(reseal_attempt(record['attempt_spec']), record, config, expected, relative)

    def test_authoritative_serialization_roundtrip_keeps_128bit_rng_integers(self):
        config, expected, record, envelope, relative = phase3_attempt_fixture()
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'proposal.json'; result = Path(directory) / 'result.json'
            p.write_text(json.dumps(envelope), encoding='utf-8')
            result.write_text(json.dumps(reseal_attempt(record)), encoding='utf-8')
            ledger = study.ReadLedger(); raw = ledger.json(p, sealed=True); saved = ledger.json(result, sealed=True)
            self.assertIn('payload_sha256', raw); self.assertIn('payload_sha256', saved)
            self.assertNotIn('payload_sha256', saved['attempt_spec'])
            self.assertEqual(raw['proposal']['bo_rng_before']['state']['state'], 2 ** 120 + 12345)
            study.verify_phase3_attempt(raw, saved, config, expected, relative)
            ledger.unchanged()

    def test_confirmation_and_all_control_metadata_follow_writer_contract(self):
        variants = [('r2_confirmation_result', 'G'), ('r2_confirmation_control', 'G'),
                    ('r2_confirmation_control', 'R1_optimized'), ('r2_confirmation_control', 'R2_neutral')]
        for kind, control in variants:
            with self.subTest(kind=kind, control=control):
                config, expected, record, envelope, relative = phase3_attempt_fixture(kind=kind, control=control)
                self.assertIsNone(envelope['proposal']); self.assertNotIn('proposal', record)
                study.verify_phase3_attempt(envelope, record, config, expected, relative)


class SignalAndDatasetTests(unittest.TestCase):
    def test_native_feature_order_scaling_and_no_mutation(self):
        observation = np.zeros((2, 67), dtype=np.float32)
        observation[:, 63] = [.25, -.75]
        observation[:, 66] = [.15, -.2]
        observation[:, 3] = [0., .3]
        observation[1, 0] = .1  # second synthetic state is not a reset state
        before = observation.copy()
        actual = study.extract_observation(observation)
        np.testing.assert_allclose(actual, [[.25, 1.5, 0.], [-.75, -2., 3.]])
        np.testing.assert_array_equal(observation, before)
        actual[0, 0] = 99
        np.testing.assert_array_equal(observation, before)

    def test_frozen_moments_reuse_and_nonzero_normalized_C0(self):
        normal = moments(); before = (normal.mean, normal.std, normal.signs)
        result = normal.normalize([0., 0., 0.])
        np.testing.assert_allclose(result, [-.1, -.1, -.1], atol=1e-7)
        self.assertEqual(before, (normal.mean, normal.std, normal.signs))
        with self.assertRaises(Exception):
            normal.mean = (0., 0., 0.)

    def test_one_initial_record_per_seed_sorted_exactly(self):
        episodes, decisions = native_fixture()
        result = study.initial_samples(reversed(decisions), episodes, moments(), study.DEV, 'synthetic')
        self.assertEqual([v['seed'] for v in result], study.expected_seeds(study.DEV))
        self.assertEqual(len(result), 256)
        self.assertNotIn('reward', result[0]); self.assertNotIn('action', result[0])

    def test_duplicate_initial_seed_rejected(self):
        episodes, decisions = native_fixture()
        with self.assertRaisesRegex(ValueError, 'Duplicate t=0'):
            study.initial_samples(decisions + [decisions[0]], episodes, moments(), study.DEV, 'synthetic')

    def test_missing_initial_never_replaced_with_future(self):
        episodes, decisions = native_fixture(); decisions[0]['time'] = '15.0'
        with self.assertRaisesRegex(ValueError, 'Missing t=0'):
            study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')

    def test_wrong_direction_and_nonfinite_features_rejected(self):
        for field, value in [('native_direction', 'not_a_native_label'),
                             ('raw_signals', '[NaN, 0, 0]'), ('normalized_signals', '[0, Infinity, 0]')]:
            episodes, decisions = native_fixture(); decisions[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')

    def test_incorrect_units_or_normalizer_rejected(self):
        episodes, decisions = native_fixture(); decisions[0]['normalized_signals'] = '[0, 0, 0]'
        with self.assertRaisesRegex(ValueError, 'scaling or frozen normalizer'):
            study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')

    def test_raw_reset_cumulative_must_be_zero(self):
        episodes, decisions = native_fixture(); decisions[0]['raw_signals'] = '[0, 0, 1]'
        with self.assertRaisesRegex(ValueError, 'cumulative scaling'):
            study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')

    def test_future_features_reward_and_actions_not_parsed(self):
        episodes, decisions = native_fixture()
        future = dict(decisions[0], time='15.0', raw_signals='DO_NOT_PARSE_FUTURE', normalized_signals='DO_NOT_PARSE_FUTURE')
        result = study.initial_samples(decisions + [future], episodes, moments(), study.DEV, 'synthetic')
        reference = study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')
        self.assertEqual(result, reference)

    def test_initial_inventory_guard(self):
        episodes, decisions = native_fixture(); decisions[0]['inventory_before'] = '19'
        with self.assertRaisesRegex(ValueError, 'pre-action'):
            study.initial_samples(decisions, episodes, moments(), study.DEV, 'synthetic')

    def test_exact_seed_join_ignores_row_position_and_rejects_mismatch(self):
        rows = development_rows()
        self.assertEqual(study.compare_initial(rows, list(reversed(rows))), 0.)
        other = copy.deepcopy(rows); other[0]['native_direction'] = 'buy'
        with self.assertRaisesRegex(ValueError, 'direction mismatch'):
            study.compare_initial(rows, other)
        other = copy.deepcopy(rows); other[0]['raw_signals'][0] += .1
        with self.assertRaisesRegex(ValueError, 'Policy-dependent'):
            study.compare_initial(rows, other)

    def test_reward_and_label_cannot_be_added_as_fourth_feature(self):
        rows = development_rows(); reference = study.dataset_arrays(rows)[0].copy()
        for row in rows:
            row.update(reward=1e9 * row['y'], future_return=99, action=[1.] * 7)
        np.testing.assert_array_equal(study.dataset_arrays(rows)[0], reference)
        with self.assertRaisesRegex(ValueError, 'three finite'):
            study.fit_classifier(np.zeros((60, 4)), np.arange(60) % 2, 'logistic_3', 0)

    def test_development_and_secondary_roles_isolated(self):
        rows = diagnostic_rows(development_rows())
        with self.assertRaisesRegex(ValueError, 'Only development'):
            study.fit_development(rows)
        rows[0].update(seed=450000000, population=study.DEV)
        with self.assertRaisesRegex(ValueError, 'final-test seed'):
            study.dataset_arrays(rows)

    def test_final_seed_role_and_paths_fail_closed(self):
        with self.assertRaises(ValueError):
            study.expected_seeds('final_test_reserved')
        with self.assertRaises(ValueError):
            study.validate_seed_population(list(range(450000000, 450000256)), study.DEV)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'escapes'):
                study.inside(Path(d), '../elsewhere/episodes.csv')


class ClassificationTests(unittest.TestCase):
    def test_seed_safe_stratified_folds_complete_and_reproducible(self):
        rows = development_rows(); _, y, seeds = study.dataset_arrays(rows)
        fold, indices = study.make_folds(seeds, y, 12)
        repeated, _ = study.make_folds(seeds, y, 12)
        np.testing.assert_array_equal(fold, repeated)
        seen = []
        for train, heldout in indices:
            self.assertFalse(set(seeds[train]) & set(seeds[heldout]))
            seen.extend(seeds[heldout].tolist())
            self.assertEqual(set(y[heldout]), {0, 1})
        self.assertEqual(sorted(seen), seeds.tolist())
        with self.assertRaisesRegex(ValueError, 'unique episode'):
            study.make_folds(np.r_[seeds[:-1], seeds[0]], y)

    def test_deterministic_logistic_training_and_probability_bounds(self):
        x, y, _ = study.dataset_arrays(development_rows())
        first = study.fit_classifier(x, y, 'logistic_3', 11)
        second = study.fit_classifier(x, y, 'logistic_3', 11)
        self.assertEqual(first, second)
        json.dumps(first, allow_nan=False)  # the auditable model artifact must be JSON-safe
        p = study.predict_probability(first, x)
        self.assertTrue(np.isfinite(p).all()); self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertEqual(first['fit_population'], study.DEV)

    def test_constant_cumulative_baseline_is_training_prior(self):
        x, y, _ = study.dataset_arrays(development_rows())
        model = study.fit_classifier(x, y, 'cumulative_only', 3)
        self.assertTrue(model['constant_prior_fallback'])
        self.assertEqual(model['orientation'], ['uninformative'] * 3)
        np.testing.assert_allclose(study.predict_probability(model, x), np.full(len(y), y.mean()))

    def test_single_signal_orientation_is_learned_only_from_training(self):
        x, y, _ = study.dataset_arrays(development_rows()); x[:, 0] *= -1
        model = study.fit_classifier(x, y, 'mof_only', 2)
        self.assertLess(model['coefficient'][0], 0)
        self.assertEqual(model['coefficient'][1:], [0., 0.])

    def test_oof_completeness_and_no_confirmation_fit_feedback(self):
        rows = development_rows(); fitted = study.fit_development(rows, 8)
        for p in fitted['oof'].values():
            self.assertEqual(len(p), len(rows)); self.assertTrue(np.isfinite(p).all())
        self.assertEqual(len(fitted['fold_models']), 25)
        before = study.fingerprint(fitted['models']); secondary = diagnostic_rows(rows)
        with patch.object(study, 'fit_classifier', side_effect=AssertionError('Secondary must never fit')):
            first = study.predict_secondary(fitted, secondary)
            for row in secondary:
                row['y'] = 1 - row['y']; row['native_direction'] = 'buy' if row['y'] else 'sell'
            second = study.predict_secondary(fitted, secondary)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(study.fingerprint(fitted['models']), before)

    def test_full_analysis_freezes_models_and_thresholds_before_secondary_labels(self):
        rows = development_rows(); fitted = study.fit_development(rows, 8)
        secondary = diagnostic_rows(rows)
        context = {'datasets': {study.DEV: rows, study.DIAGNOSTIC: secondary}}
        args = study.parse_args(['--analyze', '--bootstrap-replicates', '100'])
        with patch.object(study, 'fit_development', return_value=copy.deepcopy(fitted)) as fit, \
             patch.object(study, 'bootstrap_metrics', return_value={}), \
             patch.object(study, 'bootstrap_selective', return_value={}), patch('builtins.print'):
            first = study.analyze(context, args)
            self.assertEqual(fit.call_args.args[0], rows)
        for row in secondary:
            row['y'] = 1 - row['y']; row['native_direction'] = 'buy' if row['y'] else 'sell'
        with patch.object(study, 'fit_development', return_value=copy.deepcopy(fitted)) as fit, \
             patch.object(study, 'bootstrap_metrics', return_value={}), \
             patch.object(study, 'bootstrap_selective', return_value={}), patch('builtins.print'):
            second = study.analyze(context, args)
            self.assertEqual(fit.call_args.args[0], rows)
        self.assertEqual(first['setting'], second['setting'])
        self.assertEqual(first['fitted']['models'], second['fitted']['models'])
        self.assertEqual(first['threshold_grid'], second['threshold_grid'])


class MetricsTests(unittest.TestCase):
    def test_confusion_precision_recall_and_BUY_to_SELL_denominator(self):
        m = study.binary_metrics([1, 1, 0, 0], [.9, .2, .6, .1])
        self.assertEqual(m['confusion_matrix_BUY_SELL'], [[1, 1], [1, 1]])
        self.assertEqual(m['buy_to_sell_error'], .5)
        self.assertEqual(m['buy_episodes'], 2)
        self.assertEqual(m['balanced_accuracy'], .5)
        self.assertAlmostEqual(m['roc_auc'], .75)
        self.assertAlmostEqual(m['pr_auc_buy'], 5 / 6)

    def test_tied_auc_and_average_precision_match_sklearn(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        y = np.array([1, 0, 1, 0, 1, 0]); p = np.array([.8, .8, .5, .5, .2, .2])
        m = study.binary_metrics(y, p)
        self.assertAlmostEqual(m['roc_auc'], roc_auc_score(y, p))
        self.assertAlmostEqual(m['pr_auc_buy'], average_precision_score(y, p))
        self.assertAlmostEqual(m['pr_auc_sell'], average_precision_score(1 - y, 1 - p))

    def test_calibration_fixed_bins_handle_zero_one_and_empty_bins(self):
        y = np.array([0, 1, 1, 0]); p = np.array([0., 1., .8, .2])
        bins = study.calibration_bins(y, p, intervals=True)
        self.assertEqual(sum(r['count'] for r in bins), 4)
        self.assertEqual(bins[-1]['count'], 1)
        self.assertTrue(any(r['mean_probability'] is None for r in bins))
        self.assertGreaterEqual(study.binary_metrics(y, p)['ece'], 0.)

    def test_zero_error_exact_interval_does_not_claim_zero_risk(self):
        interval = study.binomial_interval(0, 125)
        self.assertEqual(interval[0], 0.); self.assertGreater(interval[1], 0.)
        self.assertIsNone(study.binomial_interval(0, 0))

    def test_bootstrap_reproducibility_and_pair_preservation(self):
        y = np.array([0, 1] * 10); p = np.where(y == 1, .9, .1)
        a = study.bootstrap_metrics(y, p, replicates=100, seed=37)
        b = study.bootstrap_metrics(y, p, replicates=100, seed=37)
        self.assertEqual(a, b)
        self.assertEqual(a['accuracy']['lower'], 1.)
        self.assertEqual(a['accuracy']['upper'], 1.)

    def test_empty_population_and_invalid_labels_fail(self):
        for y, p in [([], []), ([1, 0], [.5, np.nan]), ([1, .5], [.5, .4])]:
            with self.subTest(y=y), self.assertRaises(ValueError):
                study.binary_metrics(y, p)

    def test_undefined_precision_not_reported_as_perfect(self):
        result = study.binary_metrics([0, 1], [.2, .2])
        self.assertIsNone(result['buy_precision'])
        self.assertEqual(result['buy_to_sell_error'], 1.)


class SelectiveTests(unittest.TestCase):
    def test_threshold_order_and_G_abstention(self):
        result = study.select_assignments(np.array([.01, .25, .6, .95]), .1, .9)
        self.assertEqual(result.tolist(), ['A', 'G', 'G', 'F'])
        for ta, tf in [(.5, .5), (.8, .1), (-.1, .9), (.1, 1.1)]:
            with self.assertRaises(ValueError):
                study.select_assignments([.5], ta, tf)

    def test_false_A_denominators_and_zero_A_coverage(self):
        m = study.selective_metrics([1, 1, 0, 0], ['A', 'G', 'A', 'F'])
        self.assertEqual(m['a_false_activation_on_buy'], .5)
        self.assertEqual(m['a_conditional_wrong_regime'], .5)
        self.assertEqual(m['confusion_BUY_SELL_by_F_G_A'], [[0, 1, 1], [1, 0, 1]])
        no_a = study.selective_metrics([1, 0], ['G', 'F'])
        self.assertTrue(no_a['A_zero_coverage'])
        self.assertIsNone(no_a['a_conditional_wrong_regime'])
        self.assertGreater(no_a['A_on_BUY_CI95'][1], 0)

    def test_threshold_selection_development_only_deterministic(self):
        y = np.array([1] * 100 + [0] * 100); p = np.where(y == 1, .99, .01)
        first, grid = study.select_thresholds(y, p)
        second, _ = study.select_thresholds(y, p)
        self.assertEqual(first, second); self.assertEqual(first['selected_on'], study.DEV)
        self.assertEqual(len(grid), len(study.TA_GRID) * len(study.TF_GRID))
        self.assertEqual(first['mode'], 'selective')
        self.assertTrue(all(row['population'] == study.DEV for row in grid))
        choice = study.selector_for(first, p)
        self.assertEqual(study.selective_metrics(y, choice)['correct_target_coverage'], 1.)

    def test_no_feasible_threshold_returns_G_and_reports_A_limitation(self):
        setting, _ = study.select_thresholds([1, 0] * 10, np.full(20, .9))
        self.assertEqual(setting['mode'], 'always_G_no_feasible_pair')
        result = study.selective_metrics([1, 0] * 10, study.selector_for(setting, np.full(20, .9)))
        self.assertEqual(result['coverage'], 0.)
        self.assertTrue(result['A_zero_coverage'])

    def test_selection_never_calls_secondary_or_economic_cost(self):
        source = Path(study.__file__).read_text(encoding='utf-8')
        tree = ast.parse(source)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'select_thresholds')
        names = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        self.assertNotIn('DIAGNOSTIC', names)
        self.assertNotIn('historical_proxy_costs', names)
        self.assertNotIn('reward', names)


class IntegrityAndSafetyTests(unittest.TestCase):
    def test_feature_schema_rejects_reordering_and_wrong_price_units(self):
        schema = dict(schema='strategic_r1_total_v1', observation_dim=67, drop_feature=None,
            ordered_signal_names=list(study.FEATURES), signs=[1., 1., 1.], std_floor=1e-6,
            privileged_inputs=[], future_inputs=[], features=[dict(observation_index=i, multiplier=m, units=u)
                for i, m, u in study.FEATURE_CONTRACT])
        study.validate_schema(schema)
        reordered = copy.deepcopy(schema); reordered['ordered_signal_names'].reverse()
        with self.assertRaisesRegex(ValueError, 'ordering'):
            study.validate_schema(reordered)
        wrong = copy.deepcopy(schema); wrong['features'][1]['multiplier'] = 1.
        with self.assertRaisesRegex(ValueError, 'units or scaling'):
            study.validate_schema(wrong)

    def test_checksum_tampering_and_changed_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'artifact.json'; core = {'source': 'synthetic', 'value': 3}
            p.write_text(json.dumps(dict(core, payload_sha256=study.fingerprint(core))), encoding='utf-8')
            ledger = study.ReadLedger(); self.assertEqual(ledger.json(p, sealed=True)['value'], 3)
            p.write_text('{"source":"tampered"}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Protected input changed'):
                ledger.unchanged()
            with self.assertRaisesRegex(ValueError, 'Payload checksum'):
                study.ReadLedger().json(p, sealed=True)

    def test_output_directory_and_exclusive_writes_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); old = root / 'sealed'; old.mkdir(); marker = old / 'checkpoint.pt'; marker.write_bytes(b'old')
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                study.validate_output_path(old / 'nested', [old])
            with self.assertRaisesRegex(ValueError, 'exists'):
                study.validate_output_path(old, [old])
            target = study.validate_output_path(root / 'new', [old]); self.assertFalse(target.exists())
            target.mkdir(); file = target / 'new.json'; study.write_json(file, {'a': 1})
            with self.assertRaises(FileExistsError):
                study.write_json(file, {'a': 2})
            self.assertEqual(marker.read_bytes(), b'old')
            self.assertEqual(json.loads(file.read_text())['a'], 1)

    def test_analysis_module_has_no_simulator_BO_or_project_entrypoint_imports(self):
        source = Path(study.__file__).read_text(encoding='utf-8'); tree = ast.parse(source)
        imports = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports.extend(a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                imports.append(n.module or '')
        forbidden = ('simulation', 'strategic_router_r1', 'strategic_router_r2', 'optimize_',
                     'train_', 'MOE', 'subprocess', 'sklearn.gaussian_process')
        self.assertFalse([name for name in imports if name.startswith(forbidden)])
        self.assertNotIn('importlib.import_module(', source)
        self.assertNotIn('torch.inference_mode(', source)
        self.assertNotIn('get_observation(', source)

    def test_only_normalizer_tensors_may_be_deserialized_on_cpu(self):
        tree = ast.parse(Path(study.__file__).read_text(encoding='utf-8'))
        loads = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch' and n.func.attr == 'load']
        self.assertEqual(len(loads), 1)
        kwargs = {n.arg: ast.literal_eval(n.value) for n in loads[0].keywords}
        self.assertEqual(kwargs, {'map_location': 'cpu', 'weights_only': True})

    @unittest.skipUnless(os.environ.get('PHASE4A_RUN_ARTIFACT_PREFLIGHT') == '1', 'Optional read-only actual-artifact preflight; no classifier fit.')
    def test_actual_saved_artifact_schema_when_user_explicitly_requests(self):
        context = study.verify_artifacts(study.DEFAULT_PHASE3, study.DEFAULT_PHASE1)
        self.assertEqual(context['checks']['development_unique_samples'], 256)
        self.assertEqual(context['checks']['secondary_unique_samples'], 512)
        context['ledger'].unchanged()


if __name__ == '__main__':
    unittest.main()
