"""Opt-in training-side calibration and supervised Logistic Regression60 only.

No RL weights are updated. Research defaults: 1024 independent frozen-G60
calibration episodes/all valid decisions; 256 development episodes/5-fold OOF;
512 independent secondary diagnostic episodes. Fixed operating point A<=.20,
F>=.60 is inherited from Strategic20 Phase4B, never selected on these data.

Examples (WSL r l t e Python, run from RLTE):
  python -B -m experiments.classification.train_strategic60_causal_selector --self-test
  python -B -m experiments.classification.train_strategic60_causal_selector --preflight-only --device cuda --workers 8
  python -u -B -m experiments.classification.train_strategic60_causal_selector --fit-classifier --device cuda --workers 8
  python -u -B -m experiments.classification.train_strategic60_causal_selector --check-pipeline --fit-classifier --device cpu --workers 1

--stop-after-episodes is operational; --resume verifies completed receipts and
replays only uncommitted attempts, preserving them. Source/config/device/worker
changes require a new versioned owner AND freshly audited seed reservations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from regimemoe.routing.static import strategic60_selector_common as c


def calibration(owner, config, trajectories, provider):
    require = c.require
    seeds = c.role_seeds(config, 'calibration')
    require([t['descriptor']['seed'] for t in trajectories] == seeds, 'Calibration omitted/duplicated seeds.')
    moments = c.StreamingMoments()
    raw_batches = []
    for trajectory in trajectories:
        raw = np.asarray([r['raw'] for r in trajectory['transitions']], dtype=np.float32)
        require(len(raw) == len(trajectory['transitions']) and all(r['inventory_before'] > 0 for r in trajectory['transitions']),
                'Terminal padding/invalid calibration decisions.')
        moments.update(raw)
        raw_batches.append(raw.astype(np.float64))
    direct = np.concatenate(raw_batches)
    np.testing.assert_allclose(moments.mean, direct.mean(0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(moments.m2 / moments.count), direct.std(0, ddof=0), rtol=1e-12, atol=1e-12)
    record = dict(schema=c.SCHEMA, signal_schema=c.signal_schema(), config_sha256=c.fingerprint(config),
        statistics=moments.statistics(), population=dict(role='calibration', episodes=len(seeds), policy=provider.identity['G'],
            filtering='none; all valid pre-termination decisions', seeds=seeds, deterministic=True,
            original_G400_moments_reconstructed=False, direction_or_reward_used=False),
        native_data_sha256=[c.sha(c.trajectory_directory(owner, 'calibration', 'G', s) / 'result.json') for s in seeds])
    c.write_json(owner / 'normalizer.json', record, same=True)
    c.write_json(owner / 'calibration_statistics.json', dict(statistics=record['statistics'], episodes=len(seeds),
        decisions=len(direct), streaming_mean_error=float(np.max(np.abs(moments.mean - direct.mean(0)))),
        streaming_std_error=float(np.max(np.abs(np.sqrt(moments.m2 / moments.count) - direct.std(0, ddof=0))))), same=True)
    return c.normalizer_from_statistics(record['statistics'], c.sha(owner / 'normalizer.json'))


def dataset(trajectories, config, role, normalizer):
    expected = c.role_seeds(config, role)
    c.require([t['descriptor']['seed'] for t in trajectories] == expected and len(set(expected)) == len(expected),
              'Dataset seed coverage/uniqueness mismatch.')
    population = c.metrics20.DEV if role == 'development' else 'secondary_independent_diagnostic'
    rows = []
    for trajectory in trajectories:
        c.verify_trajectory(trajectory, c.descriptor(config, role, 'G', trajectory['descriptor']['seed']))
        observation = np.asarray(trajectory['initial_observation'], dtype=np.float32)
        raw = c.extract_features(observation, initial=True)
        direction = trajectory['initial_info']['native_direction']
        c.require(direction in ('buy', 'sell'), 'Invalid native target label.')
        rows.append(dict(seed=trajectory['descriptor']['seed'], population=population, source_policy='frozen_G60',
            native_direction=direction, y=int(direction == 'buy'), raw=raw.tolist(), normalized=normalizer.normalize(raw).tolist(),
            initial_time=0., initial_observation=observation.tolist(), normalizer_sha256=normalizer.identity,
            provenance=c.fingerprint(trajectory['descriptor'])))
    return rows


def validate_dataset(rows, normalizer, population):
    c.require(rows and all(r['population'] == population and r['source_policy'] == 'frozen_G60'
                          and r['initial_time'] == 0. and r['normalizer_sha256'] == normalizer.identity for r in rows),
              'Wrong fitting population/normalizer/timing.')
    seeds = [r['seed'] for r in rows]
    c.require(len(seeds) == len(set(seeds)) and seeds == sorted(seeds), 'Require unique sorted episode seeds.')
    x, y = [], []
    for row in rows:
        c.require(row['native_direction'] in ('buy', 'sell') and row['y'] == int(row['native_direction'] == 'buy'), 'Target label mismatch.')
        raw = c.extract_features(np.asarray(row['initial_observation'], dtype=np.float32), initial=True)
        c.require(row['raw'] == raw.tolist() and row['normalized'] == normalizer.normalize(raw).tolist(),
                  'Feature order/scaling/frozen moments mismatch.')
        x.append(row['normalized'])
        y.append(row['y'])
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    c.require(x.shape == (len(rows), 3) and np.isfinite(x).all(), 'Classifier must receive three finite features only.')
    return x, y, np.asarray(seeds, dtype=np.int64)


def fit_development(rows, normalizer):
    x, y, seeds = validate_dataset(rows, normalizer, c.metrics20.DEV)
    folds, split = c.metrics20.make_folds(seeds, y, c.CV_SEED)
    prediction = np.full(len(y), np.nan)
    fold_models, fold_metrics = [], []
    for fold, (train, heldout) in enumerate(split):
        model = c.metrics20.fit_classifier(x[train], y[train], 'logistic_3', c.CV_SEED + fold)
        prediction[heldout] = c.metrics20.predict_probability(model, x[heldout])
        fold_models.append(dict(fold=fold, model=model, training_seeds=seeds[train].tolist(), heldout_seeds=seeds[heldout].tolist()))
        fold_metrics.append(dict(fold=fold, train_count=len(train), heldout_count=len(heldout),
                                 **c.metrics20.binary_metrics(y[heldout], prediction[heldout])))
    c.require(np.isfinite(prediction).all(), 'Incomplete OOF predictions.')
    final = c.metrics20.fit_classifier(x, y, 'logistic_3', c.CV_SEED)
    return dict(final=final, oof=prediction, fold_models=fold_models, fold_metrics=fold_metrics,
                membership=[dict(seed=int(seed), fold=int(fold)) for seed, fold in zip(seeds, folds)])


def classifier_diagnostics(y, probability, replicates, label):
    stats = c.metrics20
    assigned = stats.select_assignments(probability, .20, .60)
    return dict(binary=stats.binary_metrics(y, probability),
        CI95=stats.bootstrap_metrics(y, probability, replicates, stats.derived_seed(c.BOOTSTRAP_SEED, label, 'binary')),
        calibration=stats.calibration_bins(y, probability, intervals=True), probability_distribution=stats.probability_summary(y, probability),
        fixed_primary_FGA=stats.selective_metrics(y, assigned),
        fixed_primary_FGA_CI95=stats.bootstrap_selective(y, assigned, replicates, stats.derived_seed(c.BOOTSTRAP_SEED, label, 'selection')),
        always_G=stats.selective_metrics(y, np.full(len(y), 'G')),
        binary_FA=stats.selective_metrics(y, np.where(probability >= .5, 'F', 'A')),
        threshold_selection_run=False, economic_reward_inferred=False)


def export_fit(owner, config, normalizer, development, secondary):
    c.require(not ({r['seed'] for r in development} & {r['seed'] for r in secondary}), 'Development/secondary seed overlap.')
    fitted = fit_development(development, normalizer)
    x, y, _ = validate_dataset(secondary, normalizer, 'secondary_independent_diagnostic')
    secondary_probability = c.metrics20.predict_probability(fitted['final'], x)  # never refit on secondary
    artifact = dict(schema=c.SCHEMA, signal_schema=c.signal_schema(), config_sha256=c.fingerprint(config), rule=c.RULE,
        normalizer_sha256=normalizer.identity, development_seeds=c.role_seeds(config, 'development'),
        fit_configuration=config['classifier'], model=fitted['final'],
        dataset_sha256=c.fingerprint(development), status='frozen_research_only_not_live_deployment',
        secondary_used_for_fitting=False, confirmation_used=False, thresholds_retuned=False)
    c.write_json(owner / 'classifier.json', artifact, same=True)
    c.write_json(owner / 'cross_validation_membership.json', dict(rows=fitted['membership'], fold_models=fitted['fold_models']), same=True)
    c.write_csv(owner / 'cross_validation_metrics.csv', fitted['fold_metrics'])
    prediction_rows = []
    results = {}
    for label, rows, probability in ((c.metrics20.DEV, development, fitted['oof']),
                                      ('secondary_independent_diagnostic', secondary, secondary_probability)):
        labels = np.array([r['y'] for r in rows], dtype=int)
        results[label] = classifier_diagnostics(labels, probability, config['classifier_bootstrap_replicates'], label)
        for row, p in zip(rows, probability):
            prediction_rows.append(dict(seed=row['seed'], population=label, native_direction=row['native_direction'],
                y=row['y'], probability_buy=float(p), expert=c.choose_probability(float(p)), raw=row['raw'], normalized=row['normalized']))
    c.write_json(owner / 'classifier_metrics.json', results, same=True)
    c.write_csv(owner / 'classification_predictions.csv', prediction_rows)
    c.write_json(owner / 'dataset_provenance.json', dict(schema=c.SCHEMA, signal_schema=c.signal_schema(),
        normalizer_sha256=normalizer.identity, calibration=c.role_seeds(config, 'calibration'),
        development=development, secondary=secondary,
        independent_final_reserved_not_read=config['plan']['future_final'], reward_or_expert_advantage_features=False), same=True)
    c.write_json(owner / 'provenance.json', dict(config_sha256=c.fingerprint(config), source_sha256=config['source_sha256'],
        expert_identities=config['experts'], normalizer_sha256=normalizer.identity,
        classifier_sha256=c.sha(owner / 'classifier.json'), global_history='unverified', final_test_run=False), same=True)
    lines = ['# STRATEGIC60 — CAUSAL CLASSIFIER', '',
        '**Functional smoke only**' if config['mode'] == 'pipeline_check' else '**Frozen development-only research classifier**', '',
        'Inputs: Total MOF obs[143], short drift 10*obs[146], cumulative 10*obs[3], first pre-action observation only.',
        'Primary fixed rule: A if p<=0.20; F if p>=0.60; otherwise G. No threshold selection.',
        f"Calibration: {config['plan']['calibration']['count']} separate frozen-G episodes/all valid decisions; population std/floor1e-6.",
        'Independent training-side calibration is offline preprocessing, not future information from a predicted episode.',
        'C0=0; normalized C0 can be nonzero and is constant at reset. No feature is removed.', '',
        '| Population | N | BUY/SELL | Accuracy | Balanced | AUC | Brier | A-on-BUY | F/G/A counts |',
        '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for name, value in results.items():
        b, s = value['binary'], value['fixed_primary_FGA']
        lines.append(f"|{name}|{b['episodes']}|{b['buy_episodes']}/{b['sell_episodes']}|{b['accuracy']}|{b['balanced_accuracy']}|"
                     f"{b['roc_auc']}|{b['brier']}|{s['a_false_activation_on_buy']}|{s['F_count']}/{s['G_count']}/{s['A_count']}|")
    lines += ['', 'Full recall, PR-AUC, confusion, calibration bins, bootstrap/exact binomial intervals and coverage are in classifier_metrics.json.',
        'Bootstrap is conditional on saved OOF/secondary predictions; it does not include all model-fitting uncertainty.',
        'Secondary data do not select the model or thresholds. No economic superiority follows from classification metrics.',
        'Total requested MOF is native simulator information; equivalent public live-feed availability and generator transfer are unverified.',
        'Global seed history remains unverified. Native equivalence and a separate confirmation experiment are required.', '']
    data = '\n'.join(lines).encode()
    target = owner / 'CLASSIFIER60_REPORT.md'
    if target.exists():
        c.require(target.read_bytes() == data, 'Classifier report changed.')
    else:
        c.write_new(target, data)
    return results


def run(args):
    provider = c.FrozenExperts(args.device)
    config = c.make_config(args, provider, 'classifier')
    owner = c.prepare_owner(args.output_dir, config, provider, resume=args.resume, preflight=args.preflight_only)
    if args.preflight_only:
        return
    with c.OwnerLock(owner):
        if (owner / 'complete.json').exists():
            c.load_classifier(owner, provider)
            print('[resume] completed classifier verified; no data collection or fitting', flush=True)
            return
        pool = c.NativePool(args.workers, traced=False)
        budget = [args.stop_after_episodes]
        try:
            trajectories = c.collect_role(pool, provider, owner, config, 'calibration', resume=args.resume, budget=budget)
            normalizer = calibration(owner, config, trajectories, provider)  # frozen BEFORE development/secondary
            development = dataset(c.collect_role(pool, provider, owner, config, 'development', resume=args.resume, budget=budget),
                                  config, 'development', normalizer)
            secondary = dataset(c.collect_role(pool, provider, owner, config, 'secondary', resume=args.resume, budget=budget),
                                config, 'secondary', normalizer)
            export_fit(owner, config, normalizer, development, secondary)
            provider.guard(files=True)
            c.finish_owner(owner, config, ('normalizer.json', 'calibration_statistics.json', 'classifier.json',
                'cross_validation_membership.json', 'cross_validation_metrics.csv', 'classifier_metrics.json',
                'classification_predictions.csv', 'dataset_provenance.json', 'provenance.json', 'CLASSIFIER60_REPORT.md'))
            c.load_classifier(owner, provider)
            print('[classifier complete] frozen; no execution-improvement claim; final-test untouched', flush=True)
        except c.CollectionStopped as stopped:
            print(str(stopped), flush=True)
        finally:
            pool.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--fit-classifier', action='store_true')
    mode.add_argument('--self-test', action='store_true')
    c.add_common_arguments(parser, training=True)
    args = c.validate_arguments(parser.parse_args(argv))
    for index, role in enumerate(c.ROLES):
        if getattr(args, role + '_seed_start') is None:
            setattr(args, role + '_seed_start', 3000000000 + index * 10000000 + (100000000 if args.check_pipeline else 0))
    args.output_dir = (args.output_dir or (c.CHECK_CLASSIFIER_OWNER if args.check_pipeline else c.CLASSIFIER_OWNER)).resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    if args.self_test:
        return self_tests()
    return run(args)


def self_tests():
    """Synthetic checks only; native integration is a separate, audited CLI."""
    import copy
    from dataclasses import FrozenInstanceError
    import tempfile
    import unittest
    from types import SimpleNamespace
    from unittest.mock import patch

    def obs(mof=0., drift=0.):
        x = np.zeros(147, dtype=np.float32); x[1] = 1.; x[143] = mof; x[146] = drift / 10
        return x

    def normalizer():
        return c.FrozenNormalizer((0., 0., .5), (1., 1., 2.), 'unit_normalizer')

    def rows(population=c.metrics20.DEV, offset=0):
        out = []
        for i in range(40):
            x = obs((i % 2 * 2 - 1) * .7, (i % 2 * 2 - 1) * .5)
            raw = c.extract_features(x, initial=True)
            out.append(dict(seed=offset + i, population=population, source_policy='frozen_G60', native_direction='buy' if i % 2 else 'sell',
                y=i % 2, raw=raw.tolist(), normalized=normalizer().normalize(raw).tolist(), initial_time=0.,
                initial_observation=x.tolist(), normalizer_sha256=normalizer().identity))
        return out

    class Checks(unittest.TestCase):
        def test_feature_layout_and_scaling(self):
            x = obs(.5, 1.)
            x[63] = -.9; x[66] = -.8
            np.testing.assert_array_equal(c.extract_features(x, initial=True), np.array([.5, 1., 0.], dtype=np.float32))
            self.assertEqual(c.extract_features(np.stack([x, x])).shape, (2, 3))
            with self.assertRaises(ValueError):
                c.extract_features(np.zeros(67))

        def test_initial_timing_no_future_or_reward_input(self):
            classifier = c.FrozenClassifier((1., 1., 0.), 0., normalizer(), 'unit')
            for index, value in ((0, .1), (1, .5), (3, .1)):
                x = obs(); x[index] = value
                with self.assertRaises(ValueError):
                    classifier.decide(x)
            with self.assertRaises(TypeError):
                classifier.decide(obs(), native_direction='buy')

        def test_no_mutation_and_no_numpy_rng_draw(self):
            x = obs(.7, .3); before = x.copy()
            rng = copy.deepcopy(np.random.get_state())
            c.FrozenClassifier((1., 2., 0.), .1, normalizer(), 'unit').decide(x)
            np.testing.assert_array_equal(x, before)
            self.assertEqual(c.fingerprint(c.plain(rng)), c.fingerprint(c.plain(np.random.get_state())))

        def test_streaming_population_moments_and_floor(self):
            x = np.random.default_rng(9).normal(size=(31, 3)); x[:, 2] = 0.
            m = c.StreamingMoments(); m.update(x[:7]); m.update(x[7:])
            np.testing.assert_allclose(m.mean, x.mean(0), atol=1e-14)
            np.testing.assert_allclose(np.sqrt(m.m2 / m.count), x.std(0), atol=1e-14)
            n = c.normalizer_from_statistics(m.statistics(), 'unit')
            self.assertEqual(n.std[2], float(np.float32(1e-6)))
            self.assertFalse(np.isnan(n.normalize([0., 0., 0.])).any())

        def test_normalized_c0_is_constant_not_necessarily_zero(self):
            self.assertEqual(float(normalizer().normalize(c.extract_features(obs(), initial=True))[2]), -.25)
            with self.assertRaises(FrozenInstanceError):
                normalizer().mean = (1., 2., 3.)

        def test_probability_matches_logistic_math(self):
            model = c.FrozenClassifier((2., -1., .5), .3, normalizer(), 'unit')
            choice = model.decide(obs(.4, .2))
            z = normalizer().normalize(c.extract_features(obs(.4, .2)))
            self.assertAlmostEqual(choice.probability_buy, 1 / (1 + np.exp(-(z.astype(float) @ [2., -1., .5] + .3))))

        def test_exact_threshold_boundaries(self):
            for p, expected in ((0., 'A'), (.2, 'A'), (np.nextafter(.2, 1), 'G'),
                                 (np.nextafter(.6, 0), 'G'), (.6, 'F'), (1., 'F')):
                self.assertEqual(c.choose_probability(p), expected)
            with self.assertRaises(ValueError):
                c.choose_probability(float('nan'))

        def test_one_expert_and_no_mid_episode_switch(self):
            session = c.SelectorSession(c.FrozenClassifier((0., 0., 0.), 4., normalizer(), 'unit'))
            session.begin(obs())
            action = np.arange(7)
            called = []
            for state in (obs(-.9), obs(.9)):
                self.assertIs(session.action(state, lambda key, x: (called.append(key), action)[1]), action)
            self.assertEqual(called, ['F', 'F'])
            with self.assertRaises(ValueError):
                session.begin(obs())

        def test_invalid_data_and_population_rejected(self):
            for mutate in (lambda r: r.append(copy.deepcopy(r[0])), lambda r: r[0].update(y=1),
                           lambda r: r[0].update(normalized=[0., 0., 0.]),
                           lambda r: r[0].update(population='confirmation')):
                data = rows(); mutate(data)
                with self.assertRaises(ValueError):
                    validate_dataset(data, normalizer(), c.metrics20.DEV)

        def test_fivefold_oof_reproducible_and_seed_isolated(self):
            data = rows(); a = fit_development(data, normalizer()); b = fit_development(data, normalizer())
            np.testing.assert_array_equal(a['oof'], b['oof'])
            self.assertEqual(a['final'], b['final'])
            self.assertEqual(len(a['membership']), 40)
            self.assertEqual({r['fold'] for r in a['membership']}, set(range(5)))
            for fold in a['fold_models']:
                self.assertFalse(set(fold['training_seeds']) & set(fold['heldout_seeds']))
            self.assertTrue(np.all((a['oof'] >= 0) & (a['oof'] <= 1)))

        def test_secondary_cannot_enter_fit(self):
            with self.assertRaises(ValueError):
                fit_development(rows('secondary_independent_diagnostic'), normalizer())

        def test_confusion_false_a_and_zero_coverage(self):
            y = np.array([1, 1, 0, 0]); p = np.array([.1, .8, .2, .9])
            result = c.metrics20.binary_metrics(y, p)
            self.assertEqual(result['confusion_matrix_BUY_SELL'], [[1, 1], [1, 1]])
            result = c.metrics20.selective_metrics(y, c.metrics20.select_assignments(p, .2, .6))
            self.assertEqual(result['a_false_buy_count'], 1)
            self.assertEqual(result['a_false_activation_on_buy'], .5)
            none = c.metrics20.selective_metrics(y, np.full(4, 'G'))
            self.assertEqual(none['A_count'], 0)
            self.assertIsNone(none['a_conditional_wrong_regime'])

        def test_bootstrap_reproducible(self):
            y = np.array([1, 1, 0, 0]); p = np.array([.1, .8, .2, .9])
            self.assertEqual(c.metrics20.bootstrap_metrics(y, p, 100, 5), c.metrics20.bootstrap_metrics(y, p, 100, 5))

        def test_strict_comparator_and_direction_canonicalization(self):
            self.assertIsNotNone(c.first_difference('buy', np.str_('buy')))
            a = c.helpers().canonical_native_direction(np.str_('buy'))
            self.assertIs(type(a), str)
            self.assertIsNone(c.first_difference(a, 'buy'))
            self.assertIsNotNone(c.first_difference(a, 'sell'))
            self.assertIsNotNone(c.first_difference(1., 1. + 1e-15))

        def test_seed_roles_and_final_execution_block(self):
            args = arguments(['--self-test'])
            plan = c.plan_for(args)
            c.validate_plan(plan)
            bad = copy.deepcopy(plan); bad['development'] = bad['calibration']
            with self.assertRaises(ValueError):
                c.validate_plan(bad)
            with self.assertRaises(ValueError):
                c.role_seeds(dict(plan=plan), 'future_final')
            self.assertEqual(plan['future_final']['count'], 0)
            explicit = arguments(['--self-test', '--check-pipeline', '--calibration-seed-start', '3200000000'])
            self.assertEqual(c.plan_for(explicit)['calibration']['start'], 3200000000)
            defaults = arguments(['--self-test', '--check-pipeline'])
            self.assertEqual(c.plan_for(defaults)['calibration']['start'], 3100000000)

        def test_no_R1_R2_or_bo_execution_dependency(self):
            import sys
            self.assertFalse(any(n.startswith(('experiments.optimization.', 'regimemoe.routing.r1.',
                                                 'regimemoe.routing.r2.')) for n in sys.modules))

        def test_atomic_write_seal_and_immutable_output(self):
            with tempfile.TemporaryDirectory(prefix='selector60_unit_') as directory:
                path = Path(directory) / 'a.json'
                c.write_json(path, dict(value=1))
                self.assertEqual(c.read_json(path, sealed=True), dict(value=1))
                c.write_json(path, dict(value=1), same=True)
                with self.assertRaises(ValueError):
                    c.write_json(path, dict(value=2), same=True)
                modified = c.read_json(path); modified['value'] = 9
                path.write_text(json.dumps(modified))
                with self.assertRaises(ValueError):
                    c.read_json(path, sealed=True)

        def test_paired_bootstrap_and_exact_seed_alignment(self):
            from experiments.stationary.evaluate_strategic60_causal_selector import align_population
            seeds = [9, 10]
            population = {key: [dict(seed=s, native_direction='buy' if s == 9 else 'sell', reward=float(s)) for s in reversed(seeds)]
                          for key in ('G', 'F', 'A')}
            aligned = align_population(population, seeds)
            self.assertEqual([r['seed'] for r in aligned['G']], seeds)
            population['A'][0]['native_direction'] = 'buy'
            with self.assertRaises(ValueError):
                align_population(population, seeds)
            matrix = np.array([[1., 2.], [3., 4.]])
            boot = c.helpers().bootstrap_means(matrix, 100, 2)
            np.testing.assert_array_equal(boot[:, 1] - boot[:, 0], np.ones(100))

        def test_native_feature_formula_empty_flow_and_terminal_at_time_zero(self):
            logs = SimpleNamespace(time_stamps=[-15., 0.], market_buy=[0, 3], market_sell=[1, 0],
                                   best_bid_prices=[1000., 1002.], best_ask_prices=[1001., 1003.])
            rng = np.random.default_rng(7)
            agent = SimpleNamespace(reference_mid_price=1002.5, volume=60, active_volume=0, market_sells=0, limit_sells=0,
                                    rng=rng, get_observation=lambda *a: (_ for _ in ()).throw(AssertionError('Extra observation')))
            env = SimpleNamespace(lob=SimpleNamespace(data=logs), agents={'rl_agent': agent}, execution_agent_id='rl_agent')
            state = copy.deepcopy(rng.bit_generator.state)
            x = obs(.5, 2.)
            self.assertTrue(c.native_feature_evidence(env, 0., x, initial=True)['native_feature_match'])
            self.assertEqual(state, rng.bit_generator.state)
            logs.market_buy = [0, 0]; logs.market_sell = [0, 0]
            x[143] = 0.
            self.assertTrue(c.native_feature_evidence(env, 0., x, initial=True)['native_feature_match'])
            # A native immediate fill at t0 is terminal, not a second reset.
            agent.volume = 0; agent.market_sells = 60; x[1] = 0.
            self.assertTrue(c.native_feature_evidence(env, 0., x, initial=False)['native_feature_match'])
            x[146] = 1.
            with self.assertRaises(ValueError):
                c.native_feature_evidence(env, 0., x)

        def test_real_strict_experts_parent_freeze_and_20_rejection(self):
            import torch
            from regimemoe.training.strategic60 import strategic60_training_common as t
            provider = c.FrozenExperts('cpu')
            self.assertEqual({k: v['selected_update'] for k, v in provider.identity.items()}, c.SELECTED_UPDATES)
            before = provider.guard(files=True)
            self.assertTrue(all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in provider.models.values()))
            self.assertEqual(before, provider.guard())
            with self.assertRaises(ValueError):
                t.load_strategic60_g(t.REF_G.parent / 'strategic_lots_20/generalist_checkpoint.pt')
            with self.assertRaises(ValueError):
                c.load_classifier(c.ROOT / 'regime_market_runs/strategic20_phase4a_causal_feasibility_v1', provider)

        def test_committed_receipt_resume_and_tampered_attempt_seed(self):
            args = arguments(['--self-test'])
            cfg = dict(kind='classifier', plan=c.plan_for(args), experts={p: dict(state_sha256=p) for p in ('G', 'F', 'A')},
                       classifier_parent=None, workers=1)
            seed = c.role_seeds(cfg, 'development')[0]
            x = obs(); after = obs(); after[0] = .1; after[1] = 0.
            action = np.array([1., 0., 0., 0., 0., 0., 0.], dtype=np.float32)
            with tempfile.TemporaryDirectory(prefix='selector60_receipt_') as directory:
                owner = Path(directory)
                path, spec = c.new_attempt(owner, cfg, 'development', 'G', seed, False)
                self.assertFalse((path.parent / 'result.json').exists())
                with self.assertRaises(FileNotFoundError):
                    c.read_episode(owner, cfg, 'development', 'G', seed)
                second, _ = c.new_attempt(owner, cfg, 'development', 'G', seed, True)
                self.assertNotEqual(path, second)
                self.assertTrue(path.is_dir())
                trajectory = dict(descriptor=spec, market=c.MARKET, initial_observation=x.tolist(),
                    initial_raw=c.extract_features(x).tolist(), initial_info=dict(time=0., volume=60., native_direction='buy'),
                    transitions=[dict(decision=0, time_before=0., inventory_before=60., observation_before_sha256=c.array_hash(x),
                        action=action.tolist(), target_lots=c.helpers().target_replica(action, 60), effective_policy='G',
                        step_reward=1., done=True, time_after=15., inventory_after=0.,
                        observation_after_sha256=c.array_hash(after), native_feature_match=True)],
                    terminal=dict(volume=0., time=15., native_direction='buy', reward=1.), choice=None)
                c.write_json(second / 'trajectory.json', trajectory)
                receipt = dict(descriptor=spec, attempt=(second / 'attempt.json').relative_to(owner).as_posix(),
                    attempt_sha256=c.sha(second / 'attempt.json'), trajectory=(second / 'trajectory.json').relative_to(owner).as_posix(),
                    trajectory_sha256=c.sha(second / 'trajectory.json'), frozen_before={p: p for p in ('G', 'F', 'A')},
                    frozen_after={p: p for p in ('G', 'F', 'A')})
                c.write_json(second.parent / 'result.json', receipt)
                self.assertEqual(c.read_episode(owner, cfg, 'development', 'G', seed), trajectory)
                def replace(path, value):
                    path.write_text(json.dumps(dict(value, payload_sha256=c.fingerprint(value))))
                wrong = copy.deepcopy(receipt); wrong['descriptor']['seed'] += 1
                replace(second.parent / 'result.json', wrong)
                with self.assertRaises(ValueError):
                    c.read_episode(owner, cfg, 'development', 'G', seed)
                replace(second.parent / 'result.json', receipt)
                attempt = c.read_json(second / 'attempt.json', sealed=True); attempt['attempt'] = 'attempt_9999'
                replace(second / 'attempt.json', attempt)
                receipt['attempt_sha256'] = c.sha(second / 'attempt.json')
                replace(second.parent / 'result.json', receipt)
                with self.assertRaises(ValueError):
                    c.read_episode(owner, cfg, 'development', 'G', seed)

        def test_resume_configuration_and_source_identity_rejected(self):
            args = arguments(['--self-test'])
            cfg = dict(plan=c.plan_for(args), workers=1, source_sha256={'module.py': 'original'})
            with tempfile.TemporaryDirectory(prefix='selector60_config_') as directory:
                owner = Path(directory)
                c.write_json(owner / 'run_config.json', dict(config=cfg, config_sha256=c.fingerprint(cfg)))
                c.write_json(owner / 'seed_manifest.json', dict(schema=c.SCHEMA, config_sha256=c.fingerprint(cfg), owner=str(owner.resolve()),
                    seed_blocks=cfg['plan'], seeds={r: c.role_seeds(cfg, r) for r in c.ROLES if r != 'future_final'},
                    global_history='unverified', future_final_executable=False))
                c.check_config(owner, cfg)
                for mutate in (lambda r: r.update(workers=2), lambda r: r['source_sha256'].update({'module.py': 'modified'}),
                               lambda r: r['plan']['confirmation'].update(start=11)):
                    bad = copy.deepcopy(cfg); mutate(bad)
                    with self.assertRaises(ValueError):
                        c.check_config(owner, bad)

        def test_mutated_episode_commitment_is_rejected(self):
            from dataclasses import replace
            session = c.SelectorSession(c.FrozenClassifier((0., 0., 0.), 4., normalizer(), 'unit'))
            session.begin(obs())
            session._choice = replace(session.choice, expert='A')
            with self.assertRaises(ValueError):
                session.action(obs(), lambda *a: np.ones(7) / 7)

        def test_completed_owner_preflight_does_not_reallocate_reserved_roles(self):
            args = arguments(['--self-test'])
            cfg = dict(plan=c.plan_for(args), workers=1, source_sha256={'module.py': 'original'})
            with tempfile.TemporaryDirectory(prefix='selector60_complete_') as directory:
                owner = Path(directory)
                c.write_json(owner / 'run_config.json', dict(config=cfg, config_sha256=c.fingerprint(cfg)))
                c.write_json(owner / 'seed_manifest.json', dict(schema=c.SCHEMA, config_sha256=c.fingerprint(cfg), owner=str(owner.resolve()),
                    seed_blocks=cfg['plan'], seeds={r: c.role_seeds(cfg, r) for r in c.ROLES if r != 'future_final'},
                    global_history='unverified', future_final_executable=False))
                c.write_json(owner / 'complete.json', {})
                with patch.object(c, 'check_owner_path', return_value=owner), \
                        patch.object(c, 'verify_complete', return_value={}) as verified, \
                        patch.object(c, 'seed_audit', side_effect=AssertionError('No new seed ownership')):
                    self.assertEqual(c.prepare_owner(owner, cfg, None, resume=True, preflight=True), owner)
                    verified.assert_called_once_with(owner, cfg)

        def test_parent_classifier_identity_is_frozen(self):
            with tempfile.TemporaryDirectory(prefix='selector60_parent_') as directory:
                owner = Path(directory)
                identity = {}
                for name, key in (('classifier.json', 'classifier_sha256'), ('normalizer.json', 'normalizer_sha256'),
                                  ('complete.json', 'complete_sha256'), ('seed_manifest.json', 'seed_manifest_sha256')):
                    c.write_json(owner / name, dict(value=name))
                    identity[key] = c.sha(owner / name)
                parent = dict(owner=owner, config={}, identity=identity)
                with patch.object(c, 'verify_complete', return_value={}):
                    c.guard_classifier_parent(parent)
                    (owner / 'classifier.json').write_text('changed unit fixture')
                    with self.assertRaises(ValueError):
                        c.guard_classifier_parent(parent)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    return result


if __name__ == '__main__':
    main()
