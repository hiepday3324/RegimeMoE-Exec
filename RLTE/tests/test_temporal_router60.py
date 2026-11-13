"""Focused Phase 1 tests. Native CPU/CUDA checks run through the smoke CLI."""
import copy
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.classification import run_temporal_router60 as run
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as t


def observation(step, mof, drift=0., obi=.25):
    x = np.zeros(147, dtype=np.float32)
    x[0], x[1], x[2], x[3], x[5] = step / 10, 1 - step / 10, 27., step * .25, obi
    x[143], x[144], x[145], x[146] = mof, .75, -.75, drift / 10
    return x


def data_fixture():
    seeds = list(range(101, 109))
    data = {key: [] for key in t.RAW_FIELDS}
    for seed in seeds:
        buy = seed % 2 == 0
        for j, source in enumerate(t.SOURCES):
            for step in range(2 + int(buy) + (j + seed) % 2):
                x = observation(step, .5 if buy else -.5, 1.25 * (step + (seed % 3)))
                values = (seed, f'{source}:{seed}', source, step, 'buy' if buy else 'sell', step * 15, x, c.array_hash(x))
                for key, value in zip(t.RAW_FIELDS, values):
                    data[key].append(value)
    return {key: np.asarray(value) for key, value in data.items()}, seeds


class TemporalRouterTests(unittest.TestCase):
    def test_native_indices_and_t0_window(self):
        x = observation(0, .25, 2.5)
        np.testing.assert_array_equal(t.CausalHistory().observe(x), [.25, 2.5, .25, 0., .25, 0., 0.])
        x[3] = 1
        with self.assertRaisesRegex(ValueError, 'first pre-action observation'):
            t.CausalHistory().observe(x)

    def test_rolling_window_uses_only_prefix_and_resets(self):
        def extract(values):
            history = t.CausalHistory()
            return [history.observe(observation(i, m, 2.5 * i)) for i, m in enumerate(values)]

        rows = extract([1., 0., -1., .5])
        changed_future = extract([1., 0., -1., -.5])
        np.testing.assert_array_equal(rows[:3], changed_future[:3])
        self.assertAlmostEqual(rows[3][4], np.mean([0., -1., .5]))
        self.assertAlmostEqual(rows[3][5], np.std([0., -1., .5]))
        self.assertAlmostEqual(rows[3][6], np.std([2.5, 5., 7.5]))
        np.testing.assert_array_equal(extract([-.5])[0][4:], [-.5, 0., 0.])

    def test_dataset_labels_are_not_features(self):
        raw, seeds = data_fixture()
        rows = t.prepare_dataset(raw, seeds)
        flipped = dict(raw, direction=np.where(raw['direction'] == 'buy', 'sell', 'buy'))
        np.testing.assert_array_equal(rows.x, t.prepare_dataset(flipped, seeds).x)
        self.assertTrue(np.all(rows.y != t.prepare_dataset(flipped, seeds).y))

    def test_rejects_cross_seed_and_noncausal_rows(self):
        raw, seeds = data_fixture()
        with self.assertRaisesRegex(ValueError, 'seed split'):
            t.prepare_dataset(raw, seeds[:-1])
        bad = dict(raw, timestep=raw['timestep'].copy())
        bad['timestep'][1] = 0
        with self.assertRaisesRegex(ValueError, 'trajectory provenance'):
            t.prepare_dataset(bad, seeds)
        with self.assertRaisesRegex(ValueError, 'Only train/development'):
            run.load_rows(Path('missing'), {}, 'evaluation')

    def test_regime_source_episode_balancing(self):
        raw, seeds = data_fixture()
        rows = t.prepare_dataset(raw, seeds)
        weights = t.training_weights(rows, np.ones(len(rows.y), dtype=bool))
        self.assertAlmostEqual(weights.sum(), len(seeds))
        for y in (0, 1):
            for source in t.SOURCES:
                cell = (rows.y == y) & (rows.source == source)
                self.assertAlmostEqual(weights[cell].sum(), len(seeds) / 8)
                for eid in set(rows.episode_id[cell]):
                    self.assertAlmostEqual(weights[rows.episode_id == eid].sum(), .25)

    def test_group_cv_and_fold_normalizer(self):
        raw, seeds = data_fixture()
        rows = t.prepare_dataset(raw, seeds)
        predictions, folds = t.cross_validate(rows, 2)
        self.assertTrue(np.isfinite(predictions).all())
        held_out = []
        for fold in folds:
            fitting, held = set(fold['fitting_seeds']), set(fold['held_out_seeds'])
            self.assertFalse(fitting & held)
            held_out.extend(held)
            mask = np.isin(rows.seed, list(fitting))
            weights = t.training_weights(rows, mask)
            np.testing.assert_array_equal(fold['normalizer']['mean'], np.average(rows.x[mask], weights=weights, axis=0))
        self.assertEqual(sorted(held_out), seeds)
        fit_mask = np.ones(len(rows.y), dtype=bool)
        self.assertEqual(t.fit_classifier(rows, fit_mask), t.fit_classifier(rows, fit_mask))

    def test_time_slice_metrics_and_wrong_specialists(self):
        raw, seeds = data_fixture()
        rows = t.prepare_dataset(raw, seeds)
        p = np.where(rows.timestep == 0, rows.y, 1 - rows.y).astype(float)
        metrics = t.classifier_metrics(rows, p)
        self.assertEqual(metrics['t0']['roc_auc'], 1.)
        self.assertEqual(metrics['t0']['brier_score'], 0.)
        self.assertEqual(metrics['later']['wrong_specialist_rate'], 1.)
        self.assertEqual(metrics['later']['buy_recall'], 0.)
        self.assertEqual(metrics['later']['sell_recall'], 0.)
        self.assertEqual(metrics['later']['calibration']['ece'], 1.)
        self.assertEqual(metrics['by_timestep']['9'], {'samples': 0})

    def test_static_dynamic_and_hysteresis(self):
        model = t.TemporalClassifier((0.,) * 7, (1.,) * 7, (4.,) + (0.,) * 6, 0.)
        routers = [t.EpisodeRouter(policy, temporal=model, confirmations=2) for policy in t.TEMPORAL_POLICIES]
        rng_before = c.fingerprint((random.getstate(), np.random.get_state()))
        outputs = [[router.decide(observation(i, m)) for i, m in enumerate([1., -1., 0., -1., -1., 1., 1.])]
                   for router in routers]
        self.assertEqual(outputs[0][0], outputs[1][0])
        self.assertEqual(outputs[0][0], outputs[2][0])
        self.assertEqual([r['selected_expert'] for r in outputs[0]], ['F'] * 7)
        self.assertEqual([r['selected_expert'] for r in outputs[1]], ['F', 'A', 'G', 'A', 'A', 'F', 'F'])
        self.assertEqual([r['selected_expert'] for r in outputs[2]], ['F', 'F', 'F', 'F', 'A', 'A', 'F'])
        self.assertEqual(c.fingerprint((random.getstate(), np.random.get_state())), rng_before)

    def test_identical_action_prefix_and_first_divergence(self):
        rows = [dict(timestep=i, observation_before_sha256=str(i), observation_after_sha256=str(i + 1),
            selected_expert='G', action=[1.], step_reward=.25, inventory_after=30 * (1 - i), time_after=15 * (i + 1), done=i == 1)
            for i in range(2)]
        fixed, dynamic = {'steps': rows}, {'steps': copy.deepcopy(rows)}
        self.assertIsNone(t.native_prefix(fixed, dynamic)['first_action_divergence'])
        dynamic['steps'][1].update(selected_expert='A', action=[0.], step_reward=9.)
        result = t.native_prefix(fixed, dynamic)
        self.assertEqual(result, dict(first_expert_divergence=1, first_action_divergence=1, identical_prefix_transitions=1))
        dynamic['steps'][0]['step_reward'] = 99.
        with self.assertRaisesRegex(ValueError, 'different native transitions'):
            t.native_prefix(fixed, dynamic)

    def test_full_protected_capacity_and_split_separation(self):
        for start in (3_040_009_999, 3_050_009_999, 3_160_009_999, run.RESEARCH_STARTS[1] - 1):
            with self.assertRaisesRegex(ValueError, 'Overlapping seed reservation'):
                run.seed_plan(overrides=(start, None, None))
        plan = run.seed_plan()
        self.assertEqual(len(run.seeds_for(plan, 'evaluation')), 512)
        self.assertEqual(len(set(s for split in run.SPLITS for s in run.seeds_for(plan, split))), 1152)

    def test_atomic_stage_keeps_original_and_verifies_lineage(self):
        with TemporaryDirectory() as temp:
            owner, config = Path(temp), dict(mode='fixture')
            original = owner / 'legacy.json'
            original.write_bytes(b'legacy artifact')

            def interrupted(directory):
                c.write_json(directory / 'model.json', {'interrupted': True})
                raise RuntimeError('interrupt')

            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                run.publish_stage(owner, config, 'training', {}, interrupted)
            self.assertFalse((owner / 'training').exists())
            dependencies = dict(collection_sha256='fixture')
            run.publish_stage(owner, config, 'training', dependencies,
                              lambda directory: c.write_json(directory / 'model.json', {'frozen': True}))
            digest = run.completed_stage(owner, config, 'training', ('model.json',), dependencies)
            with self.assertRaisesRegex(ValueError, 'already published'):
                run.publish_stage(owner, config, 'training', dependencies, interrupted)
            with self.assertRaisesRegex(ValueError, 'receipt/config mismatch'):
                run.completed_stage(owner, config, 'training', ('model.json',), {})
            self.assertEqual(run.completed_stage(owner, config, 'training', ('model.json',), dependencies), digest)
            self.assertEqual(original.read_bytes(), b'legacy artifact')
