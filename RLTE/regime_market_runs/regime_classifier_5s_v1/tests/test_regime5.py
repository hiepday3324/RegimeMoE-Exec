"""Focused tests for the isolated five-second protocol."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from classifiers import History, Hybrid5, fit, fit_weights, nomination, reset_features, seed_weights, select
from evaluation import RankedAuc, first_delay
from native5 import five_second_window, visible_direction
from preflight import schedules
import protocol as p


def observation(lots, index, *, mof=0., drift=0., obi=.25, cumulative=0.):
    value = np.zeros(p.LOTS[lots], dtype=np.float32)
    value[0], value[1], value[3], value[5] = index / p.DECISIONS, 1., cumulative, obi
    value[-4], value[-1] = mof, drift
    return value


class ProtocolTests(unittest.TestCase):
    def test_held_out_and_smoke_seeds_are_fully_disjoint(self):
        visited = set()
        for lots in p.LOTS:
            for split in p.SIZES:
                seeds = set(p.split_seeds(lots, split))
                self.assertEqual(len(seeds), p.SIZES[split])
                self.assertFalse(visited & seeds)
                visited.update(seeds)

    def test_plans_cover_modes_and_match_the_preregistered_native_grid(self):
        for lots in p.LOTS:
            for split in p.PARTITIONS:
                plans = list(schedules(lots, split))
                self.assertEqual(set(p.SCENARIOS), {case for case, _ in plans})
                for _, plan in plans:
                    self.assertTrue(all(t % p.STRATEGIC_INTERVAL == 0 for t in plan.effective_times))
                    endpoints = (0, *plan.effective_times, p.HORIZON)
                    self.assertTrue(all(stop-start >= p.MIN_DWELL for start, stop in zip(endpoints, endpoints[1:])))
                self.assertEqual(plans, list(schedules(lots, split)))

    def test_pre_action_label_excludes_a_same_timestamp_reversal(self):
        turns = [dict(effective_strategic_event_time=15, direction_before="buy", direction_after="sell"),
                 dict(effective_strategic_event_time=78, direction_before="sell", direction_after="buy")]
        self.assertEqual([visible_direction("buy", turns, time) for time in (0, 15, 20, 75, 80)],
                         ["buy", "buy", "sell", "sell", "buy"])

    def test_native_observation_log_lookback_starts_at_inclusive_left_boundary(self):
        log = SimpleNamespace(time_stamps=[-6, -5, -2, -1], market_buy=[100, 1, 3, 0], market_sell=[0, 0, 1, 0],
                              best_bid_prices=[95, 100, 101, 102], best_ask_prices=[96, 102, 103, 104])
        np.testing.assert_array_equal(five_second_window(log, 0), np.asarray([.6, .2], dtype=np.float32))

    def test_reset_uses_only_three_market_features_in_correct_units(self):
        for lots in p.LOTS:
            x = observation(lots, 0, mof=-.5, drift=.25)
            np.testing.assert_array_equal(reset_features(x, lots), [-.5, 2.5, 0.])
            x[6:12] = 10
            np.testing.assert_array_equal(reset_features(x, lots), [-.5, 2.5, 0.])
            with self.assertRaises(RuntimeError):
                reset_features(observation(lots, 1), lots)

    def test_temporal_history_is_past_only_and_resets_per_episode(self):
        history = History(20)
        for index, mof in enumerate((-.75, -.5, -.25, 0., .25, .5, .75)):
            vector = history.observe(observation(20, index, mof=mof, drift=-.25 if index % 2 else .25))
            if index == 0:
                np.testing.assert_array_equal(vector[3], vector[7])
                np.testing.assert_array_equal(vector[3][4:], [-.75, 0., 0.])
        self.assertEqual(vector[3][4], .5)
        self.assertEqual(vector[7][4], 0.)
        prefix = vector[7].copy()
        history.observe(observation(20, 7, mof=-1.))
        np.testing.assert_array_equal(vector[7], prefix)
        np.testing.assert_array_equal(History(20).observe(observation(20, 0))[7][4:], [0., 0., 0.])

    def test_temporal_training_weights_balance_class_and_source(self):
        rows = []
        for number, source in enumerate(p.SOURCES):
            rows.extend(("buy", source, f"{source}:0", 0) for _ in range(number+1))
            rows.append(("buy", source, f"{source}:1", 1))
            rows.append(("sell", source, f"{source}:0", 0))
        y, source, episode, seed = map(np.asarray, zip(*rows))
        mask = np.ones(len(rows), dtype=bool)
        weight = fit_weights(dict(current_true_regime_label=y, policy_source=source, episode_id=episode, seed=seed), mask, "temporal")
        for name in p.SOURCES:
            np.testing.assert_allclose([weight[(y == label) & (source == name)].sum() for label in ("buy", "sell")], [1/3, 1/3])
            self.assertAlmostEqual(weight[(y == "buy") & (episode == f"{name}:0")].sum(), 1/6)

    def test_fit_and_selection_reject_test_role(self):
        with self.assertRaisesRegex(RuntimeError, "TRAIN"):
            fit(20, dict(split=np.asarray(["TEST"])), "static", 0, 1.)
        with self.assertRaisesRegex(RuntimeError, "DEVELOPMENT"):
            select(20, {}, dict(split=np.asarray(["TEST"])), "static")

    def test_two_consecutive_nominations_and_fixed_mapping(self):
        self.assertEqual([nomination(score) for score in (.2, .2001, .5999, .6)], ["A", "G", "G", "F"])
        sequence = iter((.2, .4, .2, .2, .2, .6, .6))
        start = SimpleNamespace(lots=60, kind="static", probability=lambda x: .6)
        following = SimpleNamespace(lots=60, kind="temporal", window=3, probability=lambda x: next(sequence))
        router = Hybrid5(60, start, following)
        actual = [router.decide(observation(60, k))["selected_expert"] for k in range(8)]
        self.assertEqual(actual, ["F", "F", "F", "F", "A", "A", "A", "F"])

    def test_weighted_auc_with_ties_matches_the_library(self):
        y = np.asarray([False, True, False, True, True, False])
        probability = np.asarray([.2, .2, .4, .9, .9, .1])
        weights = np.asarray([.9, .2, .1, .2, .5, .3])
        self.assertAlmostEqual(RankedAuc.build(y, probability).score(weights), roc_auc_score(y, probability, sample_weight=weights))

    def test_seed_weights_equalize_linked_source_trajectories(self):
        np.testing.assert_array_equal(seed_weights([1, 1, 1, 2], ["A", "A", "G", "F"]), [.25, .25, .5, 1.])

    def test_confirmation_delay_is_relative_to_executed_event(self):
        self.assertEqual(first_delay(np.asarray([80, 85, 90]), np.asarray([False, True, True]), 78), 7)
        self.assertIsNone(first_delay(np.asarray([80]), np.asarray([False]), 78))
