"""Isolated tests for schedule/clock binding, legacy inference and typed archives."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from pilot_io import INTERVAL, SCENARIOS
from pilot_native import STEP, clock, episode_bindings, frozen5, native5, schedule_plan
from pilot_config import scenario_records
from oracle_policy import Oracle


class PilotTests(unittest.TestCase):
    def test_nine_exact_requested_schedules(self):
        expected = [(150,(75,)),(150,(45,90)),(150,(30,66,102)),(150,(36,111)),(150,(36,75,114)),
                    (225,(111,)),(225,(54,111,168)),(300,(150,)),(300,(75,150,225))]
        self.assertEqual(list(SCENARIOS.values()), expected)
        for key, (horizon, turns) in SCENARIOS.items():
            plan = schedule_plan(42, key)
            self.assertEqual(plan.requested_times, turns)
            self.assertEqual(plan.effective_times, turns)
            self.assertTrue(all(0 < t < horizon and t % 3 == 0 for t in turns))

    def test_original_150_schedule_is_an_exact_old_plan(self):
        for key in ("S1","S2","S3","S4","S5"):
            plan = schedule_plan(43, key)
            legacy = native5.dynamic.materialize_schedule(43, native5.dynamic.RegimeConfig(
                mode="fixed", switch_times_seconds=SCENARIOS[key][1]))
            self.assertEqual(plan, legacy)
            self.assertEqual(plan.record(), legacy.record())

    def test_no_original_horizon_changes(self):
        self.assertEqual([clock(h).protocol.DECISIONS for h in (150,225,300)], [30,45,60])
        self.assertEqual((native5.p.HORIZON,native5.p.DECISIONS,native5.dynamic.HORIZON), (150,30,150))
        self.assertEqual(frozen5.p.DECISIONS, 30)

    def test_scenario_duration_accounting(self):
        for row in scenario_records():
            self.assertEqual(sum(row["regime_durations_s"]), row["horizon_s"])
            self.assertGreaterEqual(min(row["regime_durations_s"]), 15)

    def test_history_features_equal_at_common_prefix_and_allow_later_ticks(self):
        for lots in (20,60):
            native = frozen5.History(lots)
            for horizon in (225,300):
                history = frozen5.History(lots)
                observe = episode_bindings(horizon).route_observe
                native = frozen5.History(lots)
                for i in range(horizon//INTERVAL):
                    obs = np.zeros(27+2*lots, dtype="f4")
                    obs[:2] = i/(horizon//INTERVAL), .5
                    obs[5], obs[-4], obs[-1], obs[3] = .17, (i%5-2)/3, (i%4-2)/10, i/10
                    values = observe(history, obs)
                    if i < 30:
                        baseline = obs.copy()
                        baseline[0] = i/30
                        reference = native.observe(baseline)
                        for n in reference:
                            np.testing.assert_array_equal(values[n], reference[n])
                with self.assertRaises(RuntimeError):
                    observe(history, obs)

    def test_history_rejects_wrong_normalized_time(self):
        obs = np.zeros(67,dtype="f4")
        obs[:2] = .1, 1.
        with self.assertRaises(RuntimeError):
            episode_bindings(300).route_observe(frozen5.History(20), obs)

    def test_oracle_strict_observation_side(self):
        change = dict(effective_strategic_event_time=150,direction_before="buy",direction_after="sell")
        oracle = Oracle(1)
        self.assertEqual(oracle.decide(native5.visible_direction("buy", [change], 150))["selected_expert"], "F")
        self.assertEqual(oracle.decide(native5.visible_direction("buy", [change], 155))["selected_expert"], "A")

    def test_long_clock_storage_does_not_wrap_at_255(self):
        arc = np.zeros(2,dtype=STEP)
        arc["time"] = [255,295]
        self.assertEqual(arc["time"].tolist(), [255,295])

    def test_invalid_long_schedule_rejected(self):
        adapter = clock(300).dynamic
        with self.assertRaises(ValueError):
            adapter.RegimeConfig(mode="fixed", switch_times_seconds=(300,))
        with self.assertRaises(ValueError):
            adapter.RegimeConfig(mode="fixed", switch_times_seconds=(225, 224))


if __name__ == "__main__":
    unittest.main(verbosity=2)

