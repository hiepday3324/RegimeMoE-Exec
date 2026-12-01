"""Run only the sealed boundary, history and threshold tests."""
from pathlib import Path
import sys
import unittest

sealed = Path(__file__).resolve().parents[2] / "dynamic_dual_clock_final_10k_v1" / "tests"
sys.path.insert(0, str(sealed))
from test_final import FinalSpec

NAMES = ("test_15s_adapter_matches_pilot_at_boundaries_without_extra_scoring",
         "test_static_tie_preserves_original_buy_threshold",
         "test_unobserved_history_cannot_be_inferred",
         "test_intermediate_grid_does_not_include_an_execution_or_terminal_tick")

if __name__ == "__main__":
    suite = unittest.TestSuite(FinalSpec(name) for name in NAMES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
