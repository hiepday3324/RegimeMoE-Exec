"""Missing calibration dependencies must fail before expensive simulations."""
import builtins
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / name))

from abides_gym.execution import learning


class TrainingDependencyTests(unittest.TestCase):
    def test_missing_skopt_has_the_correct_install_command(self):
        original_import = builtins.__import__

        def import_without_skopt(name, *args, **kwargs):
            if name == 'skopt' or name.startswith('skopt.'):
                raise ModuleNotFoundError("No module named 'skopt'", name='skopt')
            return original_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=import_without_skopt):
            with self.assertRaisesRegex(RuntimeError, 'scikit-optimize==0.10.2'):
                learning._load_router_optimizer()

    def test_training_checks_dependencies_before_screening(self):
        with patch.object(learning, '_load_router_optimizer',
                          side_effect=RuntimeError('dependency unavailable')):
            with patch.object(learning, 'screen_training_seeds') as screen:
                with self.assertRaisesRegex(RuntimeError, 'dependency unavailable'):
                    learning.run_training('unused-output')
                screen.assert_not_called()

    def test_calibration_checks_dependencies_before_normalizer_rollouts(self):
        with patch.object(learning, '_load_router_optimizer',
                          side_effect=RuntimeError('dependency unavailable')):
            with patch.object(learning, 'fit_router_normalizer') as fit:
                with self.assertRaisesRegex(RuntimeError, 'dependency unavailable'):
                    learning.calibrate_router([], [7], [8])
                fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
