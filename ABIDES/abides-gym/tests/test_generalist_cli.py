"""CLI and Python calls must resolve the same training contract."""
import importlib.util
from pathlib import Path

import pytest

from abides_gym.execution.generalist_config import resolve_config

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('generalist_training_cli', ROOT / 'train_generalist.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.mark.parametrize('mode', ['paper', 'rlte-code'])
def test_cli_and_api_defaults_match(mode):
    args, config = cli.parse_config(['--output', '/tmp/unused-g-output', '--training-setup', mode])
    assert config == resolve_config({'training_setup': mode})
    assert config['test_seeds'] == (10000 if mode == 'paper' else 2)
    assert args.output == '/tmp/unused-g-output' and not args.resume


def test_omitted_mode_is_paper_for_cli_and_api():
    _, config = cli.parse_config(['--output', '/tmp/unused-g-output'])
    assert config == resolve_config({})
    assert config['training_setup'] == 'paper'
    assert config['seed_strategy'] == 'fresh'
    assert config['observation_normalization'] == 'fixed-units'


@pytest.mark.parametrize('mode', ['paper', 'rlte-code'])
def test_explicit_test_episode_override_is_preserved(mode):
    _, config = cli.parse_config(['--output', '/tmp/unused-g-output',
                                  '--training-setup', mode, '--test-seeds', '1'])
    assert config['test_seeds'] == 1


def test_invalid_fresh_budget_fails_during_argument_processing():
    with pytest.raises(SystemExit) as error:
        cli.parse_config(['--output', '/tmp/unused-g-output', '--updates', '2',
                          '--batch-episodes', '2', '--train-seeds', '1'])
    assert error.value.code == 2
