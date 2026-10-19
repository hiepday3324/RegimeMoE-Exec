"""Policy index mapping smoke tests independent of Gym/Torch."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / 'abides_gym/execution/mode_selection.py'
spec = importlib.util.spec_from_file_location('mode_selection_under_test', PATH)
mode_selection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mode_selection)

@pytest.mark.parametrize('mode,index', [('moe',None), ('f',0),('g',1),('single',1),('a',2)])
def test_explicit_modes(mode,index):
    assert mode_selection.select_expert_index(mode,3) == index

@pytest.mark.parametrize('bad', ['F','A','unknown','',None])
def test_unsupported_mode_fails_before_evaluation(bad):
    with pytest.raises(ValueError,match='unsupported evaluation mode'):
        mode_selection.select_expert_index(bad,3)

def test_wrong_expert_count_fails():
    with pytest.raises(ValueError,match='three ordered'):
        mode_selection.select_expert_index('moe',2)
