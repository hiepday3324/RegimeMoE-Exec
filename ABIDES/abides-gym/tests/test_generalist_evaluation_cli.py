"""Standalone G loader, holdout enforcement, and output protection."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / name))
from abides_gym.execution.generalist_math import LNGeneralist
from abides_gym.execution.generalist_storage import GeneralistStorage, load_artifact

spec = importlib.util.spec_from_file_location('standalone_g_evaluation', ROOT / 'evaluate_generalist.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture(params=[4, 7])
def artifact(tmp_path, request):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    dim = request.param
    model = LNGeneralist(action_dim=dim, initialization='rlte-code' if dim == 4 else 'paper')
    metadata = dict(trained=True, market_profile='xu2025', observation_dim=11, action_dim=dim,
                    hidden_size=128, observation_mean=[0.] * 11, observation_scale=[1.] * 11,
                    partitions=dict(training_seeds=[7, 8], validation_seeds=[9], test_seeds=[10]))
    if dim == 7:
        metadata.update(training_setup='paper', limit_levels=5)
    directory = tmp_path / 'g'
    with GeneralistStorage(directory, {}, {}) as storage:
        storage.save_artifact(model.state_dict(), metadata)
    return directory, model


def test_loads_weights_and_writes_new_holdout_report_and_ledgers(artifact, tmp_path):
    directory, original = artifact
    seen = []
    def evaluator(model, seeds, mean, scale, profile, fill_callback, progress):
        assert profile == 'xu2025' and seeds == [11, 12]
        np.testing.assert_array_equal(mean, np.zeros(11))
        np.testing.assert_array_equal(scale, np.ones(11))
        assert not model.training
        assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), original.state_dict().values()))
        for seed in seeds:
            row = dict(seed=seed, reward=0.)
            fill_callback(seed, [], row)
            seen.append(row)
        return seen

    output = tmp_path / 'evaluation.json'
    report = cli.run_evaluation(directory, output, [11, 12], evaluator=evaluator)
    assert report['status'] == 'complete'
    assert json.loads(output.read_text()) == report
    assert set(report['fill_ledgers']) == {'11', '12'}
    for path in report['fill_ledgers'].values():
        assert Path(path).read_text().startswith('seed,fill_id,')


def test_overlap_and_duplicate_seeds_rejected_before_output(artifact, tmp_path):
    directory, _ = artifact
    output = tmp_path / 'evaluation.json'
    for seeds in ([8], [9], [10], [11, 11]):
        with pytest.raises(ValueError):
            cli.run_evaluation(directory, output, seeds)
    assert not output.exists() and not output.with_suffix('.fills').exists()


def test_existing_report_and_ledger_directory_are_preserved(artifact, tmp_path):
    directory, _ = artifact
    output = tmp_path / 'evaluation.json'
    output.write_text('existing result')
    with pytest.raises(FileExistsError):
        cli.run_evaluation(directory, output, [11])
    assert output.read_text() == 'existing result'
    output.unlink()
    ledger_dir = output.with_suffix('.fills')
    ledger_dir.mkdir()
    sentinel = ledger_dir / 'existing.csv'
    sentinel.write_text('keep')
    with pytest.raises(FileExistsError):
        cli.run_evaluation(directory, output, [11])
    assert not output.exists() and sentinel.read_text() == 'keep'


def test_compact_training_range_enforces_holdout_before_output(artifact, tmp_path):
    directory, _ = artifact
    state, manifest = load_artifact(directory)
    metadata = manifest['metadata']
    metadata['partitions'] = dict(training_seeds={'start': 100, 'count': 512000},
                                  validation_seeds=[900000], test_seeds=[1000000])
    with GeneralistStorage(tmp_path / 'range', {}, {}) as storage:
        storage.save_artifact(state, metadata)
    for index, seed in enumerate([100, 512099, 900000, 1000000]):
        output = tmp_path / ('forbidden-{}.json'.format(index))
        with pytest.raises(ValueError, match='overlap'):
            cli.run_evaluation(tmp_path / 'range', output, [seed])
        assert not output.exists()


@pytest.mark.parametrize('changes', [
    {'action_dim': True}, {'action_dim': 4.0}, {'action_dim': 2},
    {'hidden_size': 64}, {'limit_levels': 42}, {'training_setup': 'unknown'},
])
def test_rejects_inconsistent_model_metadata_before_output(artifact, tmp_path, changes):
    directory, _ = artifact
    state, manifest = load_artifact(directory)
    metadata = dict(manifest['metadata'], **changes)
    with GeneralistStorage(tmp_path / 'invalid', {}, {}) as storage:
        storage.save_artifact(state, metadata)
    output = tmp_path / 'invalid-result.json'
    with pytest.raises(ValueError):
        cli.run_evaluation(tmp_path / 'invalid', output, [11])
    assert not output.exists()
