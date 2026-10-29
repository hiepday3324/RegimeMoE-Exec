"""Persistence tests use no simulator and do not alter existing checkpoints."""
import importlib.util
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import pytest
import torch


PATH = Path(__file__).resolve().parents[1] / 'abides_gym/execution/generalist_storage.py'
SPEC = importlib.util.spec_from_file_location('generalist_storage_tested', PATH)
storage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(storage)

CONFIG = {'updates': 10, 'batch_size': 4, 'std': [1.0, 0.32]}
SOURCE = {'source_hash': 'abc', 'torch': str(torch.__version__)}


def test_resume_restores_rng_optimizer_and_rejects_changed_identity(tmp_path):
    torch.manual_seed(31)
    np.random.seed(31)
    random.seed(31)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    generator = np.random.default_rng(44)
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        run.save_resume({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'update': 3, 'sampler_rng': generator.bit_generator.state})
        expected = (random.random(), np.random.random(), torch.rand(3), generator.random())
    # Re-enter with the same exact identity and restore all global generators.
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE, resume=True) as run:
        saved = run.load_resume()
        restored_generator = np.random.default_rng()
        restored_generator.bit_generator.state = saved['sampler_rng']
        actual = (random.random(), np.random.random(), torch.rand(3), restored_generator.random())
        assert actual[0] == expected[0]
        assert actual[1] == expected[1]
        assert torch.equal(actual[2], expected[2])
        assert actual[3] == expected[3]
        assert saved['update'] == 3
        other = torch.nn.Linear(2, 1)
        other.load_state_dict(saved['model'])
        other_optimizer = torch.optim.Adam(other.parameters())
        other_optimizer.load_state_dict(saved['optimizer'])
        assert len(other_optimizer.state) == len(optimizer.state)
    with pytest.raises(ValueError, match='fingerprint differs'):
        with storage.GeneralistStorage(tmp_path, dict(CONFIG, updates=11), SOURCE, resume=True):
            pass
    with pytest.raises(ValueError, match='fingerprint differs'):
        with storage.GeneralistStorage(tmp_path, CONFIG, dict(SOURCE, source_hash='changed'), resume=True):
            pass
    with pytest.raises(FileExistsError):
        with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE):
            pass


def test_lock_prevents_two_writers(tmp_path):
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE):
        with pytest.raises(RuntimeError, match='already locked'):
            with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE):
                pass


def test_standalone_artifact_roundtrip_and_tamper_detection(tmp_path):
    model = torch.nn.Linear(2, 1)
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        run.save_artifact(model.state_dict(), {'selection': 'best-validation', 'update': 4})
        # Completion is idempotent only for exactly the same weights and metadata.
        run.save_artifact(model.state_dict(), {'selection': 'best-validation', 'update': 4})
        with pytest.raises(FileExistsError):
            run.save_artifact(model.state_dict(), {'selection': 'final'})
    state, manifest = storage.load_artifact(tmp_path)
    assert manifest['schema'] == storage.ARTIFACT_SCHEMA
    assert manifest['metadata']['selection'] == 'best-validation'
    assert torch.equal(state['weight'], model.weight)
    assert not (tmp_path / 'F.pt').exists()
    with (tmp_path / 'G.pt').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        storage.load_artifact(tmp_path)


def test_interrupted_artifact_publication_is_recoverable(tmp_path):
    model = torch.nn.Linear(2, 1)
    metadata = {'selection': 'best-validation', 'update': 2}
    write_json = storage._write_json

    def interrupt_manifest(path, data):
        if Path(path).name == 'manifest.json':
            raise OSError('simulated crash before manifest')
        return write_json(path, data)

    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        run.save_resume({'update': 2})
        with patch.object(storage, '_write_json', side_effect=interrupt_manifest):
            with pytest.raises(OSError, match='simulated crash'):
                run.save_artifact(model.state_dict(), metadata)
    assert (tmp_path / 'artifact_pending.json').is_file()
    assert (tmp_path / 'G.pt').is_file()
    assert not (tmp_path / 'manifest.json').exists()
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE, resume=True) as run:
        with pytest.raises(FileExistsError, match='intent differs'):
            run.save_artifact(model.state_dict(), {'selection': 'different'})
        changed = torch.nn.Linear(2, 1)
        with pytest.raises(FileExistsError, match='intent differs'):
            run.finish_pending(changed.state_dict())
        completed = run.finish_pending(model.state_dict())
        assert completed['metadata'] == metadata
    assert storage.load_artifact(tmp_path)[1]['metadata'] == metadata
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE, resume=True) as run:
        run.save_artifact(model.state_dict(), metadata)


def test_unowned_or_conflicting_weights_are_preserved(tmp_path):
    model = torch.nn.Linear(2, 1)
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        assert run.finish_pending(model.state_dict()) is None
        weights = tmp_path / 'G.pt'
        weights.write_bytes(b'unrelated')
        with pytest.raises(FileExistsError, match='unowned'):
            run.save_artifact(model.state_dict(), {})
        assert weights.read_bytes() == b'unrelated'


def test_bad_save_preserves_previous_resume(tmp_path):
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        run.save_resume({'update': 1})
        previous = (tmp_path / 'training_resume.pt').read_bytes()
        with pytest.raises(TypeError):
            run.save_resume({'unsupported': object()})
        assert (tmp_path / 'training_resume.pt').read_bytes() == previous
        assert run.load_resume(restore_rng=False)['update'] == 1


def test_resume_requires_checkpoint_and_rejects_nonfinite_config(tmp_path):
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE):
        pass
    with pytest.raises(FileNotFoundError, match='requires'):
        with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE, resume=True):
            pass
    with pytest.raises(ValueError):
        storage.GeneralistStorage(tmp_path / 'another', {'lr': float('nan')}, SOURCE)


def test_interrupted_training_matches_uninterrupted(tmp_path):
    def initialize():
        random.seed(14)
        np.random.seed(14)
        torch.manual_seed(14)
        model = torch.nn.Linear(2, 1)
        return model, torch.optim.Adam(model.parameters(), lr=0.01), np.random.default_rng(14)

    def update(model, optimizer, generator):
        x = torch.tensor([[random.random(), np.random.random()]], dtype=torch.float32)
        target = torch.tensor([[generator.random()]], dtype=torch.float32)
        loss = (model(x) - target).square().mean() + torch.rand(()) * 0.001
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model, opt, sampler = initialize()
    for _ in range(6):
        update(model, opt, sampler)
    expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model, opt, sampler = initialize()
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE) as run:
        for _ in range(3):
            update(model, opt, sampler)
        run.save_resume({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                         'sampler_rng': sampler.bit_generator.state, 'update': 3})
    model, opt, sampler = initialize()  # resets all RNGs as a restarted process might
    with storage.GeneralistStorage(tmp_path, CONFIG, SOURCE, resume=True) as run:
        saved = run.load_resume()
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        sampler.bit_generator.state = saved['sampler_rng']
        for _ in range(saved['update'], 6):
            update(model, opt, sampler)
    assert all(torch.equal(expected[name], tensor) for name, tensor in model.state_dict().items())
