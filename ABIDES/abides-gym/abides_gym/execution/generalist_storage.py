"""Standalone generalist run storage; it is not a three-expert bundle.

The caller owns the training algorithm and must save at an update boundary.
Its state must include the optimizer, sampler, schedule and validation state.
Only trusted, locally produced checkpoints should be used for resumption.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


SCHEMA = 'abides-generalist-run-v1'
ARTIFACT_SCHEMA = 'abides-generalist-artifact-v1'


def _json_value(value):
    """Canonical JSON round trip rejects unsupported values and NaN/Infinity."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _atomic_write(path, write):
    """Write a complete same-directory temporary file before replacing our file."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_json(path, data):
    encoded = (json.dumps(_json_value(data), sort_keys=True, indent=2) + '\n').encode('utf-8')
    _atomic_write(path, lambda stream: stream.write(encoded))


def _torch_value(value):
    """Convert arrays/scalars to safe primitives; preserve tensors and dict keys."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return _torch_value(value.tolist())
    if isinstance(value, np.generic):
        return _torch_value(value.item())
    if isinstance(value, dict):
        if not all(isinstance(k, (str, int)) and not isinstance(k, bool) for k in value):
            raise TypeError('checkpoint dictionary keys must be strings or integers')
        return {k: _torch_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_torch_value(v) for v in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError('unsupported checkpoint value: {}'.format(type(value).__name__))


def capture_rng():
    """Capture global RNGs. Caller separately saves any NumPy Generator state."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': {'name': name, 'keys': keys.tolist(), 'pos': int(pos),
                  'has_gauss': int(has_gauss), 'cached_gaussian': float(cached)},
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(rng):
    """Restore global RNGs, refusing to silently change CUDA RNG topology."""
    cuda_states = rng['torch_cuda']
    if cuda_states and (not torch.cuda.is_available() or len(cuda_states) != torch.cuda.device_count()):
        raise ValueError('CUDA RNG device count differs from saved run')
    numpy = rng['numpy']
    random.setstate(rng['python'])
    np.random.set_state((numpy['name'], np.asarray(numpy['keys'], dtype=np.uint32),
                         numpy['pos'], numpy['has_gauss'], numpy['cached_gaussian']))
    torch.set_rng_state(rng['torch_cpu'].cpu())
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def _load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=True)


class GeneralistStorage:
    """Own a locked run directory and exact, immutable run identity.

    config and source_fingerprint must be JSON-serializable and fully specify
    every relevant training setting and source/dependency identity. Resume is
    rejected unless both are unchanged. The output directory is never reused as
    a fresh run and files outside this run are not overwritten.
    """
    def __init__(self, directory, config, source_fingerprint, resume=False):
        self.directory = Path(directory)
        self.identity = _json_value({'schema': SCHEMA, 'config': config,
                                     'source_fingerprint': source_fingerprint})
        self.resume = bool(resume)
        self._lock = None

    def __enter__(self):
        if self.resume and not self.directory.is_dir():
            raise FileNotFoundError('resume directory does not exist')
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / 'run.lock').open('a+b')
        try:
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('generalist run is already locked') from error
            identity_path = self.directory / 'run.json'
            resume_path = self.directory / 'training_resume.pt'
            if self.resume:
                if not identity_path.is_file() or not resume_path.is_file():
                    raise FileNotFoundError('resume requires run.json and training_resume.pt')
                saved = json.loads(identity_path.read_text(encoding='utf-8'))
                if saved != self.identity:
                    raise ValueError('resume configuration or source fingerprint differs')
            else:
                if any(p.name != 'run.lock' for p in self.directory.iterdir()):
                    raise FileExistsError('run directory is not empty; use a fresh output')
                _write_json(identity_path, self.identity)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, traceback):
        if self._lock is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def _require_lock(self):
        if self._lock is None:
            raise RuntimeError('generalist storage must be used inside its context')

    def save_resume(self, state):
        self._require_lock()
        if not isinstance(state, dict):
            raise TypeError('trainer state must be a dictionary')
        payload = _torch_value({'schema': SCHEMA, 'identity': self.identity,
                                'state': state, 'rng': capture_rng()})
        _atomic_write(self.directory / 'training_resume.pt', lambda stream: torch.save(payload, stream))

    def load_resume(self, restore_rng=True):
        self._require_lock()
        payload = _load_torch(self.directory / 'training_resume.pt')
        if not isinstance(payload, dict) or payload.get('schema') != SCHEMA or payload.get('identity') != self.identity:
            raise ValueError('checkpoint identity does not match this run')
        if not isinstance(payload.get('state'), dict) or not isinstance(payload.get('rng'), dict):
            raise ValueError('invalid generalist resume checkpoint')
        if restore_rng:
            globals()['restore_rng'](payload['rng'])
        return payload['state']

    def save_artifact(self, model_state, metadata):
        """Publish final G, or finish/reuse this run's identical publication.

        A durable intent identifies the weights and metadata before G.pt is
        written. An interruption at either publication boundary can therefore
        be retried without replacing an unrelated or different artifact.
        """
        self._require_lock()
        weights = self.directory / 'G.pt'
        manifest = self.directory / 'manifest.json'
        pending = self.directory / 'artifact_pending.json'
        if not isinstance(model_state, dict) or not model_state:
            raise ValueError('model_state must be a nonempty state dictionary')
        model_state = _torch_value(model_state)
        if not all(isinstance(k, str) and isinstance(v, torch.Tensor) and bool(torch.isfinite(v).all())
                   for k, v in model_state.items()):
            raise ValueError('model_state must contain finite named tensors')
        meta = _json_value(metadata)
        if not isinstance(meta, dict):
            raise TypeError('artifact metadata must be a dictionary')
        buffer = io.BytesIO()
        torch.save(model_state, buffer)
        serialized = buffer.getvalue()
        expected = {'schema': ARTIFACT_SCHEMA, 'run_identity': self.identity,
                    'metadata': meta, 'weights_sha256': hashlib.sha256(serialized).hexdigest()}
        if manifest.exists():
            existing = json.loads(manifest.read_text(encoding='utf-8'))
            if existing != expected or not weights.is_file() or _digest(weights) != expected['weights_sha256']:
                raise FileExistsError('a different or incomplete generalist artifact already exists')
            return manifest
        if pending.exists():
            intent = json.loads(pending.read_text(encoding='utf-8'))
            if intent != expected:
                raise FileExistsError('artifact publication intent differs from requested artifact')
        else:
            if weights.exists():
                raise FileExistsError('unowned G.pt already exists without publication intent')
            _write_json(pending, expected)
        if weights.exists():
            if not weights.is_file() or _digest(weights) != expected['weights_sha256']:
                raise FileExistsError('existing G.pt differs from publication intent')
        else:
            _atomic_write(weights, lambda stream: stream.write(serialized))
        _write_json(manifest, expected)
        return manifest

    def finish_pending(self, model_state):
        """Complete a staged publication using its saved metadata, if present.

        Returns the manifest dictionary, or None when no intent exists. The
        caller supplies its checkpointed selected model; mismatches are refused.
        """
        self._require_lock()
        pending = self.directory / 'artifact_pending.json'
        if not pending.exists():
            return None
        intent = json.loads(pending.read_text(encoding='utf-8'))
        if (intent.get('schema') != ARTIFACT_SCHEMA or
                intent.get('run_identity') != self.identity or
                not isinstance(intent.get('metadata'), dict)):
            raise ValueError('invalid or mismatched artifact publication intent')
        manifest = self.save_artifact(model_state, intent['metadata'])
        return json.loads(manifest.read_text(encoding='utf-8'))


def load_artifact(directory):
    """Read standalone G artifact and verify its file hash before loading."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != ARTIFACT_SCHEMA:
        raise ValueError('unsupported generalist artifact schema')
    weights = directory / 'G.pt'
    if _digest(weights) != manifest.get('weights_sha256'):
        raise ValueError('generalist weights hash mismatch')
    state = _load_torch(weights)
    if not isinstance(state, dict) or not state or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) and bool(torch.isfinite(v).all())
            for k, v in state.items()):
        raise ValueError('invalid generalist model state')
    return state, manifest
