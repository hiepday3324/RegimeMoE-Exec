"""Explicit, audited worker-count-only fork of a stopped generalist run."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT/'ABIDES'/package))
import torch
from abides_gym.execution.generalist_config import resolve_config
from abides_gym.execution.generalist_storage import GeneralistStorage, _atomic_write, _write_json
from abides_gym.execution.generalist_training import _source_fingerprint, _write_status


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x,y in zip(a,b): equal(x,y)
    else:
        assert a == b


def migrate(source, target, workers):
    source, target = source.resolve(), target.resolve()
    if target.exists(): raise FileExistsError(str(target))
    with (source/'run.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        originals = {p.name:digest(p) for p in source.iterdir() if p.is_file()}
        old = json.loads((source/'run.json').read_text())
        payload = torch.load(source/'training_resume.pt', map_location='cpu', weights_only=True)
        if payload['identity'] != old or payload['schema'] != old['schema']:
            raise ValueError('checkpoint identity does not match parent run')
        fingerprint = _source_fingerprint()
        if old['source_fingerprint'] != fingerprint:
            raise ValueError('source/runtime fingerprint differs; worker-only migration refused')
        config = old['config']['config']
        if config['collection'] != 'parallel' or config['training_setup'] != 'paper':
            raise ValueError('requires existing parallel paper run')
        if not 0 < payload['state']['update'] < config['updates']:
            raise ValueError('requires an unfinished committed training checkpoint')
        if workers == config['workers']: raise ValueError('worker count unchanged')
        new = copy.deepcopy(old)
        new['config']['config']['workers'] = workers
        new['config']['config'] = resolve_config(new['config']['config'])
        new['config']['batch_contract']['parallel_environments'] = workers
        expected = copy.deepcopy(old)
        expected['config']['config']['workers'] = workers
        expected['config']['batch_contract']['parallel_environments'] = workers
        assert new == expected, 'unexpected configuration changes'
        migrated = dict(payload, identity=new)
        target.mkdir(parents=True, exist_ok=False)
        with GeneralistStorage(target, new['config'], fingerprint) as store:
            assert store.identity == new
            _atomic_write(target/'training_resume.pt', lambda f:torch.save(migrated,f))
            saved = torch.load(target/'training_resume.pt',map_location='cpu',weights_only=True)
            equal(saved['state'],payload['state'])
            equal(saved['rng'],payload['rng'])
            equal(store.load_resume(restore_rng=False),payload['state'])
            _write_status(store,'ready')
            record = dict(schema='worker-count-migration-v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
                parent=str(source),destination=str(target),old_workers=config['workers'],new_workers=workers,
                changed_identity_fields=['config.config.workers','config.batch_contract.parallel_environments'],
                parent_file_sha256=originals,initial_migrated_checkpoint_sha256=digest(target/'training_resume.pt'),
                source_fingerprint_unchanged=True,state_exactly_preserved=True,rng_exactly_preserved=True,
                committed_updates=payload['state']['update'],committed_episodes=payload['state']['episodes'],
                committed_transitions=payload['state']['transitions'])
            _write_json(target/'migration.json',record)
        with GeneralistStorage(target,new['config'],fingerprint,resume=True) as store:
            equal(store.load_resume(restore_rng=False),payload['state'])
        assert originals == {p.name:digest(p) for p in source.iterdir() if p.is_file()}
        print(json.dumps(record,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,required=True)
    args=parser.parse_args()
    migrate(args.source,args.output,args.workers)
