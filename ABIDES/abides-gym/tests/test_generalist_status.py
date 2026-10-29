"""Run status tracks durable progress and preserves the original failure."""
import json
import numpy as np
import pytest

from abides_gym.execution import generalist_training as trainer


CONFIG = dict(training_setup='rlte-code', profile='rmsc04', device='cpu', seed=7, train_start=10,
              train_seeds=8, validation_start=100, validation_seeds=1,
              test_start=200, test_seeds=1, normalizer_seeds=1,
              updates=2, batch_episodes=2, validation_every=1)


class Market:
    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.steps = 0
        return np.zeros(11, dtype=np.float32)

    def step(self, action):
        self.steps += 1
        return (np.full(11, self.steps, dtype=np.float32), float(action[0]),
                self.steps == 3, {'remaining_quantity': 3-self.steps})

    def close(self):
        pass


def factory(levels, profile):
    return Market()


def evaluator(fail_on_second=False):
    validations = 0

    def run(model, seeds, mean, scale, profile, env_factory):
        nonlocal validations
        if list(seeds) == [100]:
            validations += 1
            if fail_on_second and validations == 2:
                raise RuntimeError('injected validation failure')
        return [dict(seed=seed, reward=1.) for seed in seeds]
    return run


def test_status_records_only_committed_updates_and_preserves_rejected_resume(tmp_path):
    output = tmp_path / 'run'
    with pytest.raises(RuntimeError, match='injected validation failure'):
        trainer.run_generalist(output, CONFIG, env_factory=factory,
                               evaluator=evaluator(True), fingerprint={'test': 'fixed'})
    failed = json.loads((output / 'status.json').read_text())
    assert failed['status'] == 'failed'
    assert failed['error'] == {'type': 'RuntimeError', 'message': 'injected validation failure'}
    assert (failed['committed_updates'], failed['committed_episodes'],
            failed['committed_transitions']) == (1, 2, 6)
    with pytest.raises(ValueError, match='fingerprint differs'):
        trainer.run_generalist(output, dict(CONFIG, seed=8), resume=True, env_factory=factory,
                               evaluator=evaluator(), fingerprint={'test': 'fixed'})
    assert json.loads((output / 'status.json').read_text()) == failed
    trainer.run_generalist(output, CONFIG, resume=True, env_factory=factory,
                           evaluator=evaluator(), fingerprint={'test': 'fixed'})
    completed = json.loads((output / 'status.json').read_text())
    assert completed['status'] == 'complete'
    assert 'error' not in completed
    assert (completed['committed_updates'], completed['committed_episodes'],
            completed['committed_transitions']) == (2, 4, 12)


def test_status_write_failure_does_not_replace_training_failure(tmp_path, monkeypatch, capsys):
    actual = trainer._write_json

    def write(path, record):
        if record.get('status') == 'failed':
            raise OSError('injected status failure')
        return actual(path, record)

    monkeypatch.setattr(trainer, '_write_json', write)
    with pytest.raises(RuntimeError, match='injected validation failure'):
        trainer.run_generalist(tmp_path / 'run', CONFIG, env_factory=factory,
                               evaluator=evaluator(True), fingerprint={'test': 'fixed'})
    assert 'injected status failure' in capsys.readouterr().err
