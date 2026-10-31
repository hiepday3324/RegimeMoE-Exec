"""External cutoffs must not become completed G episodes or optimizer batches."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from abides_gym.execution import generalist_training as training
from abides_gym.execution.fills import ExecutionFill
from abides_gym.execution.generalist_evaluation import evaluate_generalist
from abides_gym.execution.generalist_math import LNGeneralist


class TerminalMarket:
    parent_order_size = 1000
    direction = 'SELL'
    entry_price = 100

    def __init__(self, completion):
        self.completion = completion
        self.closed = False
        self.kernel = SimpleNamespace(current_time=10)
        self.gym_agent = SimpleNamespace(execution_fills=[], episode_executed_orders=[])

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        return np.zeros(11, dtype=np.float32)

    def step(self, action):
        completed = self.completion in ('parent_complete', 'metadata-free')
        executed = self.parent_order_size if completed else 0
        penalty = 0. if completed else -1.
        if completed:
            self.gym_agent.execution_fills.append(
                ExecutionFill(1, 1, 'SELL', executed, self.entry_price, 9, 10))
            self.gym_agent.episode_executed_orders.append(object())
        info = dict(executed_quantity=executed,
                    remaining_quantity=self.parent_order_size - executed,
                    slippage_reward=0., late_penalty_reward=penalty, execution_cost=0.)
        if self.completion == 'TimeLimit.truncated':
            info['TimeLimit.truncated'] = True
        elif self.completion != 'metadata-free':
            info['timing'] = dict(
                termination_reason=self.completion,
                transition_time_ns=100 if self.completion == 'deadline' else 10,
                execution_deadline_ns=100)
        return np.zeros(11, dtype=np.float32), penalty, True, info

    def close(self):
        self.closed = True


def run_consumer(consumer, env, callbacks):
    model = LNGeneralist(hidden_size=8)
    model.train()
    factory = lambda *_: env
    if consumer == 'collect':
        result = training.collect_episode(model, 7, np.zeros(11), np.ones(11),
                                          1., 'xu2025', env_factory=factory)
    elif consumer == 'normalizer':
        result = training.fit_observation_normalizer(
            [7], 'xu2025', env_factory=factory, limit_levels=5)
    else:
        result = evaluate_generalist(model, [7], np.zeros(11), np.ones(11),
                                     env_factory=factory,
                                     fill_callback=lambda *args: callbacks.append(args))
    return result, model


@pytest.mark.parametrize('consumer', ['collect', 'normalizer', 'evaluate'])
@pytest.mark.parametrize('completion', ['kernel_stop', 'TimeLimit.truncated'])
def test_explicit_external_cutoff_is_rejected_and_environment_closes(consumer, completion):
    env = TerminalMarket(completion)
    callbacks = []
    with pytest.raises(RuntimeError, match='incomplete generalist episode'):
        run_consumer(consumer, env, callbacks)
    assert env.closed
    assert callbacks == []


@pytest.mark.parametrize('completion', ['kernel_stop', 'TimeLimit.truncated'])
@pytest.mark.parametrize('was_training', [True, False])
def test_failed_evaluation_restores_model_mode_and_emits_no_fill_callback(completion, was_training):
    model = LNGeneralist(hidden_size=8)
    model.train(was_training)
    env = TerminalMarket(completion)
    callbacks = []
    with pytest.raises(RuntimeError, match='incomplete generalist episode'):
        evaluate_generalist(model, [7], np.zeros(11), np.ones(11),
                            env_factory=lambda *_: env,
                            fill_callback=lambda *args: callbacks.append(args))
    assert env.closed
    assert model.training == was_training
    assert callbacks == []


@pytest.mark.parametrize('consumer', ['collect', 'normalizer', 'evaluate'])
@pytest.mark.parametrize('completion', ['parent_complete', 'deadline', 'metadata-free'])
def test_true_terminals_and_legacy_environment_contract_remain_usable(consumer, completion):
    env = TerminalMarket(completion)
    callbacks = []
    result, model = run_consumer(consumer, env, callbacks)
    assert env.closed and model.training
    if consumer == 'collect':
        observations, latents, rewards, remaining = result
        assert len(observations) == len(latents) == len(rewards) == 1
        assert remaining == (1000 if completion == 'deadline' else 0)
    elif consumer == 'normalizer':
        mean, scale = result
        np.testing.assert_array_equal(mean, np.zeros(11))
        np.testing.assert_array_equal(scale, np.ones(11))
    else:
        assert len(result) == len(callbacks) == 1
        assert result[0]['remaining'] == (1000 if completion == 'deadline' else 0)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_nested_equal(first, second)
    else:
        assert left == right


def test_partial_batch_does_not_step_optimizer_and_resume_replays_sampled_actions(tmp_path, monkeypatch):
    config = dict(training_setup='paper', profile='rmsc04', device='cpu', seed=7,
                  train_start=10, train_seeds=4, validation_start=100, validation_seeds=1,
                  test_start=200, test_seeds=1, updates=2, batch_episodes=2,
                  validation_every=2)
    fingerprint = {'fixture': 'external-cutoff-transaction'}

    class TrainingMarket:
        def __init__(self, records, fail_seed):
            self.records, self.fail_seed = records, fail_seed
            self.closed = False

        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            return np.asarray([self.seed_value / 100.] + [0.] * 10, dtype=np.float32)

        def step(self, action):
            self.records.append((self.seed_value, np.asarray(action).copy()))
            reason = 'kernel_stop' if self.seed_value == self.fail_seed else 'parent_complete'
            return self.reset(), float(action[0] - action[-1]), True, {
                'remaining_quantity': 1000 if reason == 'kernel_stop' else 0,
                'timing': {'termination_reason': reason}}

        def close(self):
            self.closed = True

    environments = []

    def factory(records, fail_seed=None):
        def create(*_):
            env = TrainingMarket(records, fail_seed)
            environments.append(env)
            return env
        return create

    def evaluator(model, seeds, *args, **kwargs):
        return [dict(seed=seed, reward=0.) for seed in seeds]

    def snapshot(path):
        return torch.load(path / 'training_resume.pt', map_location='cpu', weights_only=True)['state']

    full_actions, interrupted_actions, replayed_actions = [], [], []
    reference, interrupted = tmp_path / 'reference', tmp_path / 'interrupted'
    training.run_generalist(reference, config, env_factory=factory(full_actions),
                            evaluator=evaluator, fingerprint=fingerprint)
    step_calls = []
    original_step = torch.optim.Adam.step

    def count_step(self, *args, **kwargs):
        step_calls.append(True)
        return original_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, 'step', count_step)
    with pytest.raises(RuntimeError, match='incomplete generalist episode'):
        training.run_generalist(interrupted, config,
                                env_factory=factory(interrupted_actions, fail_seed=12),
                                evaluator=evaluator, fingerprint=fingerprint)
    durable = snapshot(interrupted)
    assert (durable['update'], durable['episodes'], durable['transitions']) == (1, 2, 2)
    assert len(step_calls) == 1
    assert not (interrupted / 'manifest.json').exists()

    training.run_generalist(interrupted, config, resume=True,
                            env_factory=factory(replayed_actions),
                            evaluator=evaluator, fingerprint=fingerprint)
    assert len(step_calls) == 2
    uninterrupted, resumed = snapshot(reference), snapshot(interrupted)
    for key in ('model', 'optimizer', 'sampler_state', 'best_model', 'update',
                'episodes', 'transitions', 'mean', 'scale', 'best_update', 'best_score'):
        assert_nested_equal(uninterrupted[key], resumed[key])
    assert full_actions[2][0] == interrupted_actions[2][0] == replayed_actions[0][0] == 12
    np.testing.assert_array_equal(full_actions[2][1], interrupted_actions[2][1])
    np.testing.assert_array_equal(full_actions[2][1], replayed_actions[0][1])
    assert all(env.closed for env in environments)
