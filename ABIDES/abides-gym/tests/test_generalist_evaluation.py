"""Focused deterministic G evaluation and fill-reconciliation tests."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for name in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(ROOT / name))

from abides_gym.execution.actor_critic import LogisticNormalActorCritic
from abides_gym.execution.distributions import logistic_transform
from abides_gym.execution.fills import ExecutionFill
from abides_gym.execution.generalist_evaluation import evaluate_generalist


class FixtureEnv:
    parent_order_size = 1000
    direction = 'SELL'
    entry_price = 100

    def __init__(self):
        self.kernel = SimpleNamespace(current_time=0)
        self.gym_agent = SimpleNamespace(execution_fills=[], episode_executed_orders=[])
        self.actions = []
        self.closed = False

    def seed(self, seed):
        self.market_seed = seed

    def reset(self):
        return np.zeros((11, 1), dtype=np.float32)

    def step(self, action):
        self.actions.append(action.copy())
        index = len(self.actions)
        quantity, price = ((400, 101), (600, 99))[index - 1]
        self.gym_agent.execution_fills.append(ExecutionFill(
            index, index, 'SELL', quantity, price, index * 10, index * 10 + 1))
        self.gym_agent.episode_executed_orders.append(object())
        pnl = quantity * (price - self.entry_price) / self.parent_order_size
        executed = (400, 1000)[index - 1]
        self.kernel.current_time = index * 10
        return np.zeros((11, 1), dtype=np.float32), pnl, index == 2, {
            'slippage_reward': pnl, 'late_penalty_reward': 0.,
            'executed_quantity': executed, 'remaining_quantity': 1000 - executed,
            'execution_cost': (0.4, 1.0)[index - 1],
        }

    def close(self):
        self.closed = True


def make_model():
    model = LogisticNormalActorCritic(11, 4, 8)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.actor[-1].bias.copy_(torch.tensor([0., 1., -1.]))
    return model


def test_deterministic_action_and_reconciled_metrics():
    model = make_model()
    model.train()
    environments, ledgers, progress = [], [], []

    def factory(levels, profile):
        assert (levels, profile) == (2, 'xu2025')
        env = FixtureEnv()
        environments.append(env)
        return env

    rows = evaluate_generalist(model, [21, 22], np.zeros(11), np.ones(11),
                               env_factory=factory, progress=progress.append,
                               fill_callback=lambda *args: ledgers.append(args))
    expected = logistic_transform(np.array([0., 1., -1.]))
    for env in environments:
        assert env.closed
        for action in env.actions:
            np.testing.assert_allclose(action, expected)
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert len(rows) == 2 and [r['seed'] for r in rows] == [21, 22]
    for row, (_, fills, reported) in zip(rows, ledgers):
        assert row is reported
        assert row['action_selection'] == 'deterministic_transform_of_latent_mean'
        assert row['reward'] == pytest.approx(-0.2)
        assert row['slippage_reward'] == pytest.approx(-0.2)
        assert row['realized_fill_pnl'] == -200
        assert row['execution_cost'] == pytest.approx(1.)
        assert (row['executed'], row['remaining'], row['fill_count']) == (1000, 0, 2)
        assert [f['decision_step'] for f in fills] == [1, 2]
    assert sum(p['event'] == 'evaluation_step' for p in progress) == 4


def test_bad_observation_closes_env_and_restores_model_mode():
    model = make_model()
    model.train()
    env = FixtureEnv()
    env.reset = lambda: np.full(11, np.nan)
    with pytest.raises(ValueError, match='11 finite'):
        evaluate_generalist(model, [1], np.zeros(11), np.ones(11),
                            env_factory=lambda *_: env)
    assert env.closed and model.training


def test_bad_preprocessing_fails_before_environment():
    with pytest.raises(ValueError, match='preprocessing'):
        evaluate_generalist(make_model(), [1], np.zeros(11), np.zeros(11),
                            env_factory=lambda *_: pytest.fail('must not create environment'))
