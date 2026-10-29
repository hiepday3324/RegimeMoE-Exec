import math

import pytest
import torch
from torch import nn

from abides_gym.execution.generalist_math import (
    LNGeneralist, episode_returns, generalist_loss, ln_std,
)


def _rlte_reference(observation_dim, action_dim, hidden_size):
    # Reproduce the layer-construction and initialization order in RLTE.
    def layer(layer, gain=math.sqrt(2)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.constant_(layer.bias, 0.)
        return layer

    critic = nn.Sequential(
        layer(nn.Linear(observation_dim, hidden_size)), nn.Tanh(),
        layer(nn.Linear(hidden_size, hidden_size)), nn.Tanh(),
        layer(nn.Linear(hidden_size, 1), 1.),
    )
    actor = nn.Sequential(
        layer(nn.Linear(observation_dim, hidden_size)), nn.Tanh(),
        layer(nn.Linear(hidden_size, hidden_size)), nn.Tanh(),
        layer(nn.Linear(hidden_size, action_dim - 1), 1e-5),
    )
    with torch.no_grad():
        actor[-1].bias.fill_(-1.)
        actor[-1].bias[-1] = 1.
    return critic, actor


def test_initialization_matches_rlte_and_inference_interface():
    torch.manual_seed(123)
    critic, actor = _rlte_reference(5, 4, 8)
    torch.manual_seed(123)
    model = LNGeneralist(5, 4, 8, initialization='rlte-code')
    for actual, expected in zip(model.critic.parameters(), critic.parameters()):
        assert torch.equal(actual, expected)
    for actual, expected in zip(model.actor.parameters(), actor.parameters()):
        assert torch.equal(actual, expected)
    state = torch.zeros(3, 5)
    actions, latent, _ = model.act(state, .32, deterministic=True)
    assert torch.equal(latent, model.actor(state))
    assert torch.isfinite(actions).all()
    assert torch.allclose(actions.sum(-1), torch.ones(3))
    assert torch.allclose(actions, model.act(state, .32, deterministic=True)[0])


def test_schedule_endpoints_and_invalid_inputs():
    assert ln_std(0, 400, schedule='rlte-code') == 1.
    assert ln_std(399, 400, schedule='rlte-code') == pytest.approx(.32)
    assert ln_std(1, 2, schedule='rlte-code') == pytest.approx(.32)
    for index, total in [(0, 1), (-1, 2), (2, 2), (0.5, 2), (True, 2)]:
        with pytest.raises(ValueError):
            ln_std(index, total)


def test_full_episode_returns_do_not_cross_episode_boundaries():
    returns = torch.cat((episode_returns([1., 2.]), episode_returns([10., -3.])))
    assert torch.equal(returns, torch.tensor([3., 2., 7., -3.]))
    for rewards in ([], [float('nan')], [[1., 2.]]):
        with pytest.raises(ValueError):
            episode_returns(rewards)


def test_loss_matches_ln_score_function_and_value_weight():
    torch.manual_seed(4)
    model = LNGeneralist(3, 4, 8, initialization='rlte-code')
    observations = torch.randn(4, 3)
    latents = torch.randn(4, 3, requires_grad=True)
    returns = torch.tensor([3., 2., 7., -3.])
    result = generalist_loss(model, observations, latents, returns, .7, objective='rlte-code')
    log_prob, values = model.evaluate_latent(observations, latents, .7)
    advantage = (returns - values).detach()
    normalized = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    actor = -(normalized * log_prob).mean()
    value = .5 * (values - returns).square().mean()
    assert torch.allclose(result['normalized_advantage'], normalized)
    assert torch.allclose(result['loss'], actor + .5 * value)
    result['loss'].backward()
    assert latents.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_loss_rejects_single_transition_and_nonfinite_data():
    model = LNGeneralist(3, 4, 8, initialization='rlte-code')
    with pytest.raises(ValueError):
        generalist_loss(model, torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1), .5, objective='rlte-code')
    with pytest.raises(ValueError):
        generalist_loss(model, torch.zeros(2, 3), torch.zeros(2, 3),
                        torch.tensor([float('nan'), 0.]), .5, objective='rlte-code')
