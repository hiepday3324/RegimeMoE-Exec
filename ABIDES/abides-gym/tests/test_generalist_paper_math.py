"""Check LN paper math separately from the legacy RLTE-code variant."""
import math

import pytest
import torch

from abides_gym.execution.generalist_math import LNGeneralist, generalist_loss, ln_std


def test_helpers_default_to_paper_and_accept_one_transition():
    model = LNGeneralist()
    assert model.action_dim == 7 and model.initialization == 'paper'
    assert torch.equal(model.actor[-1].bias, -torch.ones(6))
    assert ln_std(1, 2) == pytest.approx(math.sqrt(.1))
    result = generalist_loss(model, torch.zeros(1, 11), torch.zeros(1, 6),
                            torch.ones(1), 1.)
    assert result['normalized_advantage'] is None
    assert result['value_loss'].item() == pytest.approx(1.)


def test_paper_initialization_matches_gains_and_bias():
    torch.manual_seed(7)
    model = LNGeneralist(11, 4, 128, initialization='paper')
    for network in (model.actor, model.critic):
        for index in (0, 2, 4):
            layer = network[index]
            gain = 1e-5 if network is model.actor and index == 4 else .01
            w = layer.weight.detach()
            gram = w.T @ w if w.shape[0] >= w.shape[1] else w @ w.T
            assert torch.allclose(gram, torch.eye(gram.shape[0]) * gain ** 2,
                                  atol=1e-10, rtol=2e-5)
            expected_bias = -torch.ones_like(layer.bias) if network is model.actor and index == 4 else torch.zeros_like(layer.bias)
            assert torch.equal(layer.bias.detach(), expected_bias)
    actions, latent, value = model.act(torch.zeros(1, 11), 1., deterministic=True)
    assert torch.equal(latent, torch.tensor([[-1., -1., -1.]]))
    expected = torch.softmax(torch.tensor([[-1., -1., -1., 0.]]), dim=1)
    assert torch.allclose(actions, expected)
    assert value.item() == 0.
    with pytest.raises(ValueError, match='initialization'):
        LNGeneralist(initialization='bad')


def test_paper_interpolates_variance_not_standard_deviation():
    assert ln_std(0, 401, schedule='paper') == 1.
    assert ln_std(200, 401, schedule='paper') == pytest.approx(math.sqrt(.55))
    assert ln_std(400, 401, schedule='paper') == pytest.approx(math.sqrt(.1))
    assert ln_std(200, 401, schedule='rlte-code') == pytest.approx(.66)
    with pytest.raises(ValueError, match='schedule'):
        ln_std(0, 2, schedule='unknown')


def test_paper_raw_advantage_policy_gradient_and_full_value_mse():
    torch.manual_seed(9)
    model = LNGeneralist(3, 4, 8, initialization='paper')
    observations = torch.randn(5, 3)
    latents = torch.randn(5, 3, requires_grad=True)
    returns = torch.tensor([5., -2., 1., 9., 4.])
    result = generalist_loss(model, observations, latents, returns, .7, objective='paper')
    log_prob, values = model.evaluate_latent(observations, latents, .7)
    raw_advantage = (returns - values).detach()
    expected_actor = -(raw_advantage * log_prob).mean()
    expected_value = (values - returns).square().mean()
    assert torch.equal(result['policy_advantage'], raw_advantage)
    assert result['normalized_advantage'] is None
    assert torch.allclose(result['actor_loss'], expected_actor)
    assert torch.allclose(result['value_loss'], expected_value)
    assert torch.allclose(result['loss'], expected_actor + expected_value)
    result['loss'].backward()
    assert latents.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_paper_loss_one_transition_and_invalid_objective():
    model = LNGeneralist(3, 4, 8, initialization='paper')
    result = generalist_loss(model, torch.zeros(1, 3), torch.zeros(1, 3),
                             torch.ones(1), 1., objective='paper')
    assert torch.isfinite(result['loss'])
    assert result['advantage_std'].item() == 0.
    with pytest.raises(ValueError, match='objective'):
        generalist_loss(model, torch.zeros(1, 3), torch.zeros(1, 3),
                        torch.ones(1), 1., objective='bad')
