import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="install the train extra for policy tests")
from abides_ln.policy import LogisticNormalActorCritic, to_simplex
from abides_ln.toy_env import ToyExecutionEnv
from abides_ln.train import discounted_returns, train


def test_network_shapes_and_simplex():
    model = LogisticNormalActorCritic(23, 7)
    action, latent, value = model.act(torch.zeros(4, 23), std=0.5)
    assert action.shape == (4, 7) and latent.shape == (4, 6) and value.shape == (4,)
    torch.testing.assert_close(action.sum(-1), torch.ones(4))
    assert not action.requires_grad and not latent.requires_grad
    assert torch.all(model.actor[-1].bias == -1)


def test_extreme_logits_remain_finite():
    result = to_simplex(torch.tensor([1000.0, -1000.0]))
    assert torch.isfinite(result).all()
    assert result.sum() == 1


def test_latent_score_equals_transformed_density_score():
    torch.manual_seed(5)
    model = LogisticNormalActorCritic(3, 4).double()
    obs = torch.zeros(2, 3, dtype=torch.float64)
    latent = torch.tensor([[0.2, -0.4, 0.6], [0.1, 0.3, -0.1]], dtype=torch.float64)
    params = tuple(model.actor.parameters())
    log_latent, _ = model.evaluate_latent(obs, latent, 0.5)
    grad_latent = torch.autograd.grad(log_latent.sum(), params)
    log_action = model.action_log_density(obs, to_simplex(latent), 0.5)
    grad_action = torch.autograd.grad(log_action.sum(), params)
    for left, right in zip(grad_latent, grad_action):
        torch.testing.assert_close(left, right)


def test_sample_is_detached_during_score_function_update():
    model = LogisticNormalActorCritic(3, 4)
    latent = torch.randn(2, 3, requires_grad=True)
    log_prob, _ = model.evaluate_latent(torch.zeros(2, 3), latent, 1.0)
    log_prob.sum().backward()
    assert latent.grad is None
    assert model.actor[-1].bias.grad is not None


def test_returns_bootstrap_only_when_caller_supplies_value():
    assert discounted_returns([1, 2, 3]) == [6, 5, 3]
    assert discounted_returns([1, 2, 3], bootstrap=4) == [10, 9, 7]


def test_two_training_updates_are_finite_and_change_actor():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    initial = LogisticNormalActorCritic(23, 7)
    model, metrics = train(ToyExecutionEnv(), updates=2, episodes_per_update=2, seed=7)
    assert len(metrics) == 2
    assert not torch.equal(initial.actor[-1].weight, model.actor[-1].weight)
    assert all(
        np.isfinite(m["actor_loss"]) and np.isfinite(m["critic_loss"]) for m in metrics
    )
    assert metrics[-1]["variance"] == pytest.approx(0.1)
    assert all(torch.isfinite(p).all() for p in model.parameters())
