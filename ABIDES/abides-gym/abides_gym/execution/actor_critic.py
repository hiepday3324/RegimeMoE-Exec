"""Logistic-Normal actor and independent critic; PyTorch is optional elsewhere."""

import math
import torch
from torch import nn
from torch.distributions import Normal


def to_simplex(latent: torch.Tensor) -> torch.Tensor:
    """Stable additive-log-ratio transform with the inactive logit fixed to zero."""
    return torch.softmax(torch.cat((latent, torch.zeros_like(latent[..., :1])), -1), -1)


class LogisticNormalActorCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden_size: int = 128):
        super().__init__()
        if observation_dim < 1 or action_dim < 2 or hidden_size < 1:
            raise ValueError("invalid network dimensions")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size

        def network(output_size):
            return nn.Sequential(
                nn.Linear(observation_dim, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, output_size),
            )

        self.actor = network(action_dim - 1)
        self.critic = network(1)
        # Explicit paper-style initialization, not the uploaded code's last-logit +1.
        nn.init.constant_(self.actor[-1].bias, -1.0)

    def distribution(self, observation: torch.Tensor, std: float) -> Normal:
        if not math.isfinite(std) or std <= 0:
            raise ValueError("std must be finite and positive (not a variance)")
        mean = self.actor(observation)
        return Normal(mean, torch.full_like(mean, std))

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation).squeeze(-1)

    @torch.no_grad()
    def act(self, observation: torch.Tensor, std: float, deterministic=False):
        distribution = self.distribution(observation, std)
        latent = distribution.mean if deterministic else distribution.sample()
        # Store latent in the rollout. Never invert rounded or underflowed actions.
        return to_simplex(latent), latent, self.value(observation)

    def evaluate_latent(
        self, observation: torch.Tensor, latent: torch.Tensor, std: float
    ):
        distribution = self.distribution(observation, std)
        # Score-function estimator: sampled latent is fixed during differentiation.
        joint_log_prob = distribution.log_prob(latent.detach()).sum(dim=-1)
        return joint_log_prob, self.value(observation)

    def action_log_density(
        self, observation: torch.Tensor, action: torch.Tensor, std: float
    ):
        """Full interior density, for diagnostics; not defined on exact boundaries."""
        if (
            not torch.isfinite(action).all()
            or torch.any(action <= 0)
            or not torch.allclose(
                action.sum(-1), torch.ones_like(action[..., 0]), atol=1e-6, rtol=0
            )
        ):
            raise ValueError("density requires strictly positive simplex actions")
        fixed_action = action.detach()
        latent = fixed_action[..., :-1].log() - fixed_action[..., -1:].log()
        log_prob, _ = self.evaluate_latent(observation, latent, std)
        return log_prob - fixed_action.log().sum(-1)
