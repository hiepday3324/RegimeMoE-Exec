"""LN-style network and full-episode actor-critic math for generalist training.

The model retains the existing LogisticNormalActorCritic inference interface.
Rollout collection, checkpointing, and optimizer ownership belong to the trainer.
"""
import math

import torch
from torch import nn

from .actor_critic import LogisticNormalActorCritic


def _layer(input_size, output_size, gain=math.sqrt(2.0)):
    layer = nn.Linear(input_size, output_size)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class LNGeneralist(LogisticNormalActorCritic):
    """Independent networks with paper or original RLTE-code initialization."""

    def __init__(self, observation_dim=11, action_dim=7, hidden_size=128,
                 initialization='paper'):
        # Build and initialize the critic first, as in RLTE. Calling the base
        # constructor first would consume an unrelated initialization RNG stream.
        nn.Module.__init__(self)
        if observation_dim < 1 or action_dim < 2 or hidden_size < 1:
            raise ValueError('invalid network dimensions')
        if initialization not in ('rlte-code', 'paper'):
            raise ValueError('initialization must be rlte-code or paper')
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.initialization = initialization
        hidden_gain = .01 if initialization == 'paper' else math.sqrt(2.0)
        critic_gain = .01 if initialization == 'paper' else 1.0
        self.critic = nn.Sequential(
            _layer(observation_dim, hidden_size, hidden_gain), nn.Tanh(),
            _layer(hidden_size, hidden_size, hidden_gain), nn.Tanh(),
            _layer(hidden_size, 1, critic_gain),
        )
        self.actor = nn.Sequential(
            _layer(observation_dim, hidden_size, hidden_gain), nn.Tanh(),
            _layer(hidden_size, hidden_size, hidden_gain), nn.Tanh(),
            _layer(hidden_size, action_dim - 1, 1e-5),
        )
        with torch.no_grad():
            self.actor[-1].bias.fill_(-1.0)
            if initialization == 'rlte-code':
                self.actor[-1].bias[-1] = 1.0


def ln_std(update_index, total_updates, schedule='paper'):
    """Normal std for the RLTE-code or paper schedule, inclusive at both ends.

    The paper interpolates *variance*; the Normal constructor expects std.
    """
    if (isinstance(update_index, bool) or isinstance(total_updates, bool)
            or not isinstance(update_index, int) or not isinstance(total_updates, int)
            or total_updates < 2 or not 0 <= update_index < total_updates):
        raise ValueError('schedule requires 0 <= update_index < total_updates and total_updates >= 2')
    fraction = update_index / (total_updates - 1)
    if schedule == 'rlte-code':
        return 1.0 + (0.32 - 1.0) * fraction
    if schedule == 'paper':
        return math.sqrt(1.0 + (0.1 - 1.0) * fraction)
    raise ValueError('schedule must be rlte-code or paper')


def episode_returns(rewards):
    """Undiscounted reward-to-go for one complete episode, without scaling."""
    rewards = torch.as_tensor(rewards)
    if not rewards.is_floating_point():
        rewards = rewards.to(torch.float32)
    if rewards.ndim != 1 or rewards.numel() == 0 or not torch.isfinite(rewards).all():
        raise ValueError('rewards must be a nonempty finite one-dimensional episode')
    return rewards.flip(0).cumsum(0).flip(0)


def generalist_loss(model, observations, latents, returns, std, objective='paper'):
    """Compute the paper or RLTE-code loss on a batch of sampled transitions.

    Targets must respect episode boundaries. The RLTE-code objective normalizes
    advantages and needs at least two transitions; the paper uses the raw
    advantage and mean squared value error. Latents and returns remain fixed.
    """
    if objective not in ('rlte-code', 'paper'):
        raise ValueError('objective must be rlte-code or paper')
    if observations.ndim != 2 or latents.ndim != 2 or returns.ndim != 1:
        raise ValueError('expected 2D observations and latents and 1D returns')
    n = returns.shape[0]
    minimum = 2 if objective == 'rlte-code' else 1
    if (n < minimum or observations.shape != (n, model.observation_dim)
            or latents.shape != (n, model.action_dim - 1)):
        raise ValueError('inconsistent batch shapes or too few transitions')
    if not all(torch.isfinite(x).all() for x in (observations, latents, returns)):
        raise ValueError('batch must be finite')
    log_prob, values = model.evaluate_latent(observations, latents, std)
    targets = returns.detach()
    advantage = (targets - values).detach()
    advantage_mean = advantage.mean()
    advantage_std = (advantage.std(unbiased=True) if n > 1
                     else torch.zeros_like(advantage_mean))
    if objective == 'paper':
        policy_advantage = advantage
        value_loss = (values - targets).square().mean()
        loss_weight = 1.0
    else:
        policy_advantage = (advantage - advantage_mean) / (advantage_std + 1e-8)
        value_loss = 0.5 * (values - targets).square().mean()
        loss_weight = 0.5
    actor_loss = -(policy_advantage * log_prob).mean()
    loss = actor_loss + loss_weight * value_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite generalist loss')
    return dict(loss=loss, actor_loss=actor_loss, value_loss=value_loss,
                advantage_mean=advantage_mean, advantage_std=advantage_std,
                policy_advantage=policy_advantage,
                normalized_advantage=(policy_advantage if objective == 'rlte-code' else None))
