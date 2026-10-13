"""Numerically stable NumPy reference mathematics; no training dependency."""

import math
import numpy as np


def logistic_transform(latent: np.ndarray) -> np.ndarray:
    """Map (..., K) to (..., K+1), using a fixed zero reference logit."""
    latent = np.asarray(latent, dtype=np.float64)
    if latent.ndim < 1 or latent.shape[-1] < 1 or not np.isfinite(latent).all():
        raise ValueError("latent must be a finite vector or batch of vectors")
    logits = np.concatenate((latent, np.zeros_like(latent[..., :1])), axis=-1)
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def inverse_logistic(action: np.ndarray) -> np.ndarray:
    """Inverse on the simplex interior. Never use rounded share counts here."""
    action = np.asarray(action, dtype=np.float64)
    if (
        action.ndim < 1
        or action.shape[-1] < 2
        or not np.isfinite(action).all()
        or np.any(action <= 0)
        or not np.allclose(action.sum(axis=-1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("inverse requires finite, strictly positive simplex actions")
    return np.log(action[..., :-1]) - np.log(action[..., -1:])


def diagonal_gaussian_log_prob(latent, mean, std):
    """Joint log density; independent coordinates are summed on the last axis."""
    latent, mean, std = np.broadcast_arrays(latent, mean, std)
    if not all(np.isfinite(v).all() for v in (latent, mean, std)) or np.any(std <= 0):
        raise ValueError("Gaussian parameters must be finite and std positive")
    return (
        -0.5 * ((latent - mean) / std) ** 2 - np.log(std) - 0.5 * math.log(2 * math.pi)
    ).sum(axis=-1)


def logistic_normal_log_density(action, mean, std):
    """Full action density, including the change-of-variables Jacobian."""
    latent = inverse_logistic(action)
    return diagonal_gaussian_log_prob(latent, mean, std) - np.log(action).sum(axis=-1)


def scheduled_std(
    update: int,
    total_updates: int,
    initial_variance: float = 1.0,
    final_variance: float = 0.1,
) -> float:
    """RLTE-style LINEAR VARIANCE schedule; return sqrt(variance) for Normal."""
    if total_updates < 1 or not 0 <= update < total_updates:
        raise ValueError("update must index a non-empty training schedule")
    if not all(math.isfinite(v) and v > 0 for v in (initial_variance, final_variance)):
        raise ValueError("variances must be finite and positive")
    fraction = update / (total_updates - 1) if total_updates > 1 else 0.0
    return math.sqrt(initial_variance + fraction * (final_variance - initial_variance))
