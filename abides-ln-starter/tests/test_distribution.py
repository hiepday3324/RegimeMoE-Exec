import math
import numpy as np
import pytest
from abides_ln.distributions import (
    logistic_transform,
    inverse_logistic,
    diagonal_gaussian_log_prob,
    logistic_normal_log_density,
    scheduled_std,
)


def test_simplex_batch_and_inverse():
    latent = np.random.default_rng(7).normal(size=(100, 6))
    action = logistic_transform(latent)
    assert action.shape == (100, 7)
    assert np.all(action > 0)
    np.testing.assert_allclose(action.sum(-1), 1)
    np.testing.assert_allclose(inverse_logistic(action), latent, atol=1e-14)


def test_extreme_logits_do_not_overflow():
    action = logistic_transform(np.array([1000.0, -1000.0]))
    assert np.isfinite(action).all()
    assert action.sum() == 1
    # Underflow is why the trainer stores latent samples, rather than inverting action.
    with pytest.raises(ValueError):
        inverse_logistic(action)


def test_joint_log_probability_sums_coordinates():
    result = diagonal_gaussian_log_prob(np.zeros(6), np.zeros(6), 1)
    assert result == pytest.approx(-3 * math.log(2 * math.pi))


def test_change_of_variables_jacobian():
    latent = np.array([0.2, -0.3, 0.8])
    action = logistic_transform(latent)
    jacobian = np.diag(action[:-1]) - np.outer(action[:-1], action[:-1])
    log_det = np.linalg.slogdet(jacobian)[1]
    expected = diagonal_gaussian_log_prob(latent, np.zeros(3), 0.5) - log_det
    assert logistic_normal_log_density(action, np.zeros(3), 0.5) == pytest.approx(
        expected
    )


def test_linear_variance_schedule_endpoints_and_midpoint():
    assert scheduled_std(0, 3) == 1
    assert scheduled_std(1, 3) ** 2 == pytest.approx(0.55)
    assert scheduled_std(2, 3) == pytest.approx(math.sqrt(0.1))
    assert scheduled_std(0, 1) == 1


@pytest.mark.parametrize("action", [[0.5, 0.6], [0, 1], [-0.1, 1.1], [np.nan, 1]])
def test_inverse_rejects_invalid_actions(action):
    with pytest.raises(ValueError):
        inverse_logistic(action)


@pytest.mark.parametrize("std", [0, -1, np.nan, np.inf])
def test_invalid_scale(std):
    with pytest.raises(ValueError):
        diagonal_gaussian_log_prob(np.zeros(2), np.zeros(2), std)


def test_schedule_rejects_off_by_one():
    with pytest.raises(ValueError):
        scheduled_std(10, 10)
