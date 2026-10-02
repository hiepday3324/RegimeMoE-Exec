"""A Box-compatible space that actually samples and checks simplex actions."""

import gymnasium as gym
import numpy as np
from .allocation import validate_simplex


class SimplexSpace(gym.spaces.Box):
    def __init__(self, size: int):
        super().__init__(0.0, 1.0, (size,), np.float32)

    def sample(self, mask=None, probability=None):
        if mask is not None or probability is not None:
            raise ValueError("masks and custom probabilities are not supported")
        return self.np_random.dirichlet(np.ones(self.shape[0])).astype(self.dtype)

    def contains(self, x):
        try:
            validate_simplex(x, self.shape[0])
            return True
        except (ValueError, TypeError):
            return False
