"""Explicit, versionable choices for the starter MDP."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ExecutionConfig:
    """Price values are integer native price units, not necessarily dollars."""

    initial_inventory: int = 100
    limit_levels: int = 5
    tick_size: int = 1
    horizon_steps: int = 10
    step_seconds: int = 15
    terminal_penalty_ticks: float = 100.0
    price_scale_ticks: float = 10.0

    def __post_init__(self):
        for name in (
            "initial_inventory",
            "limit_levels",
            "tick_size",
            "horizon_steps",
            "step_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("terminal_penalty_ticks", "price_scale_ticks"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def action_dim(self) -> int:
        return self.limit_levels + 2  # market, L limit levels, inactive

    @property
    def latent_dim(self) -> int:
        return self.action_dim - 1

    @property
    def observation_dim(self) -> int:
        return 8 + 3 * self.limit_levels

    @classmethod
    def from_json(cls, path: str | Path) -> "ExecutionConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
