"""Order sizing and static fixture settings; does not redefine the Gym MDP."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ExecutionConfig:
    initial_inventory: int = 1000
    limit_levels: int = 2
    tick_size: int = 1
    horizon_steps: int = 10
    step_seconds: int = 60

    def __post_init__(self):
        for name in ("initial_inventory", "limit_levels", "tick_size", "horizon_steps", "step_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(name + " must be a positive integer")
