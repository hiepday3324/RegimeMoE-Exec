"""Order sizing and static fixture settings; does not redefine the Gym MDP."""
from dataclasses import dataclass


def market_environment_kwargs(profile):
    """Return an ABIDES-Gym execution setup for a named market profile.

    The Xu profile preserves the 09:30–16:00 session while giving the Gym
    agent 78 five-minute action opportunities. The 30-second initial delay is
    balanced by a 6:29:30 execution window, so the deadline remains 16:00.
    """
    if profile == "rmsc04":
        return {}
    if profile == "xu2025":
        return {
            "background_config": "xu2025",
            "mkt_close": "16:00:00",
            "timestep_duration": "00:05:00",
            "first_interval": "00:00:30",
            "execution_window": "06:29:30",
            "parent_order_size": 1000,
        }
    raise ValueError("profile must be 'rmsc04' or 'xu2025'")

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
