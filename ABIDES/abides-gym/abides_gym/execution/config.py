"""Order sizing and static fixture settings; does not redefine the Gym MDP."""
from dataclasses import dataclass


def market_environment_kwargs(profile):
    """Return an ABIDES-Gym execution setup for a named market profile.

    The Xu profile currently starts decisions at 09:30:30. Allocation-agent
    wakeups are capped at the 16:00 deadline, yielding 77 full five-minute
    periods and one 270-second period. This is NOT the confirmed benchmark's
    78 full periods; a causal valid 09:30 opening state remains to be proven.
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
