"""Published Xu et al. (2025) baseline population on the local RMSC model.

This is a parameter profile, not a claim that the entire published market is
reproduced. Agent behaviors and unspecified market parameters remain those of
``rmsc04`` and should be reported as such.
"""
from . import rmsc04


def build_config(seed=None, date="20210205", end_time="16:00:00", **kwargs):
    """Build the Xu baseline population while retaining RMSC-4 behaviors."""
    parameters = {
        "num_market_makers": 1,
        "num_noise_agents": 300,
        "num_value_agents": 100,
        "num_momentum_agents": 25,
    }
    # Deliberate overrides support documented sensitivity runs.
    parameters.update(kwargs)
    arguments = dict(date=date, end_time=end_time, **parameters)
    if seed is not None:
        arguments["seed"] = seed
    return rmsc04.build_config(**arguments)
