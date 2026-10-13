"""Allocation actions on the original ABIDES-Gym execution MDP (no training).

Unlike live_abides.py, this inherits the original observation, reward, timing,
and termination functions. Import through make_original_gym_env so a source
checkout can be selected before any ABIDES imports occur.
"""

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

from .abides_runtime import load_abides
from .allocation import validate_simplex
from .bridge import dispatch_sell_allocation
from .config import ExecutionConfig


def make_original_gym_env(repo_root=None, limit_levels=2, tick_size=1, **kwargs):
    """Return a legacy Gym execution environment with K+2 simplex actions.

    All original constructor defaults are inherited except direction=SELL.
    `order_fixed_size` no longer sizes orders; allocations use remaining shares.
    K=2 is a configurable demonstration choice, not a requirement of the paper.
    """
    load_abides(repo_root)
    if repo_root is not None:
        root = Path(repo_root).expanduser().resolve()
        root = root / "ABIDES" if (root / "ABIDES").is_dir() else root
        source = root / "abides-gym"
        if not (source / "abides_gym" / "__init__.py").is_file():
            raise ValueError("missing abides-gym source: {}".format(source))
        if "abides_gym" in sys.modules:
            imported = Path(sys.modules["abides_gym"].__file__).resolve()
            if source not in imported.parents:
                raise RuntimeError("abides_gym already imported from {}".format(imported))
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))

    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    return OriginalGymAllocationEnv(limit_levels=limit_levels, tick_size=tick_size, **kwargs)
