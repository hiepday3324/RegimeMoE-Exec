"""Train-only directional-flow seed screening for the Xu market profile."""
import numpy as np


def summarize_flow_bins(bins):
    """Summarize (buy-initiated, sell-initiated) volume per decision interval."""
    values = np.asarray(bins, dtype=float)
    if values.size == 0:
        values = np.empty((0, 2), dtype=float)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("flow bins must have shape (n, 2): buy, sell")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("flow bins must contain finite nonnegative volumes")

    active = values.sum(axis=1) > 0
    traded = values[active]
    buy_volume = float(traded[:, 0].sum()) if len(traded) else 0.0
    sell_volume = float(traded[:, 1].sum()) if len(traded) else 0.0
    total = buy_volume + sell_volume
    return {
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "pressure": (buy_volume - sell_volume) / (total + 1e-12),
        "active_bins": int(len(traded)),
        "buy_persistence": float(np.mean(traded[:, 0] > traded[:, 1])) if len(traded) else 0.0,
        "sell_persistence": float(np.mean(traded[:, 1] > traded[:, 0])) if len(traded) else 0.0,
    }


def select_fa_pools(rows, tail_fraction=0.25, min_persistence=0.60):
    """Select directional tails; all nonselected training seeds remain G seeds."""
    if not 0 < tail_fraction <= 0.5:
        raise ValueError("tail_fraction must be in (0, 0.5]")
    if not 0.5 <= min_persistence <= 1.0:
        raise ValueError("min_persistence must be in [0.5, 1]")
    eligible = [row for row in rows if int(row.get("active_bins", 0)) > 0]
    if not eligible:
        raise ValueError("no training seed has any traded-volume bins")

    pressures = np.asarray([float(row["pressure"]) for row in eligible])
    favorable_cutoff = float(np.quantile(pressures, 1.0 - tail_fraction))
    adverse_cutoff = float(np.quantile(pressures, tail_fraction))
    for row in rows:
        row["label"] = "G"
        pressure = float(row["pressure"])
        if (
            pressure > 0
            and pressure >= favorable_cutoff
            and float(row["buy_persistence"]) >= min_persistence
        ):
            row["label"] = "F"
        elif (
            pressure < 0
            and pressure <= adverse_cutoff
            and float(row["sell_persistence"]) >= min_persistence
        ):
            row["label"] = "A"

    return {
        "favorable_seeds": [int(row["seed"]) for row in rows if row["label"] == "F"],
        "adverse_seeds": [int(row["seed"]) for row in rows if row["label"] == "A"],
        "favorable_pressure_cutoff": favorable_cutoff,
        "adverse_pressure_cutoff": adverse_cutoff,
        "tail_fraction": float(tail_fraction),
        "min_persistence": float(min_persistence),
    }
