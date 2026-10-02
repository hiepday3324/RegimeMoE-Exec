"""Shared observable-feature and cash-flow conventions for both backends."""

from __future__ import annotations

import numpy as np
from .config import ExecutionConfig
from .allocation import OrderView


def observation(
    config: ExecutionConfig,
    remaining: int,
    elapsed_fraction: float,
    bids,
    asks,
    orders: list[OrderView],
    reference_bid: int,
    previous_mid: float,
) -> np.ndarray:
    if not bids or not asks:
        raise ValueError("starter requires a nonempty two-sided book")
    bid, ask = int(bids[0][0]), int(asks[0][0])
    if bid >= ask or not 0 <= remaining <= config.initial_inventory:
        raise ValueError("invalid book or inventory")
    quantity = config.initial_inventory
    tick = config.tick_size
    scale = tick * config.price_scale_ticks
    mid = (bid + ask) / 2
    bid_map, ask_map = dict(bids), dict(asks)
    bid_depth = [bid_map.get(bid - i * tick, 0) for i in range(config.limit_levels)]
    ask_depth = [ask_map.get(ask + i * tick, 0) for i in range(config.limit_levels)]
    total_depth = sum(bid_depth) + sum(ask_depth)
    imbalance = (sum(bid_depth) - sum(ask_depth)) / total_depth if total_depth else 0.0
    active = sum(o.quantity for o in orders)
    if active > remaining:
        raise ValueError("active plus pending orders exceed remaining inventory")
    own = [
        sum(o.quantity for o in orders if o.price == bid + (i + 1) * tick)
        for i in range(config.limit_levels)
    ]
    values = [
        max(0.0, 1.0 - elapsed_fraction),
        remaining / quantity,
        active / quantity,
        (ask - bid) / scale,
        (bid - reference_bid) / scale,
        imbalance,
        (mid - previous_mid) / scale,
        (remaining - active) / quantity,
    ]
    values += [q / quantity for q in bid_depth + ask_depth + own]
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (config.observation_dim,) or not np.isfinite(result).all():
        raise ValueError("invalid observation")
    return result


def sell_reward(fills, reference_bid: int, initial_inventory: int) -> float:
    """fills contains (quantity, price); return native-price-unit reward/share."""
    return float(sum(q * (p - reference_bid) for q, p in fills) / initial_inventory)


def residual_penalty(remaining: int, config: ExecutionConfig) -> float:
    return (
        -remaining
        * config.terminal_penalty_ticks
        * config.tick_size
        / config.initial_inventory
    )
