"""Pure allocation/reconciliation logic. No exchange mutations occur here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np


def validate_simplex(action, size: int) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (size,) or not np.isfinite(action).all():
        raise ValueError(f"expected a finite action of shape ({size},)")
    if np.any(action < 0) or np.any(action > 1):
        raise ValueError("action components must be in [0, 1]")
    if not np.isclose(action.sum(), 1.0, atol=1e-6, rtol=0):
        raise ValueError("action must sum to one; Box bounds alone are insufficient")
    return action / action.sum()  # correct only accepted floating-point drift


def integer_targets(action, remaining: int, limit_levels: int) -> np.ndarray:
    """Sequential rounding, preserving majority active intent for the last share.

    At quantity one, independently rounding several active weights can turn a
    majority active allocation entirely inactive. In that case give the share
    to the largest active weight (first index breaks ties). Majority inactive
    allocations and exact active/inactive ties retain the original rounding.
    This is action conversion, not a deadline-dependent liquidation rule.
    """
    if (
        isinstance(remaining, bool)
        or not isinstance(remaining, (int, np.integer))
        or remaining < 0
    ):
        raise ValueError("remaining must be a nonnegative integer")
    weights = validate_simplex(action, limit_levels + 2)
    result = np.zeros(limit_levels + 2, dtype=np.int64)
    available = int(remaining)
    for index in range(len(weights) - 1):
        result[index] = min(int(np.rint(weights[index] * remaining)), available)
        available -= int(result[index])
    result[-1] = available
    if remaining == 1 and not result[:-1].any() and weights[:-1].sum() > weights[-1]:
        result[int(np.argmax(weights[:-1]))] = 1
        result[-1] = 0
    return result


@dataclass(frozen=True)
class OrderView:
    order_id: int
    quantity: int
    price: int | None  # None represents an in-flight market order
    submitted_at: int = 0


@dataclass(frozen=True)
class CancelRequest:
    order_id: int
    quantity: int


@dataclass(frozen=True)
class SubmitRequest:
    quantity: int
    price: int | None


@dataclass(frozen=True)
class RebalancePlan:
    phase: str
    targets: tuple[int, ...]
    cancellations: tuple[CancelRequest, ...] = ()
    submissions: tuple[SubmitRequest, ...] = ()
    note: str = ""


def plan_rebalance(
    action,
    remaining: int,
    best_bid: int,
    tick_size: int,
    limit_levels: int,
    orders: Iterable[OrderView] = (),
    pending_cancels: Iterable[int] = (),
    whole_order_cancels: bool = True,
) -> RebalancePlan:
    """Plan a SELL allocation. Cancellation proceeds are never spent immediately.

    Cancel-only steps are intentional in this starter. A subsequent observation
    and policy decision replan with confirmed inventory. This differs from RLTE's
    atomic reallocation semantics. Prefer retaining earlier own orders; this is
    not a claim that we observe the full exchange queue.
    """
    targets = tuple(int(q) for q in integer_targets(action, remaining, limit_levels))
    orders = tuple(orders)
    if tick_size <= 0 or best_bid <= 0:
        raise ValueError("best_bid and tick_size must be positive")
    if len({o.order_id for o in orders}) != len(orders):
        raise ValueError("duplicate order IDs")
    if any(o.quantity <= 0 or int(o.quantity) != o.quantity for o in orders):
        raise ValueError("outstanding quantities must be positive integers")
    if sum(o.quantity for o in orders) > remaining:
        raise ValueError("outstanding commitments exceed remaining inventory")
    live_ids = {o.order_id for o in orders}
    if live_ids.intersection(pending_cancels):
        return RebalancePlan(
            "wait", targets, note="Waiting for cancellation acknowledgements"
        )
    if any(o.price is None for o in orders):
        return RebalancePlan("wait", targets, note="Market order is still unresolved")

    prices = [best_bid + (i + 1) * tick_size for i in range(limit_levels)]
    wanted = dict(zip(prices, targets[1:-1]))
    grouped: dict[int, list[OrderView]] = {}
    for order in orders:
        grouped.setdefault(order.price, []).append(order)
    cancellations = []
    for price, group in grouped.items():
        excess = sum(o.quantity for o in group) - wanted.get(price, 0)
        for order in sorted(
            group, key=lambda o: (o.submitted_at, o.order_id), reverse=True
        ):
            if excess <= 0:
                break
            quantity = (
                order.quantity if whole_order_cancels else min(excess, order.quantity)
            )
            cancellations.append(CancelRequest(order.order_id, quantity))
            excess -= quantity
    if cancellations:
        return RebalancePlan(
            "cancel",
            targets,
            tuple(cancellations),
            note="No released budget is reused before acknowledgement",
        )

    submissions = []
    if targets[0]:
        submissions.append(SubmitRequest(targets[0], None))
    for price in prices:
        present = sum(o.quantity for o in grouped.get(price, ()))
        deficit = wanted[price] - present
        if deficit > 0:
            submissions.append(SubmitRequest(deficit, price))
    free = remaining - sum(o.quantity for o in orders)
    if sum(o.quantity for o in submissions) > free:
        raise ValueError("new orders would spend reserved inventory")
    return RebalancePlan(
        "submit" if submissions else "hold", targets, submissions=tuple(submissions)
    )
