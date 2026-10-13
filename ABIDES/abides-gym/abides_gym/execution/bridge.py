"""Small dispatch boundary tested with fake agents, without importing ABIDES."""

from __future__ import annotations

from .allocation import OrderView, RebalancePlan, integer_targets, plan_rebalance
from .config import ExecutionConfig


def agent_orders(agent) -> list[OrderView]:
    """agent.orders includes submitted, unacknowledged and partially filled orders."""
    return [
        OrderView(
            int(order_id),
            int(order.quantity),
            getattr(order, "limit_price", None),
            int(order.time_placed),
        )
        for order_id, order in agent.orders.items()
    ]


def dispatch_sell_allocation(
    agent, weights, config: ExecutionConfig, pending_cancels: set[int], sell_side
):
    """Conservative full-cancel bridge. Never issue partial cancels in v0.1.

    The uploaded exchange computes partial-cancel new quantities from a request's
    snapshot. A racing fill needs a separate review before relying on that path.
    Full cancellation may sacrifice the priority of a partly retained order.
    """
    filled = -int(agent.get_holdings(agent.symbol))
    remaining = config.initial_inventory - filled
    if not 0 <= filled <= config.initial_inventory:
        raise ValueError("expected sell-only holdings starting from zero")
    for order in agent.orders.values():
        if order.symbol != agent.symbol or order.side != sell_side:
            raise ValueError("execution agent contains an unrelated order")
    pending_cancels.intersection_update(agent.orders.keys())
    bids = agent.parsed_mkt_data.get("bids", [])
    if not bids:
        # A transient empty bid book occurs with original rmsc04 seeds. There
        # is no observed reference price for limit levels; leave orders intact
        # and let the original clock advance until liquidity becomes observable.
        targets = integer_targets(weights, remaining, config.limit_levels)
        return RebalancePlan("wait", tuple(int(x) for x in targets),
                             note="no observed best bid; no orders changed")
    plan = plan_rebalance(
        weights,
        remaining,
        int(bids[0][0]),
        config.tick_size,
        config.limit_levels,
        agent_orders(agent),
        pending_cancels,
        whole_order_cancels=True,
    )
    for request in plan.cancellations:
        order = agent.orders[request.order_id]
        agent.cancel_order(order)
        pending_cancels.add(request.order_id)
    for request in plan.submissions:
        if request.price is None:
            agent.place_market_order(agent.symbol, request.quantity, sell_side)
        else:
            agent.place_limit_order(
                agent.symbol, request.quantity, sell_side, request.price
            )
    return plan
