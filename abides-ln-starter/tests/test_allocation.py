import numpy as np
import pytest
from abides_ln.allocation import (
    integer_targets,
    plan_rebalance,
    OrderView,
    validate_simplex,
)


def test_integer_targets_conserve_inventory():
    rng = np.random.default_rng(123)
    for remaining in (0, 1, 2, 7, 40, 100, 999):
        for _ in range(100):
            targets = integer_targets(rng.dirichlet(np.ones(7)), remaining, 5)
            assert targets.sum() == remaining
            assert (targets >= 0).all()


def test_rounding_is_sequential_and_residual_is_inactive():
    np.testing.assert_array_equal(
        integer_targets([0.26, 0.26, 0.26, 0.22], 2, 2), [1, 1, 0, 0]
    )
    np.testing.assert_array_equal(integer_targets([0.5, 0, 0.5], 1, 1), [0, 0, 1])


@pytest.mark.parametrize(
    "action", [[1, 1, 1], [0, 0, 0], [-1, 1, 1], [np.nan, 0, 1], [1, 0]]
)
def test_reject_invalid_simplex(action):
    with pytest.raises(ValueError):
        validate_simplex(action, 3)


def test_new_market_limit_and_inactive_allocation():
    plan = plan_rebalance([0.2, 0.3, 0.4, 0.1], 100, 1000, 2, 2)
    assert plan.phase == "submit"
    assert [(r.quantity, r.price) for r in plan.submissions] == [
        (20, None),
        (30, 1002),
        (40, 1004),
    ]


def test_repeated_target_does_not_duplicate_limit_order():
    plan = plan_rebalance([0, 1, 0], 100, 1000, 1, 1, [OrderView(1, 100, 1001)])
    assert plan.phase == "hold"
    assert not plan.submissions


def test_newest_orders_cancel_first_without_immediate_reuse():
    orders = [OrderView(1, 40, 1001, 1), OrderView(2, 40, 1001, 2)]
    plan = plan_rebalance([0.6, 0.4, 0], 100, 1000, 1, 1, orders)
    assert plan.phase == "cancel"
    assert [r.order_id for r in plan.cancellations] == [2]
    assert not plan.submissions


def test_full_cancel_can_exceed_requested_reduction():
    plan = plan_rebalance([0, 0.5, 0.5], 100, 1000, 1, 1, [OrderView(1, 80, 1001)])
    assert plan.cancellations[0].quantity == 80
    assert not plan.submissions


def test_pending_cancel_reserves_inventory():
    plan = plan_rebalance([1, 0, 0], 100, 1000, 1, 1, [OrderView(1, 100, 1001)], {1})
    assert plan.phase == "wait"
    assert not plan.submissions and not plan.cancellations


def test_unresolved_market_order_reserves_inventory():
    plan = plan_rebalance([1, 0, 0], 100, 1000, 1, 1, [OrderView(1, 20, None)])
    assert plan.phase == "wait"


def test_price_move_requires_cancel_replan():
    plan = plan_rebalance([0, 1, 0], 100, 1002, 1, 1, [OrderView(1, 100, 1001)])
    assert plan.phase == "cancel"


def test_overcommit_is_rejected():
    with pytest.raises(ValueError):
        plan_rebalance([1, 0, 0], 100, 1000, 1, 1, [OrderView(1, 101, 1001)])


def test_duplicate_order_id_is_rejected():
    with pytest.raises(ValueError):
        plan_rebalance(
            [1, 0, 0], 100, 1000, 1, 1, [OrderView(1, 10, 1001), OrderView(1, 10, 1001)]
        )
