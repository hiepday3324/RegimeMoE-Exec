"""Xu public-code execution cost; pure stdlib and independent of rewards.

The absolute value is taken AFTER netting all fills in each env.step. This is
an absolute price-deviation measure, not signed implementation shortfall,
commissions, abs(episode PnL), or a proven reproduction of Xu Table 1.
"""
import math


DEFINITION = 'xu_public_code_sum_abs_step_pnl_v1'
UNIT = 'cents/parent-order share'
SOURCE = ('https://github.com/haohanxu616/ABIDES-OrderExecution/blob/'
          '052ac735fab93d02b0ae60aa0549fd4475f87ad6/BrokersEnv.py#L378-L385')


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(name + ' must be finite numeric')
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + ' must be finite numeric') from exc
    if not math.isfinite(value):
        raise ValueError(name + ' must be finite numeric')
    return value


def _positive_integer(value, name):
    number = _finite(value, name)
    if number <= 0 or not number.is_integer():
        raise ValueError(name + ' must be a positive integer')
    return int(number)


def step_cost(pnl_cents, parent_order_size):
    """Cents per original parent share; terminal penalties never enter here."""
    parent = _positive_integer(parent_order_size, 'parent_order_size')
    return abs(_finite(pnl_cents, 'step PnL')) / parent


def cost_from_ledger(records, parent_order_size, steps):
    """Reconstruct cost from explicit reward-step membership, not timestamps.

    Exchange time and receipt time cannot establish reward-step membership at
    equal-time wakeups. Older ledgers without decision_step are insufficient.
    Empty steps contribute zero, including a completely unfilled episode.
    """
    parent = _positive_integer(parent_order_size, 'parent_order_size')
    steps = _positive_integer(steps, 'steps')
    grouped = {}
    previous = 0
    for fill in records:
        step = _positive_integer(fill.get('decision_step'), 'decision_step')
        if step > steps or step < previous:
            raise ValueError('decision_step outside episode or out of order')
        previous = step
        grouped.setdefault(step, []).append(_finite(fill['pnl_cents'], 'fill PnL'))
    return math.fsum(step_cost(math.fsum(values), parent) for values in grouped.values())


def validated_cost(row):
    """Read a versioned cost, preserving N/A for historical aggregate CSVs."""
    raw = row.get('execution_cost')
    if raw is None or raw == '':
        return None
    value = _finite(raw, 'execution_cost')
    if row.get('execution_cost_definition') != DEFINITION:
        raise ValueError('execution_cost_definition is missing or unsupported')
    if value < 0:
        raise ValueError('execution_cost must be nonnegative')
    # Necessary triangle-inequality check; exact verification needs the ledger.
    profit = abs(_finite(row['slippage_reward'], 'slippage_reward'))
    if value < profit and not math.isclose(value, profit, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('execution_cost cannot be smaller than abs(total fill profit)')
    if int(row['executed']) == 0 and value != 0:
        raise ValueError('execution_cost must be zero when no shares executed')
    return value
