"""Immutable execution events and audited, per-seed fill exports.

Prices and PnL use simulator cents. Timestamps are absolute simulator nanoseconds;
execution time comes from exchange matching, never placement or message receipt.
"""
import csv
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Optional


FILL_COLUMNS = (
    'seed', 'fill_id', 'order_id', 'side', 'execution_time_ns', 'receipt_time_ns',
    'quantity', 'price_cents', 'entry_price_cents', 'pnl_cents',
    'decision_step',
)


@dataclass(frozen=True)
class ExecutionFill:
    fill_id: int
    order_id: int
    side: str
    quantity: int
    price_cents: Optional[int]
    execution_time_ns: Optional[int]
    receipt_time_ns: int


def reconcile_fills(fills, seed, entry_price_cents, parent_order_size, executed,
                    remaining, slippage_reward, terminal_penalty, reward,
                    direction='SELL', decision_steps=None):
    """Return enriched ledger rows and PnL after inventory/reward reconciliation.

Legacy messages without exchange time remain usable by agents, but cannot pass
this benchmark audit. The reference is fixed once for the completed episode.
"""
    if direction not in ('SELL', 'BUY'):
        raise ValueError('unsupported execution direction')
    if not isfinite(entry_price_cents) or entry_price_cents <= 0:
        raise ValueError('fill ledger requires a positive finite entry reference')
    if parent_order_size <= 0 or executed < 0 or remaining < 0:
        raise ValueError('invalid episode inventory for fill reconciliation')
    if executed + remaining != parent_order_size:
        raise ValueError('executed plus remaining does not equal parent inventory')
    rows = []
    if decision_steps is not None and len(decision_steps) != len(fills):
        raise ValueError('fill decision-step membership length mismatch')
    for index, fill in enumerate(fills, 1):
        if fill.fill_id != index:
            raise ValueError('fill identifiers must be consecutive within the episode')
        if fill.side != direction or fill.quantity <= 0:
            raise ValueError('fill side or quantity violates parent order')
        if fill.price_cents is None or not isfinite(fill.price_cents) or fill.price_cents <= 0:
            raise ValueError('fill price must be positive finite simulator cents')
        if fill.execution_time_ns is None:
            raise ValueError('fill lacks exchange execution timestamp')
        if fill.execution_time_ns > fill.receipt_time_ns:
            raise ValueError('fill receipt precedes exchange execution')
        sign = 1 if direction == 'SELL' else -1
        rows.append(dict(
            seed=int(seed), fill_id=fill.fill_id, order_id=fill.order_id,
            side=fill.side, execution_time_ns=fill.execution_time_ns,
            receipt_time_ns=fill.receipt_time_ns, quantity=fill.quantity,
            price_cents=fill.price_cents, entry_price_cents=float(entry_price_cents),
            pnl_cents=sign * (fill.price_cents - entry_price_cents) * fill.quantity,
        ))
        if decision_steps is not None:
            rows[-1]['decision_step'] = decision_steps[index - 1]
    if sum(row['quantity'] for row in rows) != executed:
        raise ValueError('fill ledger quantity does not equal executed inventory')
    pnl_cents = sum(row['pnl_cents'] for row in rows)
    if not isclose(pnl_cents / parent_order_size, slippage_reward,
                   rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('fill ledger PnL does not reconcile with slippage reward')
    if not isclose(slippage_reward + terminal_penalty, reward,
                   rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('reward does not reconcile with slippage and terminal penalty')
    return tuple(rows), pnl_cents


def write_fill_ledger(path, records):
    """Write a reconciled episode CSV; an existing file is never overwritten."""
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FILL_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
