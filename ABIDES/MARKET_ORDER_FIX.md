# Fix: market-order remainder blocks every later allocation

This update is included in `ABIDES-screening-hotfix.zip`, together with the
previous flow-screening and optimizer-dependency fixes. Apply it over the
previously delivered ABIDES code from the repository root containing `ABIDES/`.

## Evidence and cause

The supplied seed-19 trace contains one `submit` and 77 `wait` steps. Executed
quantity stops at 458, remaining inventory at 542, and outstanding quantity at
147. The policy continues changing its action, but no further action is submitted.
The old trace does not identify outstanding order types or the reason for waiting,
so it cannot alone prove which order accounts for those 147 shares.

The matching code has a reproducible lifecycle bug: a market order consumes
available opposite-side liquidity, then silently discards its unfilled remainder.
Only execution messages are sent. `TradingAgent.orders` consequently retains the
unmatched shares forever, and `plan_rebalance` correctly waits for that unresolved
market order. In a controlled reproduction, selling 181 against 34 available
shares leaves a ghost market order for 147 and the note
`Market order is still unresolved`. This is a reproduction of the mechanism,
not a replay of the user's trained seed-19 checkpoint.

## Changes

- `OrderBook.handle_market_order` sends `OrderCancelledMsg` for the unfilled
  remainder, including a completely unfilled order. Market orders remain
  immediate-or-cancel; they are not placed on the book or counted as executed.
- `OrderCancelledMsg.order` accepts either limit or market orders. The existing
  exchange pipeline delay and logging apply to this acknowledgement.
- For market orders, `TradingAgent.order_cancelled` releases only the cancelled
  quantity. If cancellation arrives before some fill messages, those shares stay
  reserved until execution messages update holdings. This prevents releasing
  inventory that has already traded but has not yet been reported to the agent.
- `CoreBackgroundAgent` preserves cumulative executed/cancelled quantities and
  unresolved quantity regardless of message order. Market status is `pending`
  while acknowledgements remain, then `cancelled` if any shares expired or
  `executed` if all filled. A terminal `cancelled` order can have partial fills;
  use the quantity fields to distinguish it from an entirely unfilled order.
- `run_execution.py` flushes JSON output and adds `allocation_note`,
  `allocation_targets`, `outstanding_orders`, and `pending_cancel_ids`.
  Allocation fields describe the decision at the start of an interval; quantities
  and outstanding orders describe the state after the interval's messages.
  Pending cancellation IDs are filtered to orders still awaiting reconciliation.
- The final record preserves `completed` (episode termination) and adds
  `parent_completed`, `executed`, and `remaining`. Episode termination alone does
  not mean the parent order was fully executed.

The allocation wait guard, integer sizing, actions, router and reward formulas
are unchanged. This fix does not guarantee full execution under every policy or
liquidity path, and does not address invalid or post-close order rejection.

## Apply and replay first

Download the updated ZIP into `/mnt/f/RegimeMoE-Exec`. Preserve any local edits
to the files listed below before applying the overlay.

```bash
cd /mnt/f/RegimeMoE-Exec
unzip -o ABIDES-screening-hotfix.zip
python -u ABIDES/run_execution.py \
  --policy moe --market auto \
  --checkpoint ABIDES/checkpoints/xu2025-run \
  --seed 19 \
  | tee ABIDES/checkpoints/xu2025-run/seed19-after-market-fix.jsonl
```

Use the existing checkpoint for this diagnostic replay. Check whether subsequent
actions progress, and inspect `allocation_note` and `outstanding_orders` for any
remaining waits. A short `wait` while messages are in flight is expected. The
147-share market remainder should no longer persist after all acknowledgements
arrive. The seed-19 outcome still requires confirmation in the user's environment.

For final research results, train and calibrate again with the corrected simulator
and use a fresh output directory. The previous experts and router were optimized
against transitions affected by this defect. Their saved scores should not be
used as final evidence for comparing RLTE and ABIDES.

```bash
python ABIDES/train_execution.py \
  --output ABIDES/checkpoints/xu2025-ioc-fixed \
  --profile xu2025 --train-seeds 12 --episodes 8 --bo-calls 4
```

This repeats the earlier small experiment for comparison; it is not a claim of
adequate training coverage or statistical power. Both teams should record the
environment revision and the different reallocation/cancellation timing when
reporting comparative results.

## Validation

Before the fix, the empty-book, partial-fill and next-allocation regressions
failed against the original code. After the fix, all seven lifecycle test methods
pass. They exercise both buy and sell orders, empty and partial liquidity,
multi-level full fills, ordinary limit cancellations, pipeline-delay consistency,
and all six delivery orders of two fills plus one expiry. The permutation checks
cover both `TradingAgent` and `CoreBackgroundAgent`, verifying cash, holdings,
executed/cancelled totals and reserved quantities after every message.

These tests use the real exchange receiver, order book, trading receivers, bridge,
and kernel message queue, with controlled delivery rather than a full market-day
simulation. In a two-action liquidity fixture, the first action executes 458 and
the second executes the remaining 542 after liquidity replenishes. This is a
fixture result, not a seed-19 prediction.

The ten previous screening checks and three dependency checks also still pass.
All changed Python files pass Python 3.8 syntax checks. Gym registration is
bypassed for local pure-module tests; the local environment lacks Gym, Torch and
pomegranate, and the trained checkpoint is not present. No full Xu training or
trained seed-19 replay was performed here.

With the project dependencies installed, run the new suite from the repo root:

```bash
python -m unittest discover -s ABIDES/abides-gym/tests -p test_market_order_lifecycle.py -v
```

Files added or updated by this lifecycle fix:

- `ABIDES/abides-markets/abides_markets/order_book.py`
- `ABIDES/abides-markets/abides_markets/messages/orderbook.py`
- `ABIDES/abides-markets/abides_markets/agents/trading_agent.py`
- `ABIDES/abides-markets/abides_markets/agents/background_v2/core_background_agent.py`
- `ABIDES/run_execution.py`
- `ABIDES/abides-gym/tests/test_market_order_lifecycle.py`
- `ABIDES/MARKET_ORDER_FIX.md`
