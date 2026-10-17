# Fix: no training seed has any traded-volume bins

The updated overlay also fixes unacknowledged market-order remainders that can
block later actions. See `MARKET_ORDER_FIX.md` for the seed-19 investigation,
replay command and implications for existing checkpoints.

Apply this overlay to the previously delivered `RegimeMoE-Exec-ABIDES-flow-fix`
code, from the repository root containing `ABIDES/`.

## Cause

The local RMSC background agents, including the agents used by `xu2025`, place
limit orders. Those orders can cross the spread and execute immediately. The
previous `observed_flow_volumes()` preferred counters restricted to the Python
`MarketOrder` class. These counters stayed zero during inactive baseline runs,
even though the background traded through marketable limit orders. Consequently,
all screened seeds had zero active volume bins and pool selection raised an error.

The Requests character-detection warning is unrelated to that exception.

## Changes

- Full training checks `skopt.gp_minimize` and `skopt.space.Real` before screening
  starts. Calibration also checks them before fitting router normalization.
  Install the pinned dependency in the active environment with
  `python -m pip install "scikit-optimize==0.10.2"`. Screen-only mode does not
  need this optimizer. A successful full-run check prints `dependencies_ready`.
- Screening and routing now both use aggressive executed volume: market orders
  and marketable limit orders, classified by the incoming order's side.
- Subscriber-initiated fills are excluded. Resting/unfilled quantities are not
  counted. Fills where the subscriber is the passive counterparty remain included.
- Strict MarketOrder counters remain diagnostic; signal definitions do not switch
  according to whether their values happen to be zero.
- Startup, seed start, seed ready, every-ten-step progress and seed completion
  appear immediately with flushed output. Summaries are written before pool
  selection, so a later selection failure does not hide the collected diagnostics.
- `<output>/screening.jsonl` records incremental screening diagnostics.
- `--screen-only` supports a one-seed data-flow check, saving
  `screening_summary.json` without training networks or requiring both F/A pools.
- New checkpoint metadata records the corrected flow definition. Existing
  normalization/router parameters fitted on strict counters require refitting.

This is an explicit implementation correction to the flow definition. Both ABIDES
and RLTE reports should call it **aggressive executed volume**, and document how
each environment constructs that signal; it is not strict MarketOrder-only flow.

## Apply and run (WSL)

Place `ABIDES-screening-hotfix.zip` in `/mnt/f/RegimeMoE-Exec`. If you have edited
any of the listed files since the previous archive, preserve those edits before
overlaying this patch.

```bash
cd /mnt/f/RegimeMoE-Exec
unzip -o ABIDES-screening-hotfix.zip
python ABIDES/train_execution.py --output ABIDES/checkpoints/xu2025-screen-check --profile xu2025 --train-seeds 1 --screen-only
```

Check `screen_seed_complete` for `active_bins > 0` and positive total traded
volume. One seed can legitimately populate only one specialist pool. Screen-only
mode does not require both pools; the training run does.

Then run training:

```bash
python ABIDES/train_execution.py --output ABIDES/checkpoints/xu2025-run --profile xu2025 --train-seeds 12 --episodes 8 --bo-calls 4
```

The reported failed run stopped before model training or checkpoint saving, so
the same output path can be reused if it has no `manifest.json`. This patch does
not reduce the computational work per market simulation. One screen-only seed
still simulates a market day. Diagnostics are not resumable checkpoints, and the
training command screens its seed set again.

If the full run later reports an empty F or A specialist pool, inspect the saved
pressures/persistence first: that is a separate seed-selection result. This fix
does not force labels or relax the screening thresholds.

## Files in the overlay

- `ABIDES/train_execution.py`
- `ABIDES/abides-gym/abides_gym/execution/moe.py`
- `ABIDES/abides-gym/abides_gym/execution/learning.py`
- `ABIDES/abides-gym/tests/test_execution_moe.py`
- `ABIDES/abides-gym/tests/test_flow_screening_regression.py`
- `ABIDES/abides-gym/tests/test_training_dependencies.py`
- `ABIDES/abides-markets/tests/orderbook/test_data_methods.py`
- `ABIDES/MOE_QUICKSTART.md`
- `ABIDES/SCREENING_FIX.md`
- The seven lifecycle-fix files listed in `ABIDES/MARKET_ORDER_FIX.md`.

## Validation and limits

The original error was reproduced using the real ABIDES matcher, volume
subscription builder and receiving-agent parser. For the same executed orders,
the old helper returned `(0, 0)` and the corrected helper returned `(30, 10)`.

Ten focused regression checks passed. Six exercise flow extraction, self-exclusion,
legacy input handling, F/A selection and router consistency through the real
order-book/subscription/parser path (message transport is mocked). Four exercise
the actual screening/run-training function bodies with a deterministic test
environment, including progress output, missing data, duplicate/stale timestamps,
and screen-only saving. In the validation container, Gym package registration was
bypassed and those function bodies were loaded without their unavailable training
dependencies. This was not a complete Gym/Torch import or a full Xu training run.

All changed Python files passed Python 3.8 syntax checks; CLI `--help` passed.
The container lacks Gym, Torch and pomegranate, so full market/training validation
must run in the existing `abides` environment. To run the included regression suite
with those dependencies installed:

```bash
python -m unittest discover -s ABIDES/abides-gym/tests -p test_flow_screening_regression.py -v
python -m unittest discover -s ABIDES/abides-gym/tests -p test_training_dependencies.py -v
```

Three additional dependency regressions check the install instruction and failure
before seed screening/normalizer rollouts. They were run with the same isolated
function-body harness. Full optimization itself has not been run here.

## Recovering from the earlier missing-skopt failure

The earlier implementation imported `skopt` after expert training and the router
normalization rollouts. It saved the final model bundle only after calibration
and test evaluation, so a process that exited at that import did not save those
new weights. Screening logs cannot reconstruct them. After installing the package,
restart training; the new dependency check prevents this specific late failure.
