# Execution Cost implementation (22 October 2026)

## Definition and evidence

The author's public `ABIDES-OrderExecution` repository provides a concrete
definition absent from the attached paper's equations:

- [BrokersEnv.py, immutable commit 052ac735fab93d02b0ae60aa0549fd4475f87ad6, lines 378-385](https://github.com/haohanxu616/ABIDES-OrderExecution/blob/052ac735fab93d02b0ae60aa0549fd4475f87ad6/BrokersEnv.py#L378-L385)
  computes net PnL across the interval's fills, then accumulates its absolute
  value divided by the original parent-order size.
- [Simulation.py at the same commit](https://github.com/haohanxu616/ABIDES-OrderExecution/blob/052ac735fab93d02b0ae60aa0549fd4475f87ad6/Simulation.py)
  resets the accumulator per episode and reads the final cumulative value.

For the local SELL policy, with original inventory Q and fixed entry mid-price P0:

```text
pnl_t = SUM_fills_consumed_in_step_t [q_i * (P_i - P0)]
execution_cost = SUM_t abs(pnl_t) / Q
               = SUM_t abs(slippage_reward_t)
profit = SUM_t pnl_t / Q
reward = profit + terminal_penalty
```

Local prices and PnL use cents, so `execution_cost` is **cents per original
parent-order share**. The report also gives USD/share by dividing by 100.
`execution_cost_definition` is `xu_public_code_sum_abs_step_pnl_v1`.
The environment exposes `step_execution_cost` and cumulative `execution_cost`;
evaluation saves only the final cumulative value, never the sum of cumulative values.

The absolute value is applied after netting within each decision step. Example:
Q=1000; step 1 has fills with PnL +500 and -500 cents; step 2 has +1000;
step 3 has -1000. Profit is 0, but Execution Cost is 2 cents/share.
Taking abs(total PnL) gives 0; taking abs per fill gives 3. Both are wrong here.

This metric measures absolute step price deviations. It counts favorable price
improvements too. It is not signed implementation shortfall, exchange fees,
commissions, or a terminal inventory penalty. No fills produce zero measured
cost, so interpret it with fill rate, remaining shares, and Profit. Changing the
decision interval can change cost even with the same fills, because netting
occurs within intervals. Local paired differences use MoE minus expert: negative
cost differences mean lower measured cost, while positive Profit differences
mean higher Profit.

## What is and is not established about Xu Table 1

The formula above is verified in the cited public code. Its correspondence to
the final MoE-DPO paper experiment, units/scaling and exact reference price has
not been established. The public simulation file uses a different setup (e.g.
parent size 500). This is a source-backed metric implementation, not a rerun of
Xu's original MoE-DPO or a numeric reproduction of Table 1.

There is also a useful arithmetic warning: under these local definitions,
`execution_cost >= abs(profit)` per episode, and mean cost must be at least the
absolute mean Profit. The published Baseline pair 67.59 Profit and 1.445 Cost
does not satisfy that inequality if treated as the same units/aggregation.
Therefore a common numerical scale cannot be assumed. Published differences
and `xu_execution_cost_equivalent` remain null/N/A; the **local** cost is numeric.

## Implementation and audit trail

| File | Change |
|---|---|
| `abides-gym/abides_gym/execution/execution_cost.py` | Pure-stdlib formula, definition identifier, aggregate checks and reconstruction by decision step |
| `abides-gym/abides_gym/envs/markets_execution_environment_v0.py` | Step and episode cost diagnostics; reset with the existing metric tracker |
| `abides-gym/abides_gym/execution/learning.py` | Capture actual step membership; reconcile cost against fill ledger before returning an evaluation |
| `abides-gym/abides_gym/execution/fills.py` | Add `decision_step` to fill exports |
| `abides-gym/abides_gym/execution/provenance.py` | Independently reconstruct and validate recorded cost |
| `benchmark_xu2025_baseline.py` | CSV, progress and mean/std/SE summary output |
| `xu_metric_report.py` | Local cost with units, sample counts, missing counts and qualified literature reference |
| `compare_xu2025_policies.py`, `compare_moe_generalist.py` | Local policy costs and paired cost differences |
| `run_execution.py` | Final episode cost in the run output |

New ledgers store `decision_step` in addition to exchange and receipt times.
This records the step that actually consumed a fill; it avoids guessing how an
equal-time receipt/wakeup was ordered. Independent audit first checks fill
arithmetic and inventory/reward totals, then groups fill PnL by this field.

The reward, action selection, inventory handling, training objective, timing
and checkpoint weights are unchanged. Environment diagnostic fields and source
hashes change. Do not mix new evaluations with old source fingerprints or relax
provenance validation. Use one revision and one frozen checkpoint for all policies.
This metric-only change does not require retraining an otherwise suitable checkpoint.

## Run

From the repository root, using the existing `abides` environment:

```bash
conda activate abides

# One-seed smoke using a checkpoint included in this package.
python -u ABIDES/benchmark_xu2025_baseline.py \
  --checkpoint ABIDES/checkpoints/xu2025-fresh-cuda \
  --mode moe --device cuda --seed-start 123 --trajectories 1 \
  --output ABIDES/results/execution-cost-smoke-moe.csv

# Four policies, same checkpoint and seeds. Use an unused output prefix.
# 200..299 must remain held out from tuning/model selection.
bash ABIDES/run_xu2025_fourway.sh \
  ABIDES/checkpoints/xu2025-fresh-cuda \
  ABIDES/results/execution-cost-fourway 200 100 cuda
```

Use `--device cpu` (or the final positional argument `cpu`) on a CPU-only machine.
The new trajectory CSV includes `execution_cost` and `execution_cost_definition`.
The `.summary.json` includes cost mean, sample std, SE, count and missing_count.
The `.fills/seed_N.csv` files include decision-step membership. For a single
trajectory the cost SE is null/N/A, not zero uncertainty.

Existing reports can be regenerated under a fresh prefix without overwriting them:

```bash
python ABIDES/xu_metric_report.py \
  --csv ABIDES/results/execution-cost-smoke-moe.csv \
  --output-prefix ABIDES/results/execution-cost-smoke-report
```

Historical aggregate CSVs without this metric remain readable, but their cost
is N/A. Old ledgers without step membership do not suffice for exact
reconstruction, even when they have fill timestamps. Re-evaluate frozen policies
to obtain audited cost. Never substitute abs(total reward), abs(total Profit),
negative Profit, or a per-fill absolute sum. Historical results shipped with
this package are preserved and are not relabeled as new cost benchmarks.

## Verification

```bash
python -m pytest -q \
  ABIDES/abides-gym/tests/test_execution_cost.py \
  ABIDES/abides-gym/tests/test_execution_fills.py \
  ABIDES/abides-gym/tests/test_benchmark_progress.py \
  ABIDES/abides-gym/tests/test_execution_provenance.py \
  ABIDES/abides-gym/tests/test_moe_generalist_comparison.py \
  ABIDES/abides-gym/tests/test_xu_metric_report.py \
  ABIDES/abides-gym/tests/test_xu_four_policy_comparison.py \
  ABIDES/abides-gym/tests/test_xu_four_policy_runner_mock.py \
  ABIDES/abides-gym/tests/test_execution_timing.py
```

Coverage includes mixed-sign steps, offsetting fills within one step, BUY/SELL
sign symmetry of the metric (the allocation adapter remains SELL-only),
partial/empty execution, excluded terminal penalties, episode reset, invalid
normalization, missing legacy fields, ledger tampering, mean/SE, and runner-to-
comparison export. Tests using the real ABIDES kernel use a small deterministic
liquidity fixture; they are software checks, not performance estimates.

Verification for this patch: **108 tests passed**, plus 17 unittest subtests,
on Python 3.12, PyTorch 2.4.1 CPU and Gym 0.26.2. This includes a real-kernel
fixture episode and the mocked benchmark-to-four-policy-report pipeline.
An additional full Xu-profile seed-123 smoke was attempted with the included
`xu2025-fresh-cuda` checkpoint on CPU, but stopped before market initialization
because this runtime lacks the legacy `pomegranate.GeneralMixtureModel`
dependency. No full-population performance results or cost estimates are
claimed from that attempt. The market model was not modified to bypass it.
