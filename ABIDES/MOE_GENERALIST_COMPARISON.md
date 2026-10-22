# Paired MoE versus generalist comparison

This addition evaluates the frozen G expert from the same checkpoint on exactly
the held-out seeds recorded in an existing, completed MoE benchmark CSV. It does
not train experts, recalibrate the router, or alter the execution environment.

It works with both the original evaluator and the progress-enabled evaluator.
No additional Python packages are needed beyond the working ABIDES environment.

## Scope

This is an internal comparison: **MoE versus the G expert used inside that MoE**.
It is not a separately tuned generalist or equal-training-budget comparison.
The three experts are evaluated stochastically by the existing evaluation code.
The same market-seed and policy-sampler conventions are retained. The policies
can affect subsequent order-book states, so matching seeds does not guarantee
identical realized market paths.

The uploaded benchmark plan instead requires comparison to published Xu et al.
MoE-DPO results after verifying Profit and Execution Cost definitions and units.

The 22 October 2026 amendment adds `execution_cost` (cents per parent-order
share), defined as the sum of absolute step PnL divided by parent size from the
author's public code. New comparison outputs include its mean/SE and paired
MoE-minus-G difference. Historical rows without cost stay N/A, with sample and
missing counts. See `EXECUTION_COST.md`; numerical Table 1 equivalence remains
unverified. Use fresh output directories when adding these columns; do not append
new rows to an old CSV header.
This script does not establish that equivalence or reproduce MoE-DPO. Do not
compare the local environment reward numerically to published Profit.

## Before running

Keep the checkpoint and ABIDES environment exactly as they were for the saved
MoE run. The old MoE summary contains a checkpoint path but no model or source
hashes, so unchanged historical weights/environment cannot be verified by this
script. It records current hashes and package versions to validate future resume.
If either the environment or weights have changed since the MoE run, obtain a
new MoE benchmark with those same changes before pairing it with G.

The input CSV and adjacent `.summary.json` must contain 100 completed MoE
trajectories with distinct seeds outside the checkpoint's training, validation,
and original smoke-test seeds. The checkpoint path must match the one recorded
in the MoE summary. `--expected-trajectories` can be changed for a deliberately
different experiment; the script never silently drops or truncates rows.

## Install and run in WSL

Download `ABIDES-moe-generalist-comparison.zip` into
`F:\RegimeMoE-Exec`, then run:

```bash
conda activate abides
cd /mnt/f/RegimeMoE-Exec
unzip ABIDES-moe-generalist-comparison.zip

python -u ABIDES/compare_moe_generalist.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --moe-csv ABIDES/results/xu2025-ioc-fixed.csv \
  --output-dir ABIDES/results/xu2025-ioc-fixed-vs-g
```

The ZIP adds the comparison script, this guide, and isolated tests. Existing
training, evaluation, market, policy, and checkpoint files are unchanged.
The previous benchmark-progress hotfix is not required for this addition.

The first `comparison_start` record reports counts of saved expert updates,
router trials, and test results from the checkpoint manifest. This is metadata
inspection, not a new training run.

Every 30 seconds a heartbeat reports the last known phase/seed/step. With the
progress-enabled evaluator, decision-step progress is available too. With the
older evaluator, progress is only available between trajectories. A heartbeat
shows that the reporting thread is alive, not that simulation time advanced.

## Interruption and resume

Each completed G trajectory is flushed to disk. To resume after Ctrl+C or an
error, use the same command with `--resume`:

```bash
python -u ABIDES/compare_moe_generalist.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --moe-csv ABIDES/results/xu2025-ioc-fixed.csv \
  --output-dir ABIDES/results/xu2025-ioc-fixed-vs-g \
  --resume
```

The unfinished trajectory restarts from its seed. Resume rejects changes to
inputs, model hashes, ABIDES Python source, the comparison script, or tracked
package versions. An existing output directory without `--resume` is rejected.
If an abrupt system failure leaves an incomplete CSV line, the script refuses
to resume rather than silently discarding potentially corrupt data.

## Outputs

| File | Meaning |
| --- | --- |
| `generalist.csv` | One result per completed G trajectory; saved incrementally |
| `comparison.csv` | MoE/G means, sample standard deviations, standard errors, and paired differences |
| `paired.csv` | Same-seed reward and remaining-inventory comparisons |
| `summary.json` | Completion status, seed list, current input hashes, checkpoint audit, metrics and assumptions |
| `progress.jsonl` | Starts, trajectory/step progress, heartbeats, errors and completion |

Completion requires `comparison_complete` in the terminal and
`"status": "complete"`, `"trajectory_count": 100` in `summary.json`.
`comparison.csv` and `paired.csv` are written only after all G trajectories finish.
The original MoE CSV and summary remain at their original paths.

## Reading the results

For a metric, `paired_delta_moe_minus_g` is calculated per matching seed before
computing its mean and standard error. Its SE is not the sum of independent
MoE/G standard errors. All `+/-` values printed by the script are **standard
errors**, not standard deviations or 95% confidence intervals.

- Reward and slippage reward: a positive MoE-minus-G mean favors MoE under the
  local environment definitions.
- Remaining inventory: a negative difference favors MoE.
- `fill_rate`: executed shares / 1000, a fraction between zero and one.
- `completion_rate`: fraction of trajectories with zero remaining shares.
  For example, 0.25 means 25% of parent orders completed, not 25% of volume filled.
- `fill_count` and `steps` are descriptive; lower values alone do not imply better execution.

Do not tune the model/router after inspecting these held-out results and then
report the same seeds as untouched final test data.

## Validation of this addition

```bash
python -m unittest discover -s ABIDES/abides-gym/tests \
  -p 'test_moe_generalist_comparison.py' -v
```

The tests use deterministic evaluator fixtures to check pairing/statistics,
legacy/progress API compatibility, input validation, interruption, resume,
and preservation of inputs. A full ABIDES/Gym/Torch simulation was not run in
the code-preparation environment. The 100 real G trajectories run on your PC.
