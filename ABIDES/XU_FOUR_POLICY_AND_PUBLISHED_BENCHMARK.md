# Xu et al. (2025) published-results benchmark + local four-way ablation

## Scope agreed by proposal

*Benchmark-Setup-ABIDES* §1 and §4 requests evaluating **RegimeMoE-Exec** on the published **Xu baseline market population**, 100 held-out trajectories, and comparing against the **MoE-DPO Execution Quality** values in Xu et al. (2025) Table 1. It explicitly excludes re-implementing or training Xu's MoE-DPO. *Training-phase-ABIDES* §7 requires unfiltered held-out Xu-profile seeds after training G/F/A/router.

These are **two separate analyses**:

1. Controlled local ablation: **RegimeMoE-Exec (routed MoE) vs G, F, A** from the **same fresh checkpoint**, with the **same 100 evaluation seeds**, same local code/dependencies, and identical market settings. The comparisons are *paired differences* (MoE minus G/F/A) in local measures.
2. External literature comparison: display Xu **published Table 1, Baseline, MoE-DPO Execution Quality** Profit **67.59 ± 1.31** and Execution Cost **1.445 ± 0.006** alongside explicitly named local metrics. **This is NOT a controlled head-to-head of runnable Xu MoE-DPO against local MoE.** Local Execution Cost now follows the author public code, `SUM_t ABS(pnl_t)/parent_size`, with explicit cents/share units. Its mapping to the paper experiment and published Profit scale remain unverified, so the numeric difference against Xu is *N/A*. See `EXECUTION_COST.md`.

The local SELL Profit construction matches Xu paper's `SUM(q * (fill_price - entry_price)) / original_parent_size`, with local prices measured in **cents** and total order size **1000** shares. Local `reward` also includes terminal inventory penalty; do **not** substitute it for the Profit reference. Per-fill ledger reconciliation verifies local Profit. All local policies use SELL-only actions, unlike Xu's unrestricted MoE-DPO Table 1 results.

## Prerequisites

Execute in the user's working **WSL/Conda `abides` environment (Python 3.8)**, at the **repository root**. Use a fresh checkpoint trained after finalizing the code. Keep the same code revision and checkpoint throughout the four evaluations; do not change the Python source mid-run. You do NOT need the original Xu MoE-DPO checkpoint or implementation for this literature-reference design.

The accepted timing deviation is unchanged: market open 09:30:00, first policy decision 09:30:30; **77 × 300s plus 1 × 270s** to 16:00, rather than 78 full periods. Seed 123 preflight showed the live exchange LOB empty at exactly 09:30:00. The deviation is documented in the reports, not silently repaired.

## Commands

```bash
conda activate abides
cd /mnt/f/RegimeMoE-Exec

# Run regression tests; the first four run on your WSL Gym environment.
python -m pytest -q \
  ABIDES/abides-gym/tests/test_execution_provenance.py \
  ABIDES/abides-gym/tests/test_execution_timing.py \
  ABIDES/abides-gym/tests/test_execution_fills.py \
  ABIDES/abides-gym/tests/test_benchmark_progress.py \
  ABIDES/abides-gym/tests/test_xu_metric_report.py \
  ABIDES/abides-gym/tests/test_execution_policy_modes.py \
  ABIDES/abides-gym/tests/test_xu_four_policy_comparison.py \
  ABIDES/abides-gym/tests/test_xu_four_policy_runner_mock.py
```

### Train a fresh local checkpoint

Do this only **after** reviewing the pool selection/training adequacy. This example uses more updates than the old smoke checkpoint; **32 episodes per stage do not prove convergence**. All 12 G training seeds receive at least one episode in the cyclic training schedule (but verify the saved manifest, selected F/A pools and validation performance).

```bash
python -u ABIDES/train_execution.py \
  --profile xu2025 --seed 7 --train-seeds 12 \
  --episodes 32 --bo-calls 12 --device cpu \
  --output ABIDES/checkpoints/xu2025-fresh-v1
```

Before a *final* research claim, inspect the resulting checkpoint manifest and training/validation traces; confirm F/A pool separation, meaningful held-out specialist behavior, and router calibration. A single training budget is a diagnostic, not a convergence test. Training is not executed by this patch.

### Smoke run, then fresh final run

```bash
# One previously examined seed, four local policies, for a software diagnostic:
bash ABIDES/run_xu2025_fourway.sh \
  ABIDES/checkpoints/xu2025-fresh-v1 \
  ABIDES/results/xu2025-smoke-v1 123 1 cpu

# Reserve 200..299 as final held-out evaluation seeds if not used in training,
# validation, screening, checkpoint selection, or previous final tuning:
bash ABIDES/run_xu2025_fourway.sh \
  ABIDES/checkpoints/xu2025-fresh-v1 \
  ABIDES/results/xu2025-final-v1 200 100 cpu
```

The shell script runs each of `moe`, `g`, `f`, and `a` with identical `--checkpoint`, `--seed-start`, `--trajectories`, and `--device`. Each runner writes `<prefix>_<mode>.csv`, `<prefix>_<mode>.summary.json`, `<prefix>_<mode>.metrics.md`, `<prefix>_<mode>.published_comparison.csv`, fill ledgers and progress logs. The final command generates:

- `<prefix>_comparison.md`: primary report with local MoE/G/F/A results, paired deltas and Xu Table 1 literature values.
- `<prefix>_comparison.json`: machine-readable report with explicit `null` for Xu numerical differences/equivalent Execution Cost.
- `<prefix>_comparison.local_metrics.csv`: local mean/std/SE for each policy.
- `<prefix>_comparison.paired_differences.csv`: paired MoE-minus-G/F/A mean/std/SE.

The tool checks each result's source/checkpoint and file/ledger hashes, evaluation seeds, market profile, environment, device and dependency versions. It refuses existing output files; an interrupted run requires a new prefix or manual recovery with transparent provenance. The four-run script does **not** automatically resume.

### If four individual CSVs already exist under this code revision

```bash
python ABIDES/compare_xu2025_policies.py \
  --checkpoint ABIDES/checkpoints/xu2025-fresh-v1 \
  --moe ABIDES/results/xu2025-final-v1_moe.csv \
  --g ABIDES/results/xu2025-final-v1_g.csv \
  --f ABIDES/results/xu2025-final-v1_f.csv \
  --a ABIDES/results/xu2025-final-v1_a.csv \
  --expected-trajectories 100 \
  --output-prefix ABIDES/results/xu2025-final-v1_comparison
```

## Interpretation

*MoE vs G/F/A* tests whether the router beats its component frozen experts **under the local configuration**. If F/A do not specialize, their rankings do not establish a regime benefit; run held-out directional-condition diagnostics first. Cost differences are MoE minus expert (negative means lower measured cost); always inspect Profit and fill rate alongside this absolute-deviation metric. *Xu published* is an external reference because the exact paper code/checkpoint, identical market parameters and numeric scaling are not established. The public-code cost formula is implemented, but the report does not claim numerical superiority or inferential significance against the published number.
