# Xu (2025) benchmark: metric reporting amendment

The reporting code adds local SELL Profit and Execution Cost diagnostics while preserving market behavior, reward, training objectives, checkpoints and decision schedule. The companion four-policy evaluator selects existing frozen G/F/A experts. See **EXECUTION_COST.md** for the 22 October 2026 implementation, author-code evidence, tests and commands.

## Published benchmark evidence

- Xu et al. (2025), *Learning to Trade with Preferences: Interpretable Execution via Mixture-of-Experts*, section 2.2.2 (p. 765) defines step reward as `pnl_t / total_order_size`; p. 767 states the SELL sign convention (fill price minus entry price); Table 1 (p. 769) reports Profit `67.59 ± 1.31` and Execution Cost `1.445 ± 0.006` for **Baseline / MoE-DPO Execution Quality**.
- The benchmark proposal (pp. 3–4) and training proposal (p. 5) say to verify metric definitions and units before claiming direct comparability. They **do not provide** a numerical conversion for Table 1 Profit or an explicit Execution Cost equation.
- Price fields in local ABIDES are **cents**. Local `realized_fill_pnl` is in **cents**; `slippage_reward = realized_fill_pnl / 1000` is **cents per original parent-order share**, for SELL. The local `reward` includes a `terminal_penalty` for unexecuted inventory, whereas normalized Profit does not.
- The author's public code defines Execution Cost as `SUM_t ABS(pnl_t) / parent_size`. This is implemented locally in cents/share; see `EXECUTION_COST.md` for the pinned source. Published Table 1 Profit scaling and the public-code cost's mapping to the paper experiment remain unverified. Local cost is numeric on new evaluations; numerical equivalence/gaps against Table 1 remain **N/A**.

## Generate reports from existing benchmark CSVs

In a WSL shell from the repository root:

```bash
conda activate abides
cd /mnt/f/RegimeMoE-Exec
python ABIDES/xu_metric_report.py --csv ABIDES/results/xu2025-ioc-fixed.csv
```

The input CSV is never modified. The command creates:

- `ABIDES/results/xu2025-ioc-fixed.metrics.md`: readable metric report with units, published reference, and limitations.
- `ABIDES/results/xu2025-ioc-fixed.metrics.json`: machine-readable stats, units, mappings, seeds, and explicit `null` for unsupported numeric differences.
- `ABIDES/results/xu2025-ioc-fixed.published_comparison.csv`: published values alongside local Profit and available local cost; `numeric_difference` intentionally blank. Legacy rows without step cost remain N/A.

These file names are output reservations. The tool refuses to overwrite existing reports; use `--output-prefix ABIDES/results/new-name` to create a new report from the same source CSV. If a sidecar `.summary.json` exists, its seed list, completion status and market profile are cross-checked against the CSV. For legacy data without provenance/fill ledgers, the postprocessor does **not** invent missing generation evidence or step costs.

## Run a new benchmark (auto-generates the report)

```bash
python -u ABIDES/benchmark_xu2025_baseline.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --device cpu --trajectories 1 --seed-start 123 \
  --output ABIDES/results/xu2025-pilot-123.csv \
  --progress-every 1 --heartbeat-seconds 30
```

Seed 123 is intentionally used for this diagnostic because it was already examined during preflight. If the pilot completes, reserve a *new, unused evaluation range* (for example 200–299, provided those seeds were not used for tuning) for the eventual 100-trajectory experiment. Do not tune any checkpoint or select hyperparameters using final held-out seeds. For an existing checkpoint with no retraining, results should be labeled *pilot / smoke-trained*, not research convergence. The runner retains its existing per-fill ledgers, provenance hashes, CSV, summary JSON and progress log; the new report files are included in the summary output identities on successful completion.

**Be careful when comparing MoE and Generalist:** the existing `compare_moe_generalist.py` verifies generation-time source hashes. If you generated an MoE CSV *before* applying this amendment, comparison may reject that legacy CSV because the checked-out source has changed. Do not disable hash checks to force the comparison. Either generate a new MoE result under the patched code and then compare, or keep the unchanged original checkout for the old run. Postprocessing alone does not revalidate a historical checkpoint/source pairing.

## Accepted limitations

- **Timing:** The Xu-profile first decision is 09:30:30, not 09:30:00. The captured seed-123 full-session preflight produced 77×300-second steps and one 270-second final step ending 16:00. At exactly 09:30:00, both exchange LOB sides and the execution agent's buffers were empty; this was deliberately **not** changed. The report marks the deviation. The statement is based on the seed-123 preflight; it is not a per-seed exhaustive runtime proof.
- **Market:** local RMSC-4 agent behavior is inherited. Xu did not fully specify every background parameter, and full distributional equivalence to the published benchmark is not claimed.
- **Metric:** The public-code Execution Cost formula is implemented; its Table 1 mapping and published Profit scaling remain unverified. The report never invents a numeric gap. It reports cost coverage and missing counts.
- **Training:** short smoke checkpoints are not documented to have converged. Evaluation does not retrain a policy.
- **Statistics:** mean, sample standard deviation (ddof=1) and sample standard error are computed over trajectory-level metrics. Single-trajectory SE is `null`/N/A.

## Run reporting-only tests

```bash
python -m pytest -q ABIDES/abides-gym/tests/test_xu_metric_report.py
```

The reporting tests do not need ABIDES-Gym or GPU and check numerical units, reward/profit separation, invalid/inconsistent records, output overwrite protection, omitted Table 1 numerical gaps, summary seed matching, and correct behavior for a single trajectory. Cost-specific tests and real-kernel verification are listed in `EXECUTION_COST.md`.

For the **fresh four-way comparison** (MoE vs G/F/A + external Xu Table 1), see `XU_FOUR_POLICY_AND_PUBLISHED_BENCHMARK.md`.
