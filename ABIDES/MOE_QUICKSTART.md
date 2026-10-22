# ABIDES-Gym + Logistic-Normal + trained MoE

The implementation lives inside the original `abides-gym/abides_gym/execution/`
package. One execution environment and one action adapter serve single LN and MoE.
The delivered `checkpoints/rmsc04-draft-formulas` contains actual trained F/G/A networks
and a validation-calibrated router following RegimeMoE(1).pdf equations (33)–(111).
That existing checkpoint is still an rmsc04 smoke run; it was not trained with the
new Xu population profile or the new directional-flow seed screen.
The former rmsc04-smoke bundle is retained as a legacy source; its product router
is rejected by the current inference loader rather than silently reinterpreted. This is a short training smoke run, not a
converged model or evidence that MoE improves execution.

## Setup (verified on Linux / WSL, Python 3.8)

From the repository root, use a separate environment to preserve existing projects:

```bash
conda create -n abides-moe python=3.8 -y
conda activate abides-moe
python -m pip install "pip<25" "setuptools==65.5.0" "wheel<0.40" "Cython<3"
python -m pip install --no-build-isolation -r ABIDES/requirements-execution-py38.txt
python -m pip install "torch==2.4.1+cpu" --index-url https://download.pytorch.org/whl/cpu
```

The legacy build-tool pins matter for older Gym/pomegranate installations.
The original project requirements are retained; this separate requirements file
records the combination actually tested. Scripts import the local ABIDES packages,
so an editable install is unnecessary. No Ray dependency is needed for these runs.

## Run a saved model

```bash
python ABIDES/run_execution.py --policy moe --market auto --checkpoint ABIDES/checkpoints/rmsc04-draft-formulas --seed 22
python ABIDES/run_execution.py --policy logistic-normal --market auto --checkpoint ABIDES/checkpoints/rmsc04-draft-formulas --seed 22
```

`--market auto` follows the checkpoint manifest (`rmsc04` for older bundles).
Choose `--market xu2025` explicitly to run the new 300/100/25/1 population profile.
Without `--checkpoint`, the runner explicitly uses untrained demo heads. The
`fixture` market is static liquidity on the real kernel/exchange, not a realistic market.

## Train again

The training command checks the calibration dependency before any screening
rollouts. If it reports a missing `skopt`, install the package into the same
active Python environment:

```bash
python -m pip install "scikit-optimize==0.10.2"
python -c "from skopt import gp_minimize; from skopt.space import Real; print('skopt imports OK')"
```

```bash
python ABIDES/train_execution.py --output ABIDES/checkpoints/my-run --seed 7 --train-seeds 12 --episodes 8 --bo-calls 4
```

Training defaults to `--profile xu2025`; use `--profile rmsc04` for the original
population and timing. The Xu profile keeps local RMSC agent behaviors and changes
only the published population counts, session, and execution schedule. It is a
parameter-matched local profile, not an exact reproduction of the paper's market.
Choose a new output directory; existing checkpoint manifests are not overwritten.
`--episodes` applies separately to each G/F/A stage. Defaults are intentionally
small enough to exercise the complete workflow; larger budgets are needed for
research conclusions. The algorithm is Monte Carlo actor-critic (not PPO):
11 observations -> two 64-unit tanh layers -> Gaussian mean, fixed diagonal std
0.5 -> additive logistic transform. The critic has a separate network. Reward is
unchanged in the environment; returns are divided by 1000 inside the optimiser.
Preprocessing mean/scale is fitted on training trajectories only, then frozen.

For a one-seed data-flow check before a longer training run:

```bash
python ABIDES/train_execution.py --profile xu2025 --train-seeds 1 --screen-only --output ABIDES/checkpoints/xu2025-screen-check
```

`--screen-only` does not train networks or require both specialist pools. It still
runs the selected market day(s). Check that `screen_seed_complete` reports
`active_bins > 0` and positive buy/sell total volume. A one-seed check does not
establish that a larger seed set will contain both F and A specialists.
Screening prints startup, per-seed, and every-ten-step progress. Each event is
also appended to `<output>/screening.jsonl`, including seed summaries before pool
selection can fail. A successful screen-only run writes `screening_summary.json`.
These files are diagnostics, not resumable checkpoints. Training rescreens seeds.

1. Collect inactive baseline trajectories on training market seeds.
2. Train G on training seeds, then copy its weights to F and A.
3. Fine-tune F and A on their respective training seed subsets.
4. Freeze all networks. Tune the symbolic router using Gaussian-process Bayesian
   optimisation on validation seeds, with independent expert sampling streams.
5. Evaluate MoE and G on test seeds; save weights, preprocessing, seed partitions,
   update metrics, router trials and evaluation results in `manifest.json`.

The run uses train seeds 7–18, validation 19–20 and test 21–22. Test rewards do
not select parameters. Network parameters change in all three stages, and saved
weights are loaded with `weights_only=True` for inference.

## Directional training pools and routing signals

For the new Xu-profile run, candidate training seeds are screened using an
inactive-execution rollout. F uses the top 25% of signed buy/sell pressure only
when pressure is positive and buying dominates at least 60% of traded five-minute
bins; A uses the symmetric bottom tail and sell persistence. Other seeds remain
available to G. The thresholds are pilot design choices, stored in the checkpoint,
and are configurable with `--fa-tail-fraction` and
`--min-directional-persistence`; the run fails clearly if either specialist pool
is empty. Oracle fundamentals are not read for labels.

Validation, test and inference never read oracle values or labels. The router uses
observed depth imbalance, signed transacted buy/sell volume and one-decision
midprice drift. The source of truth is **RegimeMoE(1).pdf (Luồng Logic dự án)**,
not Report2's Methodology. Raw router signals are z-scored using mean/std fitted
on frozen-generalist trajectories from TRAIN seeds only. These statistics are
stored separately from the expert observation preprocessing and stay fixed during
validation, testing and inference. Each signal has its own positive threshold
and temperature. Signal importance is softmax(beta); directional evidence uses
weighted sums, and generalist evidence is 1 - abs(EF - EA).

Bayesian optimisation searches nine coordinates in PDF equation (85) order:
beta I/M/P in [-3,3], theta I/M/P in [0.01,3], tau I/M/P in [0.05,2] (log scale).
Bounds are implementation settings, not numbers prescribed by the draft.
Missing or stale signals fall back to G. A constant training feature uses scale 1
to avoid division by zero. Without a checkpoint, demo heads use explicitly
uncalibrated identity signal normalization and are not a fitted research model.

The router and F/A screener both use **aggressive executed volume**: executed
`MarketOrder` volume plus executed marketable `LimitOrder` volume, signed by the
incoming order's buy/sell side. Resting or unfilled quantities are not included.
The subscribing execution agent's own initiated fills are removed. Trades where
it is the passive counterparty remain included; this is aggressor self-exclusion.

This corrects the earlier strict-`MarketOrder` filter: local RMSC/Xu background
agents express their aggressive trades as marketable limit orders, so that filter
reported zero despite trades occurring. Strict market-order counters remain
diagnostics. The signal definition does not switch based on whether they are zero.
New manifests record `flow_definition` and `router_flow_source` as
`aggressive_executed_volume_excluding_agent`. Report this implementation definition
explicitly when comparing ABIDES and RLTE; it is not a count restricted to the
`MarketOrder` class. Previously fitted signal normalization/router parameters
based on the strict counters must be refitted before comparison.

The Xu profile uses a 30-second initial delay, a 6:29:30 execution window and a
five-minute interval. Together these produce 78 nominal policy decisions and a
16:00 deadline. `make_env()` checks this arithmetic; the market-profile tests check
the configured agent counts. A full ABIDES smoke run is still needed to confirm the
real event schedule on the target installation.

The original execution observation (11x1), rewards, decision interval and
termination are inherited. Router features are additional policy-side observables.
The sell-only action is market, K limit levels, inactive inventory. A convex
mixture of expert allocations is not assumed to have a single LN log density.
All expert calls occur before one env.step(); no optimiser runs inside the step.

The adapter keeps matching orders and waits for whole-cancel acknowledgements
before replacements. Cancellation-only steps advance the original clock. If no
best bid is observable it waits without changing orders and reports the reason.
Original terminal penalties do not force liquidation, and integer rounding may
leave residual shares. These are not exact RLTE environment semantics.

Run `python ABIDES/benchmark_xu2025_baseline.py --checkpoint ABIDES/checkpoints/my-run`
to evaluate 100 fresh seeds by default. It writes per-trajectory CSV plus a JSON
mean/std/standard-error summary for ABIDES reward, fills, completion and residual
inventory. It also writes `.metrics.json`, `.metrics.md`, and `.published_comparison.csv`
with locally verified SELL normalized Profit **and its units**. Published Xu Table 1
Local Execution Cost is implemented from the author public code; see `EXECUTION_COST.md`.
Published Profit scaling is unverified and numerical Xu Table 1 cost equivalence remains N/A,
not inferred from reward or negative PnL. See [XU_METRIC_REPORTING.md](XU_METRIC_REPORTING.md)
for commands, evidence and the accepted 09:30:30 timing deviation.

## Recalibrate existing experts without changing their weights

```bash
python ABIDES/calibrate_execution.py --checkpoint ABIDES/checkpoints/rmsc04-smoke --output ABIDES/checkpoints/my-draft-router --bo-calls 4
```

This fits training signal statistics, calibrates the nine-parameter router on
validation, and saves a format-v2 checkpoint in a new directory. F/G/A weight
files are copied byte-for-byte, checked with SHA-256. No new regime definition or
expert-training method is introduced. Seed 21/22 were already used for earlier
smoke tests: reruns demonstrate integration, not a new research benchmark.
See DRAFT_FORMULAS.md for the equation/code mapping and current validation.

```bash
python -m pytest -q ABIDES/abides-gym/tests
cd abides-ln-starter
python -m pytest -q tests --abides-repo ..
```

Focused regression checks for the flow-screening fix:

```bash
python -m unittest discover -s ABIDES/abides-gym/tests -p test_flow_screening_regression.py -v
```

## Fresh four-policy Xu-profile comparison (current workflow)

See **`ABIDES/XU_FOUR_POLICY_AND_PUBLISHED_BENCHMARK.md`** for complete commands and limits. Briefly, after training a new G/F/A/router checkpoint and passing tests:

```bash
bash ABIDES/run_xu2025_fourway.sh \
  ABIDES/checkpoints/xu2025-fresh-v1 ABIDES/results/xu2025-final-v1 200 100 cpu
```

This evaluates **local** MoE/G/F/A on identical seeds and includes published Xu MoE-DPO Table 1 results as a qualified external reference (without reimplementing Xu MoE-DPO). The accepted 09:30:30 timing deviation is documented; published Execution Cost remains N/A for local equivalence. Previous smoke checkpoints are not proof of convergence.
