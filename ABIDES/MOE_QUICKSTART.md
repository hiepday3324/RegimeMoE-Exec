# ABIDES-Gym + Logistic-Normal + trained MoE

The implementation lives inside the original `abides-gym/abides_gym/execution/`
package. One execution environment and one action adapter serve single LN and MoE.
The delivered `checkpoints/rmsc04-draft-formulas` contains actual trained F/G/A networks
and a validation-calibrated router following RegimeMoE(1).pdf equations (33)–(111).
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

## Run the saved models on original rmsc04

```bash
python ABIDES/run_execution.py --policy moe --market rmsc04 --checkpoint ABIDES/checkpoints/rmsc04-draft-formulas --seed 22
python ABIDES/run_execution.py --policy logistic-normal --market rmsc04 --checkpoint ABIDES/checkpoints/rmsc04-draft-formulas --seed 22
```

Without `--checkpoint`, the runner explicitly uses untrained demo heads.
Without `--market rmsc04`, it uses static liquidity on the real kernel/exchange,
which is a fixture rather than a realistic market. Neither is silently substituted
when a requested backend or checkpoint fails.

## Train again

```bash
python ABIDES/train_execution.py --output ABIDES/checkpoints/my-run --seed 7 --train-seeds 12 --episodes 8 --bo-calls 4
```

Choose a new output directory; existing checkpoint manifests are not overwritten.
`--episodes` applies separately to each G/F/A stage. Defaults are intentionally
small enough to exercise the complete workflow; larger budgets are needed for
research conclusions. The algorithm is Monte Carlo actor-critic (not PPO):
11 observations -> two 64-unit tanh layers -> Gaussian mean, fixed diagonal std
0.5 -> additive logistic transform. The critic has a separate network. Reward is
unchanged in the environment; returns are divided by 1000 inside the optimiser.
Preprocessing mean/scale is fitted on training trajectories only, then frozen.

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

## Explicit ABIDES adaptation of the paper

Original rmsc04 has no F/A label. This implementation partitions TRAINING seeds
by the sign of the cached oracle fundamental change over an inactive baseline
execution episode: positive -> F, negative -> A, zero -> generalist only.
It reads existing oracle logs without advancing its RNG. This retrospective
fundamental-direction proxy is a concrete experimental choice, not a proven label
of directional buying/selling pressure and not a specification supplied by the mathematical draft.
The oracle trajectory may depend on the background agents' query times; therefore
these labels describe the baseline seed partition, not guaranteed regimes in every
subsequent execution trajectory. Review this choice before paper experiments.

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

ABIDES transacted volume includes aggressive limit executions as well as market
orders; it is an observable aggressive-flow proxy, not a pure market-order-only
measure.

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
