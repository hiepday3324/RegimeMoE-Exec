# ABIDES-Gym + Logistic-Normal + trained MoE

The implementation lives inside the original `abides-gym/abides_gym/execution/`
package. One execution environment and one action adapter serve single LN and MoE.
The delivered `checkpoints/rmsc04-smoke` contains actual trained F/G/A networks
and a validation-calibrated router. This is a short training smoke run, not a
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
python ABIDES/run_execution.py --policy moe --market rmsc04 --checkpoint ABIDES/checkpoints/rmsc04-smoke --seed 22
python ABIDES/run_execution.py --policy logistic-normal --market rmsc04 --checkpoint ABIDES/checkpoints/rmsc04-smoke --seed 22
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
of directional buying/selling pressure and not a specification already in Report2.
The oracle trajectory may depend on the background agents' query times; therefore
these labels describe the baseline seed partition, not guaranteed regimes in every
subsequent execution trajectory. Review this choice before paper experiments.

Validation, test and inference never read oracle values or labels. The router uses
observed depth imbalance, signed transacted buy/sell volume and one-decision
midprice drift. Its exact product-score formula follows Report2. Cold-start,
missing or stale observations select G. Signal units are unchanged: drift is in
native price units. Bayesian search bounds are theta I/M in [0,1], theta D in
[0,20], and temperature in [0.05,2], the last searched logarithmically. These
bounds and the label proxy are implementation choices requiring sensitivity work.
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

## Verified results

75 tests passed on Python 3.8 (including Torch); two pre-existing unbounded
observation-space warnings remain. Full rmsc04 ran with pomegranate 0.14.5 and
its original background-agent population. Training completed 24 updates (8 per
expert), four router trials, and separate held-out rollouts.

| Test seed | Policy | Executed / 1000 | Reward |
|---|---|---:|---:|
| 21 | MoE | 139 | -887.9015 |
| 21 | G | 139 | -887.9015 |
| 22 | MoE | 986 | -50.7700 |
| 22 | G | 997 | -44.0990 |

These short-run results do not show an MoE advantage. `trained: true` means
optimiser updates were performed, not that training converged or the strategy
is ready for use. Checkpoint reload reproduces the seed-22 MoE result.

```bash
python -m pytest -q ABIDES/abides-gym/tests
cd abides-ln-starter
python -m pytest -q tests --abides-repo ..
```

GitHub publishing is blocked: the connected account receives 404 for
`hiepday3324/RegimeMoE-Exec`. No remote commit, branch update or push was made.
