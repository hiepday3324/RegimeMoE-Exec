# RegimeMoE-Exec

## Recreate the captured environment

With Conda installed, run these commands from the repository root on Linux x86_64
or WSL2. This snapshot uses Python 3.8.19 and PyTorch 2.4.1 with CUDA 12.4.

```bash
conda create --name abides-repro --file ABIDES/environment/conda-linux-64.explicit.txt
conda activate abides-repro

python -m pip install --no-deps "pip==24.0" "setuptools==57.5.0" "wheel==0.37.1" "Cython==0.29.37"
python -m pip install --no-deps --no-build-isolation -r ABIDES/environment/requirements-pip.txt
```

Check the installation:

```bash
python ABIDES/check_execution_device.py --device cpu
python ABIDES/benchmark_xu2025_baseline.py --help
python -m pip check
```

The captured environment has known dependency conflicts, so `pip check` can fail.
A fresh installation has not yet been tested. See the
[snapshot notes](ABIDES/environment/README.md) for details and optional editable
installs. Keep the install flags above to preserve the pinned versions; use these
commands without also running the older install scripts or requirements files.

For an NVIDIA GPU with a compatible driver, also check CUDA:

```bash
python ABIDES/check_execution_device.py --device cuda
```

## Train the generalist G

Project directory: `/home/doanduchieu001/RegimeMoE-Exec`. See [G training commands](G_TRAINING_COMMANDS.md) for smoke/full runs from this location.

See the [G/LN configuration audit](G_LN_CONFIGURATION_AUDIT.md) for paper-to-code comparisons, exact source locations, saved-run settings, and training/profit/timing commands.

`ABIDES/train_generalist.py` trains G independently using the **LN setup in the
RLTE paper**. The CLI and Python API default to `paper`; examples below state
that mode explicitly. This is separate from `train_execution.py`, whose staged
MoE trainer still uses its legacy G configuration. A standalone `G.pt` does not
contain F, A or a router and cannot be passed to the MoE benchmark below.

Paper mode uses independent actor/critic networks with two 128-unit Tanh
layers. Orthogonal gains are `0.01`, except the actor output gain `1e-5`; its
output biases are all `-1`. Five limit levels give seven allocation components:
market, five limit levels and inactive. Gaussian **variance** decreases linearly
from `1` to `0.1`; the Normal distribution receives its square root as standard
deviation. Training uses undiscounted returns, raw detached advantages, full
critic MSE, Adam (`lr=5e-4`, `eps=1e-5`) and one optimizer step per batch, without
PPO or gradient clipping. The final update is exported; validation and test
use the deterministic transform of the Gaussian mean.

| Setting | `paper` default | Explicit `rlte-code` mode |
| --- | --- | --- |
| Limit levels / action components | 5 / 7 | 2 / 4 |
| Updates / full episodes per update | 400 / 1,280 | 2 / 2 |
| Exploration schedule | Linear variance `1 → 0.1` | Linear standard deviation `1 → 0.32` |
| Advantage / total critic contribution | Raw / `MSE` | Standardized / `0.25 × MSE` |
| Market seed strategy | `fresh`, no reuse within a run | `replay`, sampling with replacement |
| Observation preprocessing | `fixed-units`, no calibration episodes | `training-inactive`, one calibration seed |
| Model selection | Final update | Highest validation mean reward |
| Validation interval | Final update | Every update |

Other defaults are profile `xu2025`, CPU, model/policy seed `7`, training seeds
starting at `7`, two validation seeds starting at `1,000,000`, and two internal
test seeds starting at `2,000,000`. For fresh paper runs, omitting `--train-seeds`
reserves enough distinct seeds for the requested training and calibration
budget: `512,000` with the paper defaults. Replay mode defaults to a pool of
`1,024` seeds. The complete reserved training range must be disjoint from
validation, internal test and later holdout seeds.

Paper preprocessing preserves the first five dimensionless ABIDES features,
expresses log-price impact in basis points, and expresses spread, direction
feature and the three mid-price increments in units of ten cents. The stored
mean is zero and scale is `[1, 1, 1, 1, 1, 1e-4, 10, 10, 10, 10, 10]`.
This is an explicit ABIDES feature-unit
adaptation, not identical RLTE observations or a claim of optimal scaling.
Inference always uses the artifact's saved preprocessing, including for old
artifacts. See the [G guide](ABIDES/HUONG_DAN_TRAIN_G.md) and
[implementation plan](ABIDES/KE_HOACH_TRAIN_G.md).

### Short CPU smoke

Run from the repository root with the `abides` or restored `abides-repro`
environment active. The following example performs two training episodes,
one validation episode at the final update and one internal test episode.
There is no fitted-normalizer rollout. Choose a new output directory.

```bash
python ABIDES/check_execution_device.py --device cpu
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-smoke-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2
```

The training market seeds are `7` and `8`. Paper mode collects exactly the
requested number of complete episodes before each update, even when an episode
ends in one transition. Only `rlte-code` may collect extra episodes to obtain
at least two transitions for advantage standardization. Logs and metadata
record actual episodes, transitions, seeds, losses and validation results.
A small smoke checks the workflow; it does not demonstrate convergence.

### Resume and evaluate

Resume with the same output, source, environment, device and resolved
configuration, adding `--resume`:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-smoke-new --resume \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2
```

Checkpoints commit at update boundaries. An interrupted update replays its
seeds and actions from the saved state; committed fresh seeds are not reused.
Keep `--updates` unchanged because it determines the exploration schedule.
`training_resume.pt` stores model, optimizer, RNG and committed progress;
`G.pt` and `manifest.json` contain the exported model and metadata. Fresh
training seed ranges use compact `{start, count}` metadata. The evaluator also
accepts the explicit seed lists stored in older artifacts.

`status.json` records `running`, `failed` or `complete` and the committed
updates, episodes and transitions. A failure includes its type and message.
Abrupt termination may leave the status stale; check the live process and OS
lock. An existing `run.lock` file alone does not mean a process is active.

After training, evaluate a distinct holdout seed. Both the report and its
`.fills` directory must be new:

```bash
python -u ABIDES/evaluate_generalist.py \
  --checkpoint ABIDES/checkpoints/generalist-ln-paper-smoke-new \
  --output ABIDES/results/generalist-ln-paper-smoke-new-holdout.json \
  --seed-start 3000000 --trajectories 1 --device cpu
```

The loader uses metadata and strict weight loading to support the current
seven-component model and older four-component artifacts. It keeps stored
normalization and checks holdout seeds against all reserved training,
validation and internal test seeds.

### Longer pilot and paper training budget

These are launch examples, not reports of completed runs. Measure the smoke
runtime before choosing a longer budget. This pilot collects 20 full training
episodes using 20 fresh market seeds:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-pilot-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 20 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 2 \
  --updates 10 --batch-episodes 2 --validation-every 5
```

The following **unexecuted full-budget example** requests 400 updates × 1,280
complete episodes, final validation and 10,000 internal test trajectories.
Omitting `--train-seeds` reserves exactly 512,000 fresh training seeds. CPU is
explicit; using CUDA requires a device check and does not parallelize market
simulation.

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-full-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 10000 \
  --updates 400 --batch-episodes 1280 --validation-every 400
```

Resume either example with the identical command plus `--resume`. Rollout
collection remains sequential. Its complete-episode batches follow the
paper's trajectory formulation; they do not reproduce local RLTE's 128
parallel environments × 100 transitions per update. Actual ABIDES transition
counts and wall time depend on episode lengths. No equivalent return,
convergence or completed full-budget run is implied.

### Verified paper workflow (2026-10-30)

The [verification record](ABIDES/results/generalist-paper-fix-20261030/verification.json)
records **101 passing focused tests** and a real Xu-profile CPU smoke:
two updates, two fresh training seeds, 18 training transitions, seven action
components, final-update export, successful completed-run resume, and one
standalone held-out trajectory. The older four-component artifact also passed
a separate holdout evaluation. Source changes were tested in an isolated copy
before application; the record and logs retain that location. The
[paper smoke artifact](ABIDES/checkpoints/generalist-ln-paper-smoke-20261030/manifest.json)
is a workflow check, not convergence or a full-budget result. CUDA was not tested.

### Legacy behavior and earlier evidence

Use `--training-setup rlte-code --seed-strategy replay
--observation-normalization training-inactive --normalizer-seeds 1` to select
legacy standalone behavior explicitly. This mode follows the local RLTE
reference code's initialization, standard-deviation schedule, normalized
advantage and loss weighting. It is distinct from the paper and from the
older `train_execution.py` MoE trainer (`2×64`, fixed std `0.5`, learning rate
`3e-4`).

Both `generalist-ln-xu-smoke-20261028` and
[`generalist-ln-xu-readme-smoke-20261028`](ABIDES/checkpoints/generalist-ln-xu-readme-smoke-20261028/manifest.json)
are **historical legacy-style smoke artifacts**: four actions, CPU, two updates,
two training episodes and 12 transitions. Their [holdout report](ABIDES/results/generalist-ln-xu-readme-smoke-20261028-holdout.json)
checks the earlier workflow. They remain evaluable with saved preprocessing;
source changes correctly prevent resuming their training with current code.
They are not evidence for a completed current paper-mode run.

The Xu profile is a local ABIDES configuration. The recorded strict preflight
had a 270-second final period and unverified terminal fill receipt draining;
this training setup does not establish Xu environment compliance. See the
[metric limitations](ABIDES/XU_METRIC_REPORTING.md).

## Run the Xu benchmark

With the environment active and the shared checkpoint present, evaluate one
trajectory from the repository root. This runs a full simulated market session
using a checkpoint from a short training smoke run:

```bash
python ABIDES/benchmark_xu2025_baseline.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --device cpu \
  --trajectories 1 \
  --output ABIDES/results/replication-smoke.csv
```

Use `--device cuda` after the CUDA check passes. For 100 trajectories, change
`--trajectories 1` to `--trajectories 100` and choose a new `--output` filename.
Each run requires a fresh output path. Share the same current source and checkpoint
files with colleagues; the environment snapshot does not include them.

## ABIDES-Gym Logistic-Normal integration

See [the implementation and run instructions](abides-ln-starter/ORIGINAL_GYM.md)
for the original execution environment with allocation actions and no training.

## Native ABIDES-Gym MoE inference

Run `python ABIDES/run_execution.py --policy moe` or select `--policy logistic-normal`. Both use the same original Gym execution environment and allocation adapter. See [quickstart](ABIDES/MOE_QUICKSTART.md). Without a checkpoint the demo experts are untrained. Staged training and saved rmsc04 smoke checkpoints are now included; see the quickstart for setup, limitations and measured results.

Router formula correction: [RegimeMoE(1) equation mapping](ABIDES/DRAFT_FORMULAS.md). Use the format-v2 `ABIDES/checkpoints/rmsc04-draft-formulas` bundle; legacy product-router bundles must be recalibrated.
