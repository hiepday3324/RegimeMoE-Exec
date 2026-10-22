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
