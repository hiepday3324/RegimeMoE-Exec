# G paper workflow verification — 2026-10-30

Validated in `/tmp/g-ln-fix-20261030-xlbkubo8/repo` before applying the same
source bytes to `/mnt/f/RegimeMoE-Exec`. Logs retain their actual execution
paths. Original source snapshots and the application manifest are in
`/tmp/g-ln-fix-20261030-xlbkubo8`.

## Results

- 101 focused tests passed; 4 existing dependency/deprecation warnings.
- Real ABIDES Xu CPU training: 2 updates, 2 episodes, 18 transitions, unique
  market seeds 7 and 8; seven action components and final-update selection.
- Completed-run resume succeeded (`publication_recovered`), without new training.
- Standalone paper holdout: seed 3000000, 15 steps, 1000 shares executed,
  zero remaining; reward and fill-ledger reconciliation passed.
- Historical four-component G artifact: standalone holdout succeeded too.
- 16 Bash snippets passed syntax checks; 9 training launchers parsed using the
  actual CLI and shared configuration resolver.
- No whitespace errors in the staged diff when standard CSV CRLF is recognized.

The focused suite includes configuration, range/list holdout handling,
paper/legacy math, four/seven-component loading, interruption recovery,
optimizer/RNG replay, checkpoint storage, allocation and existing MoE behavior.
It is not the entire repository suite.

## Exact test command

Run from the verified checkout with the existing `abides` interpreter:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=ABIDES/abides-gym:ABIDES/abides-core:ABIDES/abides-markets \
/home/doanduchieu001/miniforge3/envs/abides/bin/python -m pytest -q \
  -p no:cacheprovider \
  --basetemp=/tmp/g-ln-fix-20261030-xlbkubo8/pytest-verified \
  ABIDES/abides-gym/tests/test_generalist_math.py \
  ABIDES/abides-gym/tests/test_generalist_paper_math.py \
  ABIDES/abides-gym/tests/test_generalist_training.py \
  ABIDES/abides-gym/tests/test_generalist_paper_training.py \
  ABIDES/abides-gym/tests/test_generalist_single_step.py \
  ABIDES/abides-gym/tests/test_generalist_status.py \
  ABIDES/abides-gym/tests/test_generalist_storage.py \
  ABIDES/abides-gym/tests/test_generalist_evaluation.py \
  ABIDES/abides-gym/tests/test_generalist_evaluation_cli.py \
  ABIDES/abides-gym/tests/test_generalist_config.py \
  ABIDES/abides-gym/tests/test_generalist_data.py \
  ABIDES/abides-gym/tests/test_generalist_cli.py \
  ABIDES/abides-gym/tests/test_execution_learning.py \
  ABIDES/abides-gym/tests/test_execution_allocation.py \
  ABIDES/abides-gym/tests/test_moe_generalist_comparison.py
```

## Smoke commands executed

These paths contain completed evidence. Use new output paths for a new run.
The process environment also set `PYTHONDONTWRITEBYTECODE=1`,
`OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`.

```bash
/home/doanduchieu001/miniforge3/envs/abides/bin/python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-smoke-20261030 \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2
```

Resume used exactly that command with `--resume` added.

```bash
/home/doanduchieu001/miniforge3/envs/abides/bin/python -u ABIDES/evaluate_generalist.py \
  --checkpoint ABIDES/checkpoints/generalist-ln-paper-smoke-20261030 \
  --output ABIDES/results/generalist-paper-fix-20261030/paper-holdout.json \
  --seed-start 3000000 --trajectories 1 --device cpu

/home/doanduchieu001/miniforge3/envs/abides/bin/python -u ABIDES/evaluate_generalist.py \
  --checkpoint /mnt/f/RegimeMoE-Exec/ABIDES/checkpoints/generalist-ln-xu-readme-smoke-20261028 \
  --output ABIDES/results/generalist-paper-fix-20261030/legacy-holdout.json \
  --seed-start 3000000 --trajectories 1 --device cpu
```

## Evidence and limits

See [verification.json](verification.json), [pytest output](pytest.log),
[training](training.log), [resume](resume.log),
[paper holdout](paper-holdout.json), [legacy holdout](legacy-holdout.json),
and [paper artifact](../../checkpoints/generalist-ln-paper-smoke-20261030/manifest.json).

This validates the CPU workflow, not convergence, a CUDA run, a completed
400 × 1280 training budget, or equality with RLTE's simulator. Fixed-unit
preprocessing is an explicit ABIDES adaptation. Collection remains sequential.
The existing ABIDES terminal behavior is unchanged: internal test seed 2000000
reached 78 steps with two shares remaining and the existing penalty recorded.
No environment-compliance claim follows from this smoke.
