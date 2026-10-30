# G training commands

Project directory: `/home/doanduchieu001/RegimeMoE-Exec`

Windows directory: `\\wsl.localhost\Ubuntu\home\doanduchieu001\RegimeMoE-Exec`

Run these commands in a WSL Bash terminal. They use the existing `abides` Python environment and the G code in this project directory. Each run needs a new output directory. See [the configuration audit](G_LN_CONFIGURATION_AUDIT.md) for exact paper/code settings and profit/timing benchmark commands.

## Short CPU workflow check

Two updates with one complete training episode each, followed by final validation and internal test. This checks the workflow; it is not a convergence run.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_RUN="ABIDES/checkpoints/g-paper-smoke-$(date +%Y%m%dT%H%M%S)-$$"
"$ABIDES_PY" ABIDES/check_execution_device.py --device cpu
"$ABIDES_PY" -u ABIDES/train_generalist.py \
  --output "$G_RUN" \
  --training-setup paper --profile xu2025 --device cpu --limit-levels 5 \
  --seed 7 --seed-strategy fresh --train-start 7 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --updates 2 --batch-episodes 1 --validation-every 2 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1
```

## Full paper trajectory/update budget

400 updates ×1,280 complete episodes =512,000 training episodes; final validation and 10,000 internal test episodes. Collection is sequential in ABIDES and transition counts vary with episode length. This is a launch command, not a report of a completed run.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_RUN="ABIDES/checkpoints/g-paper-full-$(date +%Y%m%dT%H%M%S)-$$"
"$ABIDES_PY" -u ABIDES/train_generalist.py \
  --output "$G_RUN" \
  --training-setup paper --profile xu2025 --device cpu --limit-levels 5 \
  --seed 7 --seed-strategy fresh --train-start 7 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --updates 400 --batch-episodes 1280 --validation-every 400 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 10000
```

For CUDA, first run `"$ABIDES_PY" ABIDES/check_execution_device.py --device cuda`; use `--device cuda` in the training command only after it passes. This changes the learner device; market simulation remains on CPU.

To resume, retain the original `G_RUN` path and repeat exactly the same training command with `--resume`. Do not regenerate the directory name or change `--updates`, because the exploration schedule and saved run identity depend on it.

## Evaluate G and benchmark profit/time

For a single new holdout trajectory after the selected training run completes:

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_EVAL="ABIDES/results/g-holdout-$(date +%Y%m%dT%H%M%S)-$$.json"
"$ABIDES_PY" -u ABIDES/evaluate_generalist.py \
  --checkpoint "${G_RUN:?Set G_RUN to the completed training directory}" \
  --output "$G_EVAL" --seed-start 3000000 --trajectories 1 --device cpu
```

For mean profit, sample standard deviation, wall-clock runtime, and simulated full-fill time, run the complete command in [audit section 7.4](G_LN_CONFIGURATION_AUDIT.md#74-benchmark-g-profit-wall-time-and-simulated-fill-time). Set its `G_CHECKPOINT` to the completed `G_RUN` path. It writes per-seed results, fill ledgers and timing summaries; `execution_cost` is a price metric, not elapsed time.
