#!/usr/bin/env bash
set -euo pipefail
cd /home/doanduchieu001/RegimeMoE-Exec
exec /home/doanduchieu001/miniforge3/envs/abides/bin/python -u ABIDES/train_generalist.py \
  --resume --output ABIDES/checkpoints/g-paper-ready-12-full \
  --training-setup paper --profile xu2025 --device cuda \
  --collection parallel --workers 12 --seed 7 \
  --updates 400 --batch-episodes 1280 --limit-levels 5 \
  --seed-strategy fresh --observation-normalization fixed-units \
  --validation-seeds 2 --test-seeds 10000
