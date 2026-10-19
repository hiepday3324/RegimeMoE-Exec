#!/usr/bin/env bash
# Run four frozen LOCAL policies and compare them with Xu's published Table 1.
# Usage: bash ABIDES/run_xu2025_fourway.sh CHECKPOINT OUTPUT_PREFIX [SEED_START] [COUNT] [DEVICE]
set -euo pipefail
if [[ $# -lt 2 || $# -gt 5 ]]; then
  echo 'Usage: bash ABIDES/run_xu2025_fourway.sh CHECKPOINT OUTPUT_PREFIX [SEED_START=200] [COUNT=100] [DEVICE=cpu]' >&2
  exit 2
fi
checkpoint="$1"
prefix="$2"
first="${3:-200}"
count="${4:-100}"
device="${5:-cpu}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
for policy in moe g f a; do
  python -u ABIDES/benchmark_xu2025_baseline.py \
    --checkpoint "$checkpoint" --mode "$policy" --device "$device" \
    --trajectories "$count" --seed-start "$first" \
    --output "${prefix}_${policy}.csv" --progress-every 5 \
    --heartbeat-seconds 30 --stack-after 180
done
python ABIDES/compare_xu2025_policies.py \
  --checkpoint "$checkpoint" \
  --moe "${prefix}_moe.csv" --g "${prefix}_g.csv" \
  --f "${prefix}_f.csv" --a "${prefix}_a.csv" \
  --expected-trajectories "$count" --output-prefix "${prefix}_comparison"
echo "Comparison written to ${prefix}_comparison.md"
