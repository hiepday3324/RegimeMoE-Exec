# ABIDES G: paper training procedure and parallel collection

Decision (2026-11-01): retain ABIDES; prioritize the RLTE training procedure.
This is an ABIDES adaptation, not reproduction of the RLTE market experiment.

## Evidence and scope

Reference: [RLTE v2, Appendix B.1](https://arxiv.org/html/2507.06345v2#A2.SS1).
The paper specifies 128 parallel environments, 100 steps per environment,
1,280 ten-step trajectories per update, and 400 updates. Its machine has
64 physical cores / 128 threads and an RTX 4090. Reported LN runs take
88–115 minutes; these timings are not transferable to ABIDES or this machine.

The current ABIDES trainer collects complete, variable-length episodes. Its
first two recorded batches contain 16,535 and 16,256 transitions, versus
12,800 in the paper. The 11 observations, simulator, reward reference,
termination, and preprocessing remain ABIDES-specific. Do not truncate
ABIDES episodes to ten steps to make the counts look equal.

## Proposed implementation, recorded before code changes

Add an explicit opt-in spawned-process collector with CPU simulator workers
and batched policy inference on the learner device. Keep one frozen policy
throughout each batch; wait for every requested episode, then apply exactly
one existing actor/critic optimizer step. Preserve initialization, loss,
variance schedule, seed partitions, final-policy selection, and test budget.

Compare approaches:

| Approach | Decision |
|---|---|
| CPU environment processes, central batched inference | Implement: one policy version and one CUDA owner |
| Frozen policy copies on CPU rollout workers | Possible later benchmark; different inference placement |
| Threads for Python simulators | Not the initial implementation |
| Asynchronous actor/learner updates (e.g. IMPALA) | Exclude: changes on-policy sampling and update semantics |
| Multiple learner GPUs | Not justified by the small network or observed bottleneck |

Use deterministic per-episode policy RNG streams, keyed by run seed and
global episode index, independent of worker scheduling. Return records in
episode order. Use explicit worker errors, bounded waits, and cleanup.
Record worker count, collection mode, policy RNG scheme, and actual worker
PIDs/device in run evidence. Keep the sequential mode for legacy behavior.
Worker count is an execution choice: 128 processes on a small CPU is not a
guaranteed speedup. Benchmark bounded 1/2/4-worker workloads before choosing
the production count. Reduced concurrency is a documented hardware adaptation.

Checkpoint only complete optimizer updates; failed batches must not commit.
Existing runs retain their old configuration and source fingerprint; no
automatic migration or replacement of g-paper-full. New collection mode uses
a new run directory. Evaluation and normalizer calibration remain sequential
in this first implementation and must be disclosed in runtime estimates.

## Acceptance checks

1. Identical episode seeds and complete batch membership across worker counts.
2. Numerically matching actions/returns and optimizer results within stated
   tolerances; do not promise cross-device bitwise equality.
3. Same frozen policy throughout collection; no dropped slow episodes.
4. Failures/truncations propagate and leave the prior committed checkpoint.
5. Resume with the same configuration reproduces uninterrupted training.
6. Focused existing tests plus spawned-worker tests and a small real-ABIDES
   CPU smoke. No full training launch as part of implementation validation.

The running nine-hour experiment is not stopped by this work.

## Implemented interface

`--collection parallel --workers N` opts into spawned simulator processes.
`--collection sequential` remains the default; `--workers` then must be 1.
Parallel collection currently supports the paper objective only. Each wave
runs at most N complete episodes. The next wave starts after all current
episodes finish, so stragglers can limit throughput. The learner batches
inference across active workers at each decision step. Simulator commands
time out after 600 seconds and fail the uncommitted batch.

The policy RNG scheme differs from historical sequential runs, even at one
worker. It is recorded in the batch contract. CPU tests compare new parallel
mode at one and two workers, not bitwise continuity with the historical RNG.
Checkpoint/source-identity checks remain strict: do not add these flags to
the old run's resume command. Resuming the old run requires its original
source/configuration; changing collection requires a new run.

Example bounded verification command, not the full training budget:

```bash
conda activate abides
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/g-paper-parallel-check \
  --training-setup paper --profile xu2025 --device cuda \
  --collection parallel --workers 2 \
  --updates 2 --batch-episodes 4 --limit-levels 5 \
  --validation-seeds 1 --test-seeds 1
```

Use a new output directory for each run. For the intended full procedure,
retain 400 updates, 1,280 complete episodes per update, and 10,000 tests;
choose worker count only after resource/throughput measurements. The short
command changes the exploration schedule and is solely a workflow check.
Do not run it alongside a valuable active job without considering contention.

## Verification evidence

- 34 focused tests passed: parallel collection, complete-episode termination,
  paper math, training, failure cleanup, and exact same-configuration resume
  of model/optimizer state on the deterministic fixture.
- 39 additional configuration, CLI, legacy training, status, single-step, and
  storage tests passed.
- Real ABIDES CPU smoke completed successfully at
  `/tmp/g-ln-parallel-smoke-20261101`: two workers, two updates, four complete
  training episodes, 152 transitions, one validation and one test episode,
  final G artifact exported, status `complete`. Every training episode fully
  executed its parent order. The smoke started before the final logging-only
  additions (batch-start event and collector runtime in artifact metadata);
  the five parallel regression tests passed again after those additions.
  This does not verify the new parallel mode on CUDA or establish a scaling
  speedup. Evaluation remains sequential.
  The held-out test terminated at the 78-step deadline with 998/1,000 shares
  executed and two remaining; its terminal penalty was -2. This is completion
  of the evaluation workflow, not evidence of a fully liquidating learned policy.

Source changes: `generalist_parallel.py`, `generalist_training.py`,
`generalist_config.py`, and `ABIDES/train_generalist.py`.
Regression coverage: `test_generalist_parallel.py`.
