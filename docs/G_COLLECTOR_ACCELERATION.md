# G collector acceleration

Plan recorded before implementation: replace wave barriers with a bounded queue of episodes. Dispatch ready observations together without waiting for slower workers, and refill a worker immediately after completion. Preserve the frozen policy per training batch, original episode ordering, episode-local noise seeds, complete-episode checks, and training budget. Enforce timeouts per outstanding simulator request.

Validation: spawned-process regression tests, a deliberately uneven simulator to verify scheduling, and a bounded timing comparison against the original collector. Real ABIDES throughput and CUDA equivalence require separate measurement; synthetic timing is not a full-run speedup guarantee.

Resume: source fingerprints intentionally reject checkpoints produced by the previous collector. Do not rewrite the old run identity or checkpoints. Existing processes retain their loaded implementation; use a new output directory for the new code unless a separately validated migration is implemented.

## Implementation

The parent waits for ready pipe connections, batches only their available observations, and dispatches actions immediately. A completed slot receives the next episode without waiting for other slots. A deadline belongs to each outstanding reset/step; activity in other workers cannot indefinitely hide a hung worker. Model updates still happen only after every episode in the training batch finishes.

The scheduler is reported as `ready-worker-refill-v1` in collector runtime metadata. Noise streams remain keyed by run seed and episode index. Inference batch shapes depend on readiness, so bitwise equivalence is not promised across scheduling orders or devices.

## Using the change

A running Python process retains the previously loaded collector. The new scheduler is used on the next launch. Keep the existing output directory intact. A new run can use the original full-budget command with a new output directory and without `--resume`:

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
conda activate abides
set -o pipefail
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/g-paper-ready-full \
  --training-setup paper --profile xu2025 --device cuda \
  --collection parallel --workers 6 --seed 7 \
  --updates 400 --batch-episodes 1280 --limit-levels 5 \
  --seed-strategy fresh --observation-normalization fixed-units \
  --validation-seeds 2 --test-seeds 10000 \
  2>&1 | tee ABIDES/g-paper-ready-full.log
```

This starts training from scratch. The old checkpoint has not been migrated, and this command has not been launched as part of this change. Do not run both full jobs simultaneously when comparing throughput.

## Correctness checks

35 distinct focused tests passed across two invocations: the initial collector/termination/storage suite (34 passed), followed by the complete updated collector suite including the new per-request timeout test (7 passed). Checks cover seed/noise assignment and ordered records across worker counts, frozen model parameters, exact resumed optimizer state on the tiny CPU fixture, failure and truncation propagation, cleanup, immediate refill, and a slow-worker timeout despite other activity. This is not a full repository regression run.

The first pytest invocation could not import the checkout because the environment selected its installed package. All successful invocations explicitly used `PYTHONPATH=ABIDES/abides-gym:ABIDES/abides-core:ABIDES/abides-markets`. Existing dependency/deprecation warnings remain.

```bash
PYTHONPATH=ABIDES/abides-gym:ABIDES/abides-core:ABIDES/abides-markets \
/home/doanduchieu001/miniforge3/envs/abides/bin/python -m pytest \
  ABIDES/abides-gym/tests/test_generalist_parallel.py \
  ABIDES/abides-gym/tests/test_generalist_termination.py \
  ABIDES/abides-gym/tests/test_generalist_storage.py -q
```

The bounded real-market comparison uses profile `xu2025`, seeds 7–18, a seed-7 initialized LN policy, standard deviation 1, fixed-units normalization, and CPU inference. Each variant completes 12 episodes / 177 transitions with zero remaining quantity. The new four- and six-worker variants exactly matched the original recorded observations, latents, and rewards in this sample. This does not establish equivalence for a trained policy or CUDA. Timing includes process startup and cleanup.

The runnable benchmark and original collector snapshot are preserved in `docs/g_collector_evidence/`. Run `python docs/g_collector_evidence/benchmark.py` in the abides environment to repeat; it refuses to overwrite its output JSON. The `--baseline-only` option repeats only the old four-worker collector.

## Measured timing (2026-11-01)

| Collector | Workers | Seconds | Speed relative to isolated baseline |
|---|---:|---:|---:|
| Original wave scheduler, isolated repeat | 4 | 91.41 | 1.00x |
| Ready-worker scheduler | 4 | 58.95 | 1.55x |
| Ready-worker scheduler | 6 | 52.62 | 1.74x |

The initial original-scheduler trial took 98.35 seconds and overlapped focused tests. It is retained in the evidence, but speed ratios above use the subsequent isolated 91.41-second baseline. The four-worker ready trial also briefly overlapped the tail of tests; the six-worker trial and baseline repeat had no agent-launched tests running concurrently. These are single small samples, not a statistically controlled benchmark or a full-update/CUDA speedup guarantee. Six workers was fastest in this check and is used in the launch example; the configuration default remains unchanged.

All raw timing results and logs are retained in `g_collector_evidence/`, together with SHA-256 hashes of the original and modified collector. No full training job was launched and no checkpoint or old run identity was modified.

## CUDA worker-count benchmark — 2026-11-02

Completed 10 trials / 240 complete ABIDES episodes using a frozen checkpoint after four training updates. Each count ran 24 episodes in each of two paired seed blocks (7–30 and 31–54). Trial order was 6, 4, 8, 12, 10, then 10, 12, 8, 4, 6. Training was stopped and its lock verified free before the benchmark. No training process was suspended or restarted.

Policy inference ran on cuda:0 (Quadro P3200 with Max-Q Design); simulators ran in spawned CPU processes. The optimizer was not run. The checkpoint, normalization, exploration standard deviation, policy noise assignment and seed block were shared across worker counts.

| Workers | Round 1 (s) | Round 2 (s) | Mean per 24 episodes (s) | Throughput vs 6 |
|---:|---:|---:|---:|---:|
| 4 | 113.35 | 74.72 | 94.03 | 0.809x |
| 6 | 94.20 | 57.95 | 76.07 | 1.000x |
| 8 | 86.32 | 57.41 | 71.86 | 1.059x |
| 10 | 83.07 | 51.67 | 67.37 | 1.129x |
| 12 | 82.52 | 51.15 | 66.84 | 1.138x |

All 10 trials completed successfully. Within each seed block, recorded normalized observations, latent actions, rewards, episode lengths, and remaining quantities matched exactly across worker counts (maximum absolute difference 0). Every episode ended with zero remaining inventory. This is sample-specific evidence, not proof of bitwise replay for all seeds or trained policies.

Recommendation: 10 workers is a reasonable next configuration for a new run or an explicitly migrated checkpoint. It delivered about 13% higher throughput than 6 workers. Twelve was the measured fastest but only 0.8% faster than 10, too small to establish a reliable advantage from two trials. Eight delivered about 6% higher throughput than six.

Timings include process startup and teardown, and each round uses a different seed block. These are small paired samples, not full 1,280-episode updates or a convergence experiment. No claim of statistical significance or proportional full-run acceleration is made.

The existing run remains stopped. Its original six-worker configuration and checkpoints were not modified. Changing workers on --resume fails the configuration identity check; do not edit run.json to bypass it. Resume with the original configuration, or use a separately validated migration to change workers.

Evidence: [metadata](../benchmarks/worker_scaling/cuda_20261102/metadata.json), [individual results](../benchmarks/worker_scaling/cuda_20261102/results.json), [summary](../benchmarks/worker_scaling/cuda_20261102/summary.json), and [full log](../benchmarks/worker_scaling/cuda_20261102/run.log). All ten trajectory files are retained beside these results. The reusable harness is `benchmarks/worker_scaling/run.py`; it refuses to reuse an existing output directory.

## Twelve-worker continuation plan — 2026-11-02

User authorized a twelve-worker implementation and continuation. Fork the stopped six-worker run into `ABIDES/checkpoints/g-paper-ready-12-full`. Require the saved source/runtime fingerprint to match the current environment; change only the worker count and its batch-contract mirror. Preserve every model, optimizer, RNG, sampler, normalization, metric and progress value exactly. Record parent provenance and hashes in the new run. Validate through the normal storage resume checks before starting CUDA training. Keep the original run intact. The interrupted partial batch is recollected from the last committed update, rather than treated as completed training.

## Activated twelve-worker continuation

The worker-only migration completed successfully from `g-paper-ready-full` into `g-paper-ready-12-full`. It preserved all checkpoint state and RNG values exactly, retained the current source/runtime fingerprint, and passed normal storage resume validation. Parent file hashes were unchanged. The migration record is `ABIDES/checkpoints/g-paper-ready-12-full/migration.json`. Committed progress is four updates, 5,120 episodes, and 66,269 transitions; update 5 is recollected from its start because the interrupted batch was not committed.

The reusable migration tool is `tools/migrate_g_workers.py`; it rejects an active parent lock, existing destination, source/runtime drift, and unrelated configuration changes. The CUDA continuation launcher is `tools/run_g_12_workers.sh`. To resume this new run after stopping it, use:

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
bash tools/run_g_12_workers.sh 2>&1 | tee -a ABIDES/g-paper-ready-12-full.log
```

Do not launch another copy while the background continuation is running. Follow its output with:

```bash
tail -f /home/doanduchieu001/RegimeMoE-Exec/ABIDES/g-paper-ready-12-full.log
```

Startup verified: learner PID 291401, twelve spawned simulator workers, policy `cuda:0`, and `cuda_kernel_verified: true`. The initial shell background attempt exited before training began; `tools/start_g_12_workers.py` successfully launched a persistent detached session. `launcher.json` records the learner PID.
