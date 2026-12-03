# RegimeMoE-Exec

RegimeMoE-Exec is a regime-aware mixture-of-experts framework for optimal trade execution in a limit order book (LOB), built on [RLTE](https://github.com/moritzweiss/rlte). It combines three Logistic-Normal execution experts (Generalist, Favorable and Adverse) with causal market-regime classification and hard expert routing.

| Configuration | Observation interval | Execution interval | Routing |
| --- | ---: | ---: | --- |
| Hybrid-Temporal | 15 s | 15 s | Ternary, two consecutive confirmations |
| DualClock MoE | 5 s | 15 s | Binary, immediate switching |

Both methods initialize with Static-15s. The benchmarks consider sell orders of 20 and 60 lots, a 15-second warmup and a 150-second execution horizon. Remaining inventory is liquidated at the horizon. Rewards are measured in native price ticks per initial lot (higher is better).

## Repository structure

```text
RLTE/
├── config/              # Market parameters
├── initial_shape/       # Initial LOB depth
├── limit_order_book/    # Order book and matching engine
├── simulation/          # Simulator and agents
├── rl_files/            # Execution policy architecture
├── regimemoe/           # Expert training, routing and baselines
├── models/              # Pretrained models and normalizers
├── experiments/         # Training and evaluation entry points
├── results/             # Reference tables and figures
└── regime_market_runs/  # Local experiment outputs
```

## Installation

Verified environment: Python 3.11.0, PyTorch 2.2.2+cu121, NumPy 1.26.4 and CUDA 12.1 (NVIDIA RTX 3060).

```bash
git clone -b RegimeMoE-Execution https://github.com/hiepday3324/RegimeMoE-Exec.git
cd RegimeMoE-Exec/RLTE
conda create -n regimemoe python=3.11.0 -y
conda activate regimemoe
pip install -r requirements.txt
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install gymnasium tyro
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Run the following commands from `RLTE/` using Bash. The [model manifest](RLTE/models/manifest.json) identifies the six pretrained experts, six classifiers and associated assets. Retraining is not required to reproduce the main benchmarks.

## Training

### Execution experts

Train the Generalist (G) from scratch for 400 updates, then fine-tune independent Favorable (F) and Adverse (A) experts for 300 updates each. Each update uses 1,280 eligible episodes; learning rates are 5e-4 for G and 1e-4 for F/A. Checkpoints are selected by deterministic validation every 20 updates.

Set `OFFSET20` and `OFFSET60` to unused integer seed offsets that pass the built-in seed audit. Use fresh output directories.

```bash
python -m experiments.training.train_strategic_generalist \
  --output-dir regime_market_runs/strategic20_G400_new \
  --seed-offset "${OFFSET20:?Set an unused seed offset}" --device cuda --workers 8 --then-specialists
python -m experiments.training.train_strategic60_generalist \
  --output-dir regime_market_runs/strategic60_G400_new \
  --seed-offset "${OFFSET60:?Set an unused seed offset}" --device cuda --workers 8 --then-specialists
```

The full training configuration and seed partitions are in [`expert_training.json`](RLTE/experiments/protocols/expert_training.json). The selected pretrained G/F/A checkpoints correspond to updates 280/140/260 (20 lots) and 320/180/300 (60 lots).

### Regime classifiers

Collect trajectories with the frozen experts and fit Static-15s, Temporal-15s and Temporal-5s using the original data splits and model selection protocol:

```bash
for q in 20 60; do
  for f in static_15s temporal_15s temporal_5s; do
    run="regime_market_runs/publication_classifier_${f}_${q}"
    python -m experiments.classification.reproduce_classifiers \
      --family "$f" --inventory "$q" --collect --reproduce-published --output-dir "${run}_data"
    extra=()
    [[ "$f" == temporal_15s && "$q" == 60 ]] && extra+=(--select-hysteresis)
    python -m experiments.classification.reproduce_classifiers \
      --family "$f" --inventory "$q" --fit-from "${run}_data" \
      --reproduce-published --output-dir "${run}_fit" "${extra[@]}"
  done
done
```

See [`classifier_training.json`](RLTE/experiments/protocols/classifier_training.json) for feature, split and fitting parameters. New training outputs do not replace the frozen publication models.

## Testing pretrained models

Run one native Stationary episode and one Dynamic episode using seeds from the published cohorts:

```bash
mkdir -p regime_market_runs/smoke
printf '[3330000000]\n' > regime_market_runs/smoke/stationary_seeds.json
printf '[4255700000]\n' > regime_market_runs/smoke/dynamic_seeds.json
python -m experiments.stationary.evaluate_stationary --inventory 20 \
  --policy Hybrid-Temporal --device cuda --seeds regime_market_runs/smoke/stationary_seeds.json \
  --output regime_market_runs/smoke/stationary.jsonl
python -m experiments.dynamic.evaluate_dual_clock --inventory 20 --scenario S4 \
  --policy 'DualClock MoE' --device cuda --seeds regime_market_runs/smoke/dynamic_seeds.json \
  --output regime_market_runs/smoke/dynamic.jsonl
```

Each JSONL file contains one record per episode, including reward and execution diagnostics. Use new output filenames for subsequent runs.

## Reproducing the paper results

The evaluation uses 10,000 matched seeds per configuration. Dynamic scenarios S1, S4 and S5 introduce regime reversals at 75 s, (36, 111) s and (36, 75, 114) s, respectively. The original seeds and statistical protocols are specified in [`evaluation.json`](RLTE/experiments/protocols/evaluation.json).

| Benchmark | Policies | Episodes |
| --- | --- | ---: |
| Stationary | G, F, A, Static-Old, Hybrid-Temporal | 100,000 |
| Dynamic | G15, F15, A15, DualClock MoE, Oracle15 | 300,000 |
| External baselines | SL, TWAP, Heuristic POV | 240,000 |
| **Total** | **64 configurations** | **640,000** |

The following script evaluates all configurations using the original seed cohorts and pretrained models. Run it in a fresh output namespace; the commands execute sequentially.

```bash
set -e
for q in 20 60; do
  for s in Stationary S1 S4 S5; do
    study_main=dynamic
    if [[ "$s" == Stationary ]]; then study_main=stationary; fi
    for study in "$study_main" baselines; do
      run="regime_market_runs/publication_evaluation_${study}_${q}_${s}"
      python -m experiments.protocols.prepare_evaluation \
        --study "$study" --inventory "$q" --scenario "$s" \
        --reproduce-published --output-dir "$run"
      case "$study" in
        stationary) module=stationary.evaluate_stationary; policies=(G F A Static-Old Hybrid-Temporal); extra=(--device cuda);;
        dynamic) module=dynamic.evaluate_dual_clock; policies=(G15 F15 A15 'DualClock MoE' Oracle15); extra=(--scenario "$s" --device cuda);;
        baselines) module=baselines.evaluate_baselines; policies=(SL TWAP 'Heuristic POV'); extra=(--scenario "$s");;
      esac
      for p in "${policies[@]}"; do
        python -m "experiments.$module" --inventory "$q" --policy "$p" \
          --seeds "$run/seeds.json" --output "$run/${p// /_}.jsonl" "${extra[@]}"
      done
    done
  done
done
```

Recompute mean reward and sample standard deviation from each JSONL file (`reward` for expert/routing policies; `summary.native_reward` for baselines). Pair differences by seed, not by row position. Use 20,000 bootstrap resamples with the seeds and comparison families in `evaluation.json`, preserving shared-seed dependencies across Dynamic configurations.

## Results

| Benchmark | Reference results |
| --- | --- |
| Stationary | [Reward table](RLTE/results/external_baselines/statistics/stationary_paper_results_table.csv) |
| Dynamic | [Reward table](RLTE/results/dynamic/statistics/paper_results_table.csv) |
| External baselines | [Statistics and comparisons](RLTE/results/external_baselines/statistics/) |
| Ablations | [Available results](RLTE/results/ablations/) |

Hybrid-Temporal outperforms all three stationary baselines for both inventories. DualClock MoE improves on G15 in all six dynamic configurations, but underperforms TWAP in all six.

The complete 640,000-episode evaluation was rerun with zero numerical discrepancies on comparable reference fields (approximately 8 h 18 min with eight workers). Full statistical and plotting producers and historical raw records remain in the research archive; they are not part of this checkout. End-to-end retraining and full ablation reproduction have not been verified. Reference artifact origins are recorded in [`provenance.json`](RLTE/results/provenance.json).

## License

See [LICENSE](LICENSE) for the RegimeMoE-Exec license notice. Reused RLTE material remains attributable to its original authors; upstream redistribution permissions must be confirmed separately. The simulator is extended to support regime-conditioned training and evaluation.

## Acknowledgements

We thank Patrick Cheridito and Moritz Weiss for their work on reinforcement learning for trade execution with market and limit orders and for making the [RLTE implementation](https://github.com/moritzweiss/rlte) available.
