# Final Stationary evaluation of DualClock MoE

## Absolute native reward

Values are mean ± sample SD in native price ticks per initial parent-order lot. The run completed 20,000 new main episodes. Each cell contains 10,000 matched episode seeds. The five controls come from the verified original Stationary archives and exact post-migration reproductions. DualClock is the sole newly evaluated policy.

| Policy | Strategic20 mean ± SD | Strategic60 mean ± SD | Source |
| --- | --- | --- | --- |
| G | 1.110340 ± 2.173712 | 0.265262 ± 2.202938 | Archived |
| F | 0.748815 ± 2.630192 | 0.118622 ± 2.467556 | Archived |
| A | −0.112125 ± 0.875106 | −1.563713 ± 0.610590 | Archived |
| Static-Old | 1.196515 ± 2.127051 | 0.346328 ± 2.176285 | Archived |
| Hybrid-Temporal | 1.206060 ± 2.115472 | 0.346505 ± 2.175744 | Archived |
| DualClock MoE | 0.893680 ± 1.915861 | 0.048053 ± 2.057175 | New native episodes |

## Primary paired differences

Each contrast pairs identical seed identities and includes all 10,000 episodes per inventory. The simultaneous intervals use 20,000 whole-seed bootstrap replicates and the maximum centered standardized deviation over the ten registered contrasts. Each draw is shared across the six policies within an inventory. Draws across inventories are independent because their historical seed cohorts are disjoint.

| Inventory | DualClock minus | Mean gap | Simultaneous 95% CI | Win / loss / tie | Conclusion |
| --- | --- | --- | --- | --- | --- |
| 20 | G | −0.216660 | [−0.24509, −0.18823] | 49.50% / 37.84% / 12.66% | Supported lower reward |
| 20 | F | +0.144865 | [+0.10673, +0.18300] | 50.07% / 22.21% / 27.72% | Supported superiority |
| 20 | A | +1.005805 | [+0.96552, +1.04609] | 44.33% / 13.84% / 41.83% | Supported superiority |
| 20 | Static-Old | −0.302835 | [−0.32972, −0.27595] | 13.64% / 27.15% / 59.21% | Supported lower reward |
| 20 | Hybrid-Temporal | −0.312380 | [−0.33908, −0.28568] | 13.03% / 27.41% / 59.56% | Supported lower reward |
| 60 | G | −0.217208 | [−0.24773, −0.18668] | 51.74% / 38.84% / 9.42% | Supported lower reward |
| 60 | F | −0.070568 | [−0.10491, −0.03623] | 48.35% / 20.92% / 30.73% | Supported lower reward |
| 60 | A | +1.611767 | [+1.55796, +1.66557] | 47.99% / 5.83% / 46.18% | Supported superiority |
| 60 | Static-Old | −0.298275 | [−0.32576, −0.27079] | 11.58% / 19.56% / 68.86% | Supported lower reward |
| 60 | Hybrid-Temporal | −0.298452 | [−0.32593, −0.27097] | 11.60% / 19.55% / 68.85% | Supported lower reward |

A confidence interval spanning zero is inconclusive. Exact native reward ticks define wins, losses, and ties.

## Research conclusions

**Q1. DualClock versus G.** Strategic20 −0.21666 [−0.24509, −0.18823]. Supported lower reward. Strategic60 −0.21721 [−0.24773, −0.18668]. Supported lower reward.

**Q2. DualClock versus Static-Old.** Strategic20 −0.30284 [−0.32972, −0.27595]. Supported lower reward. Strategic60 −0.29828 [−0.32576, −0.27079]. Supported lower reward.

**Q3. DualClock versus Hybrid-Temporal.** Strategic20 −0.31238 [−0.33908, −0.28568]. Supported lower reward. Strategic60 −0.29845 [−0.32593, −0.27097]. Supported lower reward.

**Q4. Temporal corrections and unnecessary switching.** Strategic20 corrected 607 of 751 incorrect resets at least once and disrupted 3840 of 9249 correct resets at least once. 44.47% of episodes switched specialists in a constant regime. Strategic60 corrected 677 of 695 incorrect resets at least once and disrupted 2711 of 9305 correct resets at least once. 33.88% of episodes switched specialists in a constant regime.

**Q5. Stationary and Dynamic performance.** The two Stationary cohorts support superiority over G in 0 of 2 inventories. The independent Dynamic 300K benchmark supports superiority over G15 in all six predefined cells. The cohorts and analyses are kept separate. DualClock beat F in 1/2 Stationary inventories and A in 2/2 under simultaneous inference. The Dynamic findings apply to the original 15s clock and its three selected schedules.

The new router sometimes corrects an initial error, while other switches activate the opposite specialist. The reward contrasts compare complete frozen policies. Their distinct reset assignment rules and later routing leave the separate reward effect of later Temporal switching unidentified.

| Dynamic reference only | DualClock − G15 | Simultaneous 95% CI |
| --- | --- | --- |
| Strategic20 S1 | +0.70298 | [+0.67633, +0.72963] |
| Strategic20 S4 | +0.54418 | [+0.52274, +0.56562] |
| Strategic20 S5 | +0.48018 | [+0.46036, +0.50000] |
| Strategic60 S1 | +0.34497 | [+0.32061, +0.36932] |
| Strategic60 S4 | +0.30656 | [+0.28713, +0.32599] |
| Strategic60 S5 | +0.13225 | [+0.11489, +0.14961] |

## Stationary routing and specialist exposure

Static uses the first native observation with the 15s reset history. Temporal rows include later valid execution boundaries. Later-boundary statistics therefore reflect episodes still active at those times. Specialist time weights use actual settled observation-to-completion intervals. All switches occur in a constant true regime.

| Inventory | Scope | Decisions | Accuracy | ROC AUC | BUY recall | SELL recall | Correct / wrong activation | Wrong time share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | Static reset only | 10000 | 92.49% | 0.98420 | 91.66% | 93.29% | 92.49% / 7.51% | 7.04% |
| 20 | Temporal later execution boundaries | 54352 | 90.13% | 0.95707 | 93.10% | 80.64% | 90.13% / 9.87% | 9.26% |
| 20 | All active specialist decisions | 64352 | 90.50% | 0.96458 | 92.95% | 84.20% | 90.50% / 9.50% | 8.90% |
| 60 | Static reset only | 10000 | 93.05% | 0.98565 | 92.02% | 94.11% | 93.05% / 6.95% | 6.95% |
| 60 | Temporal later execution boundaries | 46834 | 92.66% | 0.96744 | 93.35% | 87.94% | 92.66% / 7.34% | 7.06% |
| 60 | All active specialist decisions | 56834 | 92.73% | 0.97422 | 93.20% | 90.73% | 92.73% / 7.27% | 7.04% |

| Inventory | Initial regime | Episodes | Expert switches | Episodes with switches | Incorrect resets corrected | Correct resets disrupted | Mean wrong-specialist seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | ALL | 10000 | 8570 | 44.47% | 607 / 751 | 3840 / 9249 | 8.180 |
| 20 | BUY | 4930 | 4886 | 46.53% | 267 / 411 | 2027 / 4519 | 9.439 |
| 20 | SELL | 5070 | 3684 | 42.47% | 340 / 340 | 1813 / 4730 | 6.957 |
| 60 | ALL | 10000 | 5297 | 33.88% | 677 / 695 | 2711 / 9305 | 5.406 |
| 60 | BUY | 5060 | 4303 | 50.67% | 386 / 404 | 2178 / 4656 | 9.020 |
| 60 | SELL | 4940 | 994 | 16.68% | 291 / 291 | 533 / 4649 | 1.703 |

## Reward by initial regime

| Inventory | Initial regime | Seeds | G | F | A | Static-Old | Hybrid-Temporal | DualClock MoE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | BUY | 4930 | 3.180771 | 3.270477 | 0.388955 | 3.208458 | 3.210953 | 2.482039 |
| 20 | SELL | 5070 | −0.902919 | −1.703215 | −0.599369 | −0.759872 | −0.743471 | −0.650819 |
| 60 | BUY | 5060 | 2.327526 | 2.450441 | −1.523057 | 2.356680 | 2.356031 | 1.699611 |
| 60 | SELL | 4940 | −1.847099 | −2.269841 | −1.605358 | −1.712858 | −1.711835 | −1.643623 |

The matched differences by initial regime are descriptive. Strategic20 DualClock minus G averages −0.6987 for BUY starts and +0.2521 for SELL starts. Strategic60 DualClock minus G averages −0.6279 for BUY starts and +0.2035 for SELL starts.

## Execution and liquidation

| Inventory | Policy | Natural completion rate | Mean / median completion (s) | Terminal liquidation rate | Mean terminal lots |
| --- | --- | --- | --- | --- | --- |
| 20 | G | 50.13% | 101.46 / 145.73 | 49.87% | — |
| 20 | F | 45.90% | 118.12 / 150.00 | 54.10% | — |
| 20 | A | 64.35% | 81.36 / 60.67 | 35.65% | — |
| 20 | Static-Old | 50.11% | 98.23 / 144.91 | 49.89% | — |
| 20 | Hybrid-Temporal | 50.10% | 98.22 / 143.42 | 49.90% | — |
| 20 | DualClock MoE | 54.55% | 91.88 / 84.39 | 45.45% | 6.764 |
| 60 | G | 50.35% | 90.24 / 126.00 | 49.65% | — |
| 60 | F | 49.40% | 100.68 / 150.00 | 50.60% | — |
| 60 | A | 98.56% | 32.53 / 19.01 | 1.44% | — |
| 60 | Static-Old | 50.44% | 85.83 / 90.00 | 49.56% | — |
| 60 | Hybrid-Temporal | 50.46% | 85.80 / 90.00 | 49.54% | — |
| 60 | DualClock MoE | 59.64% | 76.77 / 33.98 | 40.36% | 9.870 |

The historical archives store completion at the native 150s liquidation boundary. Their episode and step tapes lack the separate terminal fill quantity. DualClock quantities use actual priced terminal fills.

## Scope, integrity and reproducibility

Both inventories run the original native Stationary environment and its unforced constant Strategic direction. The frozen DualClock uses the original full 15s Static-Old features, causal read-only 5s history and Temporal-5s scoring at the 15s execution boundaries. P(BUY) at least 0.5 activates F and a lower value activates A.

The seed ranges are 3330000000–3330009999 for Strategic20 and 3260000000–3260009999 for Strategic60. This is a matched extension of the historical Stationary study. The observed t=0 array hash and initial direction matched the archive for every evaluated seed.

Preflight passed 8 exact one-versus-eight replays across 16 separate DualClock smoke episodes and 8 reset-only checks. The previously sealed G15 and Oracle15 observer evidence was reused. This study ran zero new baseline or Oracle episodes. The main run archived 121,186 native execution decisions on eight workers with deterministic CUDA expert inference.

Exactly 48,665 protected scientific SHA-256 hashes matched, the frozen models retained their verified identities, and scoped Git provenance passed on RegimeMoE-Execution at 6817a0d55ad1.

## Tables, archives, and figures

- [Paper results table](statistics/paper_results_table.csv) · [All paired contrasts](statistics/primary_paired_comparisons.csv)
- [Routing accuracy](statistics/routing_accuracy.csv) · [Switching and wrong-specialist time](statistics/stationary_switching_analysis.csv)
- [Reward by initial regime](statistics/reward_by_initial_regime.csv) · [Execution metrics](statistics/execution_metrics.csv)
- [Native episode index](episodes/native_episode_summary.csv) · [Archive schema](manifests/archive_schema.json)
- [Seeds](manifests/seed_manifest.json) · [Configuration](manifests/configuration_manifest.json) · [Frozen models](manifests/frozen_model_identity.json)
- [Preflight](manifests/preflight_results.json) · [Source verification](manifests/verified_sources.json) · [Integrity](manifests/integrity_audit.json)

- Absolute stationary reward · [Vector SVG](figures/01_absolute_stationary_reward.svg) · [PNG preview](figures/01_absolute_stationary_reward.png)
- Paired stationary comparisons · [Vector SVG](figures/02_paired_stationary_comparisons.svg) · [PNG preview](figures/02_paired_stationary_comparisons.png)
- Stationary routing and switching · [Vector SVG](figures/03_stationary_routing_and_switching.svg) · [PNG preview](figures/03_stationary_routing_and_switching.png)
