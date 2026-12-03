# Final external execution baseline benchmark

## A. Benchmark provenance

The benchmark ran **240,000 new main episodes**, with 10,000 in each of the 24 policy-by-condition cells. Stationary contributes 60,000 new episodes and Dynamic contributes 180,000. SL, native limit-order TWAP and frozen Heuristic POV contribute 80,000 each. A separate commissioning smoke check used 24 starts across all 24 cells. It reused one established diagnostic seed outside the final cohorts and the POV development cohort.

Each episode uses a native 20- or 60-lot SELL parent, a 150-second horizon, a 15-second warmup, 15-second execution and observation intervals, the unforced initial direction, and the original StrategicAgent cadence and order sizes of 3 seconds and 1 market lot plus 2 limit lots. Stationary keeps its initial regime. Dynamic S1 turns at 75 seconds, S4 at 36 and 111 seconds, and S5 at 36, 75 and 114 seconds if the episode remains active. Tied StrategicAgent events follow observation and execution. Original terminal liquidation and natural completion remain in effect. [Exact configuration](manifests/configuration_manifest.json) · [Frozen baseline identities](manifests/frozen_policy_identity.json)

The authoritative Stationary cohorts are 3330000000 through 3330009999 for Strategic20 and 3260000000 through 3260009999 for Strategic60. The 10,000 archived Dynamic identities, 4255700000 through 4255709999, are shared across both inventories, all three scenarios and every policy. We reused 100,000 authoritative Stationary controls from their exact reproductions and 300,000 sealed Dynamic controls. Original Stationary records were used to authenticate the reproductions and counted once. The primary Stationary method is Hybrid-Temporal and the primary Dynamic method is DualClock MoE. [Seed manifest and source hashes](manifests/matched_seed_manifest.json) · [Archived control lineage](manifests/source_identity.json)

Rewards are native price ticks per initial parent-order lot. Every primary comparison uses 10,000 matched seeds. The two-sided centered maximum absolute standardized bootstrap with 20,000 whole-seed resamples uses separate 95% simultaneous coverage within the six Stationary contrasts and within the eighteen Dynamic contrasts. The Stationary inventories use independent seed draws. Dynamic shares the same seed multiplicities across both inventories and all scenarios. The critical values were 2.52546 and 2.92318, respectively. Exact zero differences in native priced reward ticks define ties. Intervals containing zero are inconclusive. Initial-direction comparisons are descriptive. [Prespecified families](manifests/statistical_registration.json) · [Bootstrap evidence](statistics/bootstrap_intervals.json)

## B. Stationary performance

The proposed Stationary method had supported higher reward in **6 of 6** primary comparisons. 0 showed supported lower reward and 0 were inconclusive.

| Policy | Source | Strategic20 | Strategic60 |
|---|---|---|---|
| SL | New | -1.6890 ± 2.9529 | -2.4639 ± 3.6749 |
| TWAP | New | -0.4063 ± 3.0444 | -1.4048 ± 3.4484 |
| Heuristic POV | New | -0.3382 ± 2.8152 | -1.0071 ± 2.3957 |
| G | Archived | +1.1103 ± 2.1737 | +0.2653 ± 2.2029 |
| F | Archived | +0.7488 ± 2.6302 | +0.1186 ± 2.4676 |
| A | Archived | -0.1121 ± 0.8751 | -1.5637 ± 0.6106 |
| Static-Old | Archived | +1.1965 ± 2.1271 | +0.3463 ± 2.1763 |
| Hybrid-Temporal | Archived | +1.2061 ± 2.1155 | +0.3465 ± 2.1757 |

### Hybrid-Temporal minus each external baseline

| Condition | External method | Mean gap | Paired SD | Simultaneous 95% CI | Win / tie / loss | Conclusion |
|---|---|---|---|---|---|---|
| Strategic20 | SL | +2.8951 | 1.2959 | [+2.8623, +2.9278] | 98.4% / 0.1% / 1.6% | supported superiority |
| Strategic20 | TWAP | +1.6124 | 1.2570 | [+1.5806, +1.6441] | 92.3% / 0.7% / 6.9% | supported superiority |
| Strategic20 | Heuristic POV | +1.5442 | 1.0087 | [+1.5187, +1.5697] | 95.3% / 0.5% / 4.2% | supported superiority |
| Strategic60 | SL | +2.8104 | 1.7908 | [+2.7652, +2.8556] | 96.8% / 0.1% / 3.1% | supported superiority |
| Strategic60 | TWAP | +1.7513 | 1.5895 | [+1.7112, +1.7914] | 90.1% / 0.4% / 9.5% | supported superiority |
| Strategic60 | Heuristic POV | +1.3536 | 0.8338 | [+1.3325, +1.3746] | 96.2% / 0.1% / 3.7% | supported superiority |

### Starting-direction results

6 of 6 paired comparisons had the same directional sign in both starting-regime groups.

| Condition | External method | BUY-start mean gap (n) | SELL-start mean gap (n) |
|---|---|---|---|
| Strategic20 | SL | +2.0606 (4,930) | +3.7064 (5,070) |
| Strategic20 | TWAP | +0.6260 (4,930) | +2.5715 (5,070) |
| Strategic20 | Heuristic POV | +0.7801 (4,930) | +2.2872 (5,070) |
| Strategic60 | SL | +1.2397 (5,060) | +4.4193 (4,940) |
| Strategic60 | TWAP | +0.4368 (5,060) | +3.0977 (4,940) |
| Strategic60 | Heuristic POV | +1.1059 (5,060) | +1.6072 (4,940) |

All policy-specific reward means, sample SDs and lower tails for the two initial directions are available with their exact counts. [Stationary subgroup results](statistics/stationary_direction_analysis.csv)

## C. Dynamic performance

The proposed Dynamic method had supported higher reward in **4 of 18** primary comparisons. 14 showed supported lower reward and 0 were inconclusive. External baselines with supported higher reward were SL in Strategic20 S1, TWAP in Strategic20 S1, SL in Strategic20 S4, TWAP in Strategic20 S4, Heuristic POV in Strategic20 S4, SL in Strategic20 S5, TWAP in Strategic20 S5, Heuristic POV in Strategic20 S5, TWAP in Strategic60 S1, Heuristic POV in Strategic60 S1, TWAP in Strategic60 S4, Heuristic POV in Strategic60 S4, TWAP in Strategic60 S5, Heuristic POV in Strategic60 S5.

| Policy | Source | Strategic20 S1 | Strategic20 S4 | Strategic20 S5 | Strategic60 S1 | Strategic60 S4 | Strategic60 S5 |
|---|---|---|---|---|---|---|---|
| SL | New | +0.5985 ± 0.9467 | +0.7873 ± 0.8165 | +0.4882 ± 1.0521 | -1.3709 ± 1.5862 | -1.8961 ± 1.3208 | -2.1970 ± 1.3033 |
| TWAP | New | +0.0672 ± 0.8100 | +0.2156 ± 0.7818 | +0.2622 ± 0.6747 | -0.8932 ± 0.9320 | -0.8244 ± 0.8375 | -0.8743 ± 0.7416 |
| Heuristic POV | New | -0.3468 ± 0.7343 | -0.3549 ± 0.7941 | -0.3430 ± 0.6782 | -1.0659 ± 0.9691 | -1.0650 ± 0.8658 | -1.0571 ± 0.6774 |
| G15 | Archived | -0.9377 ± 0.7861 | -1.1163 ± 0.7737 | -0.9849 ± 0.7147 | -1.6101 ± 0.7939 | -2.0508 ± 0.7530 | -1.8428 ± 0.7240 |
| F15 | Archived | -1.5374 ± 0.8769 | -1.2151 ± 0.9200 | -1.1918 ± 0.8850 | -2.1037 ± 0.7730 | -2.1804 ± 0.9468 | -1.9971 ± 0.7671 |
| A15 | Archived | -0.4265 ± 0.4831 | -0.4926 ± 0.4201 | -0.4536 ± 0.4246 | -1.5929 ± 0.5205 | -1.6660 ± 0.4395 | -1.6553 ± 0.4484 |
| DualClock MoE | Archived | -0.2348 ± 0.8060 | -0.5721 ± 0.6115 | -0.5047 ± 0.6049 | -1.2651 ± 0.8462 | -1.7443 ± 0.6865 | -1.7105 ± 0.6626 |
| Oracle15 | Archived | -0.0986 ± 0.8213 | -0.4809 ± 0.5818 | -0.4152 ± 0.5977 | -1.0902 ± 0.8427 | -1.5497 ± 0.5852 | -1.5404 ± 0.5929 |

### DualClock MoE minus each external baseline

| Condition | External method | Mean gap | Paired SD | Simultaneous 95% CI | Win / tie / loss | Conclusion |
|---|---|---|---|---|---|---|
| Strategic20 S1 | SL | -0.8333 | 0.9232 | [-0.8603, -0.8063] | 18.9% / 1.5% / 79.7% | supported lower reward |
| Strategic20 S1 | TWAP | -0.3019 | 0.6944 | [-0.3222, -0.2816] | 31.2% / 3.0% / 65.9% | supported lower reward |
| Strategic20 S1 | Heuristic POV | +0.1121 | 0.7062 | [+0.0914, +0.1327] | 55.8% / 2.7% / 41.4% | supported superiority |
| Strategic20 S4 | SL | -1.3595 | 0.8672 | [-1.3848, -1.3341] | 7.0% / 0.3% / 92.8% | supported lower reward |
| Strategic20 S4 | TWAP | -0.7877 | 0.7782 | [-0.8104, -0.7650] | 16.1% / 1.6% / 82.3% | supported lower reward |
| Strategic20 S4 | Heuristic POV | -0.2172 | 0.7658 | [-0.2396, -0.1948] | 38.1% / 2.2% / 59.7% | supported lower reward |
| Strategic20 S5 | SL | -0.9929 | 1.0166 | [-1.0226, -0.9632] | 17.0% / 0.7% / 82.3% | supported lower reward |
| Strategic20 S5 | TWAP | -0.7668 | 0.6329 | [-0.7853, -0.7483] | 10.4% / 1.2% / 88.4% | supported lower reward |
| Strategic20 S5 | Heuristic POV | -0.1616 | 0.6513 | [-0.1807, -0.1426] | 39.1% / 2.8% / 58.1% | supported lower reward |
| Strategic60 S1 | SL | +0.1057 | 1.3571 | [+0.0661, +0.1454] | 56.8% / 0.5% / 42.8% | supported superiority |
| Strategic60 S1 | TWAP | -0.3720 | 0.8223 | [-0.3960, -0.3479] | 33.5% / 0.9% / 65.6% | supported lower reward |
| Strategic60 S1 | Heuristic POV | -0.1993 | 0.8540 | [-0.2242, -0.1743] | 44.5% / 0.9% / 54.6% | supported lower reward |
| Strategic60 S4 | SL | +0.1519 | 1.2635 | [+0.1150, +0.1888] | 54.2% / 0.4% / 45.3% | supported superiority |
| Strategic60 S4 | TWAP | -0.9198 | 0.7981 | [-0.9432, -0.8965] | 13.1% / 0.3% / 86.6% | supported lower reward |
| Strategic60 S4 | Heuristic POV | -0.6792 | 0.8025 | [-0.7027, -0.6558] | 21.1% / 0.5% / 78.4% | supported lower reward |
| Strategic60 S5 | SL | +0.4865 | 1.2369 | [+0.4504, +0.5227] | 68.8% / 0.4% / 30.9% | supported superiority |
| Strategic60 S5 | TWAP | -0.8363 | 0.7524 | [-0.8582, -0.8143] | 12.2% / 0.3% / 87.4% | supported lower reward |
| Strategic60 S5 | Heuristic POV | -0.6534 | 0.6885 | [-0.6735, -0.6333] | 16.8% / 0.7% / 82.5% | supported lower reward |

### Starting-direction results

14 of 18 paired comparisons had the same directional sign in both starting-regime groups.

| Condition | External method | BUY-start mean gap (n) | SELL-start mean gap (n) |
|---|---|---|---|
| Strategic20 S1 | SL | -0.9512 (5,010) | -0.7149 (4,990) |
| Strategic20 S1 | TWAP | -0.3480 (5,010) | -0.2556 (4,990) |
| Strategic20 S1 | Heuristic POV | +0.2077 (5,010) | +0.0160 (4,990) |
| Strategic20 S4 | SL | -1.2999 (5,010) | -1.4192 (4,990) |
| Strategic20 S4 | TWAP | -0.3371 (5,010) | -1.2402 (4,990) |
| Strategic20 S4 | Heuristic POV | +0.2220 (5,010) | -0.6582 (4,990) |
| Strategic20 S5 | SL | -1.2817 (5,010) | -0.7029 (4,990) |
| Strategic20 S5 | TWAP | -0.7404 (5,010) | -0.7934 (4,990) |
| Strategic20 S5 | Heuristic POV | +0.0232 (5,010) | -0.3472 (4,990) |
| Strategic60 S1 | SL | -0.5665 (5,010) | +0.7806 (4,990) |
| Strategic60 S1 | TWAP | -0.6033 (5,010) | -0.1396 (4,990) |
| Strategic60 S1 | Heuristic POV | -0.5260 (5,010) | +0.1287 (4,990) |
| Strategic60 S4 | SL | +0.0612 (5,010) | +0.2430 (4,990) |
| Strategic60 S4 | TWAP | -0.5981 (5,010) | -1.2429 (4,990) |
| Strategic60 S4 | Heuristic POV | -0.2383 (5,010) | -1.1219 (4,990) |
| Strategic60 S5 | SL | +0.0741 (5,010) | +0.9006 (4,990) |
| Strategic60 S5 | TWAP | -1.0162 (5,010) | -0.6556 (4,990) |
| Strategic60 S5 | Heuristic POV | -0.8674 (5,010) | -0.4386 (4,990) |

All policy-specific reward means, sample SDs and lower tails for the two initial directions are available with their exact counts. [Dynamic subgroup results](statistics/dynamic_direction_analysis.csv)

### Strongest external baseline in each matched cell

| Condition | Strongest external | External mean | RegimeMoE mean | Paired gap | Adjusted conclusion |
|---|---|---|---|---|---|
| Strategic20 | Heuristic POV | -0.3382 | +1.2061 | +1.5442 | supported superiority |
| Strategic60 | Heuristic POV | -1.0071 | +0.3465 | +1.3536 | supported superiority |
| Strategic20 S1 | SL | +0.5985 | -0.2348 | -0.8333 | supported lower reward |
| Strategic20 S4 | SL | +0.7873 | -0.5721 | -1.3595 | supported lower reward |
| Strategic20 S5 | SL | +0.4882 | -0.5047 | -0.9929 | supported lower reward |
| Strategic60 S1 | TWAP | -0.8932 | -1.2651 | -0.3720 | supported lower reward |
| Strategic60 S4 | TWAP | -0.8244 | -1.7443 | -0.9198 | supported lower reward |
| Strategic60 S5 | TWAP | -0.8743 | -1.7105 | -0.8363 | supported lower reward |

The strongest external baseline is selected here for description by its observed mean. Its paired inference still uses the original family adjustment.

## D. Execution efficiency

Of 4 supported Dynamic reward advantages, **4** also had both a lower or equal terminal-liquidation rate and lower or equal mean liquidation quantity than the external comparator. These are descriptive execution outcomes. For the Stationary controls, archived natural completion and completion times support timing comparisons. Exact terminal quantities and flags are unavailable in those tapes.

| Condition | Policy | Natural | Mean seconds | Median seconds | Liquidation rate | Mean terminal lots | Passive share |
|---|---|---|---|---|---|---|---|
| Strategic20 | SL | 49.5% | 96.63 | 150.00 | 50.5% | 9.29 | 53.5% |
| Strategic20 | TWAP | 26.8% | 147.79 | 150.00 | 73.2% | 6.50 | 67.5% |
| Strategic20 | Heuristic POV | 2.2% | 149.63 | 150.00 | 97.8% | 5.21 | 0.0% |
| Strategic20 | Hybrid-Temporal | 50.1% | 98.22 | 143.42 | NOT AVAILABLE | NOT AVAILABLE | 8.7% |
| Strategic60 | SL | 46.3% | 130.17 | 150.00 | 53.7% | 29.73 | 50.4% |
| Strategic60 | TWAP | 18.1% | 148.93 | 150.00 | 81.9% | 23.89 | 60.2% |
| Strategic60 | Heuristic POV | 55.3% | 137.28 | 135.00 | 44.7% | 3.11 | 0.0% |
| Strategic60 | Hybrid-Temporal | 50.5% | 85.80 | 90.00 | NOT AVAILABLE | NOT AVAILABLE | 26.6% |
| Strategic20 S1 | SL | 63.3% | 93.64 | 103.97 | 36.7% | 5.06 | 74.7% |
| Strategic20 S1 | TWAP | 18.2% | 148.63 | 150.00 | 81.8% | 4.47 | 77.7% |
| Strategic20 S1 | Heuristic POV | 1.4% | 149.75 | 150.00 | 98.6% | 5.42 | 0.0% |
| Strategic20 S1 | DualClock MoE | 76.2% | 86.21 | 80.61 | 23.8% | 0.76 | 14.9% |
| Strategic20 S4 | SL | 73.6% | 90.14 | 88.91 | 26.4% | 2.24 | 88.8% |
| Strategic20 S4 | TWAP | 5.5% | 149.55 | 150.00 | 94.5% | 4.09 | 79.6% |
| Strategic20 S4 | Heuristic POV | 1.1% | 149.81 | 150.00 | 98.9% | 5.45 | 0.0% |
| Strategic20 S4 | DualClock MoE | 96.3% | 67.08 | 57.00 | 3.7% | 0.07 | 17.5% |
| Strategic20 S5 | SL | 61.8% | 98.66 | 104.38 | 38.2% | 4.84 | 75.8% |
| Strategic20 S5 | TWAP | 15.4% | 148.85 | 150.00 | 84.6% | 3.71 | 81.5% |
| Strategic20 S5 | Heuristic POV | 1.1% | 149.82 | 150.00 | 98.9% | 5.46 | 0.0% |
| Strategic20 S5 | DualClock MoE | 91.4% | 65.30 | 57.00 | 8.6% | 0.23 | 17.3% |
| Strategic60 S1 | SL | 9.4% | 144.85 | 150.00 | 90.6% | 36.46 | 39.2% |
| Strategic60 S1 | TWAP | 0.1% | 149.99 | 150.00 | 99.9% | 22.81 | 62.0% |
| Strategic60 S1 | Heuristic POV | 47.5% | 139.32 | 150.00 | 52.5% | 3.79 | 0.0% |
| Strategic60 S1 | DualClock MoE | 92.9% | 64.63 | 33.47 | 7.1% | 0.72 | 3.7% |
| Strategic60 S4 | SL | 0.8% | 149.77 | 150.00 | 99.2% | 41.14 | 31.4% |
| Strategic60 S4 | TWAP | 0.1% | 149.99 | 150.00 | 99.9% | 21.24 | 64.6% |
| Strategic60 S4 | Heuristic POV | 46.7% | 139.60 | 150.00 | 53.3% | 3.86 | 0.0% |
| Strategic60 S4 | DualClock MoE | 99.5% | 45.87 | 33.47 | 0.5% | 0.08 | 0.8% |
| Strategic60 S5 | SL | 1.8% | 149.30 | 150.00 | 98.2% | 45.28 | 24.5% |
| Strategic60 S5 | TWAP | 0.1% | 149.99 | 150.00 | 99.9% | 23.48 | 60.9% |
| Strategic60 S5 | Heuristic POV | 45.3% | 140.10 | 150.00 | 54.7% | 3.91 | 0.0% |
| Strategic60 S5 | DualClock MoE | 96.9% | 48.14 | 33.47 | 3.1% | 0.31 | 1.2% |

Passive share divides regular passive lots by all executed lots, including native terminal fills. The complete execution table separates ordinary passive and aggressive volume, total aggressive volume, and requested versus realized quantities where available. [Execution metrics for all methods](statistics/execution_metrics.csv) · [Natural completion figure](figures/natural_completion_comparison.svg)

## E. Robustness

The proposed method had a higher empirical worst-5% mean reward than the strongest external baseline in **4 of eight** cells. The fifth percentile uses linear interpolation and the lower-tail mean averages the 500 smallest rewards in the full cell. Paired win, tie and loss rates appear in both primary comparison tables.

| Condition | Strongest external by mean | RegimeMoE P05 | External P05 | RegimeMoE worst 5% | External worst 5% |
|---|---|---|---|---|---|
| Strategic20 | Heuristic POV | -1.7000 | -3.8500 | -2.1214 | -4.1586 |
| Strategic60 | Heuristic POV | -2.5333 | -4.1508 | -2.9656 | -4.4621 |
| Strategic20 S1 | SL | -1.4000 | -1.4500 | -1.8243 | -1.9065 |
| Strategic20 S4 | SL | -1.7000 | -1.0500 | -2.0684 | -1.9545 |
| Strategic20 S5 | SL | -1.6000 | -1.8000 | -1.9131 | -2.3277 |
| Strategic60 S1 | TWAP | -2.5000 | -2.3175 | -2.8750 | -2.6396 |
| Strategic60 S4 | TWAP | -3.0500 | -2.2833 | -3.4164 | -2.7146 |
| Strategic60 S5 | TWAP | -2.9667 | -2.1000 | -3.2787 | -2.4797 |

[All policy medians, fifth percentiles and empirical lower-tail means](statistics/lower_tail_metrics.csv)

## F. Frozen POV participation

The frozen target shares are 10% for Strategic20 and 30% for Strategic60. Ordinary execution uses cumulative realized external volume with neither leg belonging to the execution agent, beginning at the initial execution boundary. The observed total-volume share averages defined episode ratios using ordinary executed lots over external plus ordinary executed lots. The external-volume ratio averages defined episode ratios using ordinary executed lots over external lots. Terminal liquidation contributes to native reward and has its own volume column.

| Condition | Frozen total share | External coefficient | Observed total share | External-volume ratio | Mean external lots | Mean regular fill | Mean terminal lots |
|---|---|---|---|---|---|---|---|
| Strategic20 | 10.0% | 1/9 | 8.8% | 9.7% | 152.19 | 14.79 | 5.21 |
| Strategic60 | 30.0% | 3/7 | 28.2% | 39.3% | 144.87 | 56.89 | 3.11 |
| Strategic20 S1 | 10.0% | 1/9 | 8.8% | 9.7% | 150.22 | 14.58 | 5.42 |
| Strategic20 S4 | 10.0% | 1/9 | 8.8% | 9.7% | 149.81 | 14.55 | 5.45 |
| Strategic20 S5 | 10.0% | 1/9 | 8.8% | 9.7% | 149.76 | 14.54 | 5.46 |
| Strategic60 S1 | 30.0% | 3/7 | 28.1% | 39.2% | 143.56 | 56.21 | 3.79 |
| Strategic60 S4 | 30.0% | 3/7 | 28.1% | 39.2% | 143.33 | 56.14 | 3.86 |
| Strategic60 S5 | 30.0% | 3/7 | 28.1% | 39.2% | 143.28 | 56.09 | 3.91 |

[Defined denominators, order requests and terminal liquidation statistics](statistics/pov_participation_metrics.csv)

## G. Manuscript-ready findings

**Section 5.1.** The observed Hybrid-Temporal gaps against the leading external method by mean were +1.5442 for Strategic20 and +1.3536 for Strategic60. The Stationary table supplies each contrast’s simultaneous interval and the distribution of seed-level wins and losses.

**Section 5.2.** DualClock MoE’s mean gaps against the highest-mean external baselines ranged from -1.3595 to -0.3720. The six individual Dynamic conditions retain the paired seed structure across inventories and reversal schedules.

The strongest-external table identifies where a simple order schedule is competitive with adaptive routing. The strongest simpler archived control had a higher mean than the proposed method for A15 in Strategic20 S4, A15 in Strategic20 S5, A15 in Strategic60 S4, A15 in Strategic60 S5. These comparisons describe the observed means. The existing internal comparisons remain in their original archives. [Stationary Strategic20 internal results](../strategic20_five_policy_10k_v1/REPORT.md) · [Stationary Strategic60 Hybrid results](../strategic60_hybrid_vs_static_10k_v1/REPORT.md) · [Dynamic internal comparisons](../dynamic_dual_clock_final_10k_v1/statistics/primary_paired_comparisons.csv)

## H. Limitations

Simultaneous coverage applies separately to the Stationary and Dynamic families. An inconclusive interval leaves the direction of the paired reward difference unresolved. BUY-start and SELL-start breakdowns are descriptive and share the same historical initialization calls within a condition. Differences in actions also change the subsequent market trajectory, which limits causal interpretation of differences in timing, liquidity and reward.

Legacy Stationary control tapes omit exact terminal liquidation quantities, so their terminal quantities and liquidation rates are marked NOT AVAILABLE. Horizon completion remains documented separately. The POV policy here is the validated deterministic volume heuristic. The reference ICAIF strategy is learned under a separate procedure. This evaluation uses archived final seeds that are disjoint from known POV development seeds. Global historical seed coverage remains unverified. [Matched cohort checks](manifests/matched_seed_manifest.json) · [Feasibility report](../external_baseline_feasibility_audit_v1/REPORT.md)

## I. Integrity and reproducibility

All 240,000 completed main episodes have unique durable start records and cover the exact 24 matched cells. The archive readback reconciled **4,854,714** priced fill legs to the native reward and parent inventory. SQLite worker archives retain the order calls, fills, remaining-inventory boundaries, actual reversals and causal POV decisions. The Stationary and Dynamic episode CSVs link each result to its archive row. A graceful pause drains active workers, and an unresolved start after an abrupt stop requires review. The bootstrap registration, plotting data and statistical code are included.

All **50,330** pre-existing scientific file hashes matched. The frozen policy files and previously sealed model and normalizer identities matched. The scoped Git check verified 1,068 paths and unchanged protected refs, index and worktree state. [Native receipt](manifests/native_complete.json) · [Trace schema](manifests/archive_schema.json) · [Independent readback](diagnostics/independent_readback.json) · [Scientific integrity](manifests/integrity_audit.json)

[Stationary reward figure](figures/stationary_reward_comparison.svg) · [Dynamic reward figure](figures/dynamic_reward_comparison.svg) · [Paired forest plot](figures/primary_paired_forest.svg) · [Publication figure hashes](manifests/figures_manifest.json)
