| Condition | G | Hybrid-5s | Binary-Hysteresis | Binary-Immediate | Oracle-Hysteresis | Oracle-Immediate |
|---|---|---|---|---|---|---|
| Strategic20 single | -0.420235 | -0.451155 | -0.211395 | -0.127080 | 0.149265 | 0.249110 |
| Strategic20 double | -0.550025 | -0.563720 | -0.456345 | -0.325170 | -0.220495 | -0.113790 |
| Strategic20 triple | -0.731730 | -0.771715 | -0.589255 | -0.447280 | -0.411720 | -0.298275 |
| Strategic60 single | -0.833498 | -1.034407 | -1.197152 | -1.185170 | -0.777652 | -0.728537 |
| Strategic60 double | -1.356302 | -1.487727 | -1.587800 | -1.507875 | -1.315920 | -1.227247 |
| Strategic60 triple | -1.599760 | -1.690627 | -1.750327 | -1.672663 | -1.562370 | -1.462770 |

## Decision

**MIXED / CONDITION-DEPENDENT**

The two Binary policies contributed 120,000 independently executed episodes across six 10,000-seed matched conditions. G, Hybrid-5s and the two Oracles use 240,000 sealed archived outcomes. The evaluation retains episodes that closed before a requested reversal. These seeds were inspected in the earlier benchmark and Oracle study. This follow-up diagnoses implementations on that cohort. Global seed history remains **unverified**.

Static-5s initializes the route and Temporal-5s supplies subsequent P(BUY). The Binary policies invoke the original logistic feature, normalization and probability code and nominate F at P(BUY) ≥ 0.5 and A otherwise. Binary-Hysteresis uses the original state-machine code with two confirmations. Binary-Immediate applies a single confirmation through a local binding. G cannot be nominated. BUY is the frozen positive class and the saved probabilities are decoded as fitted probabilities. The study uses the prespecified 0.5 cutoff without assuming empirical calibration is perfect. Unlike the archived Oracles, both Binary variants use only the pre-action observation and their episode-local history. The actors remain feed-forward deterministic Logistic-Normal experts without shared or expert-specific recurrent state. [Registered protocol](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/protocol.json) · [Frozen identities and probability meaning](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/manifests/model_identity_manifest.json)

## Paired reward comparisons

Within a cell, each of the 20,000 draws resamples complete matched seed vectors shared across contrasts. The 36 primary intervals are simultaneous at family-wise 95% using the maximum absolute centered bootstrap statistic over observed standard errors. The critical value was 3.1476. BUY-start and SELL-start intervals are exploratory. The prior 24-comparison Hybrid family and 30-comparison Oracle family retain their published uncertainty. Both reward bridges held on all 60,000 matched seeds in exact native ticks and exact arithmetic on the recorded binary64 values. [Bootstrap and exact bridge verification](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/statistics/analysis_b12b61ac268c4d5199c4e24544d7e9ab/bootstrap_intervals.json)

The frozen classifier's previously held-out reliability estimates show imperfect calibration. These are archived classifier diagnostics and have no role in selecting or tuning the ablation cutoff. [Archived held-out calibration](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/manifests/frozen_probability_evidence.json)

| Inventory | Frozen classifier | Seeds | Brier | Expected calibration error |
|---|---|---|---|---|
| 20 | Static-5s | 224 | 0.1783 | 0.1868 |
| 20 | Temporal-5s | 224 | 0.1011 | 0.0828 |
| 60 | Static-5s | 224 | 0.2005 | 0.1399 |
| 60 | Temporal-5s | 224 | 0.0914 | 0.0444 |

| Condition | Contrast | Matched N | Mean Δ | Sample SD | Median Δ | Simultaneous 95% CI | Adjusted conclusion | Win / Loss / Tie | Worst 5% Δ |
|---|---|---|---|---|---|---|---|---|---|
| Strategic20 single | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | 0.23976 | 0.69772 | 0.05000 | [0.21780, 0.26172] | above zero | 54.69% / 22.96% / 22.35% | -1.18550 |
| Strategic20 single | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.08432 | 0.45719 | 0.00000 | [0.06992, 0.09871] | above zero | 35.18% / 17.97% / 46.85% | -1.08740 |
| Strategic20 single | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.37619 | 0.69405 | 0.00000 | [0.35434, 0.39804] | above zero | 46.79% / 10.49% / 42.72% | -0.51910 |
| Strategic20 single | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.36066 | 0.61985 | 0.00000 | [0.34115, 0.38017] | above zero | 46.78% / 7.51% / 45.71% | -0.37260 |
| Strategic20 single | C5 · Binary-Immediate − G | 10000 | 0.29315 | 0.80586 | 0.10000 | [0.26779, 0.31852] | above zero | 64.43% / 25.44% / 10.13% | -1.31700 |
| Strategic20 single | C6 · Binary-Hysteresis − G | 10000 | 0.20884 | 0.74256 | 0.10000 | [0.18547, 0.23221] | above zero | 59.30% / 31.03% / 9.67% | -1.30580 |
| Strategic20 double | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | 0.10737 | 0.53816 | 0.05000 | [0.09044, 0.12431] | above zero | 50.90% / 24.79% / 24.31% | -1.24920 |
| Strategic20 double | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.13117 | 0.38035 | 0.00000 | [0.11920, 0.14315] | above zero | 38.27% / 14.43% / 47.30% | -0.58240 |
| Strategic20 double | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.21138 | 0.45680 | 0.00000 | [0.19700, 0.22576] | above zero | 42.02% / 12.00% / 45.98% | -0.50990 |
| Strategic20 double | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.23585 | 0.46657 | 0.00000 | [0.22116, 0.25054] | above zero | 43.66% / 9.30% / 47.04% | -0.55670 |
| Strategic20 double | C5 · Binary-Immediate − G | 10000 | 0.22485 | 0.61743 | 0.10000 | [0.20542, 0.24429] | above zero | 64.58% / 24.32% / 11.10% | -1.06100 |
| Strategic20 double | C6 · Binary-Hysteresis − G | 10000 | 0.09368 | 0.56966 | 0.05000 | [0.07575, 0.11161] | above zero | 56.03% / 33.44% / 10.53% | -1.20580 |
| Strategic20 triple | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | 0.18246 | 0.45073 | 0.05000 | [0.16827, 0.19665] | above zero | 55.51% / 20.64% / 23.85% | -0.61830 |
| Strategic20 triple | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.14197 | 0.34657 | 0.00000 | [0.13107, 0.15288] | above zero | 39.85% / 12.81% / 47.34% | -0.40650 |
| Strategic20 triple | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.14900 | 0.36813 | 0.00000 | [0.13742, 0.16059] | above zero | 39.26% / 12.73% / 48.01% | -0.53520 |
| Strategic20 triple | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.17754 | 0.39628 | 0.00000 | [0.16506, 0.19001] | above zero | 41.06% / 11.27% / 47.67% | -0.55680 |
| Strategic20 triple | C5 · Binary-Immediate − G | 10000 | 0.28445 | 0.52515 | 0.10000 | [0.26792, 0.30098] | above zero | 70.29% / 19.53% / 10.18% | -0.57400 |
| Strategic20 triple | C6 · Binary-Hysteresis − G | 10000 | 0.14247 | 0.47299 | 0.10000 | [0.12759, 0.15736] | above zero | 60.09% / 29.30% / 10.61% | -0.79140 |
| Strategic60 single | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | -0.16274 | 0.83503 | 0.00000 | [-0.18903, -0.13646] | below zero | 31.92% / 31.65% / 36.43% | -2.79457 |
| Strategic60 single | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.01198 | 0.37216 | 0.00000 | [0.00027, 0.02370] | above zero | 27.54% / 19.29% / 53.17% | -1.10690 |
| Strategic60 single | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.45663 | 0.88050 | 0.00000 | [0.42892, 0.48435] | above zero | 43.36% / 10.39% / 46.25% | -0.36367 |
| Strategic60 single | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.41950 | 0.82842 | 0.00000 | [0.39342, 0.44558] | above zero | 42.19% / 9.59% / 48.22% | -0.31727 |
| Strategic60 single | C5 · Binary-Immediate − G | 10000 | -0.35167 | 0.96646 | -0.01667 | [-0.38209, -0.32125] | below zero | 34.61% / 51.23% / 14.16% | -3.00107 |
| Strategic60 single | C6 · Binary-Hysteresis − G | 10000 | -0.36365 | 0.94653 | -0.03333 | [-0.39345, -0.33386] | below zero | 33.42% / 53.17% / 13.41% | -2.99253 |
| Strategic60 double | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | -0.10007 | 0.58036 | 0.00000 | [-0.11834, -0.08181] | below zero | 28.88% / 33.77% / 37.35% | -1.88427 |
| Strategic60 double | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.07993 | 0.32087 | 0.00000 | [0.06983, 0.09002] | above zero | 32.65% / 14.82% / 52.53% | -0.59083 |
| Strategic60 double | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.28063 | 0.53353 | 0.00000 | [0.26384, 0.29742] | above zero | 43.01% / 9.47% / 47.52% | -0.36983 |
| Strategic60 double | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.27188 | 0.51928 | 0.00000 | [0.25554, 0.28822] | above zero | 43.79% / 9.09% / 47.12% | -0.48470 |
| Strategic60 double | C5 · Binary-Immediate − G | 10000 | -0.15157 | 0.67312 | -0.00000 | [-0.17276, -0.13039] | below zero | 37.28% / 47.68% / 15.04% | -1.97087 |
| Strategic60 double | C6 · Binary-Hysteresis − G | 10000 | -0.23150 | 0.65583 | -0.03333 | [-0.25214, -0.21086] | below zero | 32.37% / 53.32% / 14.31% | -2.03347 |
| Strategic60 triple | C1 · Binary-Hysteresis − Hybrid-5s | 10000 | -0.05970 | 0.44106 | 0.00000 | [-0.07358, -0.04582] | below zero | 29.42% / 34.03% / 36.55% | -1.34767 |
| Strategic60 triple | C2 · Binary-Immediate − Binary-Hysteresis | 10000 | 0.07766 | 0.30373 | 0.00000 | [0.06810, 0.08722] | above zero | 31.90% / 15.33% / 52.77% | -0.54873 |
| Strategic60 triple | C3 · Oracle-Immediate − Binary-Immediate | 10000 | 0.20989 | 0.41344 | 0.00000 | [0.19688, 0.22291] | above zero | 42.78% / 10.02% / 47.20% | -0.42020 |
| Strategic60 triple | C4 · Oracle-Hysteresis − Binary-Hysteresis | 10000 | 0.18796 | 0.41917 | 0.00000 | [0.17476, 0.20115] | above zero | 41.94% / 12.26% / 45.80% | -0.60593 |
| Strategic60 triple | C5 · Binary-Immediate − G | 10000 | -0.07290 | 0.51330 | 0.00000 | [-0.08906, -0.05675] | below zero | 39.92% / 45.86% / 14.22% | -1.45977 |
| Strategic60 triple | C6 · Binary-Hysteresis − G | 10000 | -0.15057 | 0.51280 | -0.01667 | [-0.16671, -0.13443] | below zero | 34.60% / 51.99% / 13.41% | -1.54667 |

| Intervention | Family-wise evidence |
|---|---|
| C1 Binary-Hysteresis − Hybrid-5s | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple. |
| C2 Binary-Immediate − Binary-Hysteresis | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. |
| C3 Oracle-Immediate − Binary-Immediate | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. |
| C4 Oracle-Hysteresis − Binary-Hysteresis | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. |
| C5 Binary-Immediate − G | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple. |
| C6 Binary-Hysteresis − G | Above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple. |

### How much of the Oracle improvement is reproduced

| Condition | Binary-Hysteresis − Hybrid | Binary-Immediate − Hybrid | Oracle-Immediate − Hybrid | Immediate share of Oracle−Hybrid improvement | Oracle-Immediate − Binary-Immediate |
|---|---|---|---|---|---|
| Strategic20 single | 0.23976 | 0.32407 | 0.70027 | 46.28% | 0.37619 |
| Strategic20 double | 0.10737 | 0.23855 | 0.44993 | 53.02% | 0.21138 |
| Strategic20 triple | 0.18246 | 0.32443 | 0.47344 | 68.53% | 0.14900 |
| Strategic60 single | -0.16274 | -0.15076 | 0.30587 | -49.29% | 0.45663 |
| Strategic60 double | -0.10007 | -0.02015 | 0.26048 | -7.74% | 0.28063 |
| Strategic60 triple | -0.05970 | 0.01796 | 0.22786 | 7.88% | 0.20989 |

This fraction compares differences in whole-policy means. A negative value indicates a move farther from the Oracle result. Different execution policies generate different realized market states and termination. The additive reward identities and the shared seeds do not identify a causal share of any individual routing mistake. [Raw and adjusted intervals with lower tails](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/statistics/analysis_b12b61ac268c4d5199c4e24544d7e9ab/reward_comparisons.csv) · [Original Oracle comparisons](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/statistics/analysis_b12b61ac268c4d5199c4e24544d7e9ab/archived_oracle_comparisons.csv)

## Routing fidelity and the SELL asymmetry

| Condition | Policy | Decisions | Correct / wrong / G by decision | Correct / wrong / G by time | BUY specialist precision | SELL specialist precision |
|---|---|---|---|---|---|---|
| Strategic20 single | Hybrid-5s | 165428 | 62.93% / 10.95% / 26.12% | 59.79% / 14.18% / 26.03% | 99.79% | 64.35% |
| Strategic20 single | Binary-Hysteresis | 147006 | 84.87% / 15.13% / 0.00% | 81.57% / 18.43% / 0.00% | 93.06% | 76.71% |
| Strategic20 single | Binary-Immediate | 134870 | 86.80% / 13.20% / 0.00% | 84.10% / 15.90% / 0.00% | 89.76% | 83.58% |
| Strategic20 single | Oracle-Hysteresis | 154121 | 96.72% / 3.28% / 0.00% | 93.24% / 6.76% / 0.00% | 99.97% | 93.16% |
| Strategic20 single | Oracle-Immediate | 153016 | 100.00% / 0.00% / 0.00% | 96.59% / 3.41% / 0.00% | 100.00% | 100.00% |
| Strategic20 double | Hybrid-5s | 135834 | 58.87% / 14.06% / 27.06% | 53.91% / 19.13% / 26.95% | 96.45% | 59.02% |
| Strategic20 double | Binary-Hysteresis | 116899 | 80.64% / 19.36% / 0.00% | 74.89% / 25.11% / 0.00% | 88.05% | 74.12% |
| Strategic20 double | Binary-Immediate | 106761 | 85.75% / 14.25% / 0.00% | 81.38% / 18.62% / 0.00% | 87.48% | 84.16% |
| Strategic20 double | Oracle-Hysteresis | 118828 | 94.54% / 5.46% / 0.00% | 88.50% / 11.50% / 0.00% | 97.37% | 91.88% |
| Strategic20 double | Oracle-Immediate | 117087 | 100.00% / 0.00% / 0.00% | 93.97% / 6.03% / 0.00% | 100.00% | 100.00% |
| Strategic20 triple | Hybrid-5s | 123821 | 50.57% / 19.01% / 30.42% | 43.86% / 25.69% / 30.45% | 92.94% | 52.44% |
| Strategic20 triple | Binary-Hysteresis | 103024 | 75.19% / 24.81% / 0.00% | 67.12% / 32.88% / 0.00% | 81.29% | 70.57% |
| Strategic20 triple | Binary-Immediate | 92462 | 84.29% / 15.71% / 0.00% | 77.65% / 22.35% / 0.00% | 85.18% | 83.61% |
| Strategic20 triple | Oracle-Hysteresis | 101137 | 92.01% / 7.99% / 0.00% | 83.67% / 16.33% / 0.00% | 94.69% | 89.96% |
| Strategic20 triple | Oracle-Immediate | 99590 | 100.00% / 0.00% / 0.00% | 91.60% / 8.40% / 0.00% | 100.00% | 100.00% |
| Strategic60 single | Hybrid-5s | 135791 | 62.67% / 11.77% / 25.56% | 58.57% / 15.69% / 25.74% | 98.95% | 52.58% |
| Strategic60 single | Binary-Hysteresis | 102234 | 82.28% / 17.72% / 0.00% | 77.99% / 22.01% / 0.00% | 92.92% | 67.11% |
| Strategic60 single | Binary-Immediate | 91768 | 87.10% / 12.90% / 0.00% | 83.80% / 16.20% / 0.00% | 92.61% | 77.81% |
| Strategic60 single | Oracle-Hysteresis | 129503 | 96.18% / 3.82% / 0.00% | 91.77% / 8.23% / 0.00% | 100.00% | 90.04% |
| Strategic60 single | Oracle-Immediate | 125507 | 100.00% / 0.00% / 0.00% | 95.74% / 4.26% / 0.00% | 100.00% | 100.00% |
| Strategic60 double | Hybrid-5s | 107369 | 57.81% / 15.74% / 26.45% | 51.79% / 21.25% / 26.96% | 97.32% | 45.95% |
| Strategic60 double | Binary-Hysteresis | 76309 | 76.14% / 23.86% / 0.00% | 68.94% / 31.06% / 0.00% | 89.48% | 60.16% |
| Strategic60 double | Binary-Immediate | 67081 | 84.77% / 15.23% / 0.00% | 78.45% / 21.55% / 0.00% | 91.83% | 74.58% |
| Strategic60 double | Oracle-Hysteresis | 86423 | 94.01% / 5.99% / 0.00% | 86.56% / 13.44% / 0.00% | 99.56% | 86.19% |
| Strategic60 double | Oracle-Immediate | 81305 | 100.00% / 0.00% / 0.00% | 92.83% / 7.17% / 0.00% | 100.00% | 100.00% |
| Strategic60 triple | Hybrid-5s | 95565 | 50.65% / 20.33% / 29.01% | 42.55% / 27.71% / 29.74% | 95.21% | 42.22% |
| Strategic60 triple | Binary-Hysteresis | 67081 | 71.20% / 28.80% / 0.00% | 61.86% / 38.14% / 0.00% | 85.66% | 57.28% |
| Strategic60 triple | Binary-Immediate | 58132 | 81.78% / 18.22% / 0.00% | 73.08% / 26.92% / 0.00% | 89.99% | 72.50% |
| Strategic60 triple | Oracle-Hysteresis | 69302 | 92.20% / 7.80% / 0.00% | 82.12% / 17.88% / 0.00% | 99.00% | 84.73% |
| Strategic60 triple | Oracle-Immediate | 63946 | 100.00% / 0.00% / 0.00% | 90.36% / 9.64% / 0.00% | 100.00% | 100.00% |

Elapsed active expert time is split at executed Strategic events. The correct Oracles and Binary predictions are evaluated against true direction at the pre-action pause. A Strategic event sharing the decision timestamp comes after that decision. Oracle-Immediate is 100% correct at decision boundaries and can hold the prior specialist between the event and the next observation. Both Binary variants have zero G exposure. [Regime-specific decision and duration denominators](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/routing/analysis_b12b61ac268c4d5199c4e24544d7e9ab/routing_fidelity_by_condition.csv)

| Condition | Policy | Temporal SELL decisions | P(BUY) ≥ .5 during SELL | F active during SELL | In old neutral band during SELL | F active within band | SELL share of wrong decisions | BUY→SELL share of wrong time |
|---|---|---|---|---|---|---|---|---|
| Strategic20 single | Hybrid-5s | 80883 | 16.50% | 20.75% | 33661 | 23.14% | 99.18% | 80.95% |
| Strategic20 single | Binary-Hysteresis | 68710 | 15.46% | 22.56% | 27351 | 31.19% | 77.14% | 62.61% |
| Strategic20 single | Binary-Immediate | 59594 | 15.00% | 15.00% | 23287 | 15.02% | 59.56% | 51.54% |
| Strategic20 double | Hybrid-5s | 63945 | 16.49% | 24.69% | 26179 | 28.23% | 89.34% | 68.19% |
| Strategic20 double | Binary-Hysteresis | 57122 | 15.45% | 25.23% | 22502 | 34.92% | 71.10% | 54.34% |
| Strategic20 double | Binary-Immediate | 50650 | 14.11% | 14.11% | 19356 | 14.96% | 57.99% | 46.22% |
| Strategic20 triple | Hybrid-5s | 65797 | 17.52% | 29.17% | 27673 | 32.60% | 87.09% | 70.39% |
| Strategic20 triple | Binary-Hysteresis | 53672 | 16.08% | 28.88% | 21754 | 39.61% | 67.54% | 52.53% |
| Strategic20 triple | Binary-Immediate | 47111 | 14.38% | 14.38% | 18152 | 14.46% | 58.81% | 46.93% |
| Strategic60 single | Hybrid-5s | 55024 | 23.73% | 26.20% | 25940 | 25.19% | 95.49% | 82.32% |
| Strategic60 single | Binary-Hysteresis | 37167 | 22.83% | 33.99% | 16017 | 43.24% | 76.54% | 65.13% |
| Strategic60 single | Binary-Immediate | 29211 | 21.76% | 21.76% | 12012 | 16.39% | 64.10% | 56.54% |
| Strategic60 double | Hybrid-5s | 44209 | 26.34% | 33.27% | 19853 | 33.34% | 92.03% | 79.80% |
| Strategic60 double | Binary-Hysteresis | 29686 | 25.93% | 42.41% | 12290 | 55.87% | 75.98% | 63.50% |
| Strategic60 double | Binary-Immediate | 22405 | 25.58% | 25.58% | 8413 | 19.84% | 68.28% | 58.54% |
| Strategic60 triple | Hybrid-5s | 45558 | 27.03% | 36.87% | 20318 | 37.21% | 90.80% | 81.18% |
| Strategic60 triple | Binary-Hysteresis | 29193 | 27.78% | 45.80% | 12227 | 59.50% | 75.58% | 64.48% |
| Strategic60 triple | Binary-Immediate | 22300 | 28.13% | 28.13% | 8426 | 21.48% | 70.84% | 61.72% |

The neutral-band column uses the original 0.20 < p < 0.60 interval as an offline description of uncertainty. It does not change either new policy. Binary-Immediate directly translates every false BUY during SELL into F. Binary-Hysteresis can have a different active expert while it holds a pending nomination. Each policy contributes its own observed states, so the within-band statistics cannot identify a reward effect of abstention on a shared market state. The BUY→SELL fraction measures the late wrong-expert time after an actual BUY→SELL event, excluding wrong time from initial SELL episodes before their first reversal. [binary_prediction_diagnostics.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/routing/analysis_b12b61ac268c4d5199c4e24544d7e9ab/binary_prediction_diagnostics.csv)

| Condition | Policy | Static direction accuracy | Temporal direction accuracy | Post BUY→SELL direction accuracy | Post SELL→BUY direction accuracy |
|---|---|---|---|---|---|
| Strategic20 single | Hybrid-5s | 69.39% | 88.69% | 79.94% | 76.61% |
| Strategic20 single | Binary-Hysteresis | 69.39% | 88.66% | 80.14% | 84.33% |
| Strategic20 single | Binary-Immediate | 69.39% | 88.20% | 80.21% | 90.34% |
| Strategic20 double | Hybrid-5s | 70.11% | 87.39% | 78.76% | 87.42% |
| Strategic20 double | Binary-Hysteresis | 70.11% | 87.24% | 79.22% | 86.93% |
| Strategic20 double | Binary-Immediate | 70.11% | 87.36% | 80.73% | 88.54% |
| Strategic20 triple | Hybrid-5s | 68.58% | 85.02% | 78.77% | 81.68% |
| Strategic20 triple | Binary-Hysteresis | 68.58% | 85.40% | 79.49% | 82.50% |
| Strategic20 triple | Binary-Immediate | 68.58% | 86.20% | 81.27% | 84.05% |
| Strategic60 single | Hybrid-5s | 71.63% | 86.76% | 73.23% | — |
| Strategic60 single | Binary-Hysteresis | 71.63% | 88.03% | 73.42% | — |
| Strategic60 single | Binary-Immediate | 71.63% | 88.99% | 74.57% | — |
| Strategic60 double | Hybrid-5s | 71.66% | 83.99% | 68.57% | 79.96% |
| Strategic60 double | Binary-Hysteresis | 71.66% | 85.55% | 67.28% | 80.67% |
| Strategic60 double | Binary-Immediate | 71.66% | 87.07% | 66.48% | 84.42% |
| Strategic60 triple | Hybrid-5s | 71.00% | 81.31% | 68.04% | 78.42% |
| Strategic60 triple | Binary-Hysteresis | 71.00% | 82.74% | 64.84% | 83.50% |
| Strategic60 triple | Binary-Immediate | 71.00% | 84.02% | 62.48% | 83.26% |

The two Oracles receive exact contemporaneous direction by design. Their information accuracy is 100% at valid decisions and has no estimated posterior or calibration score. Activation can still lag under Oracle-Hysteresis. [oracle_regime_information.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/routing/analysis_b12b61ac268c4d5199c4e24544d7e9ab/oracle_regime_information.csv)

## Reversal coverage, censoring and realized adaptation

| Condition | Policy | Actual / observed | Rule eligible | Confirmed / missed | Unobserved / insufficient | Median confirmed delay s | Wrong time after event | Switches / repeats |
|---|---|---|---|---|---|---|---|---|
| Strategic20 single | Hybrid-5s | 5039 / 4966 | 4947 | 4080 / 867 | 73 / 18 | 35.0 | 31.49% | 17421 / 7052 |
| Strategic20 single | Binary-Hysteresis | 4522 / 4435 | 4326 | 4284 / 42 | 87 / 47 | 15.0 | 36.78% | 8354 / 1146 |
| Strategic20 single | Binary-Immediate | 4106 / 4036 | 3747 | 3730 / 17 | 70 / 0 | 10.0 | 28.24% | 18564 / 9910 |
| Strategic20 single | Oracle-Hysteresis | 5082 / 5051 | 5044 | 5044 / 0 | 31 / 7 | 10.0 | 20.14% | 5044 / 0 |
| Strategic20 single | Oracle-Immediate | 5082 / 5051 | 5051 | 5051 / 0 | 31 / 0 | 5.0 | 10.31% | 5051 / 0 |
| Strategic20 double | Hybrid-5s | 9040 / 7650 | 6795 | 5055 / 1740 | 1390 / 660 | 20.0 | 33.67% | 16470 / 4639 |
| Strategic20 double | Binary-Hysteresis | 7431 / 6113 | 5381 | 5109 / 272 | 1318 / 543 | 15.0 | 43.18% | 8446 / 544 |
| Strategic20 double | Binary-Immediate | 6410 / 5306 | 4743 | 4502 / 241 | 1104 / 0 | 5.0 | 29.27% | 15814 / 6763 |
| Strategic20 double | Oracle-Hysteresis | 7677 / 6488 | 6020 | 6020 / 0 | 1189 / 468 | 10.0 | 28.42% | 6020 / 0 |
| Strategic20 double | Oracle-Immediate | 7521 / 6370 | 6370 | 6370 / 0 | 1151 / 0 | 5.0 | 15.24% | 6370 / 0 |
| Strategic20 triple | Hybrid-5s | 12649 / 10793 | 9471 | 6339 / 3132 | 1856 / 918 | 19.0 | 38.93% | 17895 / 4146 |
| Strategic20 triple | Binary-Hysteresis | 10261 / 8417 | 7087 | 6458 / 629 | 1844 / 975 | 10.0 | 48.85% | 9639 / 318 |
| Strategic20 triple | Binary-Immediate | 8789 / 7005 | 6355 | 5920 / 435 | 1784 / 0 | 5.0 | 32.43% | 15257 / 5130 |
| Strategic20 triple | Oracle-Hysteresis | 9908 / 8076 | 7280 | 7280 / 0 | 1832 / 796 | 10.0 | 34.41% | 7280 / 0 |
| Strategic20 triple | Oracle-Immediate | 9716 / 7917 | 7917 | 7917 / 0 | 1799 / 0 | 5.0 | 18.02% | 7917 / 0 |
| Strategic60 single | Hybrid-5s | 4572 / 4564 | 4513 | 3178 / 1335 | 8 / 40 | 30.0 | 37.27% | 14070 / 5476 |
| Strategic60 single | Binary-Hysteresis | 3327 / 3322 | 3207 | 3180 / 27 | 5 / 8 | 15.0 | 48.76% | 6520 / 890 |
| Strategic60 single | Binary-Immediate | 2868 / 2854 | 2537 | 2517 / 20 | 14 / 0 | 10.0 | 37.01% | 10736 / 4255 |
| Strategic60 single | Oracle-Hysteresis | 4952 / 4951 | 4935 | 4935 / 0 | 1 / 16 | 10.0 | 25.63% | 4935 / 0 |
| Strategic60 single | Oracle-Immediate | 4952 / 4951 | 4951 | 4951 / 0 | 1 / 0 | 5.0 | 14.33% | 4951 / 0 |
| Strategic60 double | Hybrid-5s | 6061 / 6034 | 5574 | 3518 / 2056 | 27 / 165 | 25.0 | 39.93% | 13113 / 3733 |
| Strategic60 double | Binary-Hysteresis | 3829 / 3783 | 3517 | 3346 / 171 | 46 / 102 | 15.0 | 64.15% | 5867 / 242 |
| Strategic60 double | Binary-Immediate | 3258 / 3229 | 3054 | 3011 / 43 | 29 / 0 | 10.0 | 52.90% | 7953 / 1676 |
| Strategic60 double | Oracle-Hysteresis | 5207 / 5176 | 5116 | 5116 / 0 | 31 / 60 | 10.0 | 40.90% | 5116 / 0 |
| Strategic60 double | Oracle-Immediate | 5151 / 5125 | 5125 | 5125 / 0 | 26 / 0 | 5.0 | 25.59% | 5125 / 0 |
| Strategic60 triple | Hybrid-5s | 8023 / 7977 | 7174 | 3941 / 3233 | 46 / 344 | 20.0 | 45.06% | 13466 / 2931 |
| Strategic60 triple | Binary-Hysteresis | 4695 / 4585 | 4021 | 3561 / 460 | 110 / 189 | 15.0 | 66.02% | 6058 / 182 |
| Strategic60 triple | Binary-Immediate | 3843 / 3740 | 3506 | 3405 / 101 | 103 / 0 | 10.0 | 56.55% | 8188 / 1657 |
| Strategic60 triple | Oracle-Hysteresis | 5470 / 5409 | 5294 | 5294 / 0 | 61 / 115 | 10.0 | 46.53% | 5294 / 0 |
| Strategic60 triple | Oracle-Immediate | 5302 / 5269 | 5269 | 5269 / 0 | 33 / 0 | 5.0 | 29.88% | 5269 / 0 |

| Condition | Binary variant | Actual reversal | Executed | Observed | Eligible / adapted | Nomination median s | Confirmed median s | Opposite-specialist time after event |
|---|---|---|---|---|---|---|---|---|
| Strategic20 single | Binary-Hysteresis | BUY→SELL | 4386 | 4379 | 4297 / 4257 | 5.0 | 15.0 | 36.76% |
| Strategic20 single | Binary-Hysteresis | SELL→BUY | 136 | 56 | 29 / 27 | 5.0 | 10.0 | 39.82% |
| Strategic20 single | Binary-Immediate | BUY→SELL | 4023 | 4003 | 3719 / 3709 | 5.0 | 10.0 | 28.29% |
| Strategic20 single | Binary-Immediate | SELL→BUY | 83 | 33 | 28 / 21 | 5.0 | 5.0 | 21.93% |
| Strategic20 double | Binary-Hysteresis | BUY→SELL | 4425 | 4415 | 4323 / 4207 | 5.0 | 15.0 | 45.80% |
| Strategic20 double | Binary-Hysteresis | SELL→BUY | 3006 | 1698 | 1058 / 902 | 5.0 | 10.0 | 34.93% |
| Strategic20 double | Binary-Immediate | BUY→SELL | 4159 | 4135 | 3769 / 3757 | 5.0 | 5.0 | 30.56% |
| Strategic20 double | Binary-Immediate | SELL→BUY | 2251 | 1171 | 974 / 745 | 5.0 | 5.0 | 24.33% |
| Strategic20 triple | Binary-Hysteresis | BUY→SELL | 5515 | 5480 | 5273 / 4986 | 5.0 | 14.0 | 49.50% |
| Strategic20 triple | Binary-Hysteresis | SELL→BUY | 4746 | 2937 | 1814 / 1472 | 4.0 | 9.0 | 47.12% |
| Strategic20 triple | Binary-Immediate | BUY→SELL | 5009 | 4957 | 4531 / 4499 | 5.0 | 5.0 | 32.04% |
| Strategic20 triple | Binary-Immediate | SELL→BUY | 3780 | 2048 | 1824 / 1421 | 4.0 | 4.0 | 33.66% |
| Strategic60 single | Binary-Hysteresis | BUY→SELL | 3327 | 3322 | 3207 / 3180 | 5.0 | 15.0 | 48.76% |
| Strategic60 single | Binary-Hysteresis | SELL→BUY | 0 | 0 | 0 / 0 | — | — | — |
| Strategic60 single | Binary-Immediate | BUY→SELL | 2868 | 2854 | 2537 / 2517 | 5.0 | 10.0 | 37.01% |
| Strategic60 single | Binary-Immediate | SELL→BUY | 0 | 0 | 0 / 0 | — | — | — |
| Strategic60 double | Binary-Hysteresis | BUY→SELL | 3373 | 3362 | 3320 / 3191 | 10.0 | 15.0 | 68.17% |
| Strategic60 double | Binary-Hysteresis | SELL→BUY | 456 | 421 | 197 / 155 | 5.0 | 10.0 | 32.24% |
| Strategic60 double | Binary-Immediate | BUY→SELL | 3126 | 3104 | 2964 / 2929 | 10.0 | 10.0 | 54.32% |
| Strategic60 double | Binary-Immediate | SELL→BUY | 132 | 125 | 90 / 82 | 5.0 | 5.0 | 24.68% |
| Strategic60 triple | Binary-Hysteresis | BUY→SELL | 3802 | 3771 | 3677 / 3308 | 10.0 | 15.0 | 72.75% |
| Strategic60 triple | Binary-Hysteresis | SELL→BUY | 893 | 814 | 344 / 253 | 4.0 | 9.0 | 30.48% |
| Strategic60 triple | Binary-Immediate | BUY→SELL | 3457 | 3402 | 3269 / 3196 | 10.0 | 10.0 | 59.20% |
| Strategic60 triple | Binary-Immediate | SELL→BUY | 386 | 338 | 237 / 209 | 4.0 | 4.0 | 27.92% |

Eligibility requires that a different specialist be needed at the executed event and that one later observation for immediate confirmation or two for hysteresis exist before the next reversal or closure. The linked adaptation table also supplies a common two-observation denominator. A confirmation within a short observed window can reflect a pending nomination from before the event, and this is recorded separately where applicable. Delays condition on observed nominations or successful activation, and case mixes can differ. [post_reversal_adaptation.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/routing/analysis_b12b61ac268c4d5199c4e24544d7e9ab/post_reversal_adaptation.csv) · [Actual Binary reversal ledger](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/routing/analysis_b12b61ac268c4d5199c4e24544d7e9ab/executed_reversal_ledger.csv.gz)

## Reward, fills and remaining inventory

| Condition | Policy | Sample SD | BUY N / mean | SELL N / mean | Mean completion s | Horizon liquidations | Passive fill share | Worst 5% reward |
|---|---|---|---|---|---|---|---|---|
| Strategic20 single | G | 0.79203 | 5030 / -0.13868 | 4970 / -0.70519 | 76.69 | 1287 | 10.97% | -1.98400 |
| Strategic20 single | Hybrid-5s | 0.78246 | 5030 / -0.19699 | 4970 / -0.70839 | 80.53 | 1666 | 15.34% | -2.04060 |
| Strategic20 single | Binary-Hysteresis | 0.83800 | 5030 / 0.24061 | 4970 / -0.66885 | 71.14 | 834 | 18.25% | -1.63920 |
| Strategic20 single | Binary-Immediate | 0.89400 | 5030 / 0.37495 | 4970 / -0.63517 | 65.02 | 637 | 17.93% | -1.46150 |
| Strategic20 single | Oracle-Hysteresis | 0.92828 | 5030 / 0.83378 | 4970 / -0.54351 | 74.71 | 908 | 19.12% | -1.26920 |
| Strategic20 single | Oracle-Immediate | 0.99194 | 5030 / 1.03229 | 4970 / -0.54352 | 74.15 | 847 | 19.56% | -1.22880 |
| Strategic20 double | G | 0.73527 | 4948 / -0.39530 | 5052 / -0.70156 | 61.56 | 1137 | 10.99% | -2.08120 |
| Strategic20 double | Hybrid-5s | 0.75482 | 4948 / -0.41290 | 5052 / -0.71143 | 65.50 | 1228 | 15.67% | -2.12920 |
| Strategic20 double | Binary-Hysteresis | 0.63761 | 4948 / -0.24181 | 5052 / -0.66646 | 55.89 | 509 | 18.18% | -1.77920 |
| Strategic20 double | Binary-Immediate | 0.64563 | 4948 / -0.01357 | 5052 / -0.63035 | 50.77 | 358 | 17.66% | -1.47630 |
| Strategic20 double | Oracle-Hysteresis | 0.65965 | 4948 / 0.10268 | 5052 / -0.53702 | 56.82 | 414 | 18.94% | -1.44020 |
| Strategic20 double | Oracle-Immediate | 0.70673 | 4948 / 0.31848 | 5052 / -0.53716 | 55.96 | 403 | 19.27% | -1.32190 |
| Strategic20 triple | G | 0.62562 | 5010 / -0.76375 | 4990 / -0.69958 | 55.30 | 549 | 11.74% | -2.19740 |
| Strategic20 triple | Hybrid-5s | 0.63861 | 5010 / -0.85515 | 4990 / -0.68795 | 59.34 | 689 | 16.66% | -2.27130 |
| Strategic20 triple | Binary-Hysteresis | 0.54959 | 5010 / -0.53133 | 4990 / -0.64741 | 48.87 | 176 | 18.38% | -1.84600 |
| Strategic20 triple | Binary-Immediate | 0.53897 | 5010 / -0.27011 | 4990 / -0.62516 | 43.58 | 94 | 17.51% | -1.55120 |
| Strategic20 triple | Oracle-Hysteresis | 0.56081 | 5010 / -0.29061 | 4990 / -0.53332 | 47.91 | 106 | 18.77% | -1.62810 |
| Strategic20 triple | Oracle-Immediate | 0.57547 | 5010 / -0.06367 | 4990 / -0.53382 | 47.13 | 95 | 18.95% | -1.42970 |
| Strategic60 single | G | 1.11809 | 4999 / 0.02396 | 5001 / -1.69062 | 62.55 | 501 | 23.19% | -2.60323 |
| Strategic60 single | Hybrid-5s | 1.03725 | 4999 / -0.36390 | 5001 / -1.70465 | 63.34 | 658 | 18.70% | -2.68670 |
| Strategic60 single | Binary-Hysteresis | 1.01583 | 4999 / -0.70406 | 5001 / -1.69005 | 46.66 | 326 | 11.41% | -2.75430 |
| Strategic60 single | Binary-Immediate | 1.02028 | 4999 / -0.69626 | 5001 / -1.67389 | 41.44 | 208 | 9.21% | -2.71513 |
| Strategic60 single | Oracle-Hysteresis | 1.06051 | 4999 / 0.05224 | 5001 / -1.60721 | 60.08 | 405 | 16.64% | -2.38157 |
| Strategic60 single | Oracle-Immediate | 1.08336 | 4999 / 0.15049 | 5001 / -1.60721 | 58.06 | 361 | 15.89% | -2.36940 |
| Strategic60 double | G | 0.78203 | 4963 / -1.02709 | 5037 / -1.68067 | 48.31 | 481 | 12.20% | -2.74713 |
| Strategic60 double | Hybrid-5s | 0.78421 | 4963 / -1.28103 | 5037 / -1.69139 | 49.19 | 592 | 10.08% | -2.97227 |
| Strategic60 double | Binary-Hysteresis | 0.66638 | 4963 / -1.49486 | 5037 / -1.67938 | 33.63 | 96 | 3.96% | -2.91390 |
| Strategic60 double | Binary-Immediate | 0.67098 | 4963 / -1.35001 | 5037 / -1.66342 | 28.99 | 17 | 2.73% | -2.78000 |
| Strategic60 double | Oracle-Hysteresis | 0.67284 | 4963 / -1.02978 | 5037 / -1.59786 | 38.38 | 18 | 4.58% | -2.57337 |
| Strategic60 double | Oracle-Immediate | 0.69521 | 4963 / -0.85109 | 5037 / -1.59788 | 35.79 | 12 | 4.10% | -2.46423 |
| Strategic60 triple | G | 0.65479 | 5015 / -1.52877 | 4985 / -1.67118 | 40.06 | 76 | 7.32% | -2.96837 |
| Strategic60 triple | Hybrid-5s | 0.66515 | 5015 / -1.70220 | 4985 / -1.67899 | 43.05 | 155 | 6.77% | -3.14117 |
| Strategic60 triple | Binary-Hysteresis | 0.59703 | 5015 / -1.83259 | 4985 / -1.66757 | 29.02 | 45 | 2.50% | -3.10413 |
| Strategic60 triple | Binary-Immediate | 0.57096 | 5015 / -1.68739 | 4985 / -1.65785 | 24.53 | 7 | 1.40% | -2.91507 |
| Strategic60 triple | Oracle-Hysteresis | 0.56691 | 5015 / -1.52888 | 4985 / -1.59606 | 29.84 | 0 | 1.94% | -2.80543 |
| Strategic60 triple | Oracle-Immediate | 0.56046 | 5015 / -1.33028 | 4985 / -1.59606 | 27.12 | 0 | 1.65% | -2.62060 |

| Condition | Policy | Paired remaining lots − G at 5 s | At 5 s settled reward − G | Paired remaining lots − G at 15 s | Paired remaining lots − G at 75 s | Native liquidation lots |
|---|---|---|---|---|---|---|
| Strategic20 single | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic20 single | Hybrid-5s | -0.016 | -0.00091 | 0.871 | 0.473 | — |
| Strategic20 single | Binary-Hysteresis | -2.492 | -0.09573 | -1.006 | -1.729 | 1660 |
| Strategic20 single | Binary-Immediate | -2.492 | -0.09573 | -2.162 | -3.953 | 1100 |
| Strategic20 single | Oracle-Hysteresis | -2.721 | -0.08753 | 0.285 | 1.195 | — |
| Strategic20 single | Oracle-Immediate | -2.721 | -0.08753 | 0.285 | 1.195 | — |
| Strategic20 double | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic20 double | Hybrid-5s | -0.013 | -0.00131 | 0.940 | 0.788 | — |
| Strategic20 double | Binary-Hysteresis | -2.376 | -0.08950 | -0.887 | -2.329 | 1773 |
| Strategic20 double | Binary-Immediate | -2.376 | -0.08950 | -1.995 | -3.395 | 534 |
| Strategic20 double | Oracle-Hysteresis | -2.777 | -0.08637 | 0.285 | -2.896 | — |
| Strategic20 double | Oracle-Immediate | -2.777 | -0.08637 | 0.285 | -3.043 | — |
| Strategic20 triple | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic20 triple | Hybrid-5s | -0.013 | -0.00117 | 0.935 | 0.480 | — |
| Strategic20 triple | Binary-Hysteresis | -2.489 | -0.09702 | -0.950 | -1.036 | 354 |
| Strategic20 triple | Binary-Immediate | -2.489 | -0.09702 | -2.091 | -1.409 | 126 |
| Strategic20 triple | Oracle-Hysteresis | -2.942 | -0.09407 | 0.287 | -1.331 | — |
| Strategic20 triple | Oracle-Immediate | -2.942 | -0.09407 | 0.287 | -1.348 | — |
| Strategic60 single | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic60 single | Hybrid-5s | -4.508 | -0.16745 | -0.205 | 3.069 | — |
| Strategic60 single | Binary-Hysteresis | -15.791 | -0.54908 | -8.048 | -1.084 | 1959 |
| Strategic60 single | Binary-Immediate | -15.791 | -0.54908 | -9.644 | -3.909 | 931 |
| Strategic60 single | Oracle-Hysteresis | -13.645 | -0.43574 | -1.022 | 6.120 | — |
| Strategic60 single | Oracle-Immediate | -13.645 | -0.43574 | -1.022 | 6.120 | — |
| Strategic60 double | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic60 double | Hybrid-5s | -4.526 | -0.16778 | -0.046 | 1.649 | — |
| Strategic60 double | Binary-Hysteresis | -15.544 | -0.53697 | -7.736 | -5.744 | 1145 |
| Strategic60 double | Binary-Immediate | -15.544 | -0.53697 | -9.426 | -8.513 | 136 |
| Strategic60 double | Oracle-Hysteresis | -13.566 | -0.43261 | -1.053 | -8.445 | — |
| Strategic60 double | Oracle-Immediate | -13.566 | -0.43261 | -1.053 | -8.807 | — |
| Strategic60 triple | G | 0.000 | 0.00000 | 0.000 | 0.000 | — |
| Strategic60 triple | Hybrid-5s | -4.354 | -0.16178 | -0.020 | 1.490 | — |
| Strategic60 triple | Binary-Hysteresis | -16.194 | -0.56076 | -8.193 | -1.819 | 358 |
| Strategic60 triple | Binary-Immediate | -16.194 | -0.56076 | -9.809 | -3.003 | 65 |
| Strategic60 triple | Oracle-Hysteresis | -13.634 | -0.43150 | -0.949 | -3.116 | — |
| Strategic60 triple | Oracle-Immediate | -13.634 | -0.43150 | -0.949 | -3.144 | — |

The time profile includes every matched seed, with zero remaining lots only after verified completion. Each policy filled its initial inventory through the native engine. Historical controls retain settled interval quantities, completion time and the horizon liquidation indicator. The historical archives do not contain individual matched prices or exact liquidation quantities. The new Binary tapes contain native matched leg price, quantity, liquidity and timestamp. The fill legs reconcile to every new interval reward and the terminal inventory and passive fill share. [reward_inventory_diagnostics.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/statistics/analysis_b12b61ac268c4d5199c4e24544d7e9ab/reward_inventory_diagnostics.csv) · [reward_by_initial_regime.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/statistics/analysis_b12b61ac268c4d5199c4e24544d7e9ab/reward_by_initial_regime.csv)

## Answers and research interpretation

1. **Does binary nomination improve Hybrid-5s with confirmation held fixed?** Above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple. It changes both the set of permissible nominees and the threshold boundaries.
2. **Does immediate activation improve Binary routing outcomes?** Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. The independently published Oracle comparison favored immediate activation in all six conditions. Under imperfect predictions, the Binary comparison also includes any extra incorrect or repeated switches caused by acting on those predictions immediately.
3. **Can either Binary policy beat G?** Binary-Immediate above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple. Binary-Hysteresis above zero in Strategic20 single, Strategic20 double, Strategic20 triple. Below zero in Strategic60 single, Strategic60 double, Strategic60 triple.
4. **How far are the policies from their Oracle controls?** Oracle-Immediate minus Binary-Immediate. Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. Oracle-Hysteresis minus Binary-Hysteresis. Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple. The mean gaps and simultaneous intervals are in C3 and C4.
5. **Does regime information remain a limitation?** C3 and C4 hold binary expert mapping and the respective confirmation rule fixed and substitute exact contemporaneous information. A supported Oracle advantage identifies an information limitation of the complete policy under those rules. The aggregate gap can include execution feedback and differing reversal exposure.
6. **Do BUY→SELL errors account for most wrong-specialist time?** They account for a majority in 10 of the 12 Binary policy-by-condition observations. The table separates wrong time after an executed BUY→SELL from the broader SELL error rate. Actual realized exposure, particularly early closure, changes those denominators.
7. **Why do the inventories differ?** The evidence below compares regime recognition, exposure and early execution by inventory. Inventory size, policy training and the resulting market paths all differ. The study identifies whole-policy differences within a matched condition.
8. **What is the strongest supported next intervention?** Investigate the bottleneck separately by inventory and scenario. Compare the nomination, confirmation and regime-information contrasts before choosing the next independent test.

Strategic20 Binary-Immediate − G by schedule (single 0.29315 [0.26779, 0.31852] · double 0.22485 [0.20542, 0.24429] · triple 0.28445 [0.26792, 0.30098]). In the triple-reversal cell, Binary-Immediate predicted BUY on 14.38% of Temporal decisions during SELL. The Binary-Hysteresis median confirmed BUY→SELL delay in that cell was 14.0 seconds.

Strategic60 Binary-Immediate − G by schedule (single -0.35167 [-0.38209, -0.32125] · double -0.15157 [-0.17276, -0.13039] · triple -0.07290 [-0.08906, -0.05675]). In the triple-reversal cell, Binary-Immediate predicted BUY on 28.13% of Temporal decisions during SELL. The Binary-Hysteresis median confirmed BUY→SELL delay in that cell was 15.0 seconds.

## Reproducibility and archive schema

The preflight reproduced all six previously reported Oracle−G and Hybrid−G contrasts from the archives. All 15 semantic tests passed, including the exact 0.5 tie rule, label-independent inputs and confirmation resets. 24 Binary trajectories matched across one and eight native workers, including actions, routes, fills, timing and reward. 24 diagnostic archived control replays matched their traces. Smoke and replay episodes are accounted for separately.

The 474 immutable NPZ partitions each store matched episode rows, decision rows, original float32 observations, explicit actual Strategic reversals, a routing array with predicted BUY and confirmed switch flags, exact fill prices and quantities, and the per-episode native reference bid. A fill identifies a local episode and decision index. Active legs use mode 0, passive legs use mode 1, and native terminal liquidation legs have their own flag. The Binary archive contains 1,163,627 decisions and 1,406,293 priced native fill legs. The analysis verifies each step against native position and reward accounting. The full baseline inventory preserved 46,378 protected hashes. The scoped Git audit verified 963 metadata paths. [binary_episode_results.csv](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/episodes/analysis_b12b61ac268c4d5199c4e24544d7e9ab/binary_episode_results.csv) · [Exact storage schema](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/manifests/archive_schema.json) · [Preflight evidence](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/manifests/binary_preflight.json) · [Integrity evidence](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/manifests/integrity_audit.json) · [Completion receipt](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/complete.json)

## Figures

- [Binary vs g](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/figures/analysis_b12b61ac268c4d5199c4e24544d7e9ab_render2/01_binary_vs_g.png)
- [Routing interventions](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/figures/analysis_b12b61ac268c4d5199c4e24544d7e9ab_render2/02_routing_interventions.png)
- [Sell routing errors](D:/RegimeMoE-Exec/RLTE/regime_market_runs/dynamic_5s_binary_router_ablation_10k_v1/figures/analysis_b12b61ac268c4d5199c4e24544d7e9ab_render2/03_sell_routing_errors.png)
