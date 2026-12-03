# Final Dynamic RegimeMoE benchmark

## Absolute native reward

The report covers all 300,000 new native episodes. Each policy row uses 10,000 matched initialization seeds. The unit is native price ticks per initial parent-order lot. Larger values are better and the intervals here are marginal whole-seed 95% intervals.

| Inventory | Scenario | Policy | Mean absolute reward | Sample SD | Median | Marginal 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | S1 | G15 | −0.9377 | 0.7861 | −0.8000 | [−0.9530, −0.9222] |
| 20 | S1 | F15 | −1.5374 | 0.8769 | −1.5500 | [−1.5547, −1.5202] |
| 20 | S1 | A15 | −0.4265 | 0.4831 | −0.4500 | [−0.4361, −0.4170] |
| 20 | S1 | DualClock MoE | −0.2348 | 0.8060 | −0.3500 | [−0.2507, −0.2189] |
| 20 | S1 | Oracle15 | −0.0986 | 0.8213 | −0.3000 | [−0.1149, −0.0823] |
| 20 | S4 | G15 | −1.1163 | 0.7737 | −0.9500 | [−1.1315, −1.1010] |
| 20 | S4 | F15 | −1.2151 | 0.9200 | −1.1500 | [−1.2330, −1.1971] |
| 20 | S4 | A15 | −0.4926 | 0.4201 | −0.5000 | [−0.5007, −0.4844] |
| 20 | S4 | DualClock MoE | −0.5721 | 0.6115 | −0.5500 | [−0.5841, −0.5602] |
| 20 | S4 | Oracle15 | −0.4809 | 0.5818 | −0.5000 | [−0.4923, −0.4694] |
| 20 | S5 | G15 | −0.9849 | 0.7147 | −0.8500 | [−0.9989, −0.9708] |
| 20 | S5 | F15 | −1.1918 | 0.8850 | −1.1500 | [−1.2092, −1.1746] |
| 20 | S5 | A15 | −0.4536 | 0.4246 | −0.4500 | [−0.4619, −0.4453] |
| 20 | S5 | DualClock MoE | −0.5047 | 0.6049 | −0.5000 | [−0.5166, −0.4928] |
| 20 | S5 | Oracle15 | −0.4152 | 0.5977 | −0.4500 | [−0.4268, −0.4035] |
| 60 | S1 | G15 | −1.6101 | 0.7939 | −1.6333 | [−1.6257, −1.5946] |
| 60 | S1 | F15 | −2.1037 | 0.7730 | −2.1000 | [−2.1185, −2.0885] |
| 60 | S1 | A15 | −1.5929 | 0.5205 | −1.5833 | [−1.6031, −1.5824] |
| 60 | S1 | DualClock MoE | −1.2651 | 0.8462 | −1.4000 | [−1.2816, −1.2485] |
| 60 | S1 | Oracle15 | −1.0902 | 0.8427 | −1.2833 | [−1.1070, −1.0733] |
| 60 | S4 | G15 | −2.0508 | 0.7530 | −1.9667 | [−2.0657, −2.0361] |
| 60 | S4 | F15 | −2.1804 | 0.9468 | −2.1500 | [−2.1989, −2.1617] |
| 60 | S4 | A15 | −1.6660 | 0.4395 | −1.6333 | [−1.6747, −1.6573] |
| 60 | S4 | DualClock MoE | −1.7443 | 0.6865 | −1.6333 | [−1.7576, −1.7309] |
| 60 | S4 | Oracle15 | −1.5497 | 0.5852 | −1.5333 | [−1.5610, −1.5379] |
| 60 | S5 | G15 | −1.8428 | 0.7240 | −1.7833 | [−1.8569, −1.8285] |
| 60 | S5 | F15 | −1.9971 | 0.7671 | −1.9833 | [−2.0118, −1.9820] |
| 60 | S5 | A15 | −1.6553 | 0.4484 | −1.6167 | [−1.6641, −1.6464] |
| 60 | S5 | DualClock MoE | −1.7105 | 0.6626 | −1.6167 | [−1.7235, −1.6975] |
| 60 | S5 | Oracle15 | −1.5404 | 0.5929 | −1.5333 | [−1.5520, −1.5285] |

## Primary paired reward differences

The preregistered family contains 30 contrasts and uses 20,000 whole-seed bootstrap draws. Each draw reuses the same selected seed multiplicities across policies, all reversal scenarios and both inventory sizes. The simultaneous intervals use the centered maximum absolute standardized statistic across the family. W/L/T classify exact paired native reward signs. An interval spanning zero is inconclusive.

| Inventory | Scenario | Paired contrast | Mean [simultaneous 95% CI] | Paired SD | Win / loss / tie rate | Seeds | Adjusted conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | S1 | DualClock MoE − G15 | +0.7030 [+0.6763, +0.7296] | 0.8777 | 79.12% / 13.79% / 7.09% | 10000 | Supported superiority |
| 20 | S1 | DualClock MoE − F15 | +1.3027 [+1.2721, +1.3332] | 1.0074 | 92.45% / 5.92% / 1.63% | 10000 | Supported superiority |
| 20 | S1 | DualClock MoE − A15 | +0.1918 [+0.1721, +0.2115] | 0.6497 | 34.64% / 22.23% / 43.13% | 10000 | Supported superiority |
| 20 | S1 | Oracle15 − DualClock MoE | +0.1362 [+0.1215, +0.1509] | 0.4845 | 31.11% / 12.12% / 56.77% | 10000 | Supported superiority |
| 20 | S1 | Oracle15 − G15 | +0.8392 [+0.8122, +0.8661] | 0.8875 | 84.39% / 9.26% / 6.35% | 10000 | Supported superiority |
| 20 | S4 | DualClock MoE − G15 | +0.5442 [+0.5227, +0.5656] | 0.7063 | 78.67% / 14.00% / 7.33% | 10000 | Supported superiority |
| 20 | S4 | DualClock MoE − F15 | +0.6430 [+0.6172, +0.6688] | 0.8499 | 77.67% / 19.62% / 2.71% | 10000 | Supported superiority |
| 20 | S4 | DualClock MoE − A15 | −0.0795 [−0.0939, −0.0651] | 0.4752 | 21.89% / 35.75% / 42.36% | 10000 | Supported lower reward |
| 20 | S4 | Oracle15 − DualClock MoE | +0.0912 [+0.0799, +0.1026] | 0.3742 | 29.83% / 12.15% / 58.02% | 10000 | Supported superiority |
| 20 | S4 | Oracle15 − G15 | +0.6354 [+0.6138, +0.6570] | 0.7102 | 83.25% / 10.18% / 6.57% | 10000 | Supported superiority |
| 20 | S5 | DualClock MoE − G15 | +0.4802 [+0.4604, +0.5000] | 0.6528 | 77.41% / 14.96% / 7.63% | 10000 | Supported superiority |
| 20 | S5 | DualClock MoE − F15 | +0.6871 [+0.6605, +0.7138] | 0.8771 | 79.51% / 17.94% / 2.55% | 10000 | Supported superiority |
| 20 | S5 | DualClock MoE − A15 | −0.0511 [−0.0649, −0.0372] | 0.4571 | 23.08% / 34.45% / 42.47% | 10000 | Supported lower reward |
| 20 | S5 | Oracle15 − DualClock MoE | +0.0895 [+0.0788, +0.1002] | 0.3527 | 29.84% / 11.35% / 58.81% | 10000 | Supported superiority |
| 20 | S5 | Oracle15 − G15 | +0.5697 [+0.5496, +0.5898] | 0.6608 | 82.30% / 10.89% / 6.81% | 10000 | Supported superiority |
| 60 | S1 | DualClock MoE − G15 | +0.3450 [+0.3206, +0.3693] | 0.8022 | 66.31% / 25.35% / 8.34% | 10000 | Supported superiority |
| 60 | S1 | DualClock MoE − F15 | +0.8385 [+0.8143, +0.8628] | 0.7996 | 89.11% / 8.54% / 2.35% | 10000 | Supported superiority |
| 60 | S1 | DualClock MoE − A15 | +0.3277 [+0.3033, +0.3522] | 0.8047 | 38.55% / 14.68% / 46.77% | 10000 | Supported superiority |
| 60 | S1 | Oracle15 − DualClock MoE | +0.1750 [+0.1597, +0.1903] | 0.5045 | 24.71% / 8.24% / 67.05% | 10000 | Supported superiority |
| 60 | S1 | Oracle15 − G15 | +0.5200 [+0.4976, +0.5423] | 0.7349 | 74.27% / 17.85% / 7.88% | 10000 | Supported superiority |
| 60 | S4 | DualClock MoE − G15 | +0.3066 [+0.2871, +0.3260] | 0.6399 | 66.06% / 25.28% / 8.66% | 10000 | Supported superiority |
| 60 | S4 | DualClock MoE − F15 | +0.4362 [+0.4105, +0.4618] | 0.8456 | 75.39% / 22.11% / 2.50% | 10000 | Supported superiority |
| 60 | S4 | DualClock MoE − A15 | −0.0783 [−0.0951, −0.0615] | 0.5521 | 22.96% / 30.52% / 46.52% | 10000 | Supported lower reward |
| 60 | S4 | Oracle15 − DualClock MoE | +0.1946 [+0.1808, +0.2083] | 0.4528 | 29.47% / 6.99% / 63.54% | 10000 | Supported superiority |
| 60 | S4 | Oracle15 − G15 | +0.5011 [+0.4809, +0.5213] | 0.6653 | 76.26% / 15.84% / 7.90% | 10000 | Supported superiority |
| 60 | S5 | DualClock MoE − G15 | +0.1323 [+0.1149, +0.1496] | 0.5718 | 58.79% / 32.60% / 8.61% | 10000 | Supported superiority |
| 60 | S5 | DualClock MoE − F15 | +0.2866 [+0.2660, +0.3071] | 0.6757 | 69.05% / 28.63% / 2.32% | 10000 | Supported superiority |
| 60 | S5 | DualClock MoE − A15 | −0.0552 [−0.0714, −0.0391] | 0.5321 | 23.70% / 29.61% / 46.69% | 10000 | Supported lower reward |
| 60 | S5 | Oracle15 − DualClock MoE | +0.1701 [+0.1573, +0.1830] | 0.4231 | 28.79% / 7.90% / 63.31% | 10000 | Supported superiority |
| 60 | S5 | Oracle15 − G15 | +0.3024 [+0.2856, +0.3192] | 0.5533 | 69.42% / 22.53% / 8.05% | 10000 | Supported superiority |

## Confirmatory answers

**Q1. DualClock versus G15 in Strategic20.** Yes, the simultaneous interval is above zero in all three scenarios. **S1** +0.7030 [+0.6763, +0.7296]. Supported superiority. **S4** +0.5442 [+0.5227, +0.5656]. Supported superiority. **S5** +0.4802 [+0.4604, +0.5000]. Supported superiority.

**Q2. DualClock versus G15 in Strategic60.** Yes, the simultaneous interval is above zero in all three scenarios. **S1** +0.3450 [+0.3206, +0.3693]. Supported superiority. **S4** +0.3066 [+0.2871, +0.3260]. Supported superiority. **S5** +0.1323 [+0.1149, +0.1496]. Supported superiority.

**Q3. DualClock versus fixed specialists.** Superiority is supported against F15 in 6/6 cells and against A15 in 2/6 cells. The paired table identifies the conditions where either comparison is negative or inconclusive.

**Q4. Oracle15 gap.** Oracle15 − DualClock ranges from +0.0895 to +0.1946. Oracle15 has supported superiority over DualClock in 6/6 cells. Its input is privileged current regime information at native boundaries, so the result is a perfect-current-regime control within the tested F/A mapping.

**Q5. Independent confirmation of the pilot.** The final cohort confirms DualClock's gain over G15 in 6/6 cells. The pilot estimates below use their original 256 seeds. The final simultaneous intervals use the fresh 10,000 seeds only.

| Inventory | Scenario | Pilot DualClock − G15 | Final DualClock − G15 | Final simultaneous 95% CI | Confirmed superiority? |
| --- | --- | --- | --- | --- | --- |
| 20 | S1 | +0.6789 | +0.7030 | [+0.6763, +0.7296] | Yes |
| 20 | S4 | +0.5035 | +0.5442 | [+0.5227, +0.5656] | Yes |
| 20 | S5 | +0.4535 | +0.4802 | [+0.4604, +0.5000] | Yes |
| 60 | S1 | +0.3788 | +0.3450 | [+0.3206, +0.3693] | Yes |
| 60 | S4 | +0.2669 | +0.3066 | [+0.2871, +0.3260] | Yes |
| 60 | S5 | +0.1158 | +0.1323 | [+0.1149, +0.1496] | Yes |

**Q6. Consistency across reversal schedules.** Strategic20 spans +0.4802 in S5 to +0.7030 in S1. Strategic60 spans +0.1323 in S5 to +0.3450 in S1. These estimates compare the three registered schedules with matched seeds and naturally varying reversal exposure. Schedule, reversal count, duration and remaining inventory can interact.

**Q7. Supported specialization and adaptation.** DualClock beats both fixed specialists within 2 cells. Evidence for adaptation beyond fixed specialization is supported in Strategic20 S1, Strategic60 S1. The routing tables document recognition at observed regime changes and the active specialist at each native action. Oracle-relative gaps and routing error rates describe outcomes under the tested policies. They do not isolate the reward effect of any individual switch.

Earlier experiments found better absolute reward under 5s execution. This benchmark holds native expert execution at 15s to compare regime-aware routing consistently with the stationary experiments. The confirmatory conclusion applies to these three selected schedules, these two inventories and the frozen inputs. It does not generalize to untested schedules or rank execution clocks globally.

## Execution and lower-tail diagnostics

| Inventory | Scenario | Policy | Natural completion | Median / mean completion (s) | Mean filled lots | Mean terminal liquidation lots | Average native fill price | Reward q05 | Mean of lowest 5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | S1 | G15 | 59.73% | 114.15 / 98.61 | 20.00 | 3.400 | 998.985 | −2.3500 | −2.6768 |
| 20 | S1 | F15 | 44.93% | 150.00 / 115.99 | 20.00 | 8.470 | 998.386 | −2.9000 | −3.2202 |
| 20 | S1 | A15 | 81.88% | 59.00 / 75.45 | 20.00 | 0.505 | 999.497 | −1.1500 | −1.3612 |
| 20 | S1 | DualClock MoE | 76.19% | 80.61 / 86.21 | 20.00 | 0.761 | 999.688 | −1.4000 | −1.8243 |
| 20 | S1 | Oracle15 | 75.01% | 104.74 / 89.84 | 20.00 | 0.798 | 999.825 | −1.1525 | −1.4458 |
| 20 | S4 | G15 | 84.78% | 92.86 / 85.19 | 20.00 | 0.807 | 998.807 | −2.5500 | −2.8083 |
| 20 | S4 | F15 | 47.11% | 150.00 / 119.34 | 20.00 | 7.268 | 998.708 | −2.8000 | −3.1442 |
| 20 | S4 | A15 | 98.12% | 45.00 / 58.34 | 20.00 | 0.022 | 999.431 | −1.2000 | −1.3884 |
| 20 | S4 | DualClock MoE | 96.29% | 57.00 / 67.08 | 20.00 | 0.070 | 999.351 | −1.7000 | −2.0684 |
| 20 | S4 | Oracle15 | 96.06% | 65.54 / 69.37 | 20.00 | 0.053 | 999.442 | −1.4500 | −1.7945 |
| 20 | S5 | G15 | 68.32% | 83.78 / 89.16 | 20.00 | 2.816 | 998.938 | −2.3000 | −2.5956 |
| 20 | S5 | F15 | 40.23% | 150.00 / 120.78 | 20.00 | 9.244 | 998.731 | −2.7000 | −2.9715 |
| 20 | S5 | A15 | 94.00% | 45.00 / 57.18 | 20.00 | 0.116 | 999.470 | −1.1500 | −1.3309 |
| 20 | S5 | DualClock MoE | 91.39% | 57.00 / 65.30 | 20.00 | 0.227 | 999.419 | −1.6000 | −1.9131 |
| 20 | S5 | Oracle15 | 92.79% | 65.54 / 66.35 | 20.00 | 0.146 | 999.508 | −1.3500 | −1.7016 |
| 60 | S1 | G15 | 70.75% | 96.17 / 84.43 | 60.00 | 7.199 | 998.313 | −2.8500 | −3.1279 |
| 60 | S1 | F15 | 59.57% | 120.00 / 98.12 | 60.00 | 11.983 | 997.820 | −3.3333 | −3.6334 |
| 60 | S1 | A15 | 97.45% | 18.54 / 33.34 | 60.00 | 0.100 | 998.330 | −2.4000 | −2.5680 |
| 60 | S1 | DualClock MoE | 92.90% | 33.47 / 64.63 | 60.00 | 0.717 | 998.658 | −2.5000 | −2.8750 |
| 60 | S1 | Oracle15 | 94.18% | 105.00 / 67.80 | 60.00 | 0.313 | 998.833 | −2.2333 | −2.4650 |
| 60 | S4 | G15 | 93.92% | 75.00 / 66.35 | 60.00 | 0.878 | 997.872 | −3.3508 | −3.6135 |
| 60 | S4 | F15 | 73.61% | 105.00 / 97.15 | 60.00 | 5.233 | 997.743 | −3.7000 | −3.9689 |
| 60 | S4 | A15 | 99.64% | 18.54 / 34.67 | 60.00 | 0.005 | 998.257 | −2.4333 | −2.5986 |
| 60 | S4 | DualClock MoE | 99.46% | 33.47 / 45.87 | 60.00 | 0.076 | 998.179 | −3.0500 | −3.4164 |
| 60 | S4 | Oracle15 | 99.71% | 60.00 / 44.27 | 60.00 | 0.003 | 998.374 | −2.5167 | −2.8478 |
| 60 | S5 | G15 | 76.96% | 75.00 / 76.67 | 60.00 | 4.486 | 998.080 | −3.0833 | −3.3496 |
| 60 | S5 | F15 | 55.59% | 123.45 / 105.83 | 60.00 | 12.210 | 997.926 | −3.2500 | −3.5517 |
| 60 | S5 | A15 | 99.03% | 18.54 / 34.81 | 60.00 | 0.016 | 998.268 | −2.4167 | −2.5929 |
| 60 | S5 | DualClock MoE | 96.90% | 33.47 / 48.14 | 60.00 | 0.315 | 998.213 | −2.9667 | −3.2787 |
| 60 | S5 | Oracle15 | 98.66% | 60.00 / 45.28 | 60.00 | 0.026 | 998.383 | −2.5167 | −2.8403 |

Prices are quantity-weighted actual native execution prices. Terminal liquidation is part of the original native reward and its lot quantities are shown averaged over all 10,000 matched seeds. The worst 5% uses exactly 500 outcomes in each cell/policy.

## DualClock recognition and actual reversal exposure

| Inventory | Scenario | Static reset accuracy | Temporal later accuracy / AUC | Temporal BUY / SELL recall | Post-reversal accuracy | First boundary accuracy | Scheduled / executed / observed turns | All correct / wrong activations | Switches | Mean lots on a wrong later route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | S1 | 92.41% | 84.42% / 0.9437 | 92.17% / 77.77% | 75.41% | 72.74% | 10000 / 5319 / 4728 | 85.71% / 14.29% | 13609 | 9.52 |
| 20 | S4 | 92.41% | 80.29% / 0.9194 | 87.74% / 76.71% | 75.83% | 67.26% | 20000 / 9349 / 6968 | 82.71% / 17.29% | 13086 | 9.23 |
| 20 | S5 | 92.41% | 80.13% / 0.9150 | 88.72% / 74.88% | 75.25% | 70.19% | 30000 / 12975 / 9224 | 82.65% / 17.35% | 13349 | 9.39 |
| 60 | S1 | 92.44% | 89.28% / 0.9567 | 96.86% / 79.77% | 75.93% | 67.02% | 10000 / 4419 / 4387 | 89.89% / 10.11% | 7890 | 37.11 |
| 60 | S4 | 92.44% | 82.28% / 0.9366 | 96.35% / 74.77% | 70.01% | 50.27% | 20000 / 5137 / 5077 | 84.80% / 15.20% | 7532 | 41.59 |
| 60 | S5 | 92.44% | 81.94% / 0.9292 | 95.61% / 73.14% | 70.18% | 56.25% | 30000 / 6842 / 6711 | 84.48% / 15.52% | 8233 | 40.40 |

Temporal metrics exclude the Static reset. These rates use actual observed decisions. An actual StrategicAgent turn can occur without a subsequent active execution boundary. First-boundary accuracy includes only episodes with that valid boundary. At a coincident timestamp, the pre-action label still reflects the regime before the scheduled turn.

| Inventory | Scenario | Oracle15 − G15 | DualClock − G15 | Oracle15 − DualClock | Oracle advantage captured |
| --- | --- | --- | --- | --- | --- |
| 20 | S1 | +0.8392 | +0.7030 | +0.1362 | 83.77% |
| 20 | S4 | +0.6354 | +0.5442 | +0.0912 | 85.64% |
| 20 | S5 | +0.5697 | +0.4802 | +0.0895 | 84.29% |
| 60 | S1 | +0.5200 | +0.3450 | +0.1750 | 66.35% |
| 60 | S4 | +0.5011 | +0.3066 | +0.1946 | 61.17% |
| 60 | S5 | +0.3024 | +0.1323 | +0.1701 | 43.74% |

The captured share is descriptive and is reported only when the simultaneous Oracle15 − G15 lower endpoint is positive. The share is left unclipped.

## Configuration, provenance and reproducibility

All five policies preserve native SELL execution with a 150s horizon, 15s warmup, and up to ten original 15s expert decisions. The original market uses 1-lot market and 2-lot limit StrategicAgent submissions every 3s. The only requested reversals are S1 [75], S4 [36, 111] and S5 [36, 75, 114]. Original background market behavior, book initialization, frozen expert inputs, filled accounts and native reward passed validation. Oracle uses the actual current direction at each execution boundary.

DualClock uses Static-Old on the full 15s reset input. Intermediate 5s observations update the independently verified causal feature history, and Temporal-5s scores that history at native 15s execution boundaries. BUY probability at least 0.5 selects F and a lower value selects A. Existing orders continue operating between execution calls.

The new seed block runs from 4255700000 to 4255709999. Both inventories and all scenarios share the same new initialization identities. Local audit verified disjointness from known populations, including the sealed pilot. Global seed history remains unverified.

Preflight passed 6 isolated tests, 120 one-versus-eight worker replays, 48 exact G15/Oracle15 read-only observer comparisons, and 24 continuous-versus-boundary DualClock checks. The 312 completed smoke episodes are separate. The independent native audit checked 1,665,759 executed decisions and 3,440,062 actual priced fill legs. All supported cells completed, with zero missing or failed main jobs.

All 48,001 pre-existing scientific files retained exact hashes. Model files and memory identities reconcile with the sealed original. Scoped Git provenance passed on RegimeMoE-Execution at 6817a0d55ad1. Native rollout used eight workers and deterministic CUDA expert actions on NVIDIA GeForce RTX 3060.

- [Paper results table](statistics/paper_results_table.csv) and [paired confirmatory estimates](statistics/primary_paired_comparisons.csv)
- [Episode index](episodes/native_episode_summary.csv) and [native archive schema](manifests/archive_schema.json)
- [Routing accuracy](statistics/routing_accuracy.csv), [post-reversal support](statistics/post_reversal_accuracy.csv) and [execution metrics](statistics/execution_metrics.csv)
- [Seed manifest](manifests/seed_manifest.json), [configuration manifest](manifests/configuration_manifest.json) and [frozen model identity](manifests/frozen_model_identity.json)
- [Preflight](manifests/preflight_results.json), [boundary-only equivalence](diagnostics/boundary_only_parity.json) and [integrity audit](manifests/integrity_audit.json)

## Figures for publication

- Absolute mean reward · [Vector SVG](figures/01_absolute_mean_reward.svg) · [PNG preview](figures/01_absolute_mean_reward.png)
- Dualclock vs generalist · [Vector SVG](figures/02_dualclock_vs_generalist.svg) · [PNG preview](figures/02_dualclock_vs_generalist.png)
- Dualclock vs fixed specialists · [Vector SVG](figures/03_dualclock_vs_fixed_specialists.svg) · [PNG preview](figures/03_dualclock_vs_fixed_specialists.png)
- Oracle vs dualclock · [Vector SVG](figures/04_oracle_vs_dualclock.svg) · [PNG preview](figures/04_oracle_vs_dualclock.png)
- Temporal and post reversal accuracy · [Vector SVG](figures/05_temporal_and_post_reversal_accuracy.svg) · [PNG preview](figures/05_temporal_and_post_reversal_accuracy.png)
