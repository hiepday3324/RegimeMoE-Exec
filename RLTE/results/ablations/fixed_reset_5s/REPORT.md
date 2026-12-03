# Dynamic 5s routing with restored Static-Old reset history

## Table A. Independent reset classification

| Inventory | Original Static-5s AUC | Restored Static-Old AUC | Original accuracy | Restored accuracy |
| --- | --- | --- | --- | --- |
| Strategic20 (1,000 seeds) | 0.8153 | 0.9804 | 67.20% | 92.00% |
| Strategic60 (1,000 seeds) | 0.8174 | 0.9842 | 70.00% | 92.70% |

Each inventory uses 1,000 locally audited reset-only diagnostic seeds. The same rows also compare Static-Old with its shortened 5s input. The reward cohort has separate, previously used seeds. [Independent reset metrics](reset_validation/independent_reset_validation.csv)

## Table B. Mean matched native reward

| Condition | G | Hybrid-5s | Hybrid-FixedReset | Binary-Immediate | Binary-Immediate-FixedReset | Oracle-Immediate |
| --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | -0.420235 | -0.451155 | -0.408670 | -0.127080 | 0.017765 | 0.249110 |
| Strategic20 double | -0.550025 | -0.563720 | -0.512430 | -0.325170 | -0.225130 | -0.113790 |
| Strategic20 triple | -0.731730 | -0.771715 | -0.735180 | -0.447280 | -0.372265 | -0.298275 |
| Strategic60 single | -0.833498 | -1.034407 | -1.001738 | -1.185170 | -0.936300 | -0.728537 |
| Strategic60 double | -1.356302 | -1.487727 | -1.477232 | -1.507875 | -1.382260 | -1.227247 |
| Strategic60 triple | -1.599760 | -1.690627 | -1.683562 | -1.672663 | -1.605783 | -1.462770 |

All six cells use 10,000 matched seeds. The two FixedReset policies contribute exactly 120,000 new native episodes. G, Hybrid-5s, Binary-Immediate and both Oracle controls come from sealed archives. [Full reward means and spreads](statistics/policy_reward_means.csv)

## Table C. Primary research outcomes

| Condition | Hybrid correction gain | Binary correction gain | Corrected Binary − G | Remaining Oracle − Corrected Binary |
| --- | --- | --- | --- | --- |
| Strategic20 single | +0.0425 [+0.0310, +0.0539] | +0.1448 [+0.1289, +0.1608] | +0.4380 [+0.4130, +0.4630] | +0.2313 [+0.2129, +0.2498] |
| Strategic20 double | +0.0513 [+0.0407, +0.0618] | +0.1000 [+0.0893, +0.1108] | +0.3249 [+0.3056, +0.3442] | +0.1113 [+0.0994, +0.1232] |
| Strategic20 triple | +0.0365 [+0.0280, +0.0451] | +0.0750 [+0.0665, +0.0835] | +0.3595 [+0.3425, +0.3764] | +0.0740 [+0.0645, +0.0835] |
| Strategic60 single | +0.0327 [+0.0166, +0.0487] | +0.2489 [+0.2246, +0.2731] | -0.1028 [-0.1263, -0.0793] | +0.2078 [+0.1887, +0.2268] |
| Strategic60 double | +0.0105 [-0.0023, +0.0233] | +0.1256 [+0.1121, +0.1391] | -0.0260 [-0.0452, -0.0067] | +0.1550 [+0.1421, +0.1679] |
| Strategic60 triple | +0.0071 [-0.0034, +0.0175] | +0.0669 [+0.0573, +0.0764] | -0.0060 [-0.0219, +0.0098] | +0.1430 [+0.1317, +0.1543] |

Brackets give simultaneous 95% confidence intervals over the full 36-contrast family. The same family includes Hybrid-FixedReset − G and Oracle-Hysteresis − Hybrid-FixedReset.

## Research answers

**1. Reset recognition.** Strategic20 increased from 0.8153 to 0.9804. Strategic60 increased from 0.8174 to 0.9842. Table A uses the independent reset-only cohort.

**2. Specialist choice.** Strategic20 counts fell by 3,389 for Hybrid and 6,991 for Binary across 30,000 seeds. Strategic60 counts fell by 2,322 for Hybrid and 6,322 for Binary across 30,000 seeds. The paired confusion table reports tradeoffs and G assignments.

**3. Hybrid correction.** Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single. Include zero in Strategic60 double, Strategic60 triple.

**4. Immediate Binary correction.** Above zero in Strategic20 single, Strategic20 double, Strategic20 triple, Strategic60 single, Strategic60 double, Strategic60 triple.

**5. Strategic60 against G.** Hybrid-FixedReset intervals are below zero in single, double, triple. Binary-Immediate-FixedReset intervals are below zero in single, double. Include zero in triple.

**6. Oracle gap recovery.** Strategic20 single 38.5% [36.4%, 40.6%] · Strategic20 double 47.3% [44.8%, 49.9%] · Strategic20 triple 50.3% [47.5%, 53.2%] · Strategic60 single 54.5% [52.3%, 56.7%] · Strategic60 double 44.8% [42.5%, 47.0%] · Strategic60 triple 31.9% [29.5%, 34.2%].

**7. Remaining recognition errors.** All 30,055 corrected Binary paths with perfect observed classifications matched the Oracle action, inventory and settled reward sequences exactly. The gap contributions below are frequency × group mean, in native reward units. The groups depend on realized paths. Estimating the reward effect of one later decision would require a separate controlled intervention.

| Condition | Incorrect reset n and contribution | Correct reset, later wrong n and contribution | Perfect observed n and contribution |
| --- | --- | --- | --- |
| Strategic20 single | 764 seeds, -0.0766 | 4951 seeds, -0.1547 | 4285 seeds, +0.0000 |
| Strategic20 double | 708 seeds, -0.0450 | 4705 seeds, -0.0663 | 4587 seeds, +0.0000 |
| Strategic20 triple | 729 seeds, -0.0305 | 4562 seeds, -0.0435 | 4709 seeds, +0.0000 |
| Strategic60 single | 731 seeds, -0.0920 | 3990 seeds, -0.1157 | 5279 seeds, +0.0000 |
| Strategic60 double | 748 seeds, -0.0521 | 3625 seeds, -0.1029 | 5627 seeds, +0.0000 |
| Strategic60 triple | 770 seeds, -0.0362 | 3662 seeds, -0.1068 | 5568 seeds, +0.0000 |

The largest negative group contribution by cell was correct reset with later errors in Strategic20 single · correct reset with later errors in Strategic20 double · correct reset with later errors in Strategic20 triple · correct reset with later errors in Strategic60 single · correct reset with later errors in Strategic60 double · correct reset with later errors in Strategic60 triple.

**8. Static retraining.** The independent reset gains support using the existing frozen classifier with its proper information window. A later Static training proposal would need evidence about the remaining reset errors and a distinct validation cohort. Temporal-5s errors remain a separate question because both corrections preserve the frozen Temporal pipeline.

[Error-conditioned Binary reward gaps](statistics/classification_error_reward_associations.csv)

## Reset classification and actual specialist choice in the matched reward cohort

The pre-action true regime and unchanged 5s execution observation match across all paired policies. The score is the positive BUY probability. Accuracy, false-BUY and false-SELL use the fixed 0.5 rule. Actual Hybrid choice uses the original A≤0.20, F≥0.60 and G in between, so binary accuracy and actual assignment counts answer different questions.

| Condition | Policy | AUC | Brier | Accuracy | False BUY / true SELL | False SELL / true BUY | Correct specialist | Wrong specialist | G | A on true BUY | F on true SELL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | Hybrid-5s | 0.8285 | 0.1760 | 69.39% | 33.4% | 27.9% | 4158 | 1229 | 4613 | 43 | 1186 |
| Strategic20 single | Hybrid-FixedReset | 0.9851 | 0.0488 | 92.36% | 6.6% | 8.6% | 8396 | 189 | 1415 | 23 | 166 |
| Strategic20 single | Binary-Immediate | 0.8285 | 0.1760 | 69.39% | 33.4% | 27.9% | 6939 | 3061 | 0 | 1401 | 1660 |
| Strategic20 single | Binary-Immediate-FixedReset | 0.9851 | 0.0488 | 92.36% | 6.6% | 8.6% | 9236 | 764 | 0 | 434 | 330 |
| Strategic20 double | Hybrid-5s | 0.8273 | 0.1769 | 70.11% | 33.2% | 26.5% | 4108 | 1336 | 4556 | 57 | 1279 |
| Strategic20 double | Hybrid-FixedReset | 0.9849 | 0.0482 | 92.92% | 5.9% | 8.3% | 8426 | 167 | 1407 | 33 | 134 |
| Strategic20 double | Binary-Immediate | 0.8273 | 0.1769 | 70.11% | 33.2% | 26.5% | 7011 | 2989 | 0 | 1312 | 1677 |
| Strategic20 double | Binary-Immediate-FixedReset | 0.9849 | 0.0482 | 92.92% | 5.9% | 8.3% | 9292 | 708 | 0 | 410 | 298 |
| Strategic20 triple | Hybrid-5s | 0.8198 | 0.1809 | 68.58% | 35.4% | 27.5% | 4121 | 1361 | 4518 | 59 | 1302 |
| Strategic20 triple | Hybrid-FixedReset | 0.9848 | 0.0487 | 92.71% | 6.3% | 8.3% | 8426 | 181 | 1393 | 24 | 157 |
| Strategic20 triple | Binary-Immediate | 0.8198 | 0.1809 | 68.58% | 35.4% | 27.5% | 6858 | 3142 | 0 | 1376 | 1766 |
| Strategic20 triple | Binary-Immediate-FixedReset | 0.9848 | 0.0487 | 92.71% | 6.3% | 8.3% | 9271 | 729 | 0 | 417 | 312 |
| Strategic60 single | Hybrid-5s | 0.8208 | 0.1762 | 71.63% | 24.7% | 32.1% | 5739 | 1102 | 3159 | 262 | 840 |
| Strategic60 single | Hybrid-FixedReset | 0.9845 | 0.0481 | 92.69% | 6.8% | 7.8% | 8735 | 322 | 943 | 69 | 253 |
| Strategic60 single | Binary-Immediate | 0.8208 | 0.1762 | 71.63% | 24.7% | 32.1% | 7163 | 2837 | 0 | 1603 | 1234 |
| Strategic60 single | Binary-Immediate-FixedReset | 0.9845 | 0.0481 | 92.69% | 6.8% | 7.8% | 9269 | 731 | 0 | 391 | 340 |
| Strategic60 double | Hybrid-5s | 0.8219 | 0.1756 | 71.66% | 24.7% | 32.0% | 5725 | 1110 | 3165 | 268 | 842 |
| Strategic60 double | Hybrid-FixedReset | 0.9836 | 0.0493 | 92.52% | 6.7% | 8.3% | 8690 | 347 | 963 | 87 | 260 |
| Strategic60 double | Binary-Immediate | 0.8219 | 0.1756 | 71.66% | 24.7% | 32.0% | 7166 | 2834 | 0 | 1590 | 1244 |
| Strategic60 double | Binary-Immediate-FixedReset | 0.9836 | 0.0493 | 92.52% | 6.7% | 8.3% | 9252 | 748 | 0 | 410 | 338 |
| Strategic60 triple | Hybrid-5s | 0.8176 | 0.1787 | 71.00% | 24.7% | 33.3% | 5629 | 1106 | 3265 | 262 | 844 |
| Strategic60 triple | Hybrid-FixedReset | 0.9838 | 0.0495 | 92.30% | 6.7% | 8.7% | 8698 | 327 | 975 | 75 | 252 |
| Strategic60 triple | Binary-Immediate | 0.8176 | 0.1787 | 71.00% | 24.7% | 33.3% | 7100 | 2900 | 0 | 1669 | 1231 |
| Strategic60 triple | Binary-Immediate-FixedReset | 0.9838 | 0.0495 | 92.30% | 6.7% | 8.7% | 9230 | 770 | 0 | 436 | 334 |

| Condition | Wrong → correct | Correct → wrong | Correct under both | Wrong under both |
| --- | --- | --- | --- | --- |
| Strategic20 single | 2535 | 238 | 6701 | 526 |
| Strategic20 double | 2537 | 256 | 6755 | 452 |
| Strategic20 triple | 2654 | 241 | 6617 | 488 |
| Strategic60 single | 2349 | 243 | 6920 | 488 |
| Strategic60 double | 2320 | 234 | 6932 | 514 |
| Strategic60 triple | 2373 | 243 | 6857 | 527 |

The table joins exact reset scores and labels by seed. False BUY, false SELL, and calibration are broken down in the ledgers. [Matched confusion matrices](reset_validation/matched_reward_reset_confusion_matrices.json) · [Independent confusion matrices](reset_validation/reset_confusion_matrices.json) · [Per-seed joined reset records](reset_validation/matched_reward_reset_records.csv.gz) · [Score distributions](statistics/reset_probability_by_regime.csv)

## The 36 primary paired reward contrasts

Each 20,000-replicate bootstrap draws full matched seed vectors within a cell. Draws are shared across contrasts in that cell and independent between disjoint cells. The simultaneous intervals use the maximum absolute centered bootstrap mean divided by observed standard error across the prespecified 36 contrasts. The earlier 24-, 30-, and 36-comparison analyses retain their separate inference families. Start-regime subgroup intervals are exploratory. Wins, losses and ties use native reward ticks.

| Condition | ID | Named contrast | Paired mean and simultaneous CI95 | Sample SD | Median | Win/loss/tie | Worst 5% mean | Adjusted p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0425 [+0.0310, +0.0539] | 0.3594 | +0.0000 | 28.9%/14.3%/56.8% | -0.9060 | 0.00005 |
| Strategic20 single | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.1448 [+0.1289, +0.1608] | 0.5004 | +0.0000 | 21.4%/5.5%/73.1% | -0.5104 | 0.00005 |
| Strategic20 single | C3 | Hybrid-FixedReset − G | +0.0116 [-0.0071, +0.0303] | 0.5874 | +0.0500 | 51.4%/34.3%/14.3% | -1.5145 | 0.80331 |
| Strategic20 single | C4 | Binary-Immediate-FixedReset − G | +0.4380 [+0.4130, +0.4630] | 0.7867 | +0.1500 | 72.4%/18.4%/9.1% | -0.9436 | 0.00005 |
| Strategic20 single | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.2313 [+0.2129, +0.2498] | 0.5783 | +0.0000 | 33.6%/10.4%/56.0% | -0.5473 | 0.00005 |
| Strategic20 single | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.5579 [+0.5331, +0.5827] | 0.7787 | +0.1000 | 56.4%/4.5%/39.0% | -0.1642 | 0.00005 |
| Strategic20 double | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0513 [+0.0407, +0.0618] | 0.3316 | +0.0000 | 30.1%/13.4%/56.5% | -0.7732 | 0.00005 |
| Strategic20 double | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.1000 [+0.0893, +0.1108] | 0.3381 | +0.0000 | 21.4%/5.6%/73.0% | -0.4095 | 0.00005 |
| Strategic20 double | C3 | Hybrid-FixedReset − G | +0.0376 [+0.0213, +0.0539] | 0.5135 | +0.0500 | 53.1%/31.6%/15.3% | -1.2601 | 0.00005 |
| Strategic20 double | C4 | Binary-Immediate-FixedReset − G | +0.3249 [+0.3056, +0.3442] | 0.6064 | +0.1500 | 71.9%/18.2%/9.9% | -0.8527 | 0.00005 |
| Strategic20 double | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.1113 [+0.0994, +0.1232] | 0.3740 | +0.0000 | 28.1%/11.8%/60.2% | -0.5354 | 0.00005 |
| Strategic20 double | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.2919 [+0.2737, +0.3102] | 0.5732 | +0.0000 | 49.5%/10.3%/40.2% | -0.7464 | 0.00005 |
| Strategic20 triple | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0365 [+0.0280, +0.0451] | 0.2690 | +0.0000 | 28.7%/14.1%/57.2% | -0.6726 | 0.00005 |
| Strategic20 triple | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.0750 [+0.0665, +0.0835] | 0.2680 | +0.0000 | 21.2%/6.4%/72.4% | -0.3793 | 0.00005 |
| Strategic20 triple | C3 | Hybrid-FixedReset − G | -0.0035 [-0.0173, +0.0104] | 0.4347 | +0.0500 | 52.0%/32.7%/15.2% | -1.2008 | 1.00000 |
| Strategic20 triple | C4 | Binary-Immediate-FixedReset − G | +0.3595 [+0.3425, +0.3764] | 0.5329 | +0.1500 | 76.0%/14.9%/9.1% | -0.4581 | 0.00005 |
| Strategic20 triple | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.0740 [+0.0645, +0.0835] | 0.2978 | +0.0000 | 25.2%/11.7%/63.0% | -0.5109 | 0.00005 |
| Strategic20 triple | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.3235 [+0.3066, +0.3403] | 0.5299 | +0.0500 | 51.6%/8.3%/40.1% | -0.3155 | 0.00005 |
| Strategic60 single | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0327 [+0.0166, +0.0487] | 0.5051 | +0.0000 | 21.5%/15.3%/63.2% | -1.2689 | 0.00005 |
| Strategic60 single | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.2489 [+0.2246, +0.2731] | 0.7625 | +0.0000 | 21.4%/4.4%/74.2% | -0.5425 | 0.00005 |
| Strategic60 single | C3 | Hybrid-FixedReset − G | -0.1682 [-0.1892, -0.1473] | 0.6580 | +0.0000 | 35.2%/46.9%/17.8% | -2.0413 | 0.00005 |
| Strategic60 single | C4 | Binary-Immediate-FixedReset − G | -0.1028 [-0.1263, -0.0793] | 0.7382 | +0.0000 | 43.4%/43.3%/13.4% | -2.2911 | 0.00005 |
| Strategic60 single | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.2078 [+0.1887, +0.2268] | 0.5991 | +0.0000 | 29.9%/11.9%/58.2% | -0.3836 | 0.00005 |
| Strategic60 single | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.2241 [+0.2084, +0.2398] | 0.4935 | +0.0000 | 42.6%/13.4%/44.0% | -0.4326 | 0.00005 |
| Strategic60 double | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0105 [-0.0023, +0.0233] | 0.4008 | +0.0000 | 20.3%/15.2%/64.5% | -1.1448 | 0.26269 |
| Strategic60 double | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.1256 [+0.1121, +0.1391] | 0.4249 | +0.0000 | 19.8%/5.5%/74.7% | -0.4231 | 0.00005 |
| Strategic60 double | C3 | Hybrid-FixedReset − G | -0.1209 [-0.1396, -0.1022] | 0.5870 | +0.0000 | 35.1%/45.7%/19.1% | -1.7364 | 0.00005 |
| Strategic60 double | C4 | Binary-Immediate-FixedReset − G | -0.0260 [-0.0452, -0.0067] | 0.6045 | +0.0000 | 44.8%/40.9%/14.3% | -1.6142 | 0.00055 |
| Strategic60 double | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.1550 [+0.1421, +0.1679] | 0.4054 | +0.0000 | 30.8%/9.5%/59.7% | -0.3934 | 0.00005 |
| Strategic60 double | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.1613 [+0.1450, +0.1776] | 0.5131 | +0.0000 | 39.3%/17.5%/43.2% | -1.0085 | 0.00005 |
| Strategic60 triple | C1 | Hybrid-FixedReset − Hybrid-5s | +0.0071 [-0.0034, +0.0175] | 0.3292 | +0.0000 | 20.8%/15.9%/63.3% | -0.9350 | 0.65527 |
| Strategic60 triple | C2 | Binary-Immediate-FixedReset − Binary-Immediate | +0.0669 [+0.0573, +0.0764] | 0.2999 | +0.0000 | 18.3%/7.5%/74.2% | -0.5023 | 0.00005 |
| Strategic60 triple | C3 | Hybrid-FixedReset − G | -0.0838 [-0.0991, -0.0685] | 0.4807 | +0.0000 | 36.5%/45.6%/17.9% | -1.3711 | 0.00005 |
| Strategic60 triple | C4 | Binary-Immediate-FixedReset − G | -0.0060 [-0.0219, +0.0098] | 0.4986 | +0.0000 | 45.8%/40.8%/13.4% | -1.3146 | 0.99955 |
| Strategic60 triple | C5 | Oracle-Immediate − Binary-Immediate-FixedReset | +0.1430 [+0.1317, +0.1543] | 0.3559 | +0.0000 | 32.2%/8.9%/58.9% | -0.3859 | 0.00005 |
| Strategic60 triple | C6 | Oracle-Hysteresis − Hybrid-FixedReset | +0.1212 [+0.1073, +0.1351] | 0.4367 | +0.0000 | 38.1%/18.9%/43.0% | -0.8763 | 0.00005 |

## Oracle gap recovery

For every seed, Oracle−old Binary equals the reset correction gain plus Oracle−corrected Binary. The bridge passed both exact native integer ticks and exact rational differences of the stored binary64 rewards. Recovery divides the mean gain by the mean original gap, with a separate paired joint-bootstrap percentile interval for the ratio. The table retains any negative or greater-than-100% ratio. Post-reset actions and exposure can differ along the resulting trajectories.

| Condition | Original Oracle−Binary | Binary correction | Residual Oracle−corrected Binary | Recovery fraction and raw CI95 |
| --- | --- | --- | --- | --- |
| Strategic20 single | +0.376190 | +0.144845 | +0.231345 | 38.5% [36.4%, 40.6%] |
| Strategic20 double | +0.211380 | +0.100040 | +0.111340 | 47.3% [44.8%, 49.9%] |
| Strategic20 triple | +0.149005 | +0.075015 | +0.073990 | 50.3% [47.5%, 53.2%] |
| Strategic60 single | +0.456633 | +0.248870 | +0.207763 | 54.5% [52.3%, 56.7%] |
| Strategic60 double | +0.280628 | +0.125615 | +0.155013 | 44.8% [42.5%, 47.0%] |
| Strategic60 triple | +0.209893 | +0.066880 | +0.143013 | 31.9% [29.5%, 34.2%] |

[All primary comparisons](statistics/reward_comparisons.csv) · [BUY/SELL start contrasts](statistics/reward_by_initial_regime.csv) · [Replicate protocol and intervals](statistics/bootstrap_intervals.json) · [Seed-level Oracle bridge](statistics/oracle_gap_by_seed.csv.gz)

[Reward contrast figure](figures/primary_reward_contrasts.png) · [Reset assignment figure](figures/reset_wrong_specialist_assignments.png) · [Oracle gap recovery figure](figures/oracle_gap_recovery.png)

## Initial actions, settled lots, prices and reward

Whenever Binary-FixedReset and Oracle-Immediate selected the same initial expert under matched native inputs, both the first CUDA action and the first native settled quantity, reward and timestamp matched exactly. Original Binary and Hybrid controls were checked separately on same-expert first decisions.

| Condition | Window | Matched seeds | Cumulative lots G / old Binary / corrected Binary / Oracle | Old Binary−Oracle settled reward | Corrected Binary−Oracle settled reward | Same-expert exact first actions |
| --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | settled 5s | 10000 | 5.59 / 8.08 / 8.53 / 8.31 | -0.0082 | +0.0041 | 9236/9236 |
| Strategic20 single | settled 10s | 10000 | 8.06 / 10.36 / 9.78 / 8.69 | -0.0843 | -0.0343 | 9236/9236 |
| Strategic20 single | settled 15s | 10000 | 9.31 / 11.47 / 10.44 / 9.02 | -0.1171 | -0.0478 | 9236/9236 |
| Strategic20 single | first actual FixedReset Binary reversal | 4336 | 1.88 / 8.93 / 6.43 / 0.28 | -0.0982 | +0.0305 | 9236/9236 |
| Strategic20 single | own terminal | 10000 | 20.00 / 20.00 / 20.00 / 20.00 | -0.3762 | -0.2313 | 9236/9236 |
| Strategic20 double | settled 5s | 10000 | 5.67 / 8.05 / 8.65 / 8.45 | -0.0031 | +0.0032 | 9292/9292 |
| Strategic20 double | settled 10s | 10000 | 8.15 / 10.39 / 9.91 / 8.84 | -0.0815 | -0.0324 | 9292/9292 |
| Strategic20 double | settled 15s | 10000 | 9.45 / 11.45 / 10.56 / 9.17 | -0.1124 | -0.0444 | 9292/9292 |
| Strategic20 double | first actual FixedReset Binary reversal | 4906 | 3.40 / 8.48 / 6.13 / 2.03 | -0.1531 | -0.0545 | 9292/9292 |
| Strategic20 double | own terminal | 10000 | 20.00 / 20.00 / 20.00 / 20.00 | -0.2114 | -0.1113 | 9292/9292 |
| Strategic20 triple | settled 5s | 10000 | 5.40 / 7.89 / 8.54 / 8.34 | -0.0029 | +0.0046 | 9271/9271 |
| Strategic20 triple | settled 10s | 10000 | 8.01 / 10.31 / 9.75 / 8.71 | -0.0845 | -0.0329 | 9271/9271 |
| Strategic20 triple | settled 15s | 10000 | 9.35 / 11.44 / 10.41 / 9.06 | -0.1177 | -0.0441 | 9271/9271 |
| Strategic20 triple | first actual FixedReset Binary reversal | 6056 | 5.50 / 9.04 / 6.73 / 4.27 | -0.1601 | -0.0577 | 9271/9271 |
| Strategic20 triple | own terminal | 10000 | 20.00 / 20.00 / 20.00 / 20.00 | -0.1490 | -0.0740 | 9271/9271 |
| Strategic60 single | settled 5s | 10000 | 15.80 / 31.59 / 29.78 / 29.44 | -0.1133 | -0.0005 | 9269/9269 |
| Strategic60 single | settled 10s | 10000 | 24.80 / 36.91 / 32.18 / 30.09 | -0.2552 | -0.0617 | 9269/9269 |
| Strategic60 single | settled 15s | 10000 | 29.23 / 38.87 / 32.94 / 30.25 | -0.3153 | -0.0841 | 9269/9269 |
| Strategic60 single | first actual FixedReset Binary reversal | 3849 | 25.20 / 29.80 / 18.32 / 14.44 | -0.7148 | -0.0293 | 9269/9269 |
| Strategic60 single | own terminal | 10000 | 60.00 / 60.00 / 60.00 / 60.00 | -0.4566 | -0.2078 | 9269/9269 |
| Strategic60 double | settled 5s | 10000 | 16.15 / 31.69 / 30.14 / 29.72 | -0.1044 | -0.0013 | 9252/9252 |
| Strategic60 double | settled 10s | 10000 | 25.14 / 37.05 / 32.66 / 30.35 | -0.2488 | -0.0686 | 9252/9252 |
| Strategic60 double | settled 15s | 10000 | 29.46 / 38.89 / 33.37 / 30.52 | -0.3043 | -0.0898 | 9252/9252 |
| Strategic60 double | first actual FixedReset Binary reversal | 4161 | 9.93 / 20.52 / 5.88 / 3.46 | -0.6031 | -0.0539 | 9252/9252 |
| Strategic60 double | own terminal | 10000 | 60.00 / 60.00 / 60.00 / 60.00 | -0.2806 | -0.1550 | 9252/9252 |
| Strategic60 triple | settled 5s | 10000 | 15.73 / 31.92 / 29.98 / 29.36 | -0.1293 | -0.0086 | 9230/9230 |
| Strategic60 triple | settled 10s | 10000 | 24.83 / 37.04 / 32.34 / 30.00 | -0.2640 | -0.0688 | 9230/9230 |
| Strategic60 triple | settled 15s | 10000 | 29.21 / 39.02 / 33.19 / 30.16 | -0.3241 | -0.0935 | 9230/9230 |
| Strategic60 triple | first actual FixedReset Binary reversal | 4497 | 5.81 / 19.65 / 4.78 / 1.91 | -0.6086 | -0.0794 | 9230/9230 |
| Strategic60 triple | own terminal | 10000 | 60.00 / 60.00 / 60.00 / 60.00 | -0.2099 | -0.1430 | 9230/9230 |

The first-action rows have zero settled prior reward. The 5/10/15s rows include earlier settled intervals and carry any completed path forward. The reversal-clock rows use the first actually executed reversal on the corrected Binary path as a common cutoff and preserve a per-policy indication of whether that event was reached. A decision at the event timestamp is still pre-reversal. Terminal rows use each policy's own native completion. Absolute priced legs are available for both Binary versions. G and Oracle support exact settled quantities and reference-bid-relative VWAP. Their individual priced legs are unavailable. [Execution windows and fill metrics](statistics/initial_execution_comparison.csv) · [First action parity](statistics/initial_action_parity.csv)

## Temporal accuracy and adaptation after restoring reset

Temporal-5s uses the identical engineered feature pipeline and rolling history, beginning with the original 5s reset observation. For equal observation histories the frozen probabilities are unchanged. The following rates describe the outcomes of independent policy paths, which can differ because the reset route changes the book, inventory and reversal exposure. The directional error rates use only observations after actual effective reversals. AUC needs both true regimes.

| Condition | Policy | Later decisions | Later accuracy | BUY recall | SELL recall | Post-reversal AUC | Post-reversal Brier | BUY→SELL false BUY | SELL→BUY false SELL | Opposite specialist clock share | Matching specialist decision share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | Binary-Immediate | 124870 | 88.2% | 91.1% | 85.0% | 0.9363 | 0.1388 | 19.8% | 9.7% | 15.9% | 86.8% |
| Strategic20 single | Binary-Immediate-FixedReset | 128528 | 89.2% | 92.3% | 85.7% | 0.9343 | 0.1354 | 19.1% | 9.4% | 13.3% | 89.4% |
| Strategic20 single | Hybrid-5s | 155428 | 88.7% | 94.3% | 83.5% | 0.8827 | 0.1425 | 20.1% | 23.4% | 14.2% | 62.9% |
| Strategic20 single | Hybrid-FixedReset | 153288 | 89.0% | 94.7% | 83.7% | 0.9205 | 0.1432 | 20.3% | 13.4% | 12.4% | 70.3% |
| Strategic20 double | Binary-Immediate | 96761 | 87.4% | 89.0% | 85.9% | 0.9303 | 0.1279 | 19.3% | 11.5% | 18.6% | 85.7% |
| Strategic20 double | Binary-Immediate-FixedReset | 98648 | 88.5% | 90.4% | 86.8% | 0.9325 | 0.1248 | 18.4% | 11.1% | 15.4% | 88.9% |
| Strategic20 double | Hybrid-5s | 125834 | 87.4% | 91.4% | 83.5% | 0.9167 | 0.1323 | 21.2% | 12.6% | 19.1% | 58.9% |
| Strategic20 double | Hybrid-FixedReset | 124011 | 87.9% | 91.9% | 83.9% | 0.9161 | 0.1327 | 21.3% | 12.7% | 16.3% | 68.3% |
| Strategic20 triple | Binary-Immediate | 82462 | 86.2% | 87.0% | 85.6% | 0.9088 | 0.1317 | 18.7% | 15.9% | 22.3% | 84.3% |
| Strategic20 triple | Binary-Immediate-FixedReset | 83670 | 87.6% | 89.2% | 86.4% | 0.9094 | 0.1303 | 18.3% | 16.8% | 18.4% | 88.2% |
| Strategic20 triple | Hybrid-5s | 113821 | 85.0% | 88.5% | 82.5% | 0.8881 | 0.1436 | 21.2% | 18.3% | 25.7% | 50.6% |
| Strategic20 triple | Hybrid-FixedReset | 112228 | 85.6% | 89.2% | 82.9% | 0.8877 | 0.1446 | 21.5% | 18.1% | 22.7% | 60.6% |
| Strategic60 single | Binary-Immediate | 81768 | 89.0% | 95.0% | 78.2% | — | 0.1760 | 25.4% | — | 16.2% | 87.1% |
| Strategic60 single | Binary-Immediate-FixedReset | 99818 | 89.5% | 95.5% | 78.1% | — | 0.1741 | 25.1% | — | 13.6% | 89.8% |
| Strategic60 single | Hybrid-5s | 125791 | 86.8% | 94.9% | 76.3% | — | 0.1878 | 26.8% | — | 15.7% | 62.7% |
| Strategic60 single | Hybrid-FixedReset | 127800 | 87.0% | 95.6% | 75.3% | — | 0.1904 | 27.3% | — | 14.5% | 67.9% |
| Strategic60 double | Binary-Immediate | 57081 | 87.1% | 95.2% | 74.4% | 0.8418 | 0.2162 | 33.5% | 15.6% | 21.5% | 84.8% |
| Strategic60 double | Binary-Immediate-FixedReset | 67061 | 87.4% | 96.1% | 73.3% | 0.8303 | 0.2178 | 33.8% | 17.9% | 18.5% | 88.1% |
| Strategic60 double | Hybrid-5s | 97369 | 84.0% | 92.6% | 73.7% | 0.8196 | 0.1968 | 31.4% | 20.0% | 21.3% | 57.8% |
| Strategic60 double | Hybrid-FixedReset | 97111 | 84.2% | 93.2% | 72.6% | 0.8154 | 0.1990 | 31.6% | 20.4% | 20.0% | 64.3% |
| Strategic60 triple | Binary-Immediate | 48132 | 84.0% | 94.5% | 71.9% | 0.8267 | 0.2329 | 37.5% | 16.7% | 26.9% | 81.8% |
| Strategic60 triple | Binary-Immediate-FixedReset | 55040 | 84.1% | 95.6% | 70.5% | 0.8246 | 0.2348 | 37.6% | 17.0% | 23.9% | 85.4% |
| Strategic60 triple | Hybrid-5s | 85565 | 81.3% | 90.8% | 73.0% | 0.8076 | 0.2017 | 32.0% | 21.6% | 27.7% | 50.7% |
| Strategic60 triple | Hybrid-FixedReset | 85116 | 81.5% | 91.6% | 72.1% | 0.8082 | 0.2026 | 32.0% | 21.4% | 26.3% | 57.9% |

| Condition | Policy | Reversal | Executed | Observed | Eligible | Missed | Median confirmed delay s | Confirmed delay N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Strategic20 single | Binary-Immediate | BUY→SELL | 4023 | 4003 | 3719 | 10 | 10.0 | 3709 |
| Strategic20 single | Binary-Immediate | SELL→BUY | 83 | 33 | 28 | 7 | 5.0 | 21 |
| Strategic20 single | Binary-Immediate-FixedReset | BUY→SELL | 4276 | 4253 | 3952 | 8 | 10.0 | 3944 |
| Strategic20 single | Binary-Immediate-FixedReset | SELL→BUY | 60 | 27 | 19 | 5 | 5.0 | 14 |
| Strategic20 single | Hybrid-5s | BUY→SELL | 4928 | 4926 | 4922 | 863 | 35.0 | 4059 |
| Strategic20 single | Hybrid-5s | SELL→BUY | 111 | 40 | 25 | 4 | 10.0 | 21 |
| Strategic20 single | Hybrid-FixedReset | BUY→SELL | 4949 | 4948 | 4946 | 853 | 35.0 | 4093 |
| Strategic20 single | Hybrid-FixedReset | SELL→BUY | 78 | 28 | 16 | 2 | 10.0 | 14 |
| Strategic20 double | Binary-Immediate | BUY→SELL | 4159 | 4135 | 3769 | 12 | 5.0 | 3757 |
| Strategic20 double | Binary-Immediate | SELL→BUY | 2251 | 1171 | 974 | 229 | 5.0 | 745 |
| Strategic20 double | Binary-Immediate-FixedReset | BUY→SELL | 4397 | 4378 | 3972 | 12 | 5.0 | 3960 |
| Strategic20 double | Binary-Immediate-FixedReset | SELL→BUY | 2239 | 1200 | 1000 | 233 | 5.0 | 767 |
| Strategic20 double | Hybrid-5s | BUY→SELL | 4923 | 4919 | 4904 | 1474 | 25.0 | 3430 |
| Strategic20 double | Hybrid-5s | SELL→BUY | 4117 | 2731 | 1891 | 266 | 10.0 | 1625 |
| Strategic20 double | Hybrid-FixedReset | BUY→SELL | 4923 | 4922 | 4916 | 1459 | 25.0 | 3457 |
| Strategic20 double | Hybrid-FixedReset | SELL→BUY | 3930 | 2664 | 1852 | 261 | 10.0 | 1591 |
| Strategic20 triple | Binary-Immediate | BUY→SELL | 5009 | 4957 | 4531 | 32 | 5.0 | 4499 |
| Strategic20 triple | Binary-Immediate | SELL→BUY | 3780 | 2048 | 1824 | 403 | 4.0 | 1421 |
| Strategic20 triple | Binary-Immediate-FixedReset | BUY→SELL | 5247 | 5200 | 4749 | 32 | 5.0 | 4717 |
| Strategic20 triple | Binary-Immediate-FixedReset | SELL→BUY | 3688 | 2002 | 1792 | 421 | 4.0 | 1371 |
| Strategic20 triple | Hybrid-5s | BUY→SELL | 6839 | 6812 | 6705 | 2565 | 23.0 | 4140 |
| Strategic20 triple | Hybrid-5s | SELL→BUY | 5810 | 3981 | 2766 | 567 | 14.0 | 2199 |
| Strategic20 triple | Hybrid-FixedReset | BUY→SELL | 6848 | 6826 | 6734 | 2587 | 23.0 | 4147 |
| Strategic20 triple | Hybrid-FixedReset | SELL→BUY | 5468 | 3742 | 2621 | 521 | 14.0 | 2100 |
| Strategic60 single | Binary-Immediate | BUY→SELL | 2868 | 2854 | 2537 | 20 | 10.0 | 2517 |
| Strategic60 single | Binary-Immediate | SELL→BUY | 0 | 0 | 0 | 0 | — | 0 |
| Strategic60 single | Binary-Immediate-FixedReset | BUY→SELL | 3849 | 3828 | 3388 | 21 | 10.0 | 3367 |
| Strategic60 single | Binary-Immediate-FixedReset | SELL→BUY | 0 | 0 | 0 | 0 | — | 0 |
| Strategic60 single | Hybrid-5s | BUY→SELL | 4572 | 4564 | 4513 | 1335 | 30.0 | 3178 |
| Strategic60 single | Hybrid-5s | SELL→BUY | 0 | 0 | 0 | 0 | — | 0 |
| Strategic60 single | Hybrid-FixedReset | BUY→SELL | 4826 | 4820 | 4784 | 1418 | 35.0 | 3366 |
| Strategic60 single | Hybrid-FixedReset | SELL→BUY | 0 | 0 | 0 | 0 | — | 0 |
| Strategic60 double | Binary-Immediate | BUY→SELL | 3126 | 3104 | 2964 | 35 | 10.0 | 2929 |
| Strategic60 double | Binary-Immediate | SELL→BUY | 132 | 125 | 90 | 8 | 5.0 | 82 |
| Strategic60 double | Binary-Immediate-FixedReset | BUY→SELL | 4155 | 4133 | 3958 | 33 | 10.0 | 3925 |
| Strategic60 double | Binary-Immediate-FixedReset | SELL→BUY | 185 | 172 | 119 | 15 | 5.0 | 104 |
| Strategic60 double | Hybrid-5s | BUY→SELL | 4633 | 4624 | 4595 | 1888 | 30.0 | 2707 |
| Strategic60 double | Hybrid-5s | SELL→BUY | 1428 | 1410 | 979 | 168 | 15.0 | 811 |
| Strategic60 double | Hybrid-FixedReset | BUY→SELL | 4833 | 4831 | 4806 | 1938 | 30.0 | 2868 |
| Strategic60 double | Hybrid-FixedReset | SELL→BUY | 1476 | 1452 | 1005 | 199 | 15.0 | 806 |
| Strategic60 triple | Binary-Immediate | BUY→SELL | 3457 | 3402 | 3269 | 73 | 10.0 | 3196 |
| Strategic60 triple | Binary-Immediate | SELL→BUY | 386 | 338 | 237 | 28 | 4.0 | 209 |
| Strategic60 triple | Binary-Immediate-FixedReset | BUY→SELL | 4527 | 4483 | 4310 | 80 | 10.0 | 4230 |
| Strategic60 triple | Binary-Immediate-FixedReset | SELL→BUY | 460 | 415 | 294 | 45 | 4.0 | 249 |
| Strategic60 triple | Hybrid-5s | BUY→SELL | 5924 | 5897 | 5780 | 2932 | 25.0 | 2848 |
| Strategic60 triple | Hybrid-5s | SELL→BUY | 2099 | 2080 | 1394 | 301 | 14.0 | 1093 |
| Strategic60 triple | Hybrid-FixedReset | BUY→SELL | 6177 | 6159 | 6045 | 3034 | 25.0 | 3011 |
| Strategic60 triple | Hybrid-FixedReset | SELL→BUY | 2126 | 2110 | 1436 | 313 | 14.0 | 1123 |

Delay uses actual seconds from the executed event. Eligible means the matching specialist was inactive at the event and the realized epoch contained enough observations for the rule. Censored requested events and executed events with no observation stay separate. Repeated switches within a true epoch are counted after its first switch. The event archive preserves false-BUY/Sell sequences and actual time exposure. [Temporal classification](statistics/temporal_classification.csv) · [Routing fidelity](statistics/routing_fidelity_by_condition.csv) · [Adaptation and repeated switches](statistics/post_reversal_diagnostics.csv) · [Error sequences](routing/fixed_reset_temporal_error_sequences.csv.gz)

## Protocol, verification and limits

The new experimental sidecar projects native requested MOF, short midpoint drift and cumulative drift using the already processed 15-second warmup at native t=0. It supplies only the Static-Old classifier and original normalizer. The expert sees the original 67D or 147D observation at the original 5s cadence. The same native observation initializes Temporal-5s history. No future event or private regime label enters the decision function.

Both corrections replace the full initial Static pipeline, including the frozen checkpoint. The prior same-model feature-swap audit isolated the lookback effect on classification. Here the reward contrast measures the full corrected policy, including subsequent trajectory changes. The Oracle-Hysteresis contrast additionally differs in access to true labels and G abstention.

The reset parity check matched 512 raw vectors and 512 normalized vectors exactly. 512 of 512 frozen probabilities matched bit for bit. The largest probability difference was 0, with a reference tolerance of 2e-15. [Archived reset parity](reset_validation/reset_feature_parity.json)

All 11 isolated tests passed. The experiment separately completed 2,000 new reset-only initializations with zero orders and 96 smoke/replay episodes across 48 matched one-versus-eight-worker jobs. The replay also reproduced 621 later frozen Temporal probabilities exactly. The main run used eight native workers, deterministic CUDA and exactly 10,000 matched seeds per new policy in each of six cells.

All 47,008 pre-existing non-Git files passed SHA-256. File and in-memory frozen expert/model identities were verified. Git provenance was checked separately. The historical evaluation reward cohort was reused by design. Global seed history is unverified. Results are a controlled diagnostic follow-up, with independent validation only for reset classification.

[Registered protocol](protocol.json) · [Exact replay and unit tests](manifests/preflight.json) · [Frozen identities](manifests/model_identity_manifest.json) · [Scientific verification](manifests/scientific_after.json) · [Separate Git verification](manifests/git_provenance_after.json)
