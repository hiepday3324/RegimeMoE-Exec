# Strategic20 · Five-policy native 10K evaluation

50,000 native SELL20 episodes on 3,330,000,000–3,330,009,999. CUDA with eight CPU simulator workers. G280, F140 and A260 are frozen. Static-Old20 uses the sealed Phase4A/4B classifier. Hybrid starts with the same decision and uses the newly fitted seven-feature Temporal20 classifier with two confirmations thereafter.

Temporal20 was fitted on 512 independent seeds and checked on 128 development seeds. The separate evaluation block had no observed local collision. Global history remains unverified.

## A. Native performance

| Policy | N | Mean | Sample std | BUY | SELL | Median | Worst 5% mean | Completion (s) | Passive fill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G20 | 10,000 | 1.110340 | 2.173712 | 3.180771 | -0.902919 | -0.050000 | -2.078800 | 101.461 | 6.01% |
| F20 | 10,000 | 0.748815 | 2.630192 | 3.270477 | -1.703215 | -0.200000 | -3.500300 | 118.124 | 7.52% |
| A20 | 10,000 | -0.112125 | 0.875106 | 0.388955 | -0.599369 | -0.350000 | -1.286100 | 81.356 | 16.49% |
| Static-Old20 | 10,000 | 1.196515 | 2.127051 | 3.208458 | -0.759872 | 0.150000 | -2.254100 | 98.229 | 7.91% |
| Hybrid-Temporal20 | 10,000 | 1.206060 | 2.115472 | 3.210953 | -0.743471 | 0.150000 | -2.121400 | 98.216 | 8.67% |

## B. Paired reward differences

Percentile CI95% from 20,000 whole-seed bootstrap replicates. Base seed 20261106 and tie tolerance 1e-12. Subgroup and secondary intervals are descriptive.

| Group | N | Contrast | Mean Δ | CI95% | Win / loss / tie |
|---|---:|---|---:|---|---|
| ALL | 10,000 | Hybrid-Temporal20 minus Static-Old20 | +0.009545 | [+0.006990, +0.012170] | 7.75% / 3.22% / 89.03% |
| ALL | 10,000 | Hybrid-Temporal20 minus G20 | +0.095720 | [+0.087085, +0.104370] | 53.27% / 27.48% / 19.25% |
| ALL | 10,000 | Static-Old20 minus G20 | +0.086175 | [+0.077535, +0.094870] | 46.70% / 24.68% / 28.62% |
| ALL | 10,000 | Hybrid-Temporal20 minus F20 | +0.457245 | [+0.441190, +0.473045] | 48.78% / 5.82% / 45.40% |
| ALL | 10,000 | Hybrid-Temporal20 minus A20 | +1.318185 | [+1.284615, +1.352071] | 48.88% / 9.99% / 41.13% |
| BUY | 4,930 | Hybrid-Temporal20 minus Static-Old20 | +0.002495 | [-0.001420, +0.006278] | 4.22% / 3.53% / 92.25% |
| BUY | 4,930 | Hybrid-Temporal20 minus G20 | +0.030183 | [+0.015396, +0.045030] | 40.73% / 36.65% / 22.62% |
| BUY | 4,930 | Static-Old20 minus G20 | +0.027688 | [+0.013367, +0.041886] | 36.55% / 33.18% / 30.26% |
| BUY | 4,930 | Hybrid-Temporal20 minus F20 | -0.059523 | [-0.072221, -0.047890] | 3.33% / 6.90% / 89.78% |
| BUY | 4,930 | Hybrid-Temporal20 minus A20 | +2.821998 | [+2.788822, +2.854726] | 98.19% / 1.10% / 0.71% |
| SELL | 5,070 | Hybrid-Temporal20 minus Static-Old20 | +0.016400 | [+0.013037, +0.019882] | 11.18% / 2.92% / 85.90% |
| SELL | 5,070 | Hybrid-Temporal20 minus G20 | +0.159448 | [+0.150207, +0.168905] | 65.46% / 18.56% / 15.98% |
| SELL | 5,070 | Static-Old20 minus G20 | +0.143047 | [+0.133156, +0.153255] | 56.57% / 16.41% / 27.02% |
| SELL | 5,070 | Hybrid-Temporal20 minus F20 | +0.959744 | [+0.938451, +0.981174] | 92.98% / 4.77% / 2.25% |
| SELL | 5,070 | Hybrid-Temporal20 minus A20 | -0.144103 | [-0.154448, -0.133984] | 0.93% / 18.64% / 80.43% |

## C. Routing diagnostics

| Group | Policy | Initial G / F / A | Total switches | Switched episodes | A-on-BUY | F-on-SELL |
|---|---|---|---:|---:|---:|---:|
| ALL | Static-Old20 | 14.13% / 45.09% / 40.78% | 0 | 0 | 124 | 1,152 |
| ALL | Hybrid-Temporal20 | 14.13% / 45.09% / 40.78% | 1,625 | 1,575 | 50 | 491 |
| BUY | Static-Old20 | 11.50% / 88.01% / 0.49% | 0 | 0 | 124 | 0 |
| BUY | Hybrid-Temporal20 | 11.50% / 88.01% / 0.49% | 587 | 583 | 50 | 0 |
| SELL | Static-Old20 | 16.69% / 3.35% / 79.96% | 0 | 0 | 0 | 1,152 |
| SELL | Hybrid-Temporal20 | 16.69% / 3.35% / 79.96% | 1,038 | 992 | 0 | 491 |

Adjacent Hybrid decisions, including continued use of the same expert.

| From / to | G | F | A |
|---|---:|---:|---:|
| G | 1,843 | 573 | 829 |
| F | 27 | 43,273 | 153 |
| A | 27 | 16 | 11,530 |

First expert divergence from Static by decision index has 1,255 at 2, 8,425 at none, 115 at 4, 184 at 3, 3 at 6, 18 at 5.

First action divergence from Static by decision index has 1,255 at 2, 8,425 at none, 115 at 4, 184 at 3, 3 at 6, 18 at 5.

322 switched episodes had a negative paired reward beyond tie tolerance. The largest observed degradation was -3.750000. Switch-conditioned outcomes describe observed paths. Causal effects require a controlled intervention.

## D. Integrity

Exact t=0 selector matches across all 10,000 seeds. Smoke confirmed 10 V6/Phase4B trajectory matches and 10 trace replays.

All 44,132 inventoried pre-existing files retained their SHA-256. The frozen inference identity is bound to the Phase4A/4B seals. The input receipt lists unavailable historical handoff documents and any historical Python bytes verified directly from Git.

This benchmark measures stationary natural Strategic20 episodes. Dynamic changes in StrategicAgent direction require a separate study.
