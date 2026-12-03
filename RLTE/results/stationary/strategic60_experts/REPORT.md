# Strategic60 · Frozen expert controls on the published 10K cohort

Thirty thousand new deterministic rollouts of G60, F60 and A60 used native Strategic60 SELL execution on CUDA with eight CPU simulator workers. The two selector rows come from the sealed publication.

All five policies share seeds 3,260,000,000–3,260,009,999 and agree on the natural BUY/SELL reset and initial observation for every seed. The copied manifest is byte-identical to the original reservation.

Published completion receipt SHA-256 `b0a2318b8f1d79bdee9524a9c3b39f4f2931ed8a3409d3e9c93f64d81ab429a3`.

## A. Pure-expert performance

| Policy | N | Mean | Sample std | Median | BUY | SELL | Worst 5% mean | Mean completion (s) | Passive fill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G60 | 10,000 | 0.265262 | 2.202938 | -0.391667 | 2.327526 | -1.847099 | -2.940600 | 90.243 | 31.30% |
| F60 | 10,000 | 0.118622 | 2.467556 | 0.450000 | 2.450441 | -2.269841 | -3.534167 | 100.679 | 26.68% |
| A60 | 10,000 | -1.563713 | 0.610590 | -1.583333 | -1.523057 | -1.605358 | -2.568867 | 32.526 | 5.07% |

## B. Combined five-policy results

| Policy | N | Mean | Sample std | BUY | SELL |
|---|---:|---:|---:|---:|---:|
| G60 | 10,000 | 0.265262 | 2.202938 | 2.327526 | -1.847099 |
| F60 | 10,000 | 0.118622 | 2.467556 | 2.450441 | -2.269841 |
| A60 | 10,000 | -1.563713 | 0.610590 | -1.523057 | -1.605358 |
| Static-Old60 | 10,000 | 0.346328 | 2.176285 | 2.356680 | -1.712858 |
| Hybrid-Temporal60 | 10,000 | 0.346505 | 2.175744 | 2.356031 | -1.711835 |

## C. Post-hoc paired comparisons

These descriptive intervals use 20,000 whole-seed bootstrap replicates with base RNG seed 20261106. Tie tolerance is 1e-12. The cohort has already been inspected.

| Population | N | Contrast | Mean Δ | CI95% | Win / loss / tie |
|---|---:|---|---:|---|---|
| ALL | 10,000 | Hybrid-Temporal60 minus G60 | +0.081243 | [+0.070277, +0.091972] | 52.29% / 33.00% / 14.71% |
| ALL | 10,000 | Static-Old60 minus G60 | +0.081067 | [+0.070190, +0.091723] | 50.24% / 30.49% / 19.27% |
| ALL | 10,000 | Hybrid-Temporal60 minus F60 | +0.227883 | [+0.215400, +0.240408] | 45.31% / 6.33% / 48.36% |
| ALL | 10,000 | Hybrid-Temporal60 minus A60 | +1.910218 | [+1.867792, +1.951979] | 50.26% / 7.63% / 42.11% |
| BUY | 5,060 | Hybrid-Temporal60 minus G60 | +0.028505 | [+0.008623, +0.047879] | 49.82% / 44.78% / 5.40% |
| BUY | 5,060 | Static-Old60 minus G60 | +0.029153 | [+0.009614, +0.048469] | 46.98% / 40.99% / 12.04% |
| BUY | 5,060 | Hybrid-Temporal60 minus F60 | -0.094410 | [-0.111410, -0.078024] | 2.55% / 6.21% / 91.25% |
| BUY | 5,060 | Hybrid-Temporal60 minus A60 | +3.879088 | [+3.848195, +3.909569] | 98.40% / 0.18% / 1.42% |
| SELL | 4,940 | Hybrid-Temporal60 minus G60 | +0.135263 | [+0.126832, +0.143813] | 54.82% / 20.93% / 24.25% |
| SELL | 4,940 | Static-Old60 minus G60 | +0.134241 | [+0.125739, +0.142851] | 53.58% / 19.74% / 26.68% |
| SELL | 4,940 | Hybrid-Temporal60 minus F60 | +0.558006 | [+0.544875, +0.571306] | 89.11% / 6.46% / 4.43% |
| SELL | 4,940 | Hybrid-Temporal60 minus A60 | -0.106478 | [-0.115253, -0.098141] | 0.95% / 15.26% / 83.79% |

## D. Verification

44,119 workspace files retained their SHA-256. The original receipt, artifact hashes, expert tensors and terminal reward records were verified.

The smoke completed 6 separate native episodes and 6 exact replays on registered verification seeds.
