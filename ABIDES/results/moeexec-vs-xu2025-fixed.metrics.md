# Xu-profile execution benchmark: metric audit

**Status:** local SELL Profit formula reconciles across recorded trajectory-level fill totals; published Xu Profit scale and Execution Cost formula **not verified**.

Policy mode: `moe`. Trajectories: **100**. Seeds: `200..299 (100 consecutive seeds)`.

## Locally defined metrics (mean ± standard error)

| Metric | Mean ± SE | Unit |
|---|---:|---|
| `local_normalized_profit_cents_per_parent_share` | -13.2054 ± 6.2839 | cents/parent-order share |
| `local_normalized_profit_usd_per_parent_share` | -0.132054 ± 0.062839 | USD/parent-order share |
| `local_fill_pnl_usd` | -132.054 ± 62.839 | USD |
| `local_reward` | -13.2054 ± 6.2839 | local reward unit |
| `local_terminal_penalty` | 0 ± 0 | local reward unit |
| `local_remaining_shares` | 0 ± 0 | shares |
| `local_fill_rate` | 1 ± 0 | fraction |

A single trajectory has **N/A** standard error (not zero uncertainty).

## Xu et al. (2025) Baseline, MoE-DPO Execution Quality (Table 1)

| Published metric | Xu mean ± SE | Local comparison |
|---|---:|---|
| Profit | 67.59 ± 1.31 | Same SELL normalized fill-PnL construction, but published scale/units and entry reference unverified; **do not subtract** |
| Execution Cost | 1.445 ± 0.006 | **N/A**: paper does not define reproducible formula/units |

## Profit computation

For SELL: `SUM(quantity * (fill_price_cents - entry_price_cents)) / 1000` gives **cents per original parent-order share**. Divide by 100 for USD/share; multiply by 1000 and divide by 100 for the total PnL in USD. Reconciliation checks assert `local_normalized_profit == slippage_reward` and `reward == slippage_reward + terminal_penalty` for every row.

No Xu-equivalent Execution Cost value or Profit difference is calculated.

## Known limitations

- Configured Xu-profile timing begins at 09:30:30: 77 full 300-second periods and one 270-second period ending 16:00, not 78 full periods. Seed-123 preflight confirmed the deviation; this report does not independently replay timing for every seed.
- At 09:30:00 on seed 123 the exchange book and agent market-data buffers were empty; the zero-delay reset raised IndexError. This is accepted as a documented deviation, not repaired by reporting.
- Simulator inherits local RMSC-4 behavior; exact equivalence to Xu market dynamics is not established.
- Xu Table 1 Profit numeric scale/units and entry reference are unverified: do not calculate a published-minus-local gap or rank absolute values.
- Xu Execution Cost formula/units are unverified; do not substitute negative PnL, reward or a guessed cost.
- Profit excludes unsold inventory penalty; local reward includes it. PnL omits explicit fees.
- The 100 trajectory count is a recommended test size; fewer runs are diagnostics, not a final benchmark.
- A saved checkpoint may be a short smoke-trained model; this report does not establish convergence.
- This postprocessor checks trajectory-level fill totals against slippage_reward; it does not independently verify the original individual fill ledger if one is absent.

## Sources

- Xu et al. (2025), *Learning to Trade with Preferences*, pp. 765, 767 (SELL PnL normalization), p. 769 (Table 1).
- Benchmark-Setup-ABIDES proposal, pp. 3–4 (unit verification and N/A requirement).
- Training-phase ABIDES proposal, p. 5 (100 held-out, unfiltered trajectories).
- Local `abides_gym/execution/fills.py`, `learning.py` and `provenance.py`.
