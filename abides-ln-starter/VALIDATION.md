# v0.2.0 original-Gym validation

See [ORIGINAL_GYM.md](ORIGINAL_GYM.md#validation-performed) for the current
60-pass integration report and runtime limitations. The older records below
apply only to their named versions and custom-MDP backends.

---

# Historical validation record — v0.1.0

> Scope warning: every result below applies to the original v0.1.0 build on Python 3.12. It does **not** validate the Python 3.8 compatibility revision v0.1.1. The v0.1.1 revision has been updated to target the Python 3.8 ABIDES stack, but has not yet been executed in the user's Conda environment. Re-run the commands in `README.md` before treating v0.1.1 as validated.

## Python 3.8 compatibility revision — current checks

| Check | Result |
|---|---|
| Parse all 22 source and test files using Python 3.8 grammar | **Passed** |
| Compile source modules with the available Python 3.12 interpreter | **Passed** |
| Parse editable requirement and build wheel metadata on Python 3.12, bypassing the target-version guard for build-only checks | **Passed** |
| Runtime tests in Python 3.8 | **Not run here**; this workspace has Python 3.12, with neither pytest nor Gymnasium installed |
| Real ABIDES fixture in the user's Conda environment | **Not run here**; that environment is not mounted in this workspace |

The source changes remove the Python 3.9-only `str.removeprefix` and `Path.is_relative_to` calls and postpone modern type-hint evaluation. Runtime compatibility still needs confirmation with the commands in `README.md`.

Validated on 2026-09-29 using the supplied RegimeMoE-Exec source snapshot. This record concerns implementation mechanics, not execution-strategy performance.

## Environment actually exercised

| Component | Version |
|---|---|
| Python | 3.12.14 |
| NumPy | 2.5.3 |
| Gymnasium | 1.2.3 |
| PyTorch | 2.8.0+cpu |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| pytest | 8.4.2 |
| Black | 25.9.0 |

These are observed versions, not a claim that every version permitted by the dependency ranges has been tested. The validation runtime used isolated dependency directories. The equivalent user-facing virtual-environment commands are in the README.

## Completed checks

| Check | Result |
|---|---|
| Full pytest suite with the supplied ABIDES path and PyTorch available | **55 passed**, zero skipped, zero failures |
| Real-kernel subset | 6 passed: market fill, cancellation acknowledgement, order-ID retention, intrinsic deadline, external truncation, random allocations |
| Probability tests | Stable transform, inverse, full density/Jacobian, summed coordinate log probability, variance schedule |
| Inventory tests | Rounding conservation; non-duplication; pending cancellation; unresolved market order; overcommit rejection |
| Cancellation race | Fake-agent test: 40 fills while cancelling 100; only the confirmed residual 60 is resubmitted |
| Gymnasium checker | Passed for toy backend; observation-space warnings noted below |
| Gradient tests | Fixed-latent score matches full action-density score; latent sample detached |
| Toy CPU training | 2 updates × 2 episodes; finite losses/gradients; actor parameters changed |
| Real ABIDES fixture CPU training | 2 updates × 2 episodes; finite losses/gradients; checkpoint saved |
| Checkpoint evaluation | Both checkpoints reloaded; 2 new-seed episodes completed for each backend |
| Package build | Wheel built successfully with no dependency installation during the build |
| Installed-wheel smoke | Toy market and ABIDES fixture TWAP-like rollouts completed |
| Formatting and compilation | Black check passed for 22 Python files; compileall passed |

The six integration tests use the original ABIDES kernel/exchange and a static-liquidity fixture. They do not use or validate RMSC-4. Tests without an ABIDES path skip that subset explicitly; policy tests skip explicitly when PyTorch is absent. A default test run with skips is not the same evidence as the full result above.

## Diagnostic outputs

Default real ABIDES fixture, all-market action:

```json
{
  "filled_quantity": 100,
  "remaining_inventory": 0,
  "cash_received": 1000000,
  "terminal_penalty": 0.0,
  "terminated": true,
  "truncated": false
}
```

Default inactive action: 100 shares remain at the intrinsic deadline and return is `-100` on both backends. Default simple TWAP-like market baseline in the installed-wheel ABIDES fixture test sold all 100 shares over ten decisions, with zero residual penalty.

Final update of the toy training smoke had actor loss `-43.51921844482422`, critic loss `403.97528076171875`, and standard deviation approximately `0.3162277660`. The ABIDES fixture smoke had actor loss `-94.76817321777344` and critic loss `2103.80712890625` at the same standard deviation. These values only demonstrate finite computation; neither the sign nor size of an actor loss establishes a good policy.

Reloaded deterministic-policy returns at seeds 10001 and 10002 were `-31.16`, `-24.99` on the toy backend and `-53.0`, `-53.0` on the static ABIDES fixture. Both undertrained policies left inventory unfilled. These are not benchmark results and are not expected to be competitive.

## Warnings retained

The final full test run emitted 24 warnings:

- Two Gymnasium warnings about infinite lower/upper observation bounds. Observations themselves are checked for finiteness; broad bounds avoid asserting unsupported bounds for market depth and prices.
- Twenty-two pandas/NumPy timedelta deprecation warnings from the original ABIDES time utility path. These were not suppressed or patched in the supplied simulator.

The source also contains a legacy string-escape syntax warning that can appear on a fresh import. None of these warnings proves future-version compatibility. Pin and revalidate the full research environment.

## Not validated or implemented

- Full RMSC-4 market configuration or its legacy pomegranate installation.
- Windows/macOS execution, GPU training, or Python versions other than the one above.
- Realistic passive fills, market impact, regime changes, or matching paper statistics.
- Forced terminal liquidation and post-deadline settlement.
- Exchange rejection recovery, cancellation timeouts, or unresolved market-order recovery.
- Partial-cancellation safety under racing fills.
- BUY execution, multi-asset inventory, borrowing constraints, or fees/rebates.
- Complete RLTE feature parity, learned covariance, PPO, long-run convergence, or tuned hyperparameters.
- MoE expert specialization, symbolic router, Bayesian optimization, or final test-set results.

No original ABIDES/RLTE source was edited. No remote branch, commit, push, or pull request was created. Source fingerprints are in `docs/SOURCE_MAP.md`.
