# Original ABIDES-Gym integration (v0.2.0)

**Start here:** [ORIGINAL_GYM.md](ORIGINAL_GYM.md) documents the newly implemented
Logistic-Normal allocation interface on the original ABIDES-Gym execution MDP,
its runnable no-training examples, source fixes and validation limits.

The following v0.1.1 documentation describes the older custom-MDP path, which
is retained for compatibility. Its statements about leaving ABIDES source
untouched do not apply to v0.2.0; see the new source-change table above.

---

# Logistic-Normal execution policy for ABIDES — Python 3.8 revision v0.1.1

This package starts **Hiếu's Logistic-Normal → ABIDES task** in RegimeMoE-Exec. It provides working probability, allocation, policy-training, and simulator-integration code without changing the supplied ABIDES or RLTE files.

**Status:** This revision targets the existing Python 3.8 ABIDES environment. The earlier v0.1.0 validation record (55 tests) applies to Python 3.12 and does not validate this compatibility revision. The 3.8-specific source and dependency changes still need to be run in that environment. The full RMSC-4 market, paper reproduction, and MoE are **not validated or completed**. See [VALIDATION.md](VALIDATION.md).

## 1. What this first version does

The policy observes the market and execution state, samples a Gaussian latent vector, transforms it into allocation weights, and converts those weights into integer order targets. An adapter reconciles those targets with existing orders and sends valid SELL instructions to ABIDES. Fills determine reward and remaining inventory.

| Component | Implemented here | Boundary of this version |
|---|---|---|
| Logistic-Normal action | Stable transform, joint log probability, density/Jacobian checks | Fixed isotropic latent covariance, not learned full covariance |
| Execution allocation | Market + configurable limit levels + inactive inventory | SELL only, one symbol, integer shares |
| Outstanding orders | Keep matching orders; cancel excess; wait for confirmation | Full-order cancellations, not atomic partial reallocation |
| Environment | Gymnasium interface over the supplied ABIDES kernel | Reduced observation; explicit residual-inventory penalty |
| Training | Small on-policy Monte Carlo actor-critic | Not PPO and not the paper's complete training setup |
| Validation | Toy simulator and real ABIDES static-liquidity fixture | Neither is a realistic performance benchmark |
| Full market | Optional RMSC-4 loading path | Legacy dependencies and behavior still need validation |
| RegimeMoE | Compatible single-expert starting point | Experts, specialization, symbolic router, and BO are not implemented |

The scope is deliberately one working execution-policy baseline. Do not report this package as a completed RegimeMoE or RLTE reproduction.

## 2. Put the package beside the existing projects

Extract the source archive into the `RegimeMoE-Exec` directory. It adds an `abides-ln-starter` directory alongside `ABIDES`, `RLTE`, and `JAX-LOB`.

Do not replace the repository's root README or overwrite its simulator files. This README belongs to the new package. The archive does not contain another copy of ABIDES, pretrained research models, or installed dependencies.

Commands below assume the current directory is:

```bash
cd RegimeMoE-Exec/abides-ln-starter
```

The `--repo-root ..` and `--abides-repo ..` arguments therefore refer to `RegimeMoE-Exec`. An absolute path to that directory, or to its `ABIDES` subdirectory, also works.

## 3. Install and run the smallest example

This revision targets Python 3.8 to match the supplied ABIDES environment. In the active `(abides)` Conda environment, confirm the interpreter and install the starter from its directory:

```bash
python --version
cd /mnt/f/RegimeMoE-Exec/abides-ln-starter
python -m pip install -r requirements.txt
python -c "import sys, abides_ln, gymnasium; print(sys.version); print(abides_ln.__file__); print(gymnasium.__version__)"
```

The first line should report Python 3.8.x. The import check should print a path inside this starter folder and Gymnasium `0.29.1`.

The requirements file performs an editable install of this package and its development dependencies. It does not install PyTorch or replace ABIDES's pinned Gym, NumPy, pandas, or SciPy packages. The starter adds Gymnasium separately; the code uses the Gymnasium API, while the supplied ABIDES packages may continue using legacy Gym.

### Run a toy rollout

```bash
python -m abides_ln.smoke --backend toy --policy random --seed 7
python -m abides_ln.smoke --backend toy --policy market --seed 7
python -m abides_ln.smoke --backend toy --policy inactive --seed 7
python -m pytest -q
```

Expected with the default configuration:

- `market`: all 100 shares sold on the first step; zero remaining inventory and zero terminal penalty.
- `inactive`: all 100 shares remain at the deadline; total reward is `-100`.
- `random`: valid simplex actions and inventory accounting, not a useful learned strategy.
- Tests needing PyTorch or the external ABIDES source are explicitly skipped if those inputs are absent.

The toy backend's passive fills are a seeded binomial test law. **It is not ABIDES and is not suitable for financial conclusions.**

## 4. Run the actual ABIDES integration fixture

Install the additional adapter dependencies and point the package at the supplied source:

```bash
python -m pip install -e ".[abides]"
python -m abides_ln.smoke --backend abides-fixture --repo-root .. --policy market
python -m abides_ln.smoke --backend abides-fixture --repo-root .. --policy random
python -m pytest -q --abides-repo ..
```

This backend uses the **real supplied ABIDES kernel, exchange, order book, messages, and execution callbacks**, with one static-liquidity background agent. It is a focused integration fixture, not an RMSC market.

Its default market-order check sells 100 shares at 10,000 native price units each, producing `cash_received = 1000000`, `remaining_inventory = 0`, and `terminal_penalty = 0`. In this ABIDES snapshot those native price units are cents; `tick_size = 1` therefore means one cent, not one dollar.

No installation of legacy `abides_gym`, Gym 0.18, Ray, or pomegranate is needed for this fixture. The adapter imports `abides_core` and `abides_markets` from the explicitly provided source path. It rejects a conflicting, already-imported ABIDES installation rather than silently mixing versions.

### Why use the kernel directly?

The supplied `abides_gym` package imports old Gym/Ray dependencies. This starter provides a small Gymnasium adapter around the same kernel and background-agent interfaces, leaving the original package untouched.

Two source-specific details are important:

1. The kernel identifies its experimental agent by the **direct base-class name `CoreGymAgent`**. `abides_runtime.py` supplies that abstract interface and validates that exactly one execution agent is recognized.
2. The adapter requests market-data publication with `subscribe_freq=0`. In this snapshot, ordinary limit-order insertion does not consistently advance the book's `last_update_ts`; a positive interval can suppress a needed update. Zero requests every publication. This may increase message volume in full-market runs.

These are compatibility choices for the supplied snapshot, not promises about other ABIDES versions.

## 5. Add the policy and run a tiny training job

The policy-training tests and commands need PyTorch. The Python 3.8 extra is capped at the 2.4 release line, which has Python 3.8 wheels:

```bash
python -m pip install -e ".[train]"
```

The toy smoke commands do not need PyTorch. Install this extra only for policy-training tests and training/evaluation commands. Choose a CPU or CUDA PyTorch build that matches the machine when installing it.

Run two small updates, then reload the checkpoint:

```bash
python -m abides_ln.train --backend toy --updates 2 --episodes-per-update 2 --out runs/toy-smoke
python -m abides_ln.evaluate runs/toy-smoke/policy.pt --episodes 3 --seed 10001
```

Run the same end-to-end path through ABIDES:

```bash
python -m abides_ln.train --backend abides-fixture --repo-root .. --updates 2 --episodes-per-update 2 --out runs/abides-smoke
python -m abides_ln.evaluate runs/abides-smoke/policy.pt --repo-root .. --episodes 3 --seed 10001
python -m pytest -q --abides-repo ..
```

The **55 passed** result in [VALIDATION.md](VALIDATION.md) belongs to the earlier Python 3.12 v0.1.0 build. Re-run the suite after installing the extras in the Python 3.8 environment before treating this revision as validated.

Each training run writes `policy.pt` and `metrics.json` into a **new** output directory. Existing output directories are rejected to prevent accidental overwriting. Choose another `--out` to repeat a run. Checkpoints contain the execution configuration and backend, and evaluation reconstructs those settings.

Evaluation defaults to `transform(mean)` for repeatable actions. This is **not** the expected Logistic-Normal action. Use `--stochastic` to sample instead. Load only trusted starter checkpoints; evaluation uses PyTorch's `weights_only=True` loader.

The tiny jobs test sampling, gradients, optimizer updates, serialization, and reload. They are not evidence of convergence, profit, or superiority to a baseline.

## 6. Understand the action before changing the code

Let `L` be the number of SELL limit levels. The action has `L+2` components:

| Index | Meaning | Price or destination |
|---|---|---|
| `0` | Market-order allocation | Executes against available bids |
| `1` through `L` | Target outstanding limit quantities | Observed best bid + `k * tick_size`, for `k=1..L` |
| `L+1` | Inactive allocation | Remains uncommitted |

The default is `L=5`: seven action weights, six Gaussian latent coordinates. All weights must be nonnegative and sum to one. `SimplexSpace` checks this and samples valid simplex actions; ordinary independent `Box(0,1)` sampling would not satisfy the constraint.

For observation `s`, sample:

$$
z\sim\mathcal{N}(\mu_\theta(s),\sigma^2 I),\qquad
a=\operatorname{softmax}([z,0]).
$$

The final zero logit is the inactive reference category. A free Gaussian coordinate for every action followed by softmax would introduce redundant logits; this implementation uses the identifiable `L+1`-coordinate construction.

The actor and critic each have two 128-unit tanh hidden layers. Actor output biases start at `-1`. Covariance is not learned. Training interpolates **variance** from `1.0` to `0.1`, then takes its square root before passing the value as `Normal`'s standard deviation. With one update, the initial variance is used.

### Log probability and gradients

The rollout stores the original latent sample `z`. For the score-function update, the trainer sums Gaussian log probabilities across all latent coordinates and treats the sampled latent as fixed. It does not backpropagate through the exchange, rounding, or fills.

The full density on the interior of the simplex is:

$$
\log\pi(a\mid s)=\log\mathcal{N}(z;\mu_\theta(s),\sigma^2 I)-\sum_i\log a_i.
$$

For a fixed sampled action and a parameter-independent transform, the Jacobian term has no actor-parameter gradient. That is why the latent Gaussian score is sufficient for this policy-gradient update. Tests verify that both scores give matching actor gradients. They are **not numerically identical densities**.

Do not calculate a policy likelihood from integer order quantities. Do not call Gaussian entropy “Logistic-Normal entropy.” There is no entropy bonus in this starter. Extreme logits can produce exact zeros through floating-point underflow; storing the original latent avoids trying to invert such actions.

## 7. Inventory and order handling

The weights specify a **target allocation of current remaining inventory**, not additional order sizes to submit on every step.

`allocation.py` performs sequential ties-to-even rounding with `numpy.rint`, caps each active allocation by remaining budget, and assigns the final residual to inactive inventory. Integer targets always sum to current remaining inventory.

The adapter then:

1. Reads the agent's local `orders` registry, including unacknowledged submissions and unfilled quantities.
2. Checks that outstanding commitments do not exceed remaining inventory.
3. Retains existing matching orders where possible, cancelling newest own orders first when reducing a level.
4. Uses a **cancel-only decision interval** if any cancellation is needed.
5. Keeps cancelled quantities reserved until an acknowledgement or fill removes them from the local registry.
6. Replans from the next observation and action, then submits only deficits and the requested market quantity.

This keeps an unchanged target from duplicating resting orders and avoids spending pending-cancellation inventory twice. A fake-agent regression test covers a fill racing with cancellation; a real-kernel test covers cancellation acknowledgement before the following market submission.

Full cancellation can remove more than the desired reduction when an individual order straddles a target. Replenishing it later loses that order's queue priority. The starter does not use ABIDES partial cancellation: the supplied path derives quantities from a request snapshot, so fill/cancel races need separate review before enabling it.

An unresolved market order also reserves inventory and blocks reallocation. There is no rejection/retry/timeout recovery state machine yet. Report unresolved commitments; do not silently free them.

The simulation agent starts with zero ABM holdings, and cumulative SELL fills make its holdings negative. The parent quantity `Q` is the external execution budget. Consequently:

```text
filled = -agent.get_holdings("ABM")
remaining = Q - filled
```

This bookkeeping convention is not a complete portfolio or borrowing model. All orders must belong to this one SELL task; mixed-side or unrelated orders are rejected.

## 8. Observation, reward, and episode end

### Reduced observation: `8 + 3L` values

The default observation is a flat 23-element `float32` vector:

| Slice | Contents |
|---|---|
| `0:8` | Time remaining, inventory remaining, committed inventory, spread, bid change from arrival, depth imbalance, one-step midpoint change, uncommitted inventory |
| `8:8+L` | Bid depth at consecutive ticks from the best bid |
| `8+L:8+2L` | Ask depth at consecutive ticks from the best ask |
| `8+2L:8+3L` | Own outstanding quantity at the action's SELL price levels |

Inventory and depth quantities are divided by initial quantity `Q`. Price differences are divided by `tick_size * price_scale_ticks`. Missing quoted ticks are zero-filled. Observations use only received market data and the agent's own state, not future events or the exchange's private order book.

This is **not RLTE's full observation**: order/cancellation flows, exact queue position, and complete feature parity are absent. Own outstanding quantity is not queue position. A missing, locked, or crossed two-sided observed book raises an error; the starter does not invent prices or fall back to an oracle.

### Reward

For SELL fills `(q,p)` during one step and the initial observed best bid `b0`:

$$
r_t=\frac{\sum q(p-b_0)}{Q}.
$$

Higher sell prices give higher reward. Reward is in native price units per initial share, not dollars or basis points. The denominator is the original parent quantity, not the shrinking remaining quantity. Fees and rebates are omitted.

At the intrinsic deadline, remaining inventory receives the explicit additional penalty:

$$
r_{\mathrm{terminal}}=-\frac{q_{\mathrm{remaining}}}{Q}\,
\texttt{terminal\_penalty\_ticks}\,\texttt{tick\_size}.
$$

**This is a penalty model, not forced liquidation.** No fictitious cash or fill is credited. Outstanding orders are not settled after the episode ends; closing/resetting discards that simulation instance. The penalty can materially change learned behavior and must be agreed with the team before research experiments.

Inventory completion or the execution deadline sets `terminated=True`. An earlier external kernel stop sets `truncated=True` without applying the intrinsic terminal penalty. The trainer bootstraps the critic only for an external truncation.

The adapter does not reuse the supplied discrete execution environment's SELL terminal calculation. A fully completed sale has zero remaining-inventory penalty; this is explicitly tested.

## 9. Configuration

`configs/smoke.json` records the defaults:

| Setting | Default |
|---|---:|
| Initial inventory | 100 shares |
| Limit levels | 5 |
| Tick size | 1 native price unit |
| Decision interval | 15 seconds |
| Horizon | 10 decisions / 150 seconds |
| Residual penalty | 100 ticks per unfilled share, normalized by Q |
| Price normalization scale | 10 ticks |

Use `--config configs/smoke.json` for an explicit configuration. Unknown configuration fields and invalid sizes are rejected. The ABIDES fixture warms up for five simulated seconds; RMSC-4 defaults to five minutes. The execution horizon must end before market close and the kernel stop time.

## 10. Full RMSC-4: the next integration milestone

The optional entry point is:

```bash
python -m abides_ln.smoke --backend abides-rmsc04 --repo-root .. --policy market --seed 7
```

**This command is an integration target, not a validated quickstart.** The provided RMSC-4 configuration imports an old pomegranate `GeneralMixtureModel`/`from_json` API, which the modern starter dependencies do not provide. Installing the newest pomegranate is not a demonstrated fix. Its agent population, timing, dependency stack, and data-publication behavior must be checked in an isolated environment before using it for training.

The adapter exposes `background_overrides` through its Python constructor for controlled experiments. Changes to agent counts, market times, or latency are changes to the experiment, not harmless implementation details. The adapter uses the supplied `config_add_agents` helper for RMSC-4; that helper regenerates the latency model when adding the execution agent.

Do not begin a long training job until the full-market acceptance checks in [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) pass. Do not compare toy/fixture returns with paper results.

## 11. Where to read and edit

| File | Responsibility |
|---|---|
| `src/abides_ln/config.py` | Execution parameters and dimensions |
| `src/abides_ln/distributions.py` | NumPy transform, inverse, density, variance schedule |
| `src/abides_ln/policy.py` | PyTorch actor, critic, sampling, score |
| `src/abides_ln/allocation.py` | Pure integer-allocation and rebalance planning |
| `src/abides_ln/bridge.py` | Dispatch through agent methods; pending-cancel reservation |
| `src/abides_ln/observations.py` | Shared feature and reward conventions |
| `src/abides_ln/spaces.py` | Valid simplex sampling and membership |
| `src/abides_ln/abides_runtime.py` | Source loading, compatible agent, exchange fixture |
| `src/abides_ln/live_abides.py` | Gymnasium reset/step over the actual kernel |
| `src/abides_ln/toy_env.py` | Synthetic test environment |
| `src/abides_ln/factory.py` | Backend selection |
| `src/abides_ln/smoke.py` | Random, market, inactive, and simple TWAP-like diagnostics |
| `src/abides_ln/train.py` | Fresh on-policy batches; one update per batch; checkpoints |
| `src/abides_ln/evaluate.py` | Checkpoint reload and held-out-seed diagnostic rollouts |
| `tests/` | Mathematics, execution invariants, gradients, and real-kernel tests |

Read `distributions.py` → `allocation.py` → `bridge.py` → `live_abides.py` → `policy.py` → `train.py` before changing the training algorithm. That makes the action's execution meaning clear before tuning a network.

## 12. Relationship to the supplied resources

This starter was grounded in the supplied source snapshot and the ABIDES-Gym, RLTE, and RegimeMoE materials. [docs/SOURCE_MAP.md](docs/SOURCE_MAP.md) maps the relevant original files and records source hashes. It does not claim to match the latest GitHub branch.

Important deliberate differences from the supplied RLTE implementation include the stable transform, retaining latent samples, an explicit linear-variance schedule, all actor-output biases initialized to `-1`, asynchronous cancellation accounting, reduced observations, and residual penalty instead of final market liquidation. Preserve these distinctions when reporting results.

The project repository is [RegimeMoE-Exec, ABIDES branch](https://github.com/hiepday3324/RegimeMoE-Exec/tree/ABIDES). Interface references: [Gymnasium migration guide](https://gymnasium.farama.org/introduction/migration_guide/), [handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/), and [PyTorch distributions](https://docs.pytorch.org/docs/stable/distributions.html).

For attribution and retained ABIDES notices, see [NOTICE.md](NOTICE.md) and [COPYING.ABIDES.txt](COPYING.ABIDES.txt). Agree a license for the team's new project code before publishing it; this starter does not make that decision for the team.
