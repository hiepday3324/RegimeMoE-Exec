# Logistic-Normal actions in the original ABIDES-Gym execution environment

This is the implementation path agreed on 11 October 2026. It inherits the
original `SubGymMarketsExecutionEnv_v0` MDP and replaces its discrete action
mapping with inventory allocations. It does not use the older starter's custom
observations or reward. Training and MoE are outside this milestone.

## Run in the existing Python 3.8 ABIDES environment

Extract this updated repository to a new folder first so local uncommitted work
is not overwritten. Activate the existing `abides` environment. From the
repository root:

```bash
cd abides-ln-starter
python -m pip install --no-deps -e .
python -m abides_ln.original_gym_smoke --repo-root .. --fixture --policy market
python -m abides_ln.original_gym_smoke --repo-root .. --fixture --policy inactive
python -m abides_ln.original_gym_smoke --repo-root .. --fixture --policy logistic-normal --seed 7
python -m pytest -q tests --abides-repo ..
```

The editable install exposes `abides_ln` from this folder. `--no-deps` preserves
the already-installed environment packages; it does not install missing ABIDES
dependencies. Gym is required, but Ray and Torch are not needed by this rollout.
Use this checkout in a fresh Python process; restart an existing notebook kernel
to avoid mixing previously imported ABIDES packages with this version.

The fixture uses the actual Gym execution class, kernel, exchange, order book,
latencies and fill/cancellation callbacks, with static background liquidity.
It is an integration test, not the full RMSC-4 market or a performance result.

To use the original RMSC-4 defaults with your installed legacy dependencies:

```bash
python -m abides_ln.original_gym_smoke --repo-root .. --policy logistic-normal --seed 7
```

Omitting `--fixture` selects RMSC-4. It still requires the legacy pomegranate
API (`GeneralMixtureModel`); a current pomegranate release is not a drop-in
replacement. The supplied Python 3.8 environment pins are retained. Do not
reinstall the entire historical `ABIDES/requirements.txt` just to use this
change: that file already contains conflicting psutil pins and interpreter/tool
requirements and was not repaired by this task.

## What runs

1. The original environment produces an observation (default shape `(11, 1)`).
2. The demonstration samples `z ~ N(0, I)` with K+1 coordinates.
3. `logistic_transform(z)` produces K+2 allocations: market, K limits, inactive.
4. The overridden action mapper sends one `ALLOCATION` instruction.
5. The Gym agent reconciles inventory targets and calls the existing order APIs.
6. The inherited `step` advances the kernel once and computes the original next
   observation, step reward and terminal decision.

The demonstration uses fixed Gaussian parameters, not a trained network. No
optimizer or policy update is called. The `market` and `inactive` options are
boundary-action baselines, not Logistic-Normal samples.

K defaults to 2 for the four-category example and is configurable with
`--limit-levels`. This is not a dimension imposed by the paper. The `--tick-size`
default is 1 native ABIDES price unit (one cent for this snapshot).

## Use from another policy

```python
import numpy as np
from abides_ln.original_gym import make_original_gym_env
from abides_ln.distributions import logistic_transform

env = make_original_gym_env(repo_root="..", limit_levels=2)
env.seed(7)
observation = env.reset()
rng = np.random.RandomState(7)
done = False
while not done:
    # Replace these parameters with actor(observation.reshape(-1)) later.
    mean = np.zeros(3)
    std = np.ones(3)
    allocation = logistic_transform(rng.normal(mean, std))
    observation, reward, done, info = env.step(allocation)
env.close()
```

This keeps the original four-return Gym API. It is not a Gymnasium wrapper.
The existing optional `LogisticNormalActorCritic` can be constructed with
`observation_dim=env.observation_space.shape[0]` and
`action_dim=env.action_space.shape[0]`; flatten observations before forwarding
them through that network. The old `train.py` still targets the earlier starter
MDP and has not been adapted or validated for this new integration.

## Allocation and cancellation semantics

- Allocate the remaining parent quantity, using direction-normalized fills.
- Use RLTE's sequential ties-to-even rounding and send rounding leftovers to
  inactive inventory.
- For sell limits, use observed best bid + level * tick size.
- Retain existing orders when they fit the target. Cancel excess/out-of-range
  orders in full, newest first, preserving older orders where possible.
- If cancellation is necessary, that decision interval is cancel-only. Replan
  at the next policy decision after confirmations. Never spend a cancellation's
  budget while it is still outstanding. This deliberately differs from RLTE's
  atomic cancellation/reallocation and may sacrifice queue priority.
- A pending market order is treated as committed inventory. In this exchange,
  an unfilled market-order remainder may stay unresolved in the agent ledger;
  the adapter waits conservatively instead of risking over-execution. Thin-book
  recovery is not implemented here.
- Empty observed bids raise an explicit error: no limit-price reference is
  invented. Missing-liquidity behavior is not a claimed completed feature.
- One vector remains one environment step. There is no argmax and no repeated
  `env.step` call for its individual components.

`info['allocation']` records the plan's phase, targets, cancellations,
submissions and note. `requested_allocation`, `executed_quantity`,
`remaining_quantity`, and `outstanding_quantity` provide inspection data.

## Inherited behavior and narrowly scoped fixes

Original defaults remain: RMSC-4, 1,000 parent shares, 60-second decision interval,
30-second first interval, 10-minute execution window, and existing state/reward
functions. Direction defaults to SELL to follow the draft. `order_fixed_size`
remains an inherited constructor parameter but no longer controls allocation
orders. There is no forced terminal liquidation; the original residual-quantity
penalty applies. The simulation stops being stepped at `done`, even if passive
orders remain outstanding; this is not an exchange-wide order cancellation.

Changes to ABIDES source:

| File | Change and reason |
| --- | --- |
| `abides-core/abides_core/kernel.py` | Recognize inherited Gym agents through their MRO so the allocation agent can subclass the real FinancialGymAgent. |
| `abides-gym/abides_gym/__init__.py` | Make Ray registration optional; preserve it when Ray is installed. |
| `abides-gym/abides_gym/envs/core_environment.py` | Draw seeds with either the old RandomState or newer Generator API. |
| `abides-gym/abides_gym/envs/markets_execution_environment_v0.py` | Reset episode-local fields; compute terminal quantity error using signed direction correctly and honor the exact-completion setting. |
| `abides-markets/abides_markets/models/order_size_model.py` | Import pomegranate at model construction so importing the Gym classes does not require the full market dependency. The actual RMSC-4 model remains unchanged. |

The uploaded SELL penalty computed `abs(holdings - parent_size)` even though
sell execution makes holdings negative. At -1,000 holdings and parent size 1,000,
it penalized an error of 2,000. The correction uses executed = -holdings for SELL.
Penalty coefficients and the step reward are unchanged.

## Validation performed

On Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Gym 0.26.2,
Gymnasium 0.29.1 and pytest 9.1.1, using source paths rather than changing the
package's Python 3.8 install constraints:

- `python -m pytest -q tests --abides-repo ..`: **60 passed, 1 skipped**. The
  optional Torch policy test module was skipped because Torch is absent.
- Market-only real Gym fixture: 1 step, 1,000 filled, zero remaining, zero
  terminal quantity penalty.
- Seeded Logistic-Normal real Gym fixture: 10 steps, 862 filled, 138 remaining,
  total reward -138 with seed 7. This is a plumbing result, not a quality claim.
- New tests check inherited methods/defaults, simultaneous split submissions,
  cancellation confirmations, retained order IDs, per-episode reset, terminal
  arithmetic, invalid-action rejection and deterministic seeded traces.

The RMSC-4 command was attempted and stopped at its missing legacy pomegranate
dependency. Full RMSC-4 simulation and execution in the user's Python 3.8
environment are **not verified here**. Existing smoke/fixture results do not
claim otherwise. Tests do not claim all possible exchange race conditions are
exhaustively covered.

## Paper follow-up retained

The draft's phrase “original state/reward/dynamics” refers to Cheridito–Weiss,
whereas this integration intentionally inherits ABIDES-Gym. Its terminal and
cancellation semantics also differ from RLTE. Describe these adaptations in
the paper; do not claim exact RLTE reproduction. No paper file was modified.
