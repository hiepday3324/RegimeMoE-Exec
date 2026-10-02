# Original source map

Paths below are relative to the supplied `RegimeMoE-Exec` source directory. No original files were edited. The package is based on that snapshot, not a verified current GitHub revision.

| Original path | What to learn or verify |
|---|---|
| `RLTE/rl_files/actor_critic.py` | `AgentLogisticNormal`, latent dimension, Gaussian scale, actor loss, initialization |
| `RLTE/simulation/agents.py` | `RLAgent.generate_order`, target allocation, rounding, price levels, reward, final liquidation |
| `ABIDES/abides-gym/abides_gym/envs/core_environment.py` | Original reset/step kernel handoff and legacy four-value step API |
| `ABIDES/abides-gym/abides_gym/envs/markets_execution_environment_v0.py` | Existing discrete actions, parent-order accounting, terminal reward |
| `ABIDES/abides-gym/abides_gym/experimental_agents/core_gym_agent.py` | Experimental-agent abstract interface |
| `ABIDES/abides-gym/abides_gym/experimental_agents/financial_gym_agent.py` | Wake, snapshot, reset step buffers, return control to environment |
| `ABIDES/abides-core/abides_core/kernel.py` | Direct-base agent discovery, action dispatch, event runner, termination |
| `ABIDES/abides-markets/abides_markets/agents/background_v2/core_background_agent.py` | Market subscriptions, raw snapshots, fill tracking |
| `ABIDES/abides-markets/abides_markets/agents/trading_agent.py` | Local pending/live order registry and execution/cancellation callbacks |
| `ABIDES/abides-markets/abides_markets/order_book.py` | Matching, cancellation, partial-cancel quantity semantics |
| `ABIDES/abides-markets/abides_markets/agents/exchange_agent.py` | Publication timing, message delivery, exchange-side order handling |
| `ABIDES/abides-markets/abides_markets/configs/rmsc04.py` | Reference population, market times, oracle, dependency on OrderSizeModel |
| `ABIDES/abides-markets/abides_markets/models/order_size_model.py` | Legacy pomegranate API requirement |
| `ABIDES/abides-markets/abides_markets/utils/__init__.py` | `config_add_agents` rebuilds the latency model |

## Mathematical and implementation choices

- The action is `[market, L limit targets, inactive]`, so Gaussian dimension is `L+1`.
- The paper-style schedule is linear in variance. The uploaded code's variable named `variance` is passed directly as a Normal scale and uses a different schedule. This starter's choice is explicit rather than silently copying the variable name.
- The uploaded RLTE actor code uses a score-function actor loss; this starter does not relabel it as PPO.
- The paper-style all-`-1` latent-output bias differs from the uploaded actor's special final latent bias.
- RLTE reallocates inside its simulator and liquidates at the end. This adapter introduces conservative asynchronous cancellation intervals and a residual penalty. That changes the execution problem.
- The default discrete ABIDES execution environment is not used for this package's observation, reward, or terminal accounting.

## Source SHA-256 fingerprints

These hashes identify the exact bytes inspected; line-ending conversion changes a hash. They are not commit IDs.

```text
ABIDES/abides-core/abides_core/kernel.py
cd15156eebcfacdfddfdd9e8f610cc74ee1ad7eec04bb7db775bdc28f4c0aeca

ABIDES/abides-markets/abides_markets/agents/trading_agent.py
250205362b63d284a6bf23d65135b4eb7c4f24a551d7135fa3320c4db2a64e60

ABIDES/abides-markets/abides_markets/agents/background_v2/core_background_agent.py
17a22c64e47e8e3d4e2f8cdfc251c830727558a1e745b6c47da720cc995c17cb

RLTE/rl_files/actor_critic.py
bbe66d54e0d1b4b2dfa0e5806078578e7606e9c4596eb1b6aff1f0e381df9dd2
```
