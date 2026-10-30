# G and LN: paper configuration, executable configuration, and inspection guide

Verified 2026-10-30 (Asia/Saigon). Project root: `/home/doanduchieu001/RegimeMoE-Exec`.

Windows path: `\\wsl.localhost\Ubuntu\home\doanduchieu001\RegimeMoE-Exec`. The project, papers, audit, and command guide are stored under this root. See [G_TRAINING_COMMANDS.md](/home/doanduchieu001/RegimeMoE-Exec/G_TRAINING_COMMANDS.md) for launch commands. Historical raw result files retain the paths recorded when those runs were executed.
Source revision before this documentation change: `c7a7f9f0d5b4b002a8b825b9a1d06ea576ae4d66`.

This document prioritizes **training G while retaining ABIDES**. It extracts the LN recipe from the supplied paper, traces the local LN and G implementations, and separates defaults from settings actually saved in checkpoints. Commands for training, profit measurement, and timing are at the end.

**Finding:** standalone G in `paper` mode now implements the baseline LN policy family, network widths, initialization, variance schedule, and loss equations described in RLTE. That is configuration alignment, not evidence that G has reproduced LN's learned performance. The collector remains sequential with variable-length ABIDES episodes. The local RLTE source itself differs from the paper in several training settings; G's `rlte-code` mode preserves those mathematical choices with its own ABIDES collection and preprocessing. Neither mode reproduces every detail of the reference implementation. LNVR, the separate learned-variance variant, is outside baseline LN/G.

## 1. Which source defines which model?

| Name used here | Meaning and source |
| --- | --- |
| LN paper | Cheridito & Weiss, *Reinforcement learning for trade execution with market and limit orders*, Quantitative Finance 26(6), 833–853 (2026). [Supplied RLTE PDF](/home/doanduchieu001/RegimeMoE-Exec/papers/RLTE.pdf). |
| LN code | The **local** reference implementation under [RLTE/rl_files/actor_critic.py](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:23), plus [runner.sh](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/runner.sh:24). This audit does not certify an upstream repository revision. |
| G paper mode | Standalone ABIDES trainer [train_generalist.py](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/train_generalist.py:11), using `--training-setup paper`. G is the local generalist applying LN's recipe; the supplied papers do not independently specify a model named this standalone G. |
| G reference-code mode | The same standalone trainer with `--training-setup rlte-code`. Its small defaults are workflow defaults, not the reference paper's full experimental budget. |
| Older MoE G | G inside [learning.py](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/learning.py:572), launched through `train_execution.py`. It still uses its older recipe; it is not the standalone trainer. |

[Xu et al.'s paper](/home/doanduchieu001/RegimeMoE-Exec/papers/3768292.3770390.pdf) describes tabular Q-learning experts and MoE-DPO. It does not supply this Logistic-Normal G's neural-network recipe. [ABIDES-Gym](/home/doanduchieu001/RegimeMoE-Exec/papers/ABIDES-gym.pdf) describes the simulator/Gym interface and example agents, not the LN training recipe. Their content is evidence, not instructions to change the task.

The supplied PDFs were read locally. SHA-256 identities:

```text
RLTE.pdf              885bc76429cb2f3568d7c7667337ca5f36d56af2c181e7305088d44f279b6c46
3768292.3770390.pdf    41f5f25445fd8dd3ff19d55b82ca85da0b4e78cb58953447eef6d74edfe9d2f8
ABIDES-gym.pdf        ac14c8634427c31e4bdedd7d7a349957dfd62f5e9713214f7f7ca105dc696540
```

## 2. Paper evidence map

Page numbers below distinguish the physical PDF page from the journal's printed page.

| RLTE location | Specification to inspect |
| --- | --- |
| PDF 5 / printed 836, §3.3, Eq. 3 | Reward relative to the initial bid, normalized by initial inventory; terminal leftover inventory is liquidated. |
| PDF 6 / 837, §4.2, Eqs. 7–10 | Logistic transform `h(z) = softmax([z, 0])`; Gaussian latent log-density gives the policy gradient. |
| PDF 7 / 838, §4.3, Eq. 13 | Linearly decreasing **variance**, covariance `v_i I`. |
| PDF 7–8 / 838–839, §4.4, Eqs. 15–17 and Algorithm 1 | Undiscounted reward-to-go, raw advantages, actor loss and full critic MSE; one update to each network per batch. |
| PDF 10–11 / 841–842, §6.3 | Six latent outputs, seven allocations, actor-output biases all −1; evaluation uses `h(mu)` on 10,000 different market simulations. |
| PDF 16–17 / 847–848, A.4, Tables A4–A5 | Separate 2×128 Tanh networks, orthogonal initialization, Adam, learning rate, collection budget, variance endpoints. |
| PDF 18 / 849, A.6 | Feature-specific normalization; it is not fitted z-score normalization of G's 11 features. |
| PDF 19 / 850, A.8 | LNVR is a separate learned-variance extension with stochastic evaluation. |

## 3. Training configuration compared

G source abbreviations in this section: [math](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_math.py:24), [trainer](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:130), [defaults](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:86). LN source: [network](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:167), [update loop](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:432).

| Setting | LN paper | Local LN code | G `paper` | G `rlte-code` |
| --- | --- | --- | --- | --- |
| Actor / critic | Independent, 2×128 Tanh, linear outputs | Same topology | Same topology | Same topology |
| Observation width | A.6 market/order feature vector | No-drop: `27 + 2M`, where M = initial lots; drift-drop removes 6 | 11 ABIDES features | Same 11 |
| Action / latent width | 7 / 6: market, 5 limits, inactive | 7 / 6 | Default 7 / 6 | Default 4 / 3: market, 2 limits, inactive |
| Hidden-layer orthogonal gain | 0.01 | sqrt(2) | 0.01 | sqrt(2) |
| Critic-output gain | 0.01 | 1 | 0.01 | 1 |
| Actor-output gain | 1e−5 | 1e−5 | 1e−5 | 1e−5 |
| Actor-output biases | All −1 | All −1 except final latent +1 | All −1 | All −1 except final latent +1 |
| Other biases | 0 | 0 | 0 | 0 |
| Exploration | Linear variance 1 → 0.1 | Linear **std** 1 → 0.32 | Linear variance 1 → 0.1 | Linear std 1 → 0.32 |
| Return target | Complete undiscounted reward-to-go | GAE, gamma=lambda=1; bootstraps nonterminal rollout edges | Complete undiscounted reward-to-go | Same complete-return collector |
| Policy advantage | Raw return − value | Standardized, sample std + 1e−8 | Raw, detached | Standardized, detached |
| Total critic contribution | MSE | 0.25 × MSE | MSE | 0.25 × MSE |
| Optimizer | Adam, lr 5e−4 | Adam, lr 5e−4, eps 1e−5 | Same explicit lr/eps | Same explicit lr/eps |
| Adam betas / decay | Not specified in audited paper recipe | Library defaults | Library defaults | Library defaults |
| LR schedule | Constant in Table A4 | Constant by default; annealing flag available | Constant, hardcoded | Constant, hardcoded |
| Epochs / minibatches | One update per batch | Defaults 1 / 1 | One optimizer step on whole batch | Same |
| PPO policy clipping | Not part of Eqs. 15–17; A.4 says no clipping | Ratio computed but unused in policy loss | None | None |
| Entropy regularization | Not in stated loss | Entropy logged, not added to loss | None | None |
| Gradient clipping | No clipping specified in A.4 recipe | No gradient-clipping call | Norm measured, no clipping | Same |
| Exported policy | Final trained policy evaluated | Final in-memory model | Final update | Highest validation mean reward |
| Evaluation action | `h(mu)` | `h(mu)` | `h(mu)` | `h(mu)` |

**Variance versus standard deviation matters throughout training.** With zero-based update `i` and `H` updates, G paper mode passes `sqrt(1 - 0.9*i/(H-1))` to `Normal`; code mode passes `1 - 0.68*i/(H-1)`. The paper's final std is about 0.316228. Similar endpoints do not make the intermediate schedules equivalent. See [ln_std](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_math.py:55) and LN's [Normal constructor](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:210).

For G, `R_t = sum(reward[t:terminal])`, `A_t = stop_gradient(R_t - V(s_t))`, and `L_actor = -mean(A_t * log p(z_t|s_t))`. Paper mode adds `mean((V-R)^2)`. Code mode standardizes A, computes `0.5*MSE`, then weights it by another 0.5. The `[z,0]` transform fixes the inactive reference logit. Saved z is held fixed during differentiation; the omitted simplex Jacobian has no policy-parameter gradient for a fixed sampled action. See [sampling/log-probability](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/actor_critic.py:46) and [loss](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_math.py:82).

`h(mu)` is the deterministic transform of the latent mean, **not** the expected Logistic-Normal action. G and LN baseline do not learn the scheduled covariance. G can produce continuous allocations across all seven components when five limit levels are enabled; this does not establish equal learned execution behavior.

Adam epsilon 1e−5 is a code choice, not a value stated in the audited paper. In the inspected PyTorch environment the implicit Adam defaults are betas `(0.9, 0.999)`, weight decay 0 and AMSGrad false. Hidden width, learning rate, epsilon, loss weights and schedule endpoints are hardcoded in standalone G, not exposed CLI arguments.

### Collection, budgets, and seed semantics

| Setting | LN paper / full runner | G paper defaults | G code-mode defaults |
| --- | --- | --- | --- |
| Parallel environments | 128 | 1, sequential collection | 1, sequential collection |
| Batch | 128×100 transitions = 1,280 ten-step trajectories | 1,280 complete ABIDES episodes | 2 complete episodes |
| Updates | 400 | 400 | 2 |
| Total training | 5,120,000 transitions / 512,000 ten-step trajectories | 512,000 complete episodes; actual transitions depend on episode lengths | Normally 4 complete episodes; at least 2 transitions needed in each batch |
| Model seed | Paper does not give numerical seed; local LN default 0 | 7 | 7 |
| Market randomness | LN workers start at seed+i, then continue RNG streams across resets | Distinct market seeds in increasing order | Pool sampled with replacement |
| Training seed allocation | Not a pool of 512,000 integer seeds in LN code | Auto-sized reserved interval, default 7…512006 | Pool 7…1030 (1,024 seeds) |
| Calibration | Paper uses A.6 feature scales | None | One inactive training-seed episode |
| Validation | No separate best-validation selection in local LN path | 2 seeds from 1000000; final update by default | Same seeds, every update |
| Internal test | 10,000 simulations in paper/full runner | **2 by default**, independently configurable | 2 |

G weights all collected transitions equally in the loss. Because ABIDES episodes vary in length, this does not guarantee equal weight per episode or equal transitions per update to LN's ten-step experiment. Its `--batch-episodes` is not a `--num-steps` argument. A larger tensor batch or CUDA device does not add parallel market workers. G sets PyTorch CPU threads to 1 ([trainer line 142](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:142)).

Fresh G training seeds include any calibration reservation and advance by committed episode count; interrupted, uncommitted batches are replayed on resume. All reserved training seeds, validation seeds and internal test seeds are excluded from standalone holdout evaluation. See [seed checks](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:47) and [fresh seed calculation](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:150).

Local LN's default `seed=0`, `eval_seed=100` causes 28 overlapping initial worker seeds when using 128 workers: training 0…127 versus evaluation 100…227. The LN launch example below explicitly changes eval_seed to 1000000. That is a documented correction to the launcher, not a claim that the unmodified runner has disjoint seeds. See [training workers](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:374), [evaluation workers](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:569), and [reset behavior](/home/doanduchieu001/RegimeMoE-Exec/RLTE/simulation/market_gym.py:182).

## 4. Exact executable configurations

### G: CLI and API resolve the same defaults

There is no JSON/YAML configuration loader. [parse_config](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/train_generalist.py:11) sends CLI values to [resolve_config](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:86); direct `run_generalist` calls resolve through the same function. `--output` is required and `--resume` is an invocation flag, so neither appears inside the resolved training configuration.

Actual resolved `paper` defaults, extracted with the current parser:

```json
{
  "profile": "xu2025",
  "device": "cpu",
  "training_setup": "paper",
  "limit_levels": 5,
  "seed": 7,
  "train_start": 7,
  "train_seeds": 512000,
  "seed_strategy": "fresh",
  "validation_start": 1000000,
  "validation_seeds": 2,
  "test_start": 2000000,
  "test_seeds": 2,
  "observation_normalization": "fixed-units",
  "normalizer_seeds": 0,
  "updates": 400,
  "batch_episodes": 1280,
  "validation_every": 400
}
```

Actual resolved `rlte-code` defaults:

```json
{
  "profile": "xu2025",
  "device": "cpu",
  "training_setup": "rlte-code",
  "limit_levels": 2,
  "seed": 7,
  "train_start": 7,
  "train_seeds": 1024,
  "seed_strategy": "replay",
  "validation_start": 1000000,
  "validation_seeds": 2,
  "test_start": 2000000,
  "test_seeds": 2,
  "observation_normalization": "training-inactive",
  "normalizer_seeds": 1,
  "updates": 2,
  "batch_episodes": 2,
  "validation_every": 1
}
```

Mode defaults can be explicitly overridden: for example, `--training-setup rlte-code --limit-levels 5` uses seven components with reference-code math. Therefore inspect the resolved/saved configuration, not just the mode name. Fresh mode automatically reserves `normalizer_seeds + updates * max(batch_episodes, minimum_episodes)` seeds; its minimum is 1 for paper and 2 for code mode. Insufficient budgets, overlap, unknown API keys, invalid counts and seeds beyond uint32 are rejected.

### LN: raw Python defaults differ from runner overrides

The dataclass has repeated assignments; the last assignment is active. In particular, default evaluation episodes are **10**, lots **40**, and total transitions **50**, despite larger values appearing earlier in the file. See [Args](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:23).

| Argument group | Effective raw `Args()` values |
| --- | --- |
| Identity / output | `exp_name='log_normal'`, `tag=None`, `run_directory='runs'`, `run_name=None` |
| Randomness / device | `seed=0`, `eval_seed=100`, `torch_deterministic=True`, `cuda=True` |
| Saving / evaluation | `save_model=True`, `evaluate=True`, `n_eval_episodes=10` |
| Market | `env_type='strategic'`, `num_lots=40`, `terminal_time=150`, `time_delta=15`, `drop_feature='drift'` |
| Collection | `total_timesteps=50`, `num_envs=1`, `num_steps=10` |
| Optimization | `learning_rate=0.0005`, `anneal_lr=False`, `gamma=1`, `gae_lambda=1`, `num_minibatches=1`, `update_epochs=1` |
| Loss flags | `norm_adv=True`, `clip_coef=0.5`, `clip_vloss=False`, `ent_coef=0`, `vf_coef=0.5` |
| Derived fields | Declared as 0; runtime recomputes `batch_size=num_envs*num_steps`, `minibatch_size=batch_size//num_minibatches`, `num_iterations=total_timesteps//batch_size`. Raw defaults yield batch 10 and 5 updates. |

The [full runner](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/runner.sh:33) changes collection to 128 environments ×100 steps ×400 updates, evaluation to 10,000, removes feature dropping, and sweeps three markets ×two inventory sizes (20/60) ×two algorithms (LN/Dirichlet): **12 jobs**. Its debug branch uses 2×20×4 =160 transitions and 10 evaluation episodes. An inherited nonempty shell `tag` activates a different horizon/size branch in [runner.sh line 83](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/runner.sh:83); the single-job command at the end calls Python directly.

Local LN's `--cuda` flag is not consulted by the actual device choice: it selects the last visible GPU when CUDA is available ([device selection](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:353)). Hide GPUs with `CUDA_VISIBLE_DEVICES=""` for an explicit CPU run. `run_directory` is unused and `run_name` is recomputed; outputs go to hardcoded `models/`, `rewards/`, and `tensorboard_logs/` under RLTE. Model weights alone are saved; there is no equivalent to G's full optimizer/RNG resume artifact in this script.

### Observation preprocessing and the environment boundary

G uses `(observation - mean) / scale`. Paper mode saves zero mean and the fixed scales below; code mode defaults to [inactive-rollout calibration](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:29), with empirical mean and `max(population_std, 1)` per feature. Calibration uses only training seeds and is frozen for training and evaluation.

| Index | ABIDES feature | Fixed scale / resulting unit |
| --- | --- | --- |
| 0–4 | Holdings fraction, time fraction, holdings minus time, book imbalance, five-level imbalance | 1; preserve dimensionless values |
| 5 | Log-price impact | 0.0001; basis points |
| 6 | Spread | 10 cents; units of ten cents |
| 7 | Midprice minus last trade | 10 cents |
| 8–10 | Three midprice changes | 10 cents each |

The authoritative feature names/scales are in [generalist_config.py](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:12); the original state assembly is in [markets_execution_environment_v0.py](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/envs/markets_execution_environment_v0.py:465). These scales are an explicit ABIDES adaptation, not paper-specified optimal values.

LN A.6 scales price changes by 10 ticks, queue volumes by estimated long-run queue sizes, net order flows by the preceding interval's realized buy+sell volume of the same order type, drift by preceding midprice, time by horizon, inventory by initial inventory, active-order sizes by current inventory, order levels by K, and queue positions by 50. It includes order-specific inputs that G's 11-feature state does not contain. The local no-drop vector has 67 inputs at 20 lots or 147 at 60 lots ([feature construction](/home/doanduchieu001/RegimeMoE-Exec/RLTE/simulation/agents.py:930)).

Keeping ABIDES is the agreed scope. The relevant environment settings are in [market_environment_kwargs](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/config.py:5): Xu profile, SELL, 1,000 shares, first decision 09:30:30, five-minute decisions, deadline 16:00. The final interval is 270 seconds. `ExecutionConfig.horizon_steps=10` and `step_seconds=60` in that file are fixture defaults; they do **not** set this Gym environment's actual horizon. [make_env](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/learning.py:40) creates the real environment. Terminal receipt draining remains unverified, and one saved internal test ended with two shares remaining. Training alignment does not resolve these environment facts.

## 5. Where and how execution works

| Step | Function / location | Behavior to inspect |
| --- | --- | --- |
| 1. Resolve configuration | [train_generalist.parse_config](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/train_generalist.py:11) → [resolve_config](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_config.py:86) | Apply mode defaults, validate budgets and disjoint seeds. |
| 2. Create learner | [run_generalist](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:130) → [LNGeneralist](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_math.py:24) | Prepare device, seed model/sampler, initialize independent networks and Adam. |
| 3. Preprocess | [trainer line 196](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:196) | Use fixed units or fit the frozen legacy normalizer. |
| 4. Collect | [collect_episode](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:53) | New seeded ABIDES environment per episode, stochastic Gaussian latent, simplex action, rewards until done. 100-step guard raises if unfinished. |
| 5. Execute allocations | [OriginalGymAllocationEnv](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/envs/markets_execution_allocation.py:45) → [allocation logic](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/allocation.py:21) → [bridge](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/bridge.py) | Validate weights, convert remaining inventory into integer targets, manage cancellations and submissions through the exchange bridge. |
| 6. Learn | [update loop](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:205) → [episode_returns / generalist_loss](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_math.py:72) | Complete returns per episode, concatenate transitions, one backward/Adam step, log actual episodes and transitions. |
| 7. Select and publish | [validation/export](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_training.py:255) → [GeneralistStorage](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_storage.py:120) | Paper final model or code-mode validation winner; internal test; atomic artifact publication and resume state. |
| 8. Benchmark G | [run_evaluation](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/evaluate_generalist.py:23) → [evaluate_generalist](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/generalist_evaluation.py:18) | Verify artifact hash, strict-load actual dimensions, retain saved preprocessing, reject overlapping holdout seeds, deterministic policy, reconcile/export fills. |

For LN, follow [Args](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:23) → [derived batch configuration](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:307) → [AsyncVectorEnv](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:381) → [rollout](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:440) → [GAE](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:470) → [loss/update](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:505) → [save and embedded evaluation](/home/doanduchieu001/RegimeMoE-Exec/RLTE/rl_files/actor_critic.py:559).

### Saved artifacts are the authority for an existing run

| G artifact | Inspect for |
| --- | --- |
| `run.json` | Immutable identity: resolved settings at `config.config`, device, preprocessing contract, partitions, source/runtime fingerprint. |
| `status.json` | Last committed update/episode/transition counts and running/failed/complete status. A killed process may leave stale status. |
| `training_resume.pt` | Model, optimizer, RNG, sampler, normalizer, committed counters and selected model. Resume requires matching configuration, source, runtime and device. |
| `manifest.json` | Exported model metadata, actual training metrics, validation/test results, weights hash. |
| `G.pt` | Exported standalone G weights. It is not an F/A/router bundle. |
| Evaluation JSON + `.fills/` | Completed holdout results, actual compute device, checkpoint hash, runtime/environment information, and one reconciled fill ledger per seed. |

Current saved evidence:

| Artifact | Recorded configuration and completed work |
| --- | --- |
| [generalist-ln-paper-smoke-20261030](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/checkpoints/generalist-ln-paper-smoke-20261030/manifest.json) | Paper mode, 7 actions, hidden 128, CPU; 2 updates ×1 episode, seeds 7/8, **18 transitions**, final update 2 exported. Validation 1000000, internal test 2000000. |
| [generalist-ln-xu-readme-smoke-20261028](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/checkpoints/generalist-ln-xu-readme-smoke-20261028/manifest.json) | Historical legacy-style metadata: 4 actions, CPU, 2 updates, 2 total training episodes, **12 transitions**, best-validation export. `training_setup` was not recorded. |
| [generalist-ln-xu-smoke-20261028](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/checkpoints/generalist-ln-xu-smoke-20261028/manifest.json) | Same historical budget/dimensions; do not relabel it as a current paper-mode run. |

The existing [implementation verification record](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/results/generalist-paper-fix-20261030/verification.json) reports 101 passing focused tests and CPU training/resume/evaluation checks. Those tests were run for the preceding implementation change, not rerun as a full suite for this document. No completed 400×1,280 training run, convergence result, or CUDA performance benchmark is established here.

The saved current-paper source fingerprint is `f49703bcf780fb4e2fd10b2d42756820bc066ef5440244aa73704bc16760fdfd`. The paper smoke's weights SHA-256 is `dc744347520943c8193a025d9657ec990bd1d988fb594eb1992de4a0c4bf6a3d`. Older checkpoints remain evaluable with their saved preprocessing; current source identity checks prevent silently resuming older code under new training semantics.

The older MoE training path remains distinct: [G construction](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/learning.py:572) uses 2×64 hidden layers, std 0.5 and lr 3e−4; [train_stage](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/learning.py:189) scales returns by 1/1000 and clips gradient norm at 1. `benchmark_xu2025_baseline.py` expects the MoE bundle; use `evaluate_generalist.py` for standalone G.

## 6. Profit and execution-time definitions

For SELL fills with initial parent size Q, fixed initial reference p0 and fills `(q_j, p_j)`, G's realized fill profit is `sum((p_j-p0)*q_j)` **in simulator cents**. `slippage_reward` divides it by Q, yielding cents per parent-order share. This is execution profit relative to the initial reference, not gross sale proceeds or account investment return. `reward = slippage_reward + terminal_penalty`; keep all three fields. [Reconciliation source](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/fills.py:61).

G's reference is the initial observed **midprice** ([assignment](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/envs/markets_execution_environment_v0.py:407)). LN uses initial **bid**, with reward in its simulator price units per initial lot ([LN reward](/home/doanduchieu001/RegimeMoE-Exec/RLTE/simulation/agents.py:617)). Paper reports ticks per initial lot. Do not directly compare raw G and LN numbers without reconciling units and reference definitions.

| Measurement | Definition and scope |
| --- | --- |
| `execution_cost` | `sum_over_steps(abs(net_step_PnL))/Q`, cents per parent share. Neither elapsed time nor necessarily `abs(total_profit)`. [Source](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/execution_cost.py:10). |
| Whole evaluation wall time | `perf_counter` around the evaluator subprocess: imports, model loading, environment construction/reset, simulations, policy calls and export. |
| Per-episode rollout wall time | Final `evaluation_step.episode_elapsed_seconds`; includes setup/reset and rollout, excludes subsequent ledger reconciliation/export. Rounded to milliseconds in current logger. |
| Simulated full-fill time | Last exchange `execution_time_ns` minus first-decision clock from `reset_complete`, divided by 1e9. Only defined for fully executed orders. Incomplete episodes get null, with completion rate reported separately. |
| Quantity-weighted fill time | `sum(q_j*(fill_time_j-first_decision))/sum(q_j)`; executed shares only, not an estimate of time to fill unexecuted shares. |
| Simulated episode duration | Terminal decision-boundary clock minus first-decision clock. Can exceed the timestamp of the final exchange fill. |
| Policy-only inference latency | Not isolated by these commands. |

Use exchange matching timestamps, not receipt timestamps ([ledger fields](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/abides-gym/abides_gym/execution/fills.py:13)). Report mean and sample standard deviation with actual n; full-fill means exclude incomplete orders and must be read with completion rate. A one-seed smoke has no sample-standard-deviation estimate. A 100-seed evaluation of one checkpoint measures market-seed variation, not variation over independently trained models.

### Checks performed for this document

The embedded G benchmark command below was executed with the saved paper smoke on CPU, one holdout seed (3000000). It completed 1,000 shares in 15 decision steps: profit **1.601 cents/share**, total fill PnL **1,601 cents**, terminal penalty 0, execution cost 23.986 cents/share. Measured process wall time was **27.1664 seconds** and rollout wall time **15.151 seconds** on this execution. Simulated full-fill time was **4,226.231716572 seconds**, versus a **4,500-second** episode boundary. These are workflow-validation measurements from one undertrained checkpoint, not a performance benchmark or convergence claim.

Complete command-check evidence is retained in [results/g-ln-config-audit-20261030](/home/doanduchieu001/RegimeMoE-Exec/ABIDES/results/g-ln-config-audit-20261030/verification.json), including raw report/log, fill ledger, per-seed CSV and summary. Raw paths in those records retain the original `/tmp/g-ln-config-audit/benchmark-smoke` execution location; the copied evidence is beside the verification record. Shell syntax, G parser configurations, and LN parser arguments were checked. LN training and the full G/100-seed budgets below were **not executed** for this documentation task.

## 7. Commands: inspect, train, and benchmark

### 7.1 Environment and configuration inspection

Use the already installed ABIDES interpreter (or an equivalent restored environment from the [project README](/home/doanduchieu001/RegimeMoE-Exec/README.md)). The installed RLTE environment is separate; the ABIDES interpreter lacks `tyro`, required by the LN launcher. The local RLTE `requirements.txt` omits some required packages and is not a verified complete installation recipe.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
"$ABIDES_PY" ABIDES/check_execution_device.py --device cpu
"$ABIDES_PY" ABIDES/train_generalist.py --help
"$ABIDES_PY" ABIDES/evaluate_generalist.py --help

# Resolve settings without creating a run or starting training.
"$ABIDES_PY" - <<'PY'
import json
import sys
sys.path.insert(0, 'ABIDES')
from train_generalist import parse_config
for mode in ('paper', 'rlte-code'):
    _, config = parse_config(['--output', 'unused', '--training-setup', mode])
    print(mode, json.dumps(config, indent=2))
PY
```

### 7.2 Start a short G workflow check

This uses two training episodes, one final-validation episode and one internal-test episode. Logs and wall-time files are siblings of the artifact directory so they do not violate the trainer's fresh-directory check.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
set -o pipefail
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_RUN="ABIDES/checkpoints/g-paper-smoke-$(date +%Y%m%dT%H%M%S)-$$"
mkdir -p ABIDES/checkpoints
/usr/bin/time -f 'training_process_wall_seconds=%e' -o "${G_RUN}.wall.txt" \
  "$ABIDES_PY" -u ABIDES/train_generalist.py \
  --output "$G_RUN" --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2 \
  2>&1 | tee "${G_RUN}.log"
```

### 7.3 Start G with the paper trajectory/update budget

This is a large **unexecuted launch example**: 512,000 complete ABIDES training episodes, plus two validation and 10,000 internal test episodes. It matches the paper's trajectory/update counts, not its parallelism or guaranteed transition count. CPU is explicit. `--device cuda` changes the learner only and requires a successful device check; it does not parallelize ABIDES.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
set -o pipefail
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_RUN="ABIDES/checkpoints/g-paper-full-$(date +%Y%m%dT%H%M%S)-$$"
mkdir -p ABIDES/checkpoints
/usr/bin/time -f 'training_process_wall_seconds=%e' -o "${G_RUN}.wall.txt" \
  "$ABIDES_PY" -u ABIDES/train_generalist.py \
  --output "$G_RUN" --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 10000 \
  --updates 400 --batch-episodes 1280 --validation-every 400 \
  2>&1 | tee "${G_RUN}.log"
```

Resume either run with the **same existing output path and the identical training arguments**, adding `--resume`; use a new sibling log/time filename to preserve previous logs. Do not rerun the line that assigns a new `G_RUN`. Keep total updates unchanged because the variance schedule depends on it. Completed runs are verified/reused, not trained for additional updates.

### 7.4 Benchmark G profit, wall time, and simulated fill time

Set the checkpoint explicitly. The example points to the existing paper smoke so it is runnable; replace it with the completed training directory to measure a trained model. Use `G_BENCH_EPISODES=1` for a workflow check, 100 for a larger market-seed evaluation, or 10000 to request the paper's evaluation count in ABIDES. Seeds start at 3000000 and must be disjoint from the checkpoint's entire reserved partitions; the evaluator checks this.

The command saves all raw results, logs, per-seed fills, a CSV, a summary with units/n/std, and subprocess timing. It fails rather than reporting partial runs as complete. Each output directory must be new. CPU is explicit; use the same device and comparable machine load when comparing wall times.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec
ABIDES_PY=/home/doanduchieu001/miniforge3/envs/abides/bin/python
G_CHECKPOINT=ABIDES/checkpoints/generalist-ln-paper-smoke-20261030
G_BENCH_DIR="ABIDES/results/g-profit-time-$(date +%Y%m%dT%H%M%S)-$$"
G_BENCH_EPISODES=100
"$ABIDES_PY" - "$G_CHECKPOINT" "$G_BENCH_DIR" "$G_BENCH_EPISODES" <<'PY'
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

checkpoint, destination, count = sys.argv[1:]
count = int(count)
if count < 1:
    raise ValueError('trajectory count must be positive')
root = Path.cwd()
entrypoint = root / 'ABIDES/evaluate_generalist.py'
if not entrypoint.is_file():
    raise RuntimeError('run this command from the RegimeMoE-Exec repository root')
checkpoint = Path(checkpoint).resolve()
out = Path(destination).resolve()
out.mkdir(parents=True, exist_ok=False)
report_path = out / 'evaluation.json'
command = [sys.executable, '-u', str(entrypoint), '--checkpoint', str(checkpoint),
           '--output', str(report_path), '--seed-start', '3000000',
           '--trajectories', str(count), '--device', 'cpu']
events = {}
started = time.perf_counter()
with (out / 'evaluation.log').open('x', encoding='utf-8') as log:
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        log.write(line)
        log.flush()
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or 'seed' not in event:
            continue
        seed_events = events.setdefault(int(event['seed']), {})
        if event.get('event') == 'reset_complete':
            seed_events['start'] = event
        if event.get('event') == 'evaluation_step' and event.get('done'):
            seed_events['end'] = event
            print('Finished seed', event['seed'], flush=True)
    return_code = process.wait()
wall_seconds = time.perf_counter() - started
timing = dict(command=command, return_code=return_code,
              evaluation_process_wall_seconds=wall_seconds)
(out / 'process.json').write_text(json.dumps(timing, indent=2) + '\n')
if return_code:
    raise SystemExit('evaluation failed; inspect ' + str(out / 'evaluation.log'))
report = json.loads(report_path.read_text())
expected = list(range(3000000, 3000000 + count))
if report['status'] != 'complete' or [r['seed'] for r in report['results']] != expected:
    raise RuntimeError('evaluation did not complete the requested seed set')
rows = []
for result in report['results']:
    seed = result['seed']
    start_event, end_event = events[seed]['start'], events[seed]['end']
    start_ns = int(start_event['simulation_time'])
    end_ns = int(end_event['simulation_time'])
    with Path(report['fill_ledgers'][str(seed)]).open(newline='') as stream:
        fills = list(csv.DictReader(stream))
    quantities = [int(f['quantity']) for f in fills]
    fill_times_ns = [int(f['execution_time_ns']) for f in fills]
    executed = sum(quantities)
    if executed != result['executed'] or executed != result['fill_quantity']:
        raise RuntimeError('fill quantity mismatch')
    if any(t < start_ns or t > end_ns for t in fill_times_ns):
        raise RuntimeError('fill timestamp outside measured episode')
    complete = result['remaining'] == 0 and executed > 0
    row = {key: result[key] for key in
           ('seed', 'slippage_reward', 'reward', 'terminal_penalty',
            'realized_fill_pnl', 'execution_cost', 'executed', 'remaining', 'steps')}
    row.update(
        complete=complete,
        rollout_wall_seconds=end_event['episode_elapsed_seconds'],
        simulated_episode_seconds=(end_ns - start_ns) / 1e9,
        simulated_full_fill_seconds=(max(fill_times_ns) - start_ns) / 1e9
        if complete else None,
        simulated_quantity_weighted_fill_seconds=
        sum(q * (t - start_ns) for q, t in zip(quantities, fill_times_ns)) / executed / 1e9
        if executed else None)
    rows.append(row)

def describe(key):
    values = [r[key] for r in rows if r[key] is not None]
    if any(not math.isfinite(v) for v in values):
        raise RuntimeError('nonfinite metric: ' + key)
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                sample_std=statistics.stdev(values) if len(values) > 1 else None)

metrics = ('slippage_reward', 'reward', 'terminal_penalty', 'realized_fill_pnl',
           'execution_cost', 'rollout_wall_seconds', 'simulated_episode_seconds',
           'simulated_full_fill_seconds', 'simulated_quantity_weighted_fill_seconds')
summary = dict(
    status='complete', trajectories=len(rows), seed_start=3000000,
    checkpoint=str(checkpoint), checkpoint_weights_sha256=report['checkpoint_weights_sha256'],
    training_setup=report['training_setup'], compute=report['compute'],
    evaluation_process_wall_seconds=wall_seconds,
    amortized_process_wall_seconds_per_episode=wall_seconds / len(rows),
    completion_rate=sum(r['complete'] for r in rows) / len(rows),
    metrics={key: describe(key) for key in metrics},
    units=dict(slippage_reward='cents per parent-order share',
               reward='cents per parent-order share, including terminal penalty',
               terminal_penalty='cents per parent-order share',
               realized_fill_pnl='total simulator cents',
               execution_cost='cents per parent-order share; sum of absolute step PnL',
               wall_times='real seconds', simulated_times='simulated seconds from first decision'),
    caveats=['full-fill time includes completed orders only; inspect n and completion_rate',
             'quantity-weighted fill time uses executed shares only',
             'rollout wall time includes reset and simulation, excludes later ledger export',
             'these times do not isolate policy inference latency'])
with (out / 'per_seed.csv').open('x', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
print(json.dumps(summary, indent=2, allow_nan=False))
print('Saved all evidence to', out)
PY
```

### 7.5 Optional local LN reference training and embedded evaluation

G remains in ABIDES. This separate command is for inspecting/running the existing LN reference, one strategic-market/20-lot job. It uses local LN-code math, not the paper corrections in G. The full command was parser-validated with the installed `rlte` interpreter but was **not trained**. A short LN workflow substitutes `--num-envs 2 --num-steps 20 --total-timesteps 160 --n-eval-episodes 10` (four updates).

```bash
cd /home/doanduchieu001/RegimeMoE-Exec/RLTE
RLTE_PY=/home/doanduchieu001/miniforge3/envs/rlte/bin/python
LN_TAG="config_audit_$(date +%Y%m%dT%H%M%S)_$$"
mkdir -p models rewards tensorboard_logs
mkdir "audit_${LN_TAG}"
CUDA_VISIBLE_DEVICES="" /usr/bin/time \
  -f 'total_process_wall_seconds=%e' \
  -o "audit_${LN_TAG}/wall_time.txt" \
  "$RLTE_PY" -u rl_files/actor_critic.py \
  --exp-name log_normal \
  --env-type strategic --num-lots 20 --drop-feature None \
  --terminal-time 150 --time-delta 15 \
  --seed 0 --eval-seed 1000000 \
  --num-envs 128 --num-steps 100 --total-timesteps 5120000 \
  --n-eval-episodes 10000 \
  --learning-rate 0.0005 --gamma 1 --gae-lambda 1 \
  --num-minibatches 1 --update-epochs 1 \
  --norm-adv --no-clip-vloss --vf-coef 0.5 --no-anneal-lr \
  --save-model --evaluate --tag "$LN_TAG" \
  > "audit_${LN_TAG}/train_and_eval.log" 2>&1
```

The embedded evaluation uses the final in-memory policy. Its `evaluation time:` line measures the evaluation loop after environment creation and initial reset; whole-process timing above includes training. Rewards are saved in `rewards/*.npz`; model state is in `models/*.pt`. The NPZ has no fill timestamps, so it cannot provide simulated order-completion time. The existing standalone reference evaluator files were not established as a generic checkpoint-evaluation interface.

Summarize the just-completed job using its unique tag. Actual reward count may exceed the requested count because vector workers can finish together. This command refuses ambiguous file matches and reports actual n. Keep these LN units separate from G cents/share.

```bash
cd /home/doanduchieu001/RegimeMoE-Exec/RLTE
RLTE_PY=/home/doanduchieu001/miniforge3/envs/rlte/bin/python
# Retain LN_TAG from the preceding launch; set it to that tag if using a new shell.
"$RLTE_PY" - "${LN_TAG:?Set LN_TAG to the completed run tag}" <<'PY'
import json
import re
import sys
from pathlib import Path
import numpy as np
tag = sys.argv[1]
matches = list(Path('rewards').glob('*_log_normal_' + tag + '.npz'))
if len(matches) != 1:
    raise RuntimeError('expected exactly one reward archive, found: ' + str(matches))
with np.load(matches[0], allow_pickle=False) as archive:
    rewards = np.asarray(archive['rewards'], dtype=float).reshape(-1)
if not len(rewards) or not np.isfinite(rewards).all():
    raise RuntimeError('reward archive is empty or nonfinite')
log = Path('audit_' + tag, 'train_and_eval.log').read_text()
times = re.findall(r'evaluation time:\s*([0-9.eE+-]+)', log)
if len(times) != 1:
    raise RuntimeError('expected one completed evaluation timing record')
summary = dict(
    archive=str(matches[0]), actual_episodes=len(rewards),
    mean_reward=float(rewards.mean()),
    sample_std=float(rewards.std(ddof=1)) if len(rewards) > 1 else None,
    reward_unit='LN simulator price units per initial lot, relative to initial bid',
    evaluation_loop_wall_seconds=float(times[0]),
    total_process_timing=Path('audit_' + tag, 'wall_time.txt').read_text().strip(),
    simulated_full_fill_seconds=None)
destination = Path('audit_' + tag, 'summary.json')
with destination.open('x') as stream:
    stream.write(json.dumps(summary, indent=2, allow_nan=False) + '\n')
print(json.dumps(summary, indent=2, allow_nan=False))
PY
```
