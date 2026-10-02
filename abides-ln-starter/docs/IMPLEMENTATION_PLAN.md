# Next implementation milestones

## Milestone 0 — working starter

- [x] Stable Logistic-Normal transform and inverse/density tests.
- [x] Correct action/latent dimensionality and joint Gaussian score.
- [x] Integer targets conserving inventory.
- [x] Outstanding and pending-cancellation quantities reserved.
- [x] Gymnasium reset/step interface and explicit terminal semantics.
- [x] CPU policy update, checkpoint save, and checkpoint reload.
- [x] Real ABIDES market fill, cancellation acknowledgement, target retention, deadline, and external-stop tests.

These checks establish a starting point, not paper reproduction.

## Milestone 1 — agree the research contract with Hiệp

Before scaling up, record decisions in a versioned experiment configuration:

- [ ] SELL only or both BUY and SELL? The latter needs mirrored prices, reward, and accounting tests.
- [ ] Parent quantity, decision frequency, horizon, and tick size.
- [ ] Arrival benchmark and reward units; transaction fees/rebates.
- [ ] Residual penalty versus cancel-and-liquidate, and any grace period for acknowledgements.
- [ ] Accept the starter's cancel-only intervals, or implement finer-grained asynchronous reconciliation.
- [ ] Exact observation features and which RLTE features are unavailable in ABIDES.
- [ ] Whether to reproduce the paper, reproduce the provided RLTE code, or deliberately modify it. They differ in initialization and exploration schedule.
- [ ] Training algorithm and budget. The starter is Monte Carlo actor-critic, not PPO.
- [ ] Named train/validation/test market seeds and regimes; never tune on the final test set.

## Milestone 2 — validate a realistic ABIDES market

- [ ] Establish an isolated, reproducible RMSC-4 dependency environment. Record Python, package versions, and source revision/hashes.
- [ ] Verify initial and subsequent observed two-sided books, timestamp freshness, and publication volume.
- [ ] Run market, inactive, simple TWAP-like, and passive-limit baselines across multiple seeds.
- [ ] Compare observed fill quantities, cash changes, order IDs, and cancellations with exchange logs.
- [ ] Inject partial fills before and during cancellation acknowledgement.
- [ ] Check limited liquidity, exhausted book side, unresolved market quantity, rejection, and timeout behavior. Never release uncertain inventory silently.
- [ ] Confirm no over-selling at any event boundary, not only at decision times.
- [ ] Validate pre-close deadline behavior and external truncations.
- [ ] Validate latency after `config_add_agents`; it regenerates the model in this snapshot.
- [ ] Profile memory, event throughput, and episode duration before requesting long training jobs.

The static-liquidity fixture cannot validate market realism, impact, regime adaptation, or passive fill quality.

## Milestone 3 — close execution-model gaps

For final market liquidation, do not simply submit `remaining` while limit orders are still live. Use an explicit sequence: stop new risk, request cancellation, account for racing fills, wait for acknowledgements, submit the confirmed uncommitted residual, await executions, then handle any genuinely unfilled quantity under a documented rule. Enforce a bounded settlement interval and a clear failure mode.

For partial cancellations, first verify that an in-flight request cannot reintroduce already-filled quantity. The initial bridge intentionally uses full cancellation.

If asynchronous queue position cannot be observed, document the proxy instead of naming own-order volume “queue position.” Distinguish received data from future or private simulator state.

## Milestone 4 — train and evaluate one generalist

- [ ] Restore/justify the feature set, reward, exploration schedule, and actor initialization.
- [ ] Choose training budget using separate validation runs, not two-update smoke tests.
- [ ] Evaluate completion rate, residual inventory, implementation shortfall, execution price, and variability across held-out market seeds.
- [ ] Separate costs from penalties; report units and sign conventions.
- [ ] Compare all methods on the same market setup, parent orders, fees, terminal rules, and seeds.
- [ ] Report distributions/uncertainty, not a single successful episode.
- [ ] Keep state/action/configuration schemas stable so later experts share one interface.

## Milestone 5 — support the later MoE work

After the single-expert baseline is validated, follow the team's RegimeMoE design: generalist training, specialist fine-tuning, frozen expert policies, observable regime features, and validation-only router tuning.

If the specified router combines expert action vectors, preserve that exact meaning. A convex combination of valid simplex actions is valid, but it is not automatically a mixture density with the same training likelihood. Do not reuse one expert's Gaussian log probability as the likelihood of a routed/averaged action.

No GitHub branch, commit, push, or pull request is created by this package. Review the files and test in the team repository before committing them.
