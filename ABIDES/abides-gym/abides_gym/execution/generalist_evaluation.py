"""Evaluate one generalist using the transformed Gaussian mean.

This is a deterministic evaluation policy, not the mean of the transformed
Logistic-Normal distribution. Seed partition and model selection are the
caller's responsibility.
"""
import math
from time import monotonic

import numpy as np
import torch

from .distributions import logistic_transform
from .execution_cost import DEFINITION as COST_DEFINITION, cost_from_ledger, step_cost
from .fills import reconcile_fills
from .generalist_rollout import require_complete_episode


def evaluate_generalist(model, seeds, mean, scale, profile='xu2025',
                        progress=None, progress_every=10, fill_callback=None,
                        env_factory=None):
    """Evaluate a single actor without manufacturing F/A experts or a router.

    Results and optional reconciled fill callbacks follow ``learning.evaluate``.
    ``env_factory`` accepts ``(limit_levels, profile)`` and is injectable for
    focused tests. Each fresh environment is closed even if an episode fails.
    """
    if progress_every < 1:
        raise ValueError('progress_every must be positive')
    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    scale = np.asarray(scale, dtype=np.float32).reshape(-1)
    if (mean.shape != (11,) or scale.shape != (11,) or
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or
            np.any(scale <= 0)):
        raise ValueError('expected finite 11-feature preprocessing with positive scale')
    if model.action_dim < 3:
        raise ValueError('generalist action dimension must include limit levels')
    if env_factory is None:
        from .learning import make_env
        env_factory = make_env
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    results = []
    try:
        for seed in seeds:
            started = monotonic()
            env = None

            def report(event, **fields):
                if progress is not None:
                    progress(dict(event=event, seed=int(seed), mode='g',
                                  episode_elapsed_seconds=round(monotonic() - started, 3),
                                  **fields))

            def clock():
                value = getattr(getattr(env, 'kernel', None), 'current_time', None)
                return int(value) if value is not None else None

            total = slippage_reward = terminal_penalty = 0.
            step_costs, decision_steps = [], []
            try:
                report('evaluation_start', step=0)
                env = env_factory(model.action_dim - 2, profile)
                env.seed(int(seed))
                report('reset_start', step=0)
                obs = env.reset()
                report('reset_complete', step=0, simulation_time=clock())
                for step in range(100):
                    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
                    if obs.shape != (11,) or not np.isfinite(obs).all():
                        raise ValueError('expected 11 finite original Gym observation features')
                    x = (obs - mean) / scale
                    with torch.no_grad():
                        latent = model.actor(torch.as_tensor(x, dtype=torch.float32, device=device))
                    action = logistic_transform(latent.cpu().numpy())
                    if action.shape != (model.action_dim,):
                        raise ValueError('actor output dimension does not match action dimension')
                    obs, reward, done, info = env.step(action)
                    if done:
                        require_complete_episode(info)
                    total += float(reward)
                    slippage_reward += float(info.get('slippage_reward', 0.))
                    terminal_penalty += float(info.get('late_penalty_reward', 0.))
                    step_costs.append(step_cost(float(info['slippage_reward']) * env.parent_order_size,
                                                env.parent_order_size))
                    decision_steps.extend([step + 1] *
                                          (len(env.gym_agent.execution_fills) - len(decision_steps)))
                    if progress is not None and (step == 0 or (step + 1) % progress_every == 0 or done):
                        allocation = info.get('allocation') or {}
                        report('evaluation_step', step=step + 1, simulation_time=clock(),
                               executed=int(info['executed_quantity']),
                               remaining=int(info['remaining_quantity']),
                               outstanding=int(info.get('outstanding_quantity', 0)),
                               allocation_phase=allocation.get('phase'),
                               allocation_note=allocation.get('note'), done=bool(done))
                    if done:
                        break
                else:
                    raise RuntimeError('evaluation episode failed to terminate')
                fills = tuple(env.gym_agent.execution_fills)
                if len(fills) != len(env.gym_agent.episode_executed_orders):
                    raise ValueError('fill ledger and execution callback counts disagree')
                records, fill_pnl = reconcile_fills(
                    fills, seed=int(seed), entry_price_cents=float(env.entry_price),
                    parent_order_size=env.parent_order_size,
                    executed=info['executed_quantity'], remaining=info['remaining_quantity'],
                    slippage_reward=slippage_reward, terminal_penalty=terminal_penalty,
                    reward=total, direction=env.direction, decision_steps=decision_steps)
                execution_cost = math.fsum(step_costs)
                audited_cost = cost_from_ledger(records, env.parent_order_size, step + 1)
                if not math.isclose(execution_cost, audited_cost, rel_tol=1e-9, abs_tol=1e-8):
                    raise ValueError('step execution cost does not reconcile with fill ledger')
                if 'execution_cost' in info and not math.isclose(
                        execution_cost, float(info['execution_cost']), rel_tol=1e-9, abs_tol=1e-8):
                    raise ValueError('environment execution cost does not reconcile')
                result = dict(
                    seed=int(seed), mode='g', market_profile=profile,
                    reward=total, slippage_reward=slippage_reward,
                    terminal_penalty=terminal_penalty, executed=info['executed_quantity'],
                    remaining=info['remaining_quantity'], fill_count=len(fills),
                    fill_quantity=sum(fill.quantity for fill in fills), realized_fill_pnl=fill_pnl,
                    steps=step + 1, execution_cost=execution_cost,
                    execution_cost_definition=COST_DEFINITION,
                    action_selection='deterministic_transform_of_latent_mean')
                if fill_callback is not None:
                    fill_callback(int(seed), records, result)
                results.append(result)
            finally:
                if env is not None:
                    env.close()
    finally:
        model.train(was_training)
    return results
