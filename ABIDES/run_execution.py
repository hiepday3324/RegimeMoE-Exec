"""Run the original execution MDP with single LN or three-expert MoE."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('moe', 'logistic-normal'), default='moe')
    parser.add_argument('--market', choices=('auto', 'fixture', 'rmsc04', 'xu2025'), default='auto')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--checkpoint', help='directory containing manifest.json and F/G/A.pt')
    parser.add_argument('--limit-levels', type=int, default=2)
    parser.add_argument('--device', default='cpu', help='trained policy device: cpu, cuda, cuda:N, or auto')
    args = parser.parse_args()
    if not args.checkpoint and args.device not in ('cpu', 'auto'):
        parser.error('CUDA requires --checkpoint; the untrained demo uses NumPy on CPU')
    import numpy as np
    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    from abides_gym.execution.moe import ObservableSignals, RegimeMoEPolicy, demo_experts
    from abides_gym.execution.config import market_environment_kwargs
    metadata = {'trained': False, 'status': 'untrained demo'}
    router = None
    if args.checkpoint:
        from abides_gym.execution.learning import load_bundle
        experts, router, metadata = load_bundle(args.checkpoint, device=args.device)
        if experts[0].action_dim != args.limit_levels + 2:
            parser.error('checkpoint action dimension disagrees with --limit-levels')
    else:
        experts = demo_experts(args.limit_levels + 2)
    market = args.market
    if market == 'auto':
        market = metadata.get('market_profile', 'rmsc04')
    if market == 'fixture':
        env = OriginalGymAllocationEnv(limit_levels=args.limit_levels)
        from abides_gym.execution.fixture import fixture_config
        from abides_gym.execution.config import ExecutionConfig
        config = ExecutionConfig(initial_inventory=env.parent_order_size,
                                 limit_levels=args.limit_levels, step_seconds=60)
        env.background_config_pair = (lambda seed, **kw: fixture_config(seed, config, 30), {})
    else:
        env = OriginalGymAllocationEnv(
            limit_levels=args.limit_levels,
            **market_environment_kwargs(market),
        )
    policy = RegimeMoEPolicy(experts, router=router, seed=args.seed)
    signals = ObservableSignals()
    rng = np.random.default_rng(args.seed)
    env.seed(args.seed)
    total = 0.
    print(json.dumps({'policy': args.policy, 'market': market, 'trained': bool(metadata.get('trained', False)),
                      'seed': args.seed, 'policy_device': str(getattr(experts[0], 'device', 'cpu'))}), flush=True)
    try:
        observation = env.reset()
        for step in range(100):
            if args.policy == 'moe':
                action, diagnostics = policy.act(observation, signals.observe(env.gym_agent))
                diagnostics['flow_excludes_execution_agent'] = signals.flow_excludes_agent
            else:
                action, diagnostics = experts[1].act(observation, rng), {}
            observation, reward, done, info = env.step(action)
            total += float(reward)
            # Plan fields describe dispatch at the start of this interval; the
            # outstanding orders below are the state after processing messages.
            outstanding_orders = [
                {'order_id': int(order_id), 'type': type(order).__name__,
                 'quantity': int(order.quantity),
                 'limit_price': int(order.limit_price) if hasattr(order, 'limit_price') else None,
                 'time_placed': int(order.time_placed)}
                for order_id, order in sorted(env.gym_agent.orders.items())
            ]
            print(json.dumps(dict(diagnostics, step=step+1, action=action.tolist(), reward=float(reward),
                                  executed=info['executed_quantity'], remaining=info['remaining_quantity'],
                                  outstanding=info['outstanding_quantity'], phase=info['allocation']['phase'],
                                  allocation_note=info['allocation']['note'],
                                  allocation_targets=info['allocation']['targets'],
                                  outstanding_orders=outstanding_orders,
                                  pending_cancel_ids=sorted(int(order_id) for order_id in
                                      env.gym_agent.pending_cancels.intersection(env.gym_agent.orders)),
                                  done=bool(done))), flush=True)
            if done:
                print(json.dumps({'completed': True, 'parent_completed': info['remaining_quantity'] == 0,
                                  'executed': info['executed_quantity'], 'remaining': info['remaining_quantity'],
                                  'steps': step+1, 'total_reward': total,
                                  'execution_cost': info['execution_cost'],
                                  'execution_cost_unit': 'cents/parent-order share',
                                  'trained': bool(metadata.get('trained', False))}), flush=True)
                return
        raise RuntimeError('safety limit reached before termination')
    finally:
        env.close()


if __name__ == '__main__':
    main()
