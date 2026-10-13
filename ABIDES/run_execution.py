"""Run the original execution MDP with single LN or three-expert MoE."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
for package in ('abides-core', 'abides-markets', 'abides-gym'):
    sys.path.insert(0, str(root / package))


def main():
    import numpy as np
    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    from abides_gym.execution.moe import ObservableSignals, RegimeMoEPolicy, demo_experts
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('moe', 'logistic-normal'), default='moe')
    parser.add_argument('--market', choices=('fixture', 'rmsc04'), default='fixture')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--checkpoint', help='directory containing manifest.json and F/G/A.pt')
    parser.add_argument('--limit-levels', type=int, default=2)
    args = parser.parse_args()
    env = OriginalGymAllocationEnv(limit_levels=args.limit_levels)
    if args.market == 'fixture':
        from abides_gym.execution.fixture import fixture_config
        from abides_gym.execution.config import ExecutionConfig
        config = ExecutionConfig(initial_inventory=env.parent_order_size,
                                 limit_levels=args.limit_levels, step_seconds=60)
        env.background_config_pair = (lambda seed, **kw: fixture_config(seed, config, 30), {})
    metadata = {'trained': False, 'status': 'untrained demo'}
    router = None
    if args.checkpoint:
        from abides_gym.execution.learning import load_bundle
        experts, router, metadata = load_bundle(args.checkpoint)
        if experts[0].action_dim != args.limit_levels + 2:
            parser.error('checkpoint action dimension disagrees with --limit-levels')
    else:
        experts = demo_experts(args.limit_levels + 2)
    policy = RegimeMoEPolicy(experts, router=router, seed=args.seed)
    signals = ObservableSignals()
    rng = np.random.default_rng(args.seed)
    env.seed(args.seed)
    total = 0.
    print(json.dumps({'policy': args.policy, 'market': args.market, 'trained': bool(metadata.get('trained', False)), 'seed': args.seed}))
    try:
        observation = env.reset()
        for step in range(100):
            if args.policy == 'moe':
                action, diagnostics = policy.act(observation, signals.observe(env.gym_agent))
            else:
                action, diagnostics = experts[1].act(observation, rng), {}
            observation, reward, done, info = env.step(action)
            total += float(reward)
            print(json.dumps(dict(diagnostics, step=step+1, action=action.tolist(), reward=float(reward),
                                  executed=info['executed_quantity'], remaining=info['remaining_quantity'],
                                  outstanding=info['outstanding_quantity'], phase=info['allocation']['phase'], done=bool(done))))
            if done:
                print(json.dumps({'completed': True, 'steps': step+1, 'total_reward': total, 'trained': bool(metadata.get('trained', False))}))
                return
        raise RuntimeError('safety limit reached before termination')
    finally:
        env.close()


if __name__ == '__main__':
    main()
