"""Check the real actor/critic on CPU/CUDA without importing Gym or running ABIDES."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda', help='cpu, cuda, cuda:N, or auto')
    args = parser.parse_args(argv)
    print(json.dumps(dict(event='device_check_start', requested_device=args.device)), flush=True)
    try:
        import numpy as np
        import torch
        folder = Path(__file__).resolve().parent / 'abides-gym/abides_gym/execution'
        devices = load_module('execution_device_check', folder / 'device.py')
        actor = load_module('execution_actor_check', folder / 'actor_critic.py')
        selected, info = devices.prepare_device(args.device)
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = actor.LogisticNormalActorCritic(11, 4, 64).to(selected)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        observation = torch.ones((8, 11), dtype=torch.float32, device=selected)
        latent = torch.full((8, 3), 0.3, dtype=torch.float32, device=selected)
        initial = [p.detach().clone() for p in model.parameters()]
        started = monotonic()
        logp, value = model.evaluate_latent(observation, latent, 0.5)
        loss = -logp.mean() + value.square().mean()
        loss.backward()
        if not all(p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                   and p.grad.device == selected for p in model.parameters()):
            raise RuntimeError('missing, nonfinite or incorrectly placed gradients')
        optimizer.step()
        devices.synchronize(selected)
        if not any(not torch.equal(old, p) for old, p in zip(initial, model.parameters())):
            raise RuntimeError('actor/critic parameters did not update')
        if not all(p.device == selected for p in model.parameters()):
            raise RuntimeError('model parameters are on the wrong device')
        with torch.no_grad():
            mu = model.actor(observation[0]).cpu().numpy()
            action = np.exp(np.append(mu, 0.) - max(float(mu.max()), 0.))
            action /= action.sum()
        if not np.isfinite(action).all() or not np.isclose(action.sum(), 1.):
            raise RuntimeError('CPU/NumPy policy bridge failed')
        print(json.dumps(dict(event='device_check_passed', **info,
                              actor_critic_forward_backward_verified=True,
                              parameter_device=str(next(model.parameters()).device),
                              numpy_bridge_verified=True, loss=float(loss.detach().cpu()),
                              check_seconds=round(monotonic()-started, 6),
                              **devices.memory_stats(selected))), flush=True)
        return 0
    except Exception as error:
        print(json.dumps(dict(event='device_check_failed', requested_device=args.device,
                              error_type=type(error).__name__, error=str(error))), flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
