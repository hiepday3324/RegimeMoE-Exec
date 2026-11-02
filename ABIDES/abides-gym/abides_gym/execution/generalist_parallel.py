"""Spawned CPU simulators with central, frozen-policy batched inference."""
import multiprocessing as mp
from multiprocessing.connection import wait
from time import monotonic
import os
import traceback

import numpy as np
import torch

from .actor_critic import to_simplex
from .generalist_rollout import require_complete_episode
from .learning import finite_observation


def _worker(connection, factory, levels, profile):
    env = None
    try:
        torch.set_num_threads(1)
        while True:
            command, payload = connection.recv()
            if command == 'close':
                break
            if command == 'reset':
                if env is not None:
                    env.close()
                    env = None
                env = factory(levels, profile)
                env.seed(payload)
                result = env.reset()
            elif command == 'step':
                result = env.step(payload)
            else:
                raise ValueError('unknown worker command')
            connection.send(('ok', result))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class ParallelCollector:
    """One CPU environment per process; the caller owns the only policy.

    Every batch uses deterministic episode-local CPU noise streams. Worker
    count and readiness affect batching, not episode seed/noise assignment.
    Numerical matrix-kernel differences can still depend on batch size;
    bitwise replay across different scheduling orders is not guaranteed.
    """

    def __init__(self, workers, factory, levels, profile, timeout=600.):
        self.count = workers
        self.factory, self.levels, self.profile = factory, levels, profile
        self.timeout = timeout
        self.connections, self.processes = [], []

    def __enter__(self):
        context = mp.get_context('spawn')
        try:
            for _ in range(self.count):
                parent, child = context.Pipe()
                process = context.Process(target=_worker,
                    args=(child, self.factory, self.levels, self.profile), daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        # Outstanding simulator calls may be expensive; never wait indefinitely
        # after an exception or user interrupt. These are only our own children.
        for connection in self.connections:
            try:
                connection.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=1.)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.)
            if process.is_alive():
                process.kill()
                process.join()
        for connection in self.connections:
            connection.close()

    def _receive(self, slot):
        connection = self.connections[slot]
        if not connection.poll(self.timeout):
            raise TimeoutError('simulator worker {} exceeded {} seconds'.format(slot, self.timeout))
        try:
            status, payload = connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError('simulator worker {} exited without a result'.format(slot)) from error
        if status != 'ok':
            raise RuntimeError('simulator worker {} failed:\n{}'.format(slot, payload))
        return payload

    def collect(self, model, seeds, mean, scale, std, run_seed, episode_offset,
                progress=None):
        records = [None] * len(seeds)
        device = next(model.parameters()).device
        # Each slot has at most one outstanding request. Episode-local noise
        # and indexed records keep scheduling independent of seed assignment.
        pending, streams = {}, {}
        next_index = 0

        def dispatch(slot, index, command, payload):
            self.connections[slot].send((command, payload))
            pending[slot] = (index, command, monotonic() + self.timeout)

        def start_episode(slot):
            nonlocal next_index
            if next_index >= len(seeds):
                return
            index = next_index
            next_index += 1
            noise_seed = int(np.random.SeedSequence(
                [int(run_seed), int(episode_offset + index)]).generate_state(1)[0])
            streams[slot] = torch.Generator(device='cpu').manual_seed(noise_seed)
            records[index] = ([], [], [], None)
            dispatch(slot, index, 'reset', int(seeds[index]))

        for slot in range(min(self.count, len(seeds))):
            start_episode(slot)
        while pending:
            deadline = min(item[2] for item in pending.values())
            ready = wait([self.connections[s] for s in pending],
                         timeout=max(0., deadline - monotonic()))
            observations = {}
            for slot in sorted(list(pending)):
                index, command, expires = pending[slot]
                if self.connections[slot] not in ready:
                    if monotonic() >= expires:
                        raise TimeoutError('simulator worker {} exceeded {} seconds'.format(
                            slot, self.timeout))
                    continue
                del pending[slot]
                result = self._receive(slot)
                if command == 'reset':
                    observations[slot] = (index, result)
                    continue
                observation, reward, done, info = result
                obs_rows, latent_rows, rewards, _ = records[index]
                rewards.append(float(reward))
                if done:
                    require_complete_episode(info)
                    records[index] = (obs_rows, latent_rows, rewards,
                                      int(info['remaining_quantity']))
                    start_episode(slot)
                    if progress is not None:
                        progress(index, int(seeds[index]), len(rewards))
                else:
                    if len(rewards) >= 100:
                        raise RuntimeError('training episode failed to terminate')
                    observations[slot] = (index, observation)
            if not observations:
                continue
            slots = sorted(observations)
            inputs = np.stack([(finite_observation(observations[s][1]) - mean) / scale
                               for s in slots])
            with torch.no_grad():
                x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
                mu = model.actor(x)
                noise = torch.stack([torch.randn(model.action_dim - 1, generator=streams[s])
                                     for s in slots]).to(device)
                latents = mu + float(std) * noise
                actions = to_simplex(latents).cpu().numpy()
                latents = latents.cpu().numpy()
            for pos, slot in enumerate(slots):
                index, _ = observations[slot]
                obs_rows, latent_rows, _, _ = records[index]
                obs_rows.append(inputs[pos].copy())
                latent_rows.append(latents[pos].copy())
                dispatch(slot, index, 'step', actions[pos])
        return records

    def runtime(self):
        return dict(simulator_device='cpu', worker_pids=[p.pid for p in self.processes],
                    learner_pid=os.getpid(), start_method='spawn',
                    inference='central batched policy on learner device',
                    scheduling='ready-worker-refill-v1',
                    policy_rng='episode-seedsequence-cpu-v1')
