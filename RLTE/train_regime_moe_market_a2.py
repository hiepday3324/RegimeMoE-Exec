"""A2 exploration ablation: independent copy of the immutable A1 V6 trainer.

Use --generalist-network-init rlte-gains --actor-initialization paper
--generalist-std-schedule rlte-linear-std --training-scope generalist.
Only G training exploration changes: Normal(scale)=1.0-0.68*k/(K-1).
The legacy-variance branch, F/A scale, deterministic validation, and selected
checkpoint scale remain unchanged. Resume only this A2 runner's own outputs.
The default output names are separate from V6/A1; never resume A1 checkpoints.

RegimeMoE V6: all G/F/A/router/test stages stay in ONE target market.

Place beside RLTE/rl_files/MOE.py, simulation/, config/, initial_shape/.
Train three independent suites by choosing --market noise, flow or strategic,
with a NEW --output-dir for each market/inventory. No cross-market weights.
Each suite: train G -> deepcopy selected G into F AND A with new optimizers ->
fine-tune F/A -> freeze experts -> validation-only router BO -> same-market test.

Critical V6 change: Noise and Flow NEVER create a Strategic environment.
For them F/A are full episodes selected at t=0 BEFORE any execution action:
 score = mean((initial [OBI, MOF, price_drift] - G-start mean) / G-start std).
F selects score > --regime-threshold; A selects score < -threshold (default 0).
Statistics come ONLY from G TRAIN episode starts and stay frozen. This is an
explicit NEW causal pressure heuristic; it is NOT a profit label, NOT guaranteed
future favorable/adverse conditions and NOT prescribed by the original paper.
No timestep masking, reward-based episode selection or test-data calibration.
Candidates rejected at reset receive no action. Accepted live simulator slots
run to termination, including terminal liquidation. No fallback to Strategic.
In the Strategic suite only, F/A retain forced strategic BUY/SELL respectively;
G, router calibration and final test keep the original random direction.

Actor-critic architecture/loss, advantage normalization, Adam optimizers, norm
clipping, variance schedule and validation-best selection preserve V4/V5.
Default actor init remains repository; --actor-initialization paper explicitly
selects all-negative final latent biases. This is a MoE extension, not exact
reproduction of the original single-LN-per-market paper or of Training-phase
RLTE(8)'s cross-market G design. F/A specialization must be checked empirically.

Windows FULL GPU example, one suite:
 python train_regime_moe_market_v6.py --market noise --lots 20 --device cuda --workers 4 --output-dir regime_market_runs/noise20_v6
For Flow/Strategic change --market and output directory; --lots 60 selects 60.
Resume: repeat the EXACT command plus --resume. V4/V5 checkpoints cannot resume
this new protocol. Original source/checkpoints are never overwritten.
Full budget per suite: G=400 x1280 trajectories; F/A=100 x1280 each. Filtering
adds reset/warm-up work and does not guarantee faster training or higher reward.
Final benchmark: G/F/A/MoE, same original market/seeds, 10000 episodes each.
Default final inference deterministic; --evaluation-mode stochastic uses sampling.
--evaluation-mode both evaluates both modes on the same frozen checkpoint/seeds.
Training actions stay stochastic. Expert selection, specialization and router BO
use deterministic expert actions; market dynamics retain their fixed-seed randomness.
New runs calibrate one deterministic-validation router shared by all final modes.
--evaluate reuses the saved router and preserves its actual calibration provenance,
including stochastic-validation calibration in older V6 checkpoints; no BO rerun.
--policies moe reduces benchmark to MoE but removes expert comparison.
--check-pipeline is a tiny FUNCTIONAL check, not research performance evidence.
--evaluate only finalized V6 checkpoints; it never trains or calibrates router.

Training ablations (opt-in): --generalist-network-init rlte-gains preserves the
native AgentLogisticNormal gains and keeps --actor-initialization's bias choice.
--training-diagnostics adds deterministic, detached probes without sampling.
--training-scope generalist saves a standalone selected G; no F/A, BO or final
benchmark is run. --stop-at-generalist-update 40 stops at an update boundary,
keeping --generalist-updates 400 as the exploration horizon. Resume the same
configuration with --resume and omit the stop flag to continue to update 400.
--generalist-std-schedule legacy-variance retains A1 exploration exactly.
--generalist-std-schedule rlte-linear-std uses linear standard deviation for G
training only. Losses, optimizers, clipping and checkpoint selection are unchanged.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import multiprocessing
import os
import random
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

VERSION = 6
A1_REFERENCE_SHA256 = {
    'train_regime_moe_market_v6.py': '3ff1bf3c898a1d176aefa8ab3e90ac183a2b94560f54322c8407c3945ee2b246',
    'evaluate_generalist_ablation_v6.py': '89407daa5eaa482fdc4428afbd709dc2b2c6f75bd789c9c9563beb7812e203f8',
}
REGIME_DOCUMENT = dict(name='RegimeMoE (2).pdf',pages=13,
    sha256='22e7eaa0716f3307d9f56d03ae15a3ba3790bd600ef4cc6c5ac8f8ed72c7cf8c',
    signal_statistics='(33), train data only',memberships='(39)-(40)',
    signal_importance='(50)',evidence='(52)-(56)',routing_weights='(64)-(69)',
    action_mixture='(70), (106)',expert_training='(78)-(83)',
    router_optimization='(84)-(91)',stochastic_test='(92)-(106)',pipeline='(111)')
MARKETS = ('noise', 'flow', 'strategic')
POLICIES = ('generalist','favorable','adverse','moe')


def json_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def csv_write(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value,(list,dict)) else value
                             for key,value in row.items()})
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024*1024), b''):
            digest.update(data)
    return digest.hexdigest()


def returns_to_go(rewards):
    total, result = 0., []
    for reward in reversed(rewards):
        total += float(reward)
        result.append(total)
    return result[::-1]


def variance_at(index, count):
    if count < 2 or not 0 <= index < count:
        raise ValueError('Invalid variance schedule.')
    return 1 - .9 * index/(count-1)


def generalist_exploration_at(index, count, schedule='legacy-variance'):
    """Return (actual variance, Normal standard deviation), with a fixed horizon."""
    if schedule=='legacy-variance':
        variance=variance_at(index,count)
        return variance,math.sqrt(variance)
    if schedule!='rlte-linear-std':raise ValueError('Unknown Generalist std schedule.')
    if count<2 or not 0<=index<count:raise ValueError('Invalid standard deviation schedule.')
    standard_deviation=1.0-.68*index/(count-1)
    return standard_deviation**2,standard_deviation


def generalist_exploration_metadata(schedule, count):
    if schedule=='legacy-variance':
        return dict(parameter='variance',formula='1 - 0.9*k/(K-1)',
                    normal_scale='sqrt(variance)',horizon=count,index_base=0)
    if schedule!='rlte-linear-std':raise ValueError('Unknown Generalist std schedule.')
    return dict(parameter='standard_deviation',formula='1.0 - 0.68*k/(K-1)',
                normal_scale='sigma',horizon=count,index_base=0)


def configuration_fingerprint(config):
    """Bind artifacts to scientific settings AND the actual runner/native sources."""
    encoded=json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class GeneralistTrainingStopped(Exception):
    """A completed update was checkpointed; this is not a completed stage."""
    def __init__(self, progress):
        super().__init__('Generalist stopped at the requested update boundary.')
        self.progress=progress


def initialize_generalist(base,torch,lots,device,network_init='legacy',actor_initialization='repository'):
    if network_init not in ('legacy','rlte-gains') or actor_initialization not in ('repository','paper'):
        raise ValueError('Unknown Generalist initialization or actor bias mode.')
    expert=base.LogisticNormalExpert(27+2*lots,7).to(device)
    for network in [expert.actor_mean,expert.critic]:
        layers=[layer for layer in network if isinstance(layer,torch.nn.Linear)]
        if len(layers)!=3:raise AssertionError('Native architecture is not the expected 2x128 network.')
        if network_init=='legacy':
            for layer in layers:
                torch.nn.init.orthogonal_(layer.weight,gain=.01);torch.nn.init.zeros_(layer.bias)
    if network_init=='legacy':
        torch.nn.init.orthogonal_(expert.actor_mean[-1].weight,gain=1e-5)
    # The gains treatment must not also change the baseline allocation prior.
    with torch.no_grad():
        bias=torch.full_like(expert.actor_mean[-1].bias,-1.0)
        if actor_initialization=='repository':bias[-1]=1.0
        expert.actor_mean[-1].bias.copy_(bias)
    expert.set_std(1.)
    return expert


def layer_gradient_norms(expert,torch):
    result={}
    for name,layer in expert.named_modules():
        if isinstance(layer,torch.nn.Linear):
            terms={key:float(value.grad.detach().double().square().sum().cpu())
                   if value.grad is not None else 0. for key,value in layer.named_parameters(recurse=False)}
            result[name]=dict(norm=math.sqrt(sum(terms.values())),
                              **{key+'_norm':math.sqrt(value) for key,value in terms.items()})
    return result


def activation_diagnostics(expert,probe,torch):
    result={}
    with torch.no_grad():
        for name,network in [('actor',expert.actor_mean),('critic',expert.critic)]:
            value=probe
            for index,layer in enumerate(network):
                value=layer(value)
                detail=dict(rms=float(value.double().square().mean().sqrt().cpu()),
                            state_std=float(value.std(dim=0,unbiased=False).mean().cpu()))
                if isinstance(layer,torch.nn.Tanh):
                    detail['saturation_fraction_abs_gt_0_95']=float((value.abs()>.95).float().mean().cpu())
                result[f'{name}.{index}']=detail
    return result


def state_fingerprint(module):
    """Stable hash of actual tensors, used to bind calibration to frozen experts."""
    return tensor_state_fingerprint(module.state_dict())


def tensor_state_fingerprint(state):
    import numpy as np
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        array=np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(name.encode());digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def audit_router_trace(trace):
    """Check the PDF equations against a real recorded inference decision."""
    import numpy as np
    def array(key):
        data=np.asarray(trace[key],dtype=np.float64)
        if not np.isfinite(data).all():raise FloatingPointError('Non-finite PDF trace: '+key)
        return data
    def close(observed,expected,label):
        if observed.shape!=expected.shape or not np.allclose(observed,expected,atol=5e-6,rtol=1e-5):
            raise AssertionError('RegimeMoE PDF equation mismatch: '+label)
    raw,mean,std,signs=[array(key) for key in ['raw_signals','training_signal_mean','training_signal_std','signal_signs']]
    beta,theta,tau=[array(key) for key in ['beta','theta','tau']]
    if any(a.shape!=(3,) for a in [raw,mean,std,signs,beta,theta,tau]):
        raise AssertionError('PDF router must use exactly three observable signals.')
    if (std<=0).any() or (theta<=0).any() or (tau<=0).any() or not np.isin(signs,[-1.,1.]).all():
        raise AssertionError('Invalid PDF normalization or threshold/softness parameters.')
    normalized=(raw*signs-mean)/std
    close(array('normalized_signals'),normalized,'(33)')
    alpha=np.exp(beta-beta.max());alpha/=alpha.sum()
    close(array('alpha'),alpha,'(50)')
    mf=np.exp(-np.logaddexp(0.,-(normalized-theta)/tau))
    ma=np.exp(-np.logaddexp(0.,-(-normalized-theta)/tau))
    close(array('favorable_membership'),mf,'(39)')
    close(array('adverse_membership'),ma,'(40)')
    ef=float(alpha@mf);ea=float(alpha@ma)
    evidence=np.array([ef,1-abs(ef-ea),ea])
    close(array('evidence'),evidence,'(52)-(56), order F/G/A')
    weights=evidence/evidence.sum()
    close(array('weights'),weights,'(64)-(69)')
    actions=array('expert_actions');final=array('final_action')
    if actions.shape!=(3,7) or (actions<0).any():raise AssertionError('Invalid F/G/A simplex actions.')
    close(actions.sum(-1),np.ones(3),'(30), (71)')
    close(final,(weights[:,None]*actions).sum(0),'(70), (106)')
    if final.shape!=(7,) or (final<0).any() or not math.isclose(float(final.sum()),1.,abs_tol=1e-6):
        raise AssertionError('Final action is outside the simplex.')


def load_backend(project_root):
    """Use the native model/simulator directly; never import the old trainer."""
    import importlib
    import importlib.metadata
    import platform
    import subprocess
    import numpy as np
    import torch
    root=Path(project_root).resolve()
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'rl_files'))
    native=importlib.import_module('MOE')

    def environment(settings,market_type,seed,forced_direction=None):
        return native.make_market(market_type,settings.num_lots,settings.terminal_time,
                                  settings.time_delta,settings.drop_feature,seed,
                                  forced_direction=forced_direction)

    def verify_environment(env,settings,market_type,forced_direction=None):
        execution=env.agents[env.execution_agent_id];initial=env.agents['initial_agent']
        if env.execution_agent_id!='rl_agent' or execution.initial_volume!=settings.num_lots:
            raise ValueError('Environment execution agent/inventory differs from protocol.')
        if execution.terminal_time!=150 or execution.time_delta!=15 or execution.drop_feature is not None:
            raise ValueError('Expected horizon=150, interval=15, full observation.')
        if initial.initial_bid!=1000 or initial.initial_ask!=1001:
            raise ValueError('Expected initial bid/ask=1000/1001.')
        if env.action_space.shape!=(7,) or env.observation_space.shape!=(27+2*settings.num_lots,):
            raise ValueError('Native environment observation/action dimensions differ.')
        strategic=env.agents.get('strategic_agent')
        if market_type=='strategic':
            if strategic is None or strategic.forced_direction!=forced_direction:
                raise ValueError('Incorrect strategic direction configuration.')
            if (strategic.time_delta,strategic.market_order_volume,strategic.limit_order_volume)!=(3,1,2):
                raise ValueError('Expected strategic interval/market/limit sizes=3/1/2.')
        elif strategic is not None or forced_direction is not None:
            raise ValueError('Non-strategic market cannot have a strategic direction override.')

    def runtime_metadata():
        versions=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=str(np.__version__))
        for name in ['gymnasium','scipy','scikit-learn','pandas','sortedcontainers']:
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]='unavailable'
        commit=dirty=None
        try:
            commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,stderr=subprocess.DEVNULL,text=True).strip()
            dirty=bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],
                                               cwd=root,stderr=subprocess.DEVNULL,text=True).strip())
        except (OSError,subprocess.CalledProcessError):pass
        paths=['simulation/agents.py','simulation/market_gym.py','config/config.py',
               'limit_order_book/limit_order_book.py','rl_files/actor_critic.py','rl_files/MOE.py',
               'initial_shape/noise_65.npz','initial_shape/noise_flow_65.npz']
        missing=[relative for relative in paths if not (root/relative).is_file()]
        if missing:raise FileNotFoundError('Missing native RLTE files: '+', '.join(missing))
        return dict(versions=versions,git_commit=commit,tracked_worktree_dirty=dirty,
                    source_sha256={relative:file_hash(root/relative) for relative in paths},
                    argv=list(sys.argv),python_executable=sys.executable,platform=platform.platform())

    return SimpleNamespace(PROJECT_ROOT=root,EXPERT_NAMES=native.EXPERT_NAMES,
        LogisticNormalExpert=native.LogisticNormalExpert,SignalNormalizer=native.SignalNormalizer,
        RegimeMoE=native.RegimeMoE,extract_router_signals=native.extract_router_signals,
        environment=environment,verify_environment=verify_environment,runtime_metadata=runtime_metadata)


def simulator_worker(connection, project_root, lots, backend_module=None):
    """Each process owns isolated markets; only the parent uses CUDA."""
    import importlib
    import traceback
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import numpy as np
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(Path(project_root) / 'rl_files'))
    environments = {}
    totals = {}
    def pack_info(env, info):
        strategic = env.agents.get('strategic_agent')
        return dict(time=float(info['time']), volume=float(info['volume']), reward=float(info['reward']),
                    passive_fill_rate=float(info['passive_fill_rate']),
                    strategic_direction=strategic.direction if strategic is not None else None)
    try:
        backend = load_backend(project_root) if backend_module is None else importlib.import_module(backend_module)
        if backend_module is None:
            import torch
            torch.set_num_threads(1)
        settings = SimpleNamespace(num_lots=lots, terminal_time=150, time_delta=15,
                                   drop_feature=None, device='cpu', gamma=1.0,
                                   market_types=['noise', 'flow', 'strategic'], deterministic=False)
        while True:
            command, payload = connection.recv()
            if command == 'close':
                break
            result = []
            if command == 'start':
                for env in environments.values():
                    env.close()
                environments.clear()
                totals.clear()
                for job in payload:
                    slot, market, seed = job[:3]
                    direction = job[3] if len(job) > 3 else None
                    env = backend.environment(settings, market, seed, direction)
                    environments[slot] = env
                    backend.verify_environment(env, settings, market, direction)
                    obs, info = env.reset()
                    if info['time'] != 0 or info['volume'] != lots or info['reward'] != 0:
                        raise AssertionError('Unexpected episode starting time, inventory or reward.')
                    totals[slot] = 0.
                    signal = backend.extract_router_signals(env, info['time'], obs)
                    if not np.isfinite(obs).all() or not np.isfinite(signal).all():
                        raise FloatingPointError('Non-finite reset observation/signal.')
                    result.append((slot, np.asarray(obs, dtype=np.float32), signal, pack_info(env, info)))
            elif command == 'step':
                for slot, action in payload:
                    env = environments[slot]
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = bool(terminated or truncated)
                    if not np.isfinite(obs).all() or not math.isfinite(float(reward)):
                        raise FloatingPointError('Non-finite parallel rollout.')
                    totals[slot] += float(reward)
                    packed = pack_info(env, info)
                    if done:
                        if info['volume'] != 0 or not math.isclose(totals[slot], float(info['reward']), abs_tol=1e-6):
                            raise AssertionError('Parallel rollout inventory/reward mismatch.')
                        signal = None
                        env.close()
                        del environments[slot]
                        del totals[slot]
                    else:
                        signal = backend.extract_router_signals(env, info['time'], obs)
                        if not np.isfinite(signal).all():
                            raise FloatingPointError('Non-finite parallel router signal.')
                    result.append((slot, np.asarray(obs, dtype=np.float32), float(reward), done, signal, packed))
            else:
                raise ValueError('Unknown worker operation: ' + command)
            connection.send(dict(ok=True, rows=result))
    except EOFError:
        pass
    except Exception:
        try:
            connection.send(dict(ok=False, error=traceback.format_exc()))
        except (EOFError, OSError):
            pass
    finally:
        for env in environments.values():
            env.close()
        connection.close()


class CpuMarketPool:
    """Fixed market slots, spawn-safe on Windows, independent of worker count."""
    def __init__(self, root, lots, workers, backend_module=None, allowed_market=None):
        import multiprocessing as mp
        self.connections, self.processes = [], []
        self.allowed_market=allowed_market
        context = mp.get_context('spawn')
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=simulator_worker,
                    args=(child, str(root), lots, backend_module), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise

    def exchange(self, command, entries):
        if command=='start' and self.allowed_market is not None:
            if any(entry[1]!=self.allowed_market for entry in entries):
                raise AssertionError('Attempt to create an environment outside the suite target market.')
        groups = [[] for _ in self.connections]
        for entry in entries:
            groups[entry[0] % len(groups)].append(entry)
        pending = []
        for index, group in enumerate(groups):
            if group:
                self.connections[index].send((command, group))
                pending.append(index)
        rows = []
        for index in pending:
            connection = self.connections[index]
            waited = 0
            while not connection.poll(30):
                waited += 30
                if not self.processes[index].is_alive():
                    raise RuntimeError('Simulation worker exited unexpectedly.')
                print(f'[waiting] CPU worker {index}: {waited}s; operation={command}', flush=True)
            try:
                response = connection.recv()
            except EOFError as exc:
                raise RuntimeError('Simulation worker disconnected.') from exc
            if not response['ok']:
                raise RuntimeError(response['error'])
            rows.extend(response['rows'])
        return sorted(rows, key=lambda row: row[0])

    def close(self):
        for connection in self.connections:
            try:
                connection.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for connection in self.connections:
            connection.close()



def rollout_jobs(pool, infer, jobs, device, collect_states=False, initial_rows=None):
    """Vectorized policy inference; jobs are (market,seed,forced_direction)."""
    import numpy as np
    import torch
    jobs=jobs if isinstance(jobs,dict) else dict(enumerate(jobs))
    starts=initial_rows if initial_rows is not None else pool.exchange(
        'start',[(slot,market,seed,direction) for slot,(market,seed,direction) in sorted(jobs.items())])
    if set(jobs)!={row[0] for row in starts}:raise AssertionError('Prestarted slots/jobs mismatch.')
    active={slot:(obs,signals,info) for slot,obs,signals,info in starts}
    initial_signals={slot:np.asarray(signals,dtype=float).tolist() for slot,obs,signals,info in starts}
    trajectories = {i:dict(states=[],actions=[],signals=[],rewards=[],routes=[],inventory=[],trace=[])
                    for i in jobs}
    final = {}
    for _ in range(10):
        if not active:
            break
        slots = sorted(active)
        states = np.stack([active[i][0] for i in slots])
        signals = np.stack([active[i][1] for i in slots])
        with torch.no_grad():
            action_tensor, route_tensor = infer(
                torch.as_tensor(states,dtype=torch.float32,device=device),
                torch.as_tensor(signals,dtype=torch.float32,device=device))
            action_batch = action_tensor.detach().cpu().numpy()
            route_batch = None if route_tensor is None else route_tensor.detach().cpu().numpy()
        trace_slots={slot for slot in slots if jobs[slot][1] in getattr(infer,'trace_seeds',set())}
        details=getattr(infer,'last_details',None)
        trace_data={}
        trace_constants={}
        if trace_slots:
            if details is None:raise AssertionError('Missing actual MoE decision details.')
            trace_data={key:details[key].detach().cpu().numpy() for key in
                        ['normalized_signals','favorable_membership','adverse_membership','evidence','weights','expert_actions']}
            trace_constants=dict(infer.trace_constants,alpha=details['alpha'].detach().cpu().tolist())
        if not np.isfinite(action_batch).all() or (action_batch < 0).any() or not np.allclose(action_batch.sum(-1),1,atol=1e-6):
            raise FloatingPointError('Invalid native LN/simplex action.')
        if collect_states and (action_batch <= 0).any():
            raise FloatingPointError('LN action underflow: training log-probability requires positive components.')
        requests = []
        for index,slot in enumerate(slots):
            t = trajectories[slot]
            if collect_states:
                t['states'].append(states[index].copy())
                t['signals'].append(signals[index].copy())
            t['actions'].append(action_batch[index].copy())
            if route_batch is not None:
                t['routes'].append(route_batch[index].copy())
            info = active[slot][2]
            t['inventory'].append([info['time'],info['volume']])
            if slot in trace_slots:
                trace=dict(decision_index=len(t['rewards']),time=info['time'],inventory_before=info['volume'],
                           raw_signals=signals[index].tolist(),final_action=action_batch[index].tolist(),
                           **trace_constants,
                           **{key:value[index].tolist() for key,value in trace_data.items()})
                audit_router_trace(trace)
                t['trace'].append(trace)
            requests.append((slot,action_batch[index]))
        next_active = {}
        for slot,obs,reward,done,signals,info in pool.exchange('step',requests):
            trajectories[slot]['rewards'].append(float(reward))
            trace=trajectories[slot]['trace']
            if trace and trace[-1]['decision_index']==len(trajectories[slot]['rewards'])-1:
                trace[-1].update(step_reward=float(reward),inventory_after=info['volume'])
            if done:
                final[slot]=info
            else:
                next_active[slot]=(obs,signals,info)
        active = next_active
    if active or len(final)!=len(jobs):
        raise AssertionError('Incomplete rollout or more than ten decisions.')
    state_data,action_data,target_data,signal_data,rows = [],[],[],[],[]
    for slot,(market,seed,direction) in sorted(jobs.items()):
        t=trajectories[slot]; info=final[slot]
        if direction is not None and info['strategic_direction']!=direction:
            raise AssertionError('Specialist strategic direction mismatch.')
        t['inventory'].append([info['time'],info['volume']])
        if collect_states:
            state_data.extend(t['states']); action_data.extend(t['actions'])
            target_data.extend(returns_to_go(t['rewards'])); signal_data.extend(t['signals'])
        rows.append(dict(market=market,seed=seed,initial_signals=initial_signals[slot],reward=sum(t['rewards']),
                         discounted_return=sum(t['rewards']),steps=len(t['rewards']),remaining_volume=info['volume'],
                         strategic_direction=info['strategic_direction'],
                         mean_weights=np.mean(t['routes'],axis=0).tolist() if t['routes'] else [],
                         mean_action=np.mean(t['actions'],axis=0).tolist(),
                         passive_fill_rate=info['passive_fill_rate'],inventory_path=t['inventory'],decision_trace=t['trace']))
    if collect_states:
        return (np.stack(state_data),np.stack(action_data),np.array(target_data,dtype=np.float32),
                np.asarray(signal_data,dtype=np.float64),rows)
    return rows


def update_moments(count, mean, m2, data):
    """Stable streaming moments; called on G TRAIN episode-start signals only."""
    import numpy as np
    data=np.asarray(data,dtype=np.float64)
    if data.ndim!=2 or data.shape[1]!=3 or not np.isfinite(data).all():
        raise ValueError('Invalid G start-signal data.')
    n=len(data)
    if not n:return count,mean,m2
    other_mean=data.mean(0);other_m2=((data-other_mean)**2).sum(0)
    total=count+n;delta=other_mean-mean
    return total,mean+delta*n/total,m2+other_m2+delta*delta*count*n/total


def start_pressure(signals, calibration):
    """A causal proxy for SELL execution, NOT a realized-profit label.

    Equal-weight z-scores of OBI/MOF/price drift at t=0 BEFORE any agent action.
    Positive means above the G-training-start average buy-pressure proxy.
    This does NOT guarantee positive reward or a favorable entire future path.
    """
    import numpy as np
    x=np.asarray(signals,dtype=np.float64)
    mean=np.asarray(calibration['mean'],dtype=np.float64)
    std=np.asarray(calibration['std'],dtype=np.float64)
    if x.shape[-1]!=3 or not np.isfinite(x).all() or not np.isfinite(mean).all() or (std<=0).any():
        raise ValueError('Invalid immutable regime calibration.')
    return ((x-mean)/std).mean(axis=-1)


def matches_regime(score, regime, threshold):
    if regime=='favorable':return score>threshold
    if regime=='adverse':return score < -threshold
    raise ValueError('Expected favorable or adverse regime.')


def select_regime_jobs(pool, market, regime, count, first_seed, calibration, threshold,
                       candidate_limit=10000, chunk_size=128):
    """Choose validation jobs by reset observations only; no reward or action.

    Each seed block is explicit and bounded, disjoint from train/router/test.
    Later expert evaluation repeats these same selected seed episodes.
    """
    if market=='strategic':
        direction='buy' if regime=='favorable' else 'sell'
        return [(market,first_seed+i,direction) for i in range(count)]
    selected=[];cursor=0
    while len(selected)<count and cursor<candidate_limit:
        n=min(chunk_size,candidate_limit-cursor)
        jobs=[(market,first_seed+cursor+i,None) for i in range(n)]
        starts=pool.exchange('start',[(i,*job) for i,job in enumerate(jobs)])
        for slot,obs,signals,info in starts:
            score=float(start_pressure(signals,calibration))
            if matches_regime(score,regime,threshold):selected.append(jobs[slot])
            if len(selected)==count:break
        cursor+=n
    if len(selected)!=count:
        raise RuntimeError(f'Only {len(selected)}/{count} {regime} reset episodes in {candidate_limit} seeds for {market}. '
                           'No fallback to a different market. Inspect initial-signal distribution/threshold.')
    return selected


def regime_training_rollout(pool,infer,market,regime,count,first_seed,cursor,calibration,
                            threshold,device,max_batches=100,chunk_size=128):
    """Full episodes from SAME market, conditionally sampled at reset.

    Retain accepted live simulator slots to avoid replaying their warm-up.
    Rejected candidates are only reset, never stepped using an expert policy.
    Candidate cursor is checkpointed with the update, so partial updates replay.
    """
    import numpy as np
    xs=[];actions=[];targets=[];signals_all=[];rows=[];initial_cursor=cursor
    for attempt in range(max_batches):
        if len(rows)==count:break
        n=chunk_size
        if cursor+n>9000000:raise RuntimeError('Specialist candidate stream exceeds reserved train seed block.')
        candidates=[(market,first_seed+cursor+i,None) for i in range(n)]
        starts=pool.exchange('start',[(i,*job) for i,job in enumerate(candidates)])
        keep=[];jobs={};scores={}
        needed=count-len(rows)
        for item in starts:
            slot,obs,signal,info=item
            score=float(start_pressure(signal,calibration))
            if matches_regime(score,regime,threshold):
                keep.append(item);jobs[slot]=candidates[slot];scores[candidates[slot][1]]=score
            if len(keep)==needed:break
        cursor+=n
        if keep:
            x,a,y,z,part=rollout_jobs(pool,infer,jobs,device,collect_states=True,initial_rows=keep)
            for row in part:
                row['regime']=regime;row['start_pressure_score']=scores[row['seed']]
                if row['market']!=market or not matches_regime(scores[row['seed']],regime,threshold):
                    raise AssertionError('Specialist episode escaped target market/regime.')
            xs.append(x);actions.append(a);targets.append(y);signals_all.append(z);rows.extend(part)
        if attempt and (attempt+1)%10==0:
            print(f'[regime sampling] {market} {regime}: {len(rows)}/{count} accepted; candidates={cursor-initial_cursor}',flush=True)
    if len(rows)!=count:
        raise RuntimeError(f'Insufficient {regime} episodes in {market}. Adjust explicit regime settings in a NEW run; '
                           'never switch markets or use future rewards to label episodes.')
    return (np.concatenate(xs),np.concatenate(actions),np.concatenate(targets),np.concatenate(signals_all),rows),cursor



def parse_args():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--market',choices=MARKETS,required=True,help='All training/validation/router/test stay in this target market.')
    p.add_argument('--regime-threshold',type=float,default=0.,help='Noise/Flow F/A causal start-pressure threshold in z-score units.')
    p.add_argument('--regime-max-batches',type=int,default=100,help='Bound rejection-sampling batches per specialist collection round.')
    p.add_argument('--policies',nargs='+',choices=POLICIES)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--lots',type=int,nargs='+',choices=[20,60])
    p.add_argument('--evaluate',type=Path,help='Evaluate a finalized RegimeMoE checkpoint unchanged; never train experts or run BO.')
    p.add_argument('--evaluation-mode',choices=['stochastic','deterministic','both'],default='deterministic',
                   help='Final expert action inference (default: deterministic); new runs share one frozen deterministic-validation router. --evaluate preserves the saved calibration mode.')
    p.add_argument('--actor-initialization',choices=['repository','paper'],default='repository',
                   help='repository: final latent bias +1, as requested in review. paper: all latent biases -1.')
    p.add_argument('--generalist-network-init',choices=['legacy','rlte-gains'],default='legacy',
                   help='Generalist gains only. rlte-gains keeps the native constructor gains; actor bias still follows --actor-initialization. F/A inherit selected G.')
    p.add_argument('--generalist-std-schedule',choices=['legacy-variance','rlte-linear-std'],default='legacy-variance',
                   help='G training only: legacy variance 1 to .1, or linear Normal standard deviation 1 to .32. F/A and validation are unchanged.')
    p.add_argument('--training-diagnostics',action='store_true',
                   help='Record detached activation/layer-gradient/clip/critic/policy diagnostics without consuming RNG.')
    p.add_argument('--training-scope',choices=['full','generalist'],default='full',
                   help='generalist trains/saves G only; it never enters F/A, router BO or final benchmark branches.')
    p.add_argument('--stop-at-generalist-update',type=int,
                   help='Absolute G update at which to checkpoint and stop. Does not change the schedule horizon or scientific configuration; omit on resume to continue.')
    p.add_argument('--check-pipeline',action='store_true',help='Optional small end-to-end execution check; never a research benchmark.')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--generalist-updates',type=int,default=400)
    p.add_argument('--specialist-updates',type=int,default=100)
    p.add_argument('--learning-rate',type=float,default=5e-4)
    p.add_argument('--specialist-learning-rate',type=float,default=1e-4)
    p.add_argument('--max-grad-norm',type=float,default=1.)
    p.add_argument('--validation-episodes',type=int,default=100,help='Per market/scenario for expert selection.')
    p.add_argument('--validate-every',type=int,default=20)
    p.add_argument('--bo-trials',type=int,default=15)
    p.add_argument('--bo-validation-episodes',type=int,default=300,help='Episodes from the target market only.')
    p.add_argument('--bo-initial-points',type=int,default=5)
    p.add_argument('--bo-candidates',type=int,default=512)
    p.add_argument('--specialization-episodes',type=int,default=300,help='Per same-market specialization scenario, separate validation seeds.')
    p.add_argument('--test-batch',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.policies=a.policies or (['generalist'] if a.training_scope=='generalist' else list(POLICIES))
    if a.training_scope=='generalist' and a.policies!=['generalist']:
        p.error('--training-scope generalist supports only --policies generalist.')
    if a.evaluate and (a.training_scope!='full' or a.generalist_network_init!='legacy' or a.generalist_std_schedule!='legacy-variance'
                       or a.training_diagnostics or a.stop_at_generalist_update is not None):
        p.error('Training ablation/scope/stop flags cannot be combined with --evaluate; saved checkpoint weights are evaluated unchanged.')
    if len(set(a.policies))!=len(a.policies):p.error('Duplicate policies.')
    if not math.isfinite(a.regime_threshold) or a.regime_threshold<0 or a.regime_max_batches<1:
        p.error('Regime threshold must be finite/nonnegative and max-batches positive.')
    if a.check_pipeline and a.evaluate:
        p.error('--check-pipeline cannot be combined with --evaluate.')
    a.explicit_lots=a.lots is not None
    a.lots=a.lots or [20,60]
    a.num_envs,a.trajectories_per_env,a.test_episodes=128,10,10000
    if a.check_pipeline:
        a.num_envs,a.trajectories_per_env,a.test_episodes=8,1,8
        a.generalist_updates=a.specialist_updates=2
        a.validation_episodes=a.specialization_episodes=4
        a.validate_every=1;a.bo_trials=3;a.bo_initial_points=2;a.bo_candidates=16
        a.bo_validation_episodes=6;a.test_batch=8
        a.evaluation_mode='both'
    if a.output_dir is None:
        a.output_dir=Path('regime_full_runs')/(f'{a.market}_pipeline_check_a2' if a.check_pipeline else
                        f'{a.market}_evaluation_a2' if a.evaluate else f'{a.market}_review_a2')
    if len(a.lots)!=len(set(a.lots)):
        p.error('Duplicate lot sizes.')
    if min(a.generalist_updates,a.specialist_updates)<2:
        p.error('At least two updates per training stage.')
    if a.stop_at_generalist_update is not None and not 1<=a.stop_at_generalist_update<=a.generalist_updates:
        p.error('--stop-at-generalist-update must be between 1 and --generalist-updates (after pipeline-check overrides).')
    if max(a.generalist_updates,a.specialist_updates)*1280>=900000:
        p.error('Training budget exceeds allocated seed block.')
    counts=[a.workers,a.validation_episodes,a.validate_every,a.bo_trials,a.bo_validation_episodes,
            a.bo_initial_points,a.bo_candidates,a.specialization_episodes,a.test_batch]
    if min(counts)<1 or not 0<=a.seed<100000 or a.validation_episodes>=10000 or a.specialization_episodes>=10000:
        p.error('Invalid count or seed.')
    if a.bo_validation_episodes>=100000 or a.test_batch>10000:
        p.error('Evaluation count exceeds split/batch limit.')
    if any(not math.isfinite(v) or v<=0 for v in [a.learning_rate,a.specialist_learning_rate,a.max_grad_norm]):
        p.error('Invalid optimizer settings.')
    return a


def load_evaluation_checkpoint(path,base,torch,device,allow_pipeline_check=False):
    """Load a finalized native RegimeMoE; never train or calibrate a router.

    The native RegimeMoE.save/load format is unchanged. New V6 routers use
    deterministic validation; older stochastic-validation routers remain supported
    with their actual provenance. State and environment checks still apply.
    """
    path=Path(path).resolve()
    checkpoint_sha=file_hash(path)
    try:
        payload=torch.load(str(path),map_location='cpu',weights_only=True)
    except Exception as exc:
        raise ValueError('Cannot safely load final RegimeMoE checkpoint: '+str(path)) from exc
    if not isinstance(payload,dict) or not isinstance(payload.get('model_state_dict'),dict):
        raise ValueError('Expected final moe_checkpoint.pt saved by RegimeMoE.save(); expert-only weights are unsupported.')
    architecture=payload.get('architecture')
    if not isinstance(architecture,dict):raise ValueError('Missing RegimeMoE checkpoint architecture.')
    inputs=architecture.get('observation_dim')
    if inputs not in (67,147) or architecture.get('action_dim')!=7 or architecture.get('hidden_dim')!=128:
        raise ValueError('Expected full-observation 20/60-lot experts with 7 actions and 2x128 hidden layers.')
    lots=(inputs-27)//2
    metadata=payload.get('training_config')
    if not isinstance(metadata,dict):raise ValueError('Missing final RegimeMoE training metadata.')
    if metadata.get('num_lots')!=lots:raise ValueError('Checkpoint inventory metadata conflicts with network dimensions.')
    trainer_config=metadata.get('trainer_config',{})
    if not isinstance(trainer_config,dict):raise ValueError('Invalid checkpoint trainer configuration.')
    pipeline_check=(bool(metadata.get('smoke_test')) or
                    trainer_config.get('run_kind')=='pipeline_check_not_research' or
                    metadata.get('run_kind')=='pipeline_check_not_research')
    if pipeline_check and not allow_pipeline_check:
        raise ValueError('A pipeline-check checkpoint cannot be used as a research evaluation checkpoint.')
    for key,value in [('terminal_time',150),('time_delta',15),('drop_feature',None),('gamma',1.)]:
        if key not in metadata or metadata[key]!=value:raise ValueError('Checkpoint environment mismatch or missing field: '+key)
    objective=metadata.get('router_best_validation_objective')
    counts=[metadata.get('router_trials'),metadata.get('router_validation_episodes')]
    calibration_mode=metadata.get('router_calibration_mode',metadata.get('evaluation_mode'))
    if (calibration_mode not in ('deterministic','stochastic')
            or metadata.get('deterministic_calibration',False) is not (calibration_mode=='deterministic')
            or metadata.get('experts_frozen') is not True or metadata.get('router_frozen_for_test') is not True
            or not isinstance(objective,(int,float)) or isinstance(objective,bool) or not math.isfinite(objective)
            or any(not isinstance(n,int) or isinstance(n,bool) or n<1 for n in counts)):
        raise ValueError('Checkpoint lacks consistent finalized deterministic/stochastic-validation BO metadata. '
                         '--evaluate never trains experts or runs BO; supply the final moe_checkpoint.pt.')
    try:
        model,loaded_metadata=base.RegimeMoE.load(path,device)
    except Exception as exc:
        raise ValueError('Incompatible RegimeMoE format, architecture or state: '+str(path)) from exc
    if file_hash(path)!=checkpoint_sha or loaded_metadata!=metadata:
        raise RuntimeError('Checkpoint changed while loading.')
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Checkpoint contains non-finite model tensors.')
    if (model.normalizer.count.item()<2 or (model.normalizer.std<=0).any()
            or (model.normalizer.signs.abs()!=1).any()):
        raise ValueError('Checkpoint has invalid training-only signal normalization.')
    if any((expert.action_std<=0).any() for expert in model.experts.values()):
        raise ValueError('Checkpoint has invalid expert action standard deviation.')
    parameters=model.router.parameter_vector()
    if len(parameters)!=9 or not all(math.isfinite(float(v)) for v in parameters) or any(v<=0 for v in parameters[3:]):
        raise ValueError('Checkpoint has invalid router beta/theta/tau parameters.')
    for key,module in [('frozen_experts_sha256',model.experts),('frozen_normalizer_sha256',model.normalizer),
                       ('frozen_router_sha256',model.router)]:
        if key in metadata and metadata[key]!=state_fingerprint(module):
            raise ValueError('Checkpoint frozen-state fingerprint mismatch: '+key)
    model.to(device).eval().requires_grad_(False)
    return model,dict(metadata,router_calibration_mode=calibration_mode,num_lots=lots,
                      checkpoint_kind='moe',checkpoint_path=str(path),checkpoint_sha256=checkpoint_sha)


def main():
    args=parse_args()
    global MARKETS,POLICIES
    MARKETS=(args.market,)
    POLICIES=tuple(args.policies)
    root=args.project_root.resolve()
    if not (root/'rl_files/MOE.py').is_file():
        raise SystemExit('Place this file in RLTE/, beside rl_files/ and simulation/.')
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'rl_files'))
    try:
        import numpy as np
        import torch
        base=load_backend(root)
        import scipy
        import sklearn
    except ImportError as exc:
        raise SystemExit('Missing dependency in env rlte: '+str(exc))
    if args.device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable: Torch='+str(torch.__version__)+'. Install CUDA-enabled Torch after freeing disk space; or explicitly use --device cpu.')
    torch.set_num_threads(1)
    if args.evaluate:
        _,info=load_evaluation_checkpoint(args.evaluate,base,torch,args.device)
        if args.explicit_lots and args.lots!=[info['num_lots']]:
            raise SystemExit('--evaluate accepts only its checkpoint inventory. Use a separate run for the other inventory.')
        args.lots=[info['num_lots']]
        if info.get('target_market')!=args.market or info.get('regime_protocol')!='same_market_v6':
            raise SystemExit('Checkpoint target_market differs or is missing. Use its V6 target; V4/V5 checkpoints are unsupported here.')
    runtime=base.runtime_metadata()
    runner_hash=file_hash(Path(__file__))
    for relative,digest in A1_REFERENCE_SHA256.items():
        if file_hash(root/relative)!=digest:raise SystemExit('Immutable A1 reference source differs: '+relative)
    config=dict(version=VERSION,target_market=args.market,policies=list(POLICIES),
                training_experiment='A2_exploration_ablation',a1_reference_sha256=dict(A1_REFERENCE_SHA256),
                training_artifact_schema=1,training_scope=args.training_scope,
                generalist_network_init='from_checkpoint_unchanged' if args.evaluate else args.generalist_network_init,
                generalist_std_schedule=args.generalist_std_schedule,training_diagnostics=args.training_diagnostics,
                initialization_gains=(None if args.evaluate else dict(
                    actor_hidden=math.sqrt(2) if args.generalist_network_init=='rlte-gains' else .01,
                    critic_hidden=math.sqrt(2) if args.generalist_network_init=='rlte-gains' else .01,
                    actor_output=1e-5,critic_output=1. if args.generalist_network_init=='rlte-gains' else .01)),
                actor_latent_bias=(None if args.evaluate else [-1.]*5+[1. if args.actor_initialization=='repository' else -1.]),
                initialization_implementation=('from_checkpoint_unchanged' if args.evaluate else
                    'native AgentLogisticNormal constructor gains; baseline actor bias retained' if args.generalist_network_init=='rlte-gains'
                    else 'V6 legacy reinitialization; original RNG call order'),
                gamma=1.,return_estimator='full_episode_undiscounted_return_to_go',
                advantage_std_unbiased=False,actor_loss='negative_mean_detached_normalized_advantage_times_latent_log_prob',
                critic_loss_coefficient=1.,entropy_loss_coefficient=0.,optimizer_steps_per_network_per_update=1,
                architecture=dict(hidden_sizes=[128,128],activation='Tanh',action_dim=7),
                generalist_exploration=generalist_exploration_metadata(args.generalist_std_schedule,args.generalist_updates),
                specialist_action_std=math.sqrt(.1),validation_and_selected_action_std=math.sqrt(.1),
                generalist_markets=list(MARKETS),specialist_markets=args.market,regime_protocol='same_market_v6',
                regime_threshold=args.regime_threshold,regime_max_batches=args.regime_max_batches,
                noise_flow_regime='equal-weight standardized episode-start signals; statistics from G train starts only',
                strategic_regime='same strategic market, forced BUY for F and SELL for A',
                runner_sha256=runner_hash,lots=args.lots,device=args.device,
                workers=args.workers,effective_workers=min(args.workers,args.num_envs),
                terminal_time=150,time_delta=15,drop_feature=None,forced_liquidation=True,
                num_envs=args.num_envs,trajectories_per_env=args.trajectories_per_env,
                batch_trajectories=args.num_envs*args.trajectories_per_env,
                generalist_updates=args.generalist_updates,specialist_updates=args.specialist_updates,
                learning_rate=args.learning_rate,specialist_learning_rate=args.specialist_learning_rate,
                adam_epsilon=1e-5,max_grad_norm=args.max_grad_norm,
                validate_every=args.validate_every,validation_episodes=args.validation_episodes,
                bo_trials=args.bo_trials,bo_initial_points=args.bo_initial_points,bo_candidates=args.bo_candidates,
                bo_validation_episodes=args.bo_validation_episodes,specialization_episodes=args.specialization_episodes,
                test_episodes=args.test_episodes,test_batch=args.test_batch,seed=args.seed,
                run_kind='pipeline_check_not_research' if args.check_pipeline else 'evaluation_only' if args.evaluate else
                         'generalist_training' if args.training_scope=='generalist' else 'full_training',
                benchmark_modes=['stochastic','deterministic'] if args.evaluation_mode=='both' else [args.evaluation_mode],
                evaluation_checkpoint=({str(args.evaluate.resolve()):file_hash(args.evaluate)} if args.evaluate else {}),
                actor_initialization='from_checkpoint_unchanged' if args.evaluate else args.actor_initialization,
                initialization_note=('evaluation only: expert weights and their original initialization are not changed' if args.evaluate else
                    'repository latent bias [-1,...,-1,+1]' if args.actor_initialization=='repository'
                    else 'paper initialization: all-negative latent bias'),
                router_calibration=(f'reuse finalized {info["router_calibration_mode"]}-validation router; no BO' if args.evaluate else
                                    'not run; Generalist-only training' if args.training_scope=='generalist' else
                                    'one deterministic validation Bayesian optimization per lot size before final testing'),
                source_sha256=runtime['source_sha256'],torch_version=str(torch.__version__),software_versions=runtime['versions'],
                advantage_normalization='whole_batch',evaluation_mode=args.evaluation_mode,
                regime_document=REGIME_DOCUMENT,imports_old_trainer=False,
                policy_rng='Torch seed 50000000 + first environment seed of each fixed evaluation batch (<=128)',
                evaluation_batch_size=128,
                generalist_variance=('linear_1_to_0.1_per_update' if args.generalist_std_schedule=='legacy-variance'
                                    else 'square_of_linear_std_1_to_0.32_per_update'),specialist_variance='fixed_0.1_no_restart',
                actor_critic_optimizers='independent_Adam',critic_loss='mean_squared_error',
                implementation_choices=['G target-market only','whole-batch advantage normalization','separate gradient norm clipping',
                                        'validation-best expert selection','F/A training budgets and learning rate','validation/router budgets',
                                        'same-market F/A episode selection; causal start-pressure for Noise/Flow, forced BUY/SELL for Strategic',
                                        f'All G/F/A/router/test use {args.market}; Noise/Flow F/A use causal start-pressure, Strategic F/A forced direction'],
                initial_lob_shapes_identical=runtime['source_sha256'].get('initial_shape/noise_65.npz')==runtime['source_sha256'].get('initial_shape/noise_flow_65.npz'),
                seed_offsets=dict(train_G=10000000,train_F=20000000,train_A=30000000,
                                  expert_G_selection=5000000,expert_F_selection=5100000,expert_A_selection=5200000,
                                  specialization_buy=600000,specialization_sell=800000,router_validation=1000000,
                                  test_noise=2000000,test_flow=3000000,test_strategic=4000000))
    output=args.output_dir.resolve()
    config_sha=configuration_fingerprint(config)
    run_controls=dict(stop_at_generalist_update=args.stop_at_generalist_update,
                      note='Operational stop only; Generalist schedule horizon and target budget are unchanged.')
    if args.resume:
        if not (output/'run_config.json').is_file():
            raise SystemExit('No run_config.json in --output-dir to resume.')
        previous_run=json.loads((output/'run_config.json').read_text(encoding='utf-8'))
        previous=previous_run['config']
        if previous!=config:
            differences=[k for k in set(previous)|set(config) if previous.get(k)!=config.get(k)]
            raise SystemExit('Resume source/settings differ: '+', '.join(sorted(differences)))
        if previous_run.get('config_sha256')!=config_sha:
            raise SystemExit('Resume run configuration fingerprint is missing or inconsistent.')
    elif output.exists() and any(output.iterdir()):
        raise SystemExit('Output is not empty. Add --resume for the same run, or choose another directory.')
    output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output).free<1024**3:
        raise SystemExit('Less than 1 GiB free on output drive. Free space before the full run.')
    lock_path=output/'run.lock'
    lock_stream=lock_path.open('a+b')
    lock_stream.seek(0);lock_stream.write(b'0');lock_stream.flush();lock_stream.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock_stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock_stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except (OSError,IOError):
        lock_stream.close()
        raise SystemExit('Another process holds this output directory.')
    try:
        if not args.resume:
            json_write(output/'run_config.json',dict(config=config,config_sha256=config_sha,runtime=runtime,run_controls=run_controls))
        invocation_dir=output/'invocations';invocation_dir.mkdir(exist_ok=True)
        json_write(invocation_dir/f'{time.time_ns()}.json',dict(config_sha256=config_sha,resume=args.resume,
                   run_controls=run_controls,runtime=runtime))
        print('[run] RegimeMoE A2; target market='+args.market+'; independent G/F/A/router; evaluation=',args.evaluation_mode,'; actor init=',config['actor_initialization'],'; kind=',config['run_kind'],'; device=',args.device,
              '; GPU=',torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',flush=True)
        print('[training] scope=',args.training_scope,'; G gains=',config['generalist_network_init'],
              '; G std schedule=',args.generalist_std_schedule,'; diagnostics=',args.training_diagnostics,flush=True)
        print('[budget]',args.num_envs,'environments x',args.trajectories_per_env,'trajectories =',
              config['batch_trajectories'],'/update; G=',args.generalist_updates,
              '; F/A each=',args.specialist_updates if args.training_scope=='full' else 'not run',
              '; test=',args.test_episodes if args.training_scope=='full' else 'not run','episodes/case/policy',flush=True)
        execute(args,base,torch,np,config,output,runtime)
    finally:
        lock_stream.close()


def execute(args,base,torch,np,config,output,runtime):
    device=args.device
    config_sha=configuration_fingerprint(config)
    def save(path,value):
        temporary=Path(path).with_suffix(Path(path).suffix+'.tmp')
        torch.save(value,str(temporary));temporary.replace(path)
    def model_save(model,path,cfg):
        temporary=Path(path).with_suffix(Path(path).suffix+'.tmp')
        model.save(temporary,cfg);temporary.replace(path)
    def rng():
        return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    def restore(state):
        random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
        if state['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
    @contextmanager
    def isolated_rng():
        state=rng()
        try:yield
        finally:restore(state)
    def expert_infer(expert,deterministic=False):
        return lambda states,signals:(expert.sample(states,deterministic)[0],None)
    def model_infer(model,mode,trace_seeds=(),deterministic=False):
        if mode in model.experts:
            return expert_infer(model.experts[mode],deterministic)
        def infer(states,signals):
            actions,detail=model(states,signals,deterministic)
            if infer.trace_seeds:
                detail['normalized_signals']=model.normalizer(signals)
                infer.last_details=detail
            return actions,detail['weights']
        infer.trace_seeds=set(trace_seeds)
        if infer.trace_seeds:
            infer.trace_constants={key:value.detach().cpu().tolist() for key,value in
                dict(training_signal_mean=model.normalizer.mean,training_signal_std=model.normalizer.std,
                     signal_signs=model.normalizer.signs,beta=model.router.beta,theta=model.router.theta,tau=model.router.tau).items()}
        return infer
    def evaluate(pool,infer,jobs,verbose=False):
        rows=[]
        with isolated_rng():
            for start in range(0,len(jobs),128):
                chunk=jobs[start:start+128]
                policy_seed=50000000+int(chunk[0][1])
                torch.manual_seed(policy_seed)
                part=rollout_jobs(pool,infer,chunk,device)
                for row in part:row['policy_rng_batch_seed']=policy_seed
                rows.extend(part)
                if verbose:print(f'[evaluate] {len(rows)}/{len(jobs)}',flush=True)
        return rows
    def summary(rows):
        rewards=np.asarray([r['reward'] for r in rows],dtype=float)
        if not np.isfinite(rewards).all() or not len(rewards):raise FloatingPointError('Invalid evaluation rewards.')
        mean=float(rewards.mean());std=float(rewards.std(ddof=1)) if len(rewards)>1 else 0.
        return dict(mean_reward=mean,std_reward=std,standard_error=std/math.sqrt(len(rewards)),episodes=len(rewards))
    def source_unchanged():
        if any(file_hash(base.PROJECT_ROOT/relative)!=digest for relative,digest in config['source_sha256'].items()):
            raise RuntimeError('Source changed during run. Restore source before resuming.')
        if file_hash(Path(__file__))!=config['runner_sha256']:
            raise RuntimeError('Trainer source changed during run. Restore source before resuming.')
        if any(file_hash(base.PROJECT_ROOT/relative)!=digest for relative,digest in config['a1_reference_sha256'].items()):
            raise RuntimeError('Immutable A1 reference source changed during the A2 run.')
    def initialize(lots):
        return initialize_generalist(base,torch,lots,device,args.generalist_network_init,args.actor_initialization)
    def norm(parameters):
        terms=[p.grad.detach().double().square().sum() for p in parameters if p.grad is not None]
        return float(torch.stack(terms).sum().sqrt().cpu()) if terms else 0.
    def norm_change(before,parameters):
        return float(torch.stack([(p.detach().double()-b.double()).square().sum() for b,p in zip(before,parameters)]).sum().sqrt().cpu())
    def learn(expert,actor_optimizer,critic_optimizer,data):
        states,actions,targets=data
        x=torch.as_tensor(states,dtype=torch.float32,device=device)
        a=torch.as_tensor(actions,dtype=torch.float32,device=device)
        target=torch.as_tensor(targets,dtype=torch.float32,device=device)
        logs=expert.log_prob(x,a.detach())
        values=expert.critic(x).squeeze(-1)
        with torch.no_grad():
            probe=x[:min(128,len(x))]
            mean_before=expert.actor_mean(probe).detach().clone()
            action_before=expert.deterministic_action(probe).detach().clone()
        raw=target-values.detach()
        advantages=(raw-raw.mean())/(raw.std(unbiased=False)+1e-8)
        actor_loss=-(advantages.detach()*logs).mean();critic_loss=(values-target).square().mean()
        if not torch.isfinite(actor_loss+critic_loss):raise FloatingPointError('Non-finite loss.')
        actor_optimizer.zero_grad(set_to_none=True);critic_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward();critic_loss.backward()
        ag,cg=norm(expert.actor_mean.parameters()),norm(expert.critic.parameters())
        if not math.isfinite(ag+cg):raise FloatingPointError('Non-finite gradient.')
        pa=[p.detach().clone() for p in expert.actor_mean.parameters()]
        pc=[p.detach().clone() for p in expert.critic.parameters()]
        extra={}
        if args.training_diagnostics:
            extra=dict(activation_before=activation_diagnostics(expert,probe,torch),
                       layer_gradient_norms_pre_clip=layer_gradient_norms(expert,torch),
                       raw_advantage_mean=float(raw.mean().cpu()),raw_advantage_std=float(raw.std(unbiased=False).cpu()),
                       critic_prediction_bias_before=float((values.detach()-target).mean().cpu()),
                       critic_prediction_mean_before=float(values.detach().mean().cpu()),
                       target_return_mean=float(target.mean().cpu()),
                       latent_state_std_before=float(mean_before.std(dim=0,unbiased=False).mean().cpu()))
        actor_clip_total=torch.nn.utils.clip_grad_norm_(expert.actor_mean.parameters(),args.max_grad_norm,error_if_nonfinite=True)
        critic_clip_total=torch.nn.utils.clip_grad_norm_(expert.critic.parameters(),args.max_grad_norm,error_if_nonfinite=True)
        if args.training_diagnostics:
            extra.update(layer_gradient_norms_post_clip=layer_gradient_norms(expert,torch),
                actor_gradient_norm_pre_clip=ag,critic_gradient_norm_pre_clip=cg,
                actor_gradient_norm_post_clip=norm(expert.actor_mean.parameters()),
                critic_gradient_norm_post_clip=norm(expert.critic.parameters()),
                actor_clipping_coefficient=float((args.max_grad_norm/(actor_clip_total+1e-6)).clamp(max=1.).cpu()),
                critic_clipping_coefficient=float((args.max_grad_norm/(critic_clip_total+1e-6)).clamp(max=1.).cpu()))
        actor_optimizer.step();critic_optimizer.step()
        if not all(torch.isfinite(p).all() for p in expert.parameters()):raise FloatingPointError('Non-finite parameter.')
        tv=float(target.var(unbiased=False).cpu())
        with torch.no_grad():
            mean_after=expert.actor_mean(probe)
            action_after=expert.deterministic_action(probe)
            critic_after=expert.critic(x).squeeze(-1)
        metrics=dict(actor_loss=float(actor_loss.detach().cpu()),critic_mse=float(critic_loss.detach().cpu()),
                    actor_gradient_norm=ag,critic_gradient_norm=cg,
                    actor_parameter_change=norm_change(pa,expert.actor_mean.parameters()),
                    critic_parameter_change=norm_change(pc,expert.critic.parameters()),
                    explained_variance=None if tv<1e-12 else 1-float((target-values.detach()).var(unbiased=False).cpu())/tv,
                    advantage_mean=float(advantages.mean().cpu()),advantage_std=float(advantages.std(unbiased=False).cpu()),
                    latent_mean_change_rms=float((mean_after-mean_before).square().mean().sqrt().cpu()),
                    deterministic_action_change_rms=float((action_after-action_before).square().mean().sqrt().cpu()),
                    latent_state_std=float(mean_after.std(dim=0,unbiased=False).mean().cpu()),
                    critic_prediction_std=float(critic_after.std(unbiased=False).cpu()),
                    target_return_std=math.sqrt(tv))
        if args.training_diagnostics:
            with torch.no_grad():
                action_mean=a.mean(dim=0)
                extra.update(activation_after=activation_diagnostics(expert,probe,torch),
                    critic_mse_after=float((critic_after-target).square().mean().cpu()),
                    critic_prediction_bias_after=float((critic_after-target).mean().cpu()),
                    critic_explained_variance_after=None if tv<1e-12 else
                        1-float((target-critic_after).var(unbiased=False).cpu())/tv,
                    latent_policy_kl_on_probe=float((.5*((mean_after-mean_before)/expert.variance).square().sum(-1)).mean().cpu()),
                    action_allocations=dict(order=['market','L1','L2','L3','L4','L5','inactive'],
                        training_mean=action_mean.cpu().tolist(),training_std=a.std(dim=0,unbiased=False).cpu().tolist(),
                        training_market=float(action_mean[0].cpu()),training_limit=float(action_mean[1:-1].sum().cpu()),
                        training_inactive=float(action_mean[-1].cpu()),
                        deterministic_probe_before=action_before.mean(dim=0).cpu().tolist(),
                        deterministic_probe_after=action_after.mean(dim=0).cpu().tolist()),
                    parameter_updates_by_layer={})
                for name,network,before in [('actor',expert.actor_mean,pa),('critic',expert.critic,pc)]:
                    for (parameter_name,parameter),previous in zip(network.named_parameters(),before):
                        change=float((parameter.detach().double()-previous.double()).square().sum().sqrt().cpu())
                        previous_norm=float(previous.double().square().sum().sqrt().cpu())
                        extra['parameter_updates_by_layer'][name+'.'+parameter_name]=dict(
                            norm=change,relative_to_previous_norm=change/(previous_norm+1e-12))
            metrics.update(extra)
        return metrics

    def train_stage(pool,lots,stage,expert,directory,regime_calibration=None,parent_generalist_sha256=None):
        stage_dir=directory/stage;stage_dir.mkdir(exist_ok=True)
        last_path=stage_dir/'training_resume.pt';selected_path=stage_dir/'selected.pt'
        done_path=stage_dir/'stage_complete.json'
        identity=dict(schema=1,config_sha256=config_sha,stage=stage,num_lots=lots,
                      parent_generalist_sha256=parent_generalist_sha256)
        if done_path.is_file():
            completed=json.loads(done_path.read_text(encoding='utf-8'))
            if completed.get('provenance')!=identity:
                raise RuntimeError('Completed stage configuration/provenance mismatch.')
            expected_updates=args.generalist_updates if stage=='generalist' else args.specialist_updates
            if completed.get('optimizer_updates')!=expected_updates:
                raise RuntimeError('Completed stage training budget mismatch.')
            if file_hash(selected_path)!=completed['selected_sha256']:raise RuntimeError('Selected expert checksum mismatch.')
            if stage=='generalist' and file_hash(stage_dir/'normalizer.pt')!=completed.get('normalizer_sha256'):
                raise RuntimeError('Generalist normalizer checksum mismatch.')
            expert.load_state_dict(torch.load(str(selected_path),map_location=device,weights_only=True),strict=True)
            normalizer_state=torch.load(str(stage_dir/'normalizer.pt'),map_location=device,weights_only=True) if stage=='generalist' else None
            print('[resume] completed stage',lots,stage,flush=True)
            return expert,completed,normalizer_state
        update_budget=args.generalist_updates if stage=='generalist' else args.specialist_updates
        learning_rate=args.learning_rate if stage=='generalist' else args.specialist_learning_rate
        stage_index={'generalist':0,'favorable':1,'adverse':2}[stage]
        torch.manual_seed(args.seed+stage_index*200000)
        np.random.seed(args.seed+stage_index*200000)
        random.seed(args.seed+stage_index*200000)
        expert.train().requires_grad_(True)
        ao=torch.optim.Adam(expert.actor_mean.parameters(),lr=learning_rate,eps=1e-5)
        co=torch.optim.Adam(expert.critic.parameters(),lr=learning_rate,eps=1e-5)
        updates=episodes=steps=signal_count=0
        initial_count=regime_cursor=0
        initial_mean=np.zeros(3);initial_m2=np.zeros(3)
        signal_mean=np.zeros(3);signal_m2=np.zeros(3)
        history=[];validation=[];last_validation=-1
        best_score=-float('inf');best_state=None;best_update=0
        market_episodes={market:0 for market in ('noise','flow','strategic')}
        if last_path.is_file():
            cp=torch.load(str(last_path),map_location='cpu',weights_only=False)
            if cp.get('provenance')!=identity or cp.get('training_config')!=config:
                raise RuntimeError('Resume checkpoint configuration/provenance mismatch; do not mix experiments.')
            if cp['stage']!=stage or cp['num_lots']!=lots:raise RuntimeError('Wrong stage resume checkpoint.')
            if not 0<=cp['updates']<=update_budget or cp['episodes']!=cp['updates']*config['batch_trajectories']:
                raise RuntimeError('Resume checkpoint update/episode budget mismatch.')
            expert.load_state_dict(cp['expert'],strict=True);ao.load_state_dict(cp['actor_optimizer']);co.load_state_dict(cp['critic_optimizer'])
            updates,episodes,steps=cp['updates'],cp['episodes'],cp['steps']
            signal_count,signal_mean,signal_m2=cp['signal_count'],cp['signal_mean'],cp['signal_m2']
            initial_count,initial_mean,initial_m2=cp['initial_count'],cp['initial_mean'],cp['initial_m2']
            regime_cursor=cp['regime_cursor']
            history,validation=cp['history'],cp['validation']
            best_score,best_state,best_update=cp['best_score'],cp['best_state'],cp['best_update']
            last_validation,market_episodes=cp['last_validation'],cp['market_episodes']
            restore(cp['rng'])
            print(f'[resume] {lots} {stage}: update={updates}/{update_budget}; steps={steps}',flush=True)
        def checkpoint():
            save(last_path,dict(provenance=identity,training_config=config,
                 stage=stage,num_lots=lots,expert=expert.state_dict(),
                 actor_optimizer=ao.state_dict(),critic_optimizer=co.state_dict(),updates=updates,episodes=episodes,steps=steps,
                 signal_count=signal_count,signal_mean=signal_mean,signal_m2=signal_m2,
                 initial_count=initial_count,initial_mean=initial_mean,initial_m2=initial_m2,regime_cursor=regime_cursor,
                 history=history,validation=validation,best_score=best_score,best_state=best_state,best_update=best_update,
                 last_validation=last_validation,market_episodes=market_episodes,rng=rng()))
        def validate():
            nonlocal best_score,best_state,best_update,last_validation
            with isolated_rng():
                candidate=copy.deepcopy(expert).eval().requires_grad_(False)
                candidate.set_std(math.sqrt(.1))
                selection_start=args.seed+5000000+stage_index*100000
                if stage=='generalist':
                    jobs=[(args.market,selection_start+i,None) for i in range(args.validation_episodes)]
                    scenario='random'
                else:
                    jobs=select_regime_jobs(pool,args.market,stage,args.validation_episodes,selection_start,
                        regime_calibration,args.regime_threshold,candidate_limit=100000,chunk_size=args.num_envs)
                    scenario=stage
                rows=evaluate(pool,expert_infer(candidate,deterministic=True),jobs)
                if any(r['market']!=args.market for r in rows):raise AssertionError('Cross-market validation.')
                if stage!='generalist' and args.market!='strategic':
                    if not all(matches_regime(float(start_pressure(r['initial_signals'],regime_calibration)),
                                              stage,args.regime_threshold) for r in rows):
                        raise AssertionError('Validation episode regime differs at reset.')
                stats=summary(rows);score=stats['mean_reward']
                validation.append(dict(stage=stage,updates=updates,steps=steps,market=args.market,scenario=scenario,
                                       evaluation_mode='deterministic',**stats))
                if score>best_score:
                    best_score,best_update=score,updates
                    best_state={k:v.detach().cpu().clone() for k,v in candidate.state_dict().items()}
                last_validation=updates
                csv_write(stage_dir/'validation_curve.csv',validation)
                print(f'[validation] market={args.market} lots={lots} {stage} update={updates} mean={score:.6f}; best={best_score:.6f}',flush=True)

        # Resume a pending scheduled/final validation after a crash, but never
        # add a candidate at an ordinary non-validation update boundary.
        if last_validation!=updates and (updates==0 or updates%args.validate_every==0 or updates==update_budget):
            validate();checkpoint()
        # Rebuild logs from authoritative checkpoint when resuming after an interrupted write.
        csv_write(stage_dir/'gradient_diagnostics.csv',history)
        csv_write(stage_dir/'validation_curve.csv',validation)
        def stop_if_requested():
            limit=args.stop_at_generalist_update
            if stage=='generalist' and limit is not None and limit<=updates<update_budget:
                raise GeneralistTrainingStopped(dict(status='stopped_at_update',training_complete=False,
                    market=args.market,num_lots=lots,updates=updates,target_updates=update_budget,
                    schedule_horizon=update_budget,next_schedule_index=updates,
                    next_action_std=generalist_exploration_at(updates,update_budget,args.generalist_std_schedule)[1],
                    episodes=episodes,actual_steps=steps,last_validation_update=last_validation,
                    checkpoint=str(last_path.resolve()),checkpoint_sha256=file_hash(last_path),
                    config_sha256=config_sha,provenance=identity))
        stop_if_requested()
        while updates<update_budget:
            source_unchanged()
            variance,action_std=(generalist_exploration_at(updates,update_budget,args.generalist_std_schedule)
                                 if stage=='generalist' else (.1,math.sqrt(.1)))
            expert.set_std(action_std);expert.train().requires_grad_(True)
            started=time.monotonic()
            all_states=[];all_actions=[];all_targets=[];all_rewards=[]
            regime_audit=[];cursor_before=regime_cursor
            for round_index in range(args.trajectories_per_env):
                infer=lambda states,signals:(expert.sample(states,False)[0],None)
                if stage!='generalist' and args.market!='strategic':
                    data,regime_cursor=regime_training_rollout(pool,infer,args.market,stage,args.num_envs,
                        args.seed+10000000*(stage_index+1),regime_cursor,regime_calibration,
                        args.regime_threshold,device,max_batches=args.regime_max_batches,chunk_size=args.num_envs)
                    x,a,y,signals,rows=data
                    for row in rows:
                        regime_audit.append(dict(seed=row['seed'],market=row['market'],regime=stage,
                            start_signals=row['initial_signals'],score=row['start_pressure_score'],
                            complete_episode=True,steps=row['steps']))
                else:
                    jobs=[]
                    for slot in range(args.num_envs):
                        index=episodes+round_index*args.num_envs+slot
                        direction=None if stage=='generalist' else ('buy' if stage=='favorable' else 'sell')
                        jobs.append((args.market,args.seed+10000000*(stage_index+1)+index,direction))
                    x,a,y,signals,rows=rollout_jobs(pool,infer,jobs,device,collect_states=True)
                if any(row['market']!=args.market for row in rows):raise AssertionError('Cross-market training.')
                all_states.append(x);all_actions.append(a);all_targets.append(y)
                all_rewards.extend(row['reward'] for row in rows)
                for row in rows:market_episodes[row['market']]+=1
                if stage=='generalist':
                    signal_count,signal_mean,signal_m2=update_moments(signal_count,signal_mean,signal_m2,signals)
                    initial_count,initial_mean,initial_m2=update_moments(initial_count,initial_mean,initial_m2,
                        [row['initial_signals'] for row in rows])
                print(f'[collect] market={args.market} lots={lots} {stage} update={updates+1}/{update_budget} trajectories={(round_index+1)*args.num_envs}/{config["batch_trajectories"]}',flush=True)

            states=np.concatenate(all_states);actions=np.concatenate(all_actions);targets=np.concatenate(all_targets)
            if len(all_rewards)!=config['batch_trajectories']:raise AssertionError('Incorrect complete trajectory count.')
            metrics=learn(expert,ao,co,(states,actions,targets))
            updates+=1;episodes+=config['batch_trajectories'];steps+=len(targets)
            seconds=time.monotonic()-started
            history.append(dict(stage=stage,updates=updates,steps=steps,episodes=episodes,batch_trajectories=config['batch_trajectories'],
                                batch_states=len(targets),variance=variance,action_std=action_std,
                                mean_training_reward=float(np.mean(all_rewards)),seconds_per_update=seconds,
                                regime_candidates=regime_cursor-cursor_before,**metrics))
            if regime_audit:
                audit_dir=stage_dir/'regime_batches';audit_dir.mkdir(exist_ok=True)
                json_write(audit_dir/f'{updates:06d}.json',dict(update=updates,market=args.market,stage=stage,
                    classifier='pre-action t=0 pressure',threshold=args.regime_threshold,calibration=regime_calibration,
                    candidate_cursor_before=cursor_before,candidate_cursor_after=regime_cursor,accepted=regime_audit))
            checkpoint();csv_write(stage_dir/'gradient_diagnostics.csv',history)
            print(f'[train] lots={lots} {stage} update={updates}/{update_budget} steps={steps} '
                  f'actor_grad={metrics["actor_gradient_norm"]:.4g} critic_grad={metrics["critic_gradient_norm"]:.4g}; '
                  f'remaining_stage~{(update_budget-updates)*seconds/3600:.2f}h excluding validation',flush=True)
            if updates%args.validate_every==0:
                validate();checkpoint()
            stop_if_requested()
        if last_validation!=updates:
            validate();checkpoint()
        if best_state is None:raise RuntimeError('No validated expert checkpoint.')
        expert.load_state_dict(best_state,strict=True);expert.set_std(math.sqrt(.1))
        expert.eval().requires_grad_(False)
        save(selected_path,expert.state_dict())
        normalizer_state=None
        if market_episodes[args.market]!=episodes or any(v for k,v in market_episodes.items() if k!=args.market):
            raise AssertionError('Expert trained outside its target market.')
        if stage=='generalist':
            if market_episodes[args.market]!=episodes or any(count for market,count in market_episodes.items() if market!=args.market) or signal_count!=steps:
                raise AssertionError('Incorrect G market coverage or training signal count.')
            if initial_count!=episodes:raise AssertionError('G start-signal statistics must contain one sample per training episode.')
            normalizer=base.SignalNormalizer().to(device)
            normalizer.mean.copy_(torch.tensor(signal_mean,dtype=torch.float32,device=device))
            normalizer.std.copy_(torch.tensor(np.sqrt(signal_m2/signal_count),dtype=torch.float32,device=device).clamp_min(1e-6))
            normalizer.count.fill_(signal_count)
            normalizer_state=normalizer.state_dict();save(stage_dir/'normalizer.pt',normalizer_state)
        stats=dict(stage=stage,num_lots=lots,optimizer_updates=updates,episodes=episodes,actual_steps=steps,
                   provenance=identity,normalizer_sha256=file_hash(stage_dir/'normalizer.pt') if stage=='generalist' else None,
                   episodes_per_market=market_episodes,target_market=args.market,regime_candidate_cursor=regime_cursor,
                   start_signal_calibration=(dict(count=initial_count,mean=initial_mean.tolist(),
                       std=np.maximum(np.sqrt(initial_m2/max(initial_count,1)),1e-6).tolist(),source='G_train_episode_starts_only')
                       if stage=='generalist' else regime_calibration),
                   selected_update=best_update,best_validation_mean=best_score,validation_evaluation_mode='deterministic',
                   selection_includes_untrained_or_inherited_control=True,
                   selected_sha256=file_hash(selected_path),training_complete=True,
                   budget_note='G/F/A budgets and learning rates are explicit RegimeMoE implementation choices.')
        json_write(done_path,stats)
        print(f'[stage complete] lots={lots} {stage}; selected update={best_update}; mean={best_score:.6f}',flush=True)
        return expert,stats,normalizer_state

    def specialization(pool,model,directory,regime_calibration):
        target=directory/'specialization_report.json'
        if target.is_file():return
        report=dict(purpose='same_market_heldout_specialization',market=args.market,evaluation_mode='deterministic',
                    regime_definition=('strategic forced BUY/SELL' if args.market=='strategic' else 'causal episode-start pressure'),
                    threshold=args.regime_threshold,scenarios={})
        for regime,offset in [('favorable',600000),('adverse',800000)]:
            jobs=select_regime_jobs(pool,args.market,regime,args.specialization_episodes,args.seed+offset,
                regime_calibration,args.regime_threshold,candidate_limit=200000,chunk_size=args.num_envs)
            report['scenarios'][regime]={}
            seed_set=None
            for mode in ['generalist','favorable','adverse']:
                rows=evaluate(pool,model_infer(model,mode,deterministic=True),jobs)
                seeds=[r['seed'] for r in rows]
                if seed_set is None:seed_set=seeds
                if seeds!=seed_set or any(r['market']!=args.market for r in rows):
                    raise AssertionError('Specialization comparison market/seeds mismatch.')
                if args.market!='strategic' and not all(matches_regime(float(start_pressure(r['initial_signals'],
                        regime_calibration)),regime,args.regime_threshold) for r in rows):
                    raise AssertionError('Specialization regime mismatch.')
                report['scenarios'][regime][mode]=dict(**summary(rows),
                    mean_action=np.mean([r['mean_action'] for r in rows],axis=0).tolist())
                csv_write(directory/f'specialization_{regime}_{mode}.csv',rows)
        report['interpretation']='Assess rewards and allocation behavior within each SAME-market scenario. Start-pressure is a causal proxy, not a guarantee about future returns. Test remains unconditioned.'
        json_write(target,report)

    def optimize_router(pool,model,directory):
        from scipy.stats import norm as gaussian
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
        frozen={k:v.detach().cpu().clone() for k,v in model.experts.state_dict().items()}
        normalizer_before={k:v.detach().cpu().clone() for k,v in model.normalizer.state_dict().items()}
        evaluation_mode='deterministic'
        directory.mkdir(parents=True,exist_ok=True)
        search_path=directory/'router_search.json'
        identity=dict(evaluation_mode=evaluation_mode,experts=state_fingerprint(model.experts),
                      normalizer=state_fingerprint(model.normalizer),seed=args.seed,
                      validation_seed_start=args.seed+1000000,validation_episodes=args.bo_validation_episodes,
                      bo_trials=args.bo_trials,bo_initial_points=args.bo_initial_points,bo_candidates=args.bo_candidates)
        records=[]
        if search_path.is_file():
            previous_search=json.loads(search_path.read_text(encoding='utf-8'))
            if previous_search.get('identity')!=identity:raise RuntimeError('Router search mode/experts/normalizer/settings differ.')
            records=previous_search['trials']
        lower=np.array([-2.]*3+[.05]*6);upper=np.array([2.]*9)
        # Start from the default router. Expert tensors are never reinitialized.
        default=type(model.router)().parameter_vector().copy()
        bo_rng=np.random.default_rng(args.seed+700000)
        jobs=[(MARKETS[i%len(MARKETS)],args.seed+1000000+i,None) for i in range(args.bo_validation_episodes)]
        # Re-create the deterministic candidate sequence on resume; no pickled GP is required.
        for trial in range(args.bo_trials):
            if trial==0:
                parameters=default.copy();origin='default'
            elif trial<min(args.bo_initial_points,args.bo_trials):
                parameters=bo_rng.uniform(lower,upper);origin='warmup'
            else:
                previous=records[:trial]
                xs=(np.array([r['parameters'] for r in previous])-lower)/(upper-lower)
                ys=np.array([r['validation_objective'] for r in previous])
                kernel=ConstantKernel(1.,(.01,100))*Matern(np.ones(9),(.05,10),nu=2.5)+WhiteKernel(.01,(1e-6,1))
                gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,random_state=args.seed,alpha=1e-6)
                gp.fit(xs,ys)
                candidates=bo_rng.uniform(0,1,size=(args.bo_candidates,9))
                mean,sd=gp.predict(candidates,return_std=True)
                improvement=mean-max(ys)-.01;z=improvement/np.maximum(sd,1e-12)
                ei=improvement*gaussian.cdf(z)+sd*gaussian.pdf(z);ei[sd<1e-12]=0
                parameters=lower+candidates[int(np.argmax(ei))]*(upper-lower);origin='GP_expected_improvement'
            if trial<len(records):
                if not np.allclose(parameters,records[trial]['parameters'],rtol=0,atol=1e-10):
                    raise RuntimeError('Router candidate replay changed; check software/source before resuming.')
                continue
            model.router.set_parameters(parameters)
            result=summary(evaluate(pool,model_infer(model,'moe',deterministic=True),jobs))
            records.append(dict(trial=trial,source=origin,parameters=parameters.tolist(),validation_objective=result['mean_reward'],
                                validation_std=result['std_reward'],episodes=result['episodes'],evaluation_mode=evaluation_mode))
            json_write(search_path,dict(identity=identity,trials=records))
            print(f'[router BO {evaluation_mode}] {trial+1}/{args.bo_trials} mean={result["mean_reward"]:.6f} std={result["std_reward"]:.6f}',flush=True)
        best=max(records,key=lambda r:r['validation_objective'])
        model.router.set_parameters(best['parameters'])
        if any(not torch.equal(before,model.experts.state_dict()[key].detach().cpu()) for key,before in frozen.items()):
            raise AssertionError('An expert changed during router BO.')
        if any(not torch.equal(before,model.normalizer.state_dict()[key].detach().cpu()) for key,before in normalizer_before.items()):
            raise AssertionError('Training signal statistics changed during router BO.')
        model.router.requires_grad_(False)
        result=dict(trials=records,best_parameters=best['parameters'],best_validation_objective=best['validation_objective'],
                    identity=identity,experts_unchanged=True,training_signal_statistics_unchanged=True,evaluation_mode=evaluation_mode)
        json_write(search_path,result)
        return result

    all_summaries=[];all_profiles=[];generalist_results=[]
    for lots in args.lots:
        directory=output/f'{args.market}_lots_{lots}';directory.mkdir(exist_ok=True)
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        source_unchanged()
        pool=CpuMarketPool(root=base.PROJECT_ROOT,lots=lots,workers=min(args.workers,args.num_envs),allowed_market=args.market)
        try:
            checkpoint_path=directory/'moe_checkpoint.pt'
            if args.evaluate:
                checkpoint_path=args.evaluate.resolve()
                model,model_config=load_evaluation_checkpoint(checkpoint_path,base,torch,device)
                if model_config['num_lots']!=lots:raise ValueError('Evaluation checkpoint lot size differs.')
                if config['evaluation_checkpoint'].get(str(checkpoint_path))!=model_config['checkpoint_sha256']:
                    raise RuntimeError('Evaluation checkpoint changed after run configuration was recorded.')
                json_write(directory/'evaluation_checkpoint.json',model_config)
            elif checkpoint_path.is_file():
                model,model_config=load_evaluation_checkpoint(checkpoint_path,base,torch,device,
                                                            allow_pipeline_check=args.check_pipeline)
                if model_config.get('num_lots')!=lots or model_config.get('trainer_config')!=config:
                    raise RuntimeError('Frozen checkpoint does not match this lot size/run configuration.')
                json_write(directory/'training_config.json',model_config)
                print('[resume] frozen checkpoint',lots,flush=True)
            else:
                generalist=initialize(lots)
                generalist,stats_g,normalizer_state=train_stage(pool,lots,'generalist',generalist,directory)
                if args.training_scope=='generalist':
                    source_unchanged()
                    generalist_path=directory/'generalist_checkpoint.pt'
                    expert_sha=state_fingerprint(generalist)
                    if generalist_path.is_file():
                        saved=torch.load(str(generalist_path),map_location='cpu',weights_only=True)
                        if (saved.get('checkpoint_kind')!='generalist' or saved.get('config_sha256')!=config_sha
                                or saved.get('training_config')!=config or saved.get('training_stats')!=stats_g
                                or saved.get('expert_sha256')!=expert_sha
                                or tensor_state_fingerprint(saved['model_state_dict'])!=expert_sha
                                or tensor_state_fingerprint(saved['normalizer_state_dict'])!=tensor_state_fingerprint(normalizer_state)):
                            raise RuntimeError('Standalone Generalist checkpoint configuration/state mismatch.')
                    else:
                        save(generalist_path,dict(checkpoint_kind='generalist',format_version=1,
                            architecture=dict(observation_dim=27+2*lots,action_dim=7,hidden_dim=128),
                            model_state_dict=generalist.state_dict(),normalizer_state_dict=normalizer_state,
                            training_config=config,config_sha256=config_sha,training_stats=stats_g,
                            expert_sha256=expert_sha,source_sha256=config['source_sha256'],
                            runner_sha256=config['runner_sha256'],
                            checkpoint_selection='unchanged deterministic validation best; includes update 0',
                            resume_checkpoint=str((directory/'generalist'/'training_resume.pt').resolve()),
                            runtime=runtime))
                    result=dict(status='complete',training_scope='generalist',num_lots=lots,
                        config_sha256=config_sha,checkpoint=str(generalist_path.resolve()),
                        checkpoint_sha256=file_hash(generalist_path),selected_update=stats_g['selected_update'],
                        optimizer_updates=stats_g['optimizer_updates'],episodes=stats_g['episodes'],
                        actual_steps=stats_g['actual_steps'],specialists_trained=False,router_optimized=False,
                        final_benchmark_run=False)
                    json_write(directory/'complete.json',result);generalist_results.append(result)
                    print('[Generalist complete]',generalist_path,'; no F/A, BO or final benchmark',flush=True)
                    continue
                regime_calibration=stats_g['start_signal_calibration']
                json_write(directory/'regime_calibration.json',regime_calibration)
                # Copies are made BEFORE either specialist is fine-tuned.
                favorable=copy.deepcopy(generalist);adverse=copy.deepcopy(generalist)
                parent_sha=state_fingerprint(generalist)
                favorable,stats_f,_=train_stage(pool,lots,'favorable',favorable,directory,regime_calibration,parent_sha)
                adverse,stats_a,_=train_stage(pool,lots,'adverse',adverse,directory,regime_calibration,parent_sha)
                normalizer=base.SignalNormalizer().to(device);normalizer.load_state_dict(normalizer_state,strict=True)
                model=base.RegimeMoE(dict(favorable=favorable,generalist=generalist,adverse=adverse),normalizer).to(device)
                model.freeze_experts()
                # Checkpoint evaluation_mode describes router calibration; final modes are in trainer_config.
                model_config=dict(protocol='regime_moe_market_v6',regime_protocol='same_market_v6',
                                  regime_calibration=regime_calibration,regime_threshold=args.regime_threshold,
                                  target_market=args.market,num_lots=lots,terminal_time=150,time_delta=15,
                                  drop_feature=None,gamma=1.,seed=args.seed,market_types=list(MARKETS),
                                  specialization='same_market_full_episode_initial_pressure_or_strategic_direction',direction_adapter='native_constructor_parameter',
                                  deterministic_calibration=True,evaluation_mode='deterministic',smoke_test=args.check_pipeline,
                                  normalizer_source='generalist_training_states_only',training_stats=dict(generalist=stats_g,favorable=stats_f,adverse=stats_a),
                                  regime_document=REGIME_DOCUMENT,
                                  training_profiles=dict(generalist=f'{args.market} only',
                                                         favorable=(f'{args.market} causal positive start-pressure full episodes' if args.market!='strategic' else 'strategic BUY full episodes'),
                                                         adverse=(f'{args.market} causal negative start-pressure full episodes' if args.market!='strategic' else 'strategic SELL full episodes')),
                                  specialist_data_definition='same-market extension: causal start-pressure for Noise/Flow; strategic forced BUY/SELL only within Strategic; not original-paper methodology',
                                  trainer_config=config,runtime=runtime)
                before_path=directory/'experts_before_router.pt'
                model_save(model,before_path,model_config)
                specialization(pool,model,directory,regime_calibration)
                bo=optimize_router(pool,model,directory)
                model_config.update(router_best_validation_objective=bo['best_validation_objective'],router_trials=args.bo_trials,
                                    router_validation_episodes=args.bo_validation_episodes,experts_frozen=True,router_frozen_for_test=True,
                                    router_calibration_mode=bo['evaluation_mode'],router_best_parameters=model.router.parameter_vector().tolist(),
                                    frozen_experts_sha256=state_fingerprint(model.experts),
                                    frozen_normalizer_sha256=state_fingerprint(model.normalizer),
                                    frozen_router_sha256=state_fingerprint(model.router))
                source_unchanged()
                model_save(model,checkpoint_path,model_config)
                json_write(directory/'training_config.json',model_config)
            # One saved final checkpoint is shared by every requested inference mode.
            # In particular, --evaluate reaches no training or BO branch.
            model.eval().requires_grad_(False)
            if any(p.requires_grad for p in model.parameters()):raise AssertionError('Unfrozen test parameter.')
            frozen={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            checkpoint_sha=file_hash(checkpoint_path)
            frozen_fingerprints=dict(experts=state_fingerprint(model.experts),
                                     normalizer=state_fingerprint(model.normalizer),router=state_fingerprint(model.router))
            benchmark_dir=directory/'benchmark';benchmark_dir.mkdir(exist_ok=True)
            modes=config['benchmark_modes']
            profiles=[]
            for market_index,market in enumerate(MARKETS):
                seed_start=args.seed+2000000+('noise','flow','strategic').index(market)*1000000
                profiles.append(dict(case=f'{market}_{lots}',market=market,num_lots=lots,execution='SELL',
                    terminal_time=150,time_delta=15,max_decisions=10,initial_bid=1000,initial_ask=1001,
                    drop_feature=None,forced_liquidation=True,strategic_direction='random_equal_probability',
                    initial_lob_file='noise_65.npz' if market=='noise' else 'noise_flow_65.npz',
                    seed_start=seed_start,seed_end=seed_start+args.test_episodes-1))
            json_write(directory/'environment_profiles.json',profiles)
            all_profiles.extend(profiles);json_write(output/'environment_profiles.json',all_profiles)
            json_write(benchmark_dir/'benchmark_metadata.json',dict(checkpoint=str(checkpoint_path),checkpoint_sha256=checkpoint_sha,
                checkpoint_training_config=model_config,run_kind=config['run_kind'],evaluation_modes=modes,policies=list(POLICIES),
                episodes_per_case_per_policy=args.test_episodes,standard_deviation_ddof=1,
                policy_rng='fixed batches up to 128; exact results depend on batch configuration',
                router_calibration_mode=model_config['router_calibration_mode'],
                deterministic_calibration=model_config.get('deterministic_calibration',False),
                router_parameters=model.router.parameter_vector().tolist(),
                frozen_state_sha256=frozen_fingerprints,same_final_checkpoint_for_all_modes=True,
                same_test_seed_set_for_all_modes=True,test_used_for_selection_or_calibration=False,
                stochastic_moe='Mix sampled expert actions with the frozen router; see router_calibration_mode.',
                deterministic_moe='Mix deterministic expert actions with that same final frozen router.',runtime=runtime))
            for profile in profiles:
                market,case,seed_start=profile['market'],profile['case'],profile['seed_start']
                for evaluation_mode in modes:
                    for policy in POLICIES:
                        source_unchanged()
                        infer=model_infer(model,policy,trace_seeds=(seed_start,seed_start+1),
                                          deterministic=evaluation_mode=='deterministic')
                        batch_dir=benchmark_dir/'batches'/f'{case}_{evaluation_mode}_{policy}'
                        batch_dir.mkdir(parents=True,exist_ok=True)
                        rows=[]
                        for start in range(0,args.test_episodes,args.test_batch):
                            count=min(args.test_batch,args.test_episodes-start)
                            batch_path=batch_dir/f'{start:06d}.json'
                            identity=dict(checkpoint_sha256=checkpoint_sha,case=case,policy=policy,
                                seed_start=seed_start+start,episodes=count,evaluation_mode=evaluation_mode,
                                source_sha256=config['source_sha256'],runner_sha256=config['runner_sha256'])
                            if batch_path.is_file():
                                record=json.loads(batch_path.read_text(encoding='utf-8'))
                                if record['identity']!=identity:raise RuntimeError('Benchmark batch identity differs.')
                                part=record['rows']
                            else:
                                jobs=[(market,seed_start+start+i,None) for i in range(count)]
                                part=evaluate(pool,infer,jobs,verbose=True)
                                json_write(batch_path,dict(identity=identity,rows=part))
                            if len(part)!=count or [r['seed'] for r in part]!=list(range(seed_start+start,seed_start+start+count)):
                                raise AssertionError('Benchmark batch count/seeds mismatch.')
                            if any(r['remaining_volume']!=0 or r['market']!=market or not math.isfinite(r['reward']) for r in part):
                                raise AssertionError('Invalid benchmark episode.')
                            rows.extend(part)
                            print(f'[test] {case} {evaluation_mode} {policy}: {len(rows)}/{args.test_episodes}',flush=True)
                        stats=summary(rows)
                        if stats['episodes']!=args.test_episodes:raise AssertionError('Incorrect benchmark episode count.')
                        stem=f'{case}_{evaluation_mode}_{policy}'
                        csv_write(benchmark_dir/f'{stem}_episodes.csv',rows)
                        traces=[dict(case=case,seed=episode['seed'],evaluation_mode=evaluation_mode,**trace)
                                for episode in rows for trace in episode['decision_trace']]
                        if policy=='moe':
                            for trace in traces:audit_router_trace(trace)
                            if len({r['seed'] for r in traces})!=2:raise AssertionError('Missing two MoE trace episodes.')
                            csv_write(benchmark_dir/f'{stem}_router_trace.csv',traces)
                            json_write(benchmark_dir/f'{stem}_router_trace_checks.json',dict(status='passed',
                                actual_test_decisions=len(traces),test_episodes=2,evaluation_mode=evaluation_mode,
                                checkpoint_sha256=checkpoint_sha,router_sha256=frozen_fingerprints['router'],document=REGIME_DOCUMENT))
                        reward_array=np.asarray([r['reward'] for r in rows],dtype=float)
                        temporary=benchmark_dir/f'{stem}_rewards.tmp.npz'
                        np.savez_compressed(temporary,rewards=reward_array,seeds=np.asarray([r['seed'] for r in rows],dtype=np.int64))
                        temporary.replace(benchmark_dir/f'{stem}_rewards.npz')
                        row=dict(case=case,market=market,num_lots=lots,policy=policy,**stats,
                            evaluation_mode=evaluation_mode,run_kind=config['run_kind'],
                            checkpoint_sha256=checkpoint_sha,seed_start=seed_start,seed_end=seed_start+args.test_episodes-1)
                        all_summaries.append(row)
                        csv_write(output/'benchmark_summary.csv',all_summaries)
                        json_write(output/'benchmark_summary.json',dict(rows=all_summaries,config=config,runtime=runtime))
                        print(f'[result] {case} {evaluation_mode} {policy}: E[R]={stats["mean_reward"]:.6f} sigma[R]={stats["std_reward"]:.6f} n={args.test_episodes}',flush=True)
            if any(not torch.equal(value,model.state_dict()[key].detach().cpu()) for key,value in frozen.items()):
                raise AssertionError('Experts, normalizer or router changed during test.')
            if file_hash(checkpoint_path)!=checkpoint_sha:raise AssertionError('Final checkpoint file changed during test.')
            json_write(directory/'complete.json',dict(status='complete',num_lots=lots,
                run_kind=config['run_kind'],model_unchanged_during_test=True,checkpoint_sha256=checkpoint_sha,
                router_unchanged_during_test=True,same_final_checkpoint_for_all_modes=True,
                test_policy_cases=sum(r['num_lots']==lots for r in all_summaries),episodes_per_policy_case=args.test_episodes))
        except GeneralistTrainingStopped as stopped:
            json_write(directory/'generalist_progress.json',stopped.progress)
            json_write(output/'run_status.json',stopped.progress)
            print('[stopped] G update=',stopped.progress['updates'],'; horizon=',args.generalist_updates,
                  '; repeat with --resume and omit --stop-at-generalist-update to continue.',flush=True)
            return
        finally:
            pool.close()
    source_unchanged()
    if args.training_scope=='generalist':
        if len(generalist_results)!=len(args.lots):raise AssertionError('Missing Generalist training result.')
        completion=dict(status='complete',training_scope='generalist',config_sha256=config_sha,
            run_kind=config['run_kind'],results=generalist_results,specialists_trained=False,
            router_optimized=False,final_benchmark_run=False)
        json_write(output/'complete.json',completion);json_write(output/'run_status.json',completion)
        if args.check_pipeline:
            json_write(output/'pipeline_check_results.json',dict(completion,
                warning='Generalist-only functional check; no specialization, BO or final benchmark.'))
        print('GENERALIST TRAINING COMPLETE:',output,flush=True)
        return
    if len(all_summaries)!=len(args.lots)*len(MARKETS)*len(config['benchmark_modes'])*len(POLICIES):
        raise AssertionError('Missing MoE evaluation market/mode cases.')
    completion=dict(status='complete',run_kind=config['run_kind'],lot_sizes=args.lots,
        policies=list(POLICIES),evaluation_modes=config['benchmark_modes'],policy_cases=len(all_summaries),
        episodes_per_policy_case=args.test_episodes,total_test_episodes=len(all_summaries)*args.test_episodes,
        model_unchanged_during_test=True,router_unchanged_during_test=True,same_final_checkpoint_for_all_modes=True,
        summary='benchmark_summary.csv')
    json_write(output/'complete.json',completion)
    json_write(output/'run_status.json',completion)
    if args.check_pipeline:
        json_write(output/'pipeline_check_results.json',dict(completion,training_and_bo_completed=True,
            stochastic_and_deterministic_completed=set(config['benchmark_modes'])=={'stochastic','deterministic'},
            actor_initialization=config['actor_initialization'],single_deterministic_router_per_lot=True,
            warning='Small end-to-end functional check only. Not a performance estimate or research benchmark.'))
    print('PIPELINE CHECK COMPLETE:' if args.check_pipeline else 'EVALUATION COMPLETE:' if args.evaluate else 'FULL PIPELINE COMPLETE:',output,flush=True)


if __name__=='__main__':
    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Repeat the same command with --resume to continue from the last saved update.',flush=True)
        raise SystemExit(130)
