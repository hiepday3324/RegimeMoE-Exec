"""RegimeMoE V4 - training and independent router calibration per evaluation mode.

Place this canonical entrypoint in RLTE/, beside rl_files/, simulation/ and config/.
Use this file for new runs; do not replace the source of an active V2/V3 run.
V4 does not resume old training checkpoints. Finalized V2/V3 expert/MoE weights
can be evaluated and their routers recalibrated without retraining F/G/A.

Windows CMD examples (use the Python executable from your rlte environment):
  python train_regime_moe_full_v4.py --check-pipeline --device cuda --workers 4
  python train_regime_moe_full_v4.py --device cuda --workers 4 --include-heuristics
  python train_regime_moe_full_v4.py --evaluate path/to/moe_checkpoint.pt --device cuda --evaluation-mode both
  python train_regime_moe_full_v4.py --evaluate path/to/new_selected.pt --compare-checkpoint path/to/old_generalist.pt --evaluation-mode both
  python train_regime_moe_full_v4.py --evaluate path/to/moe_checkpoint.pt --recalibrate-router --include-heuristics
  python train_regime_moe_full_v4.py --evaluate path/to/moe_checkpoint.pt --baseline-checkpoint ln noise 20 path/to/noise_ln.pt --baseline-checkpoint dr noise 20 path/to/noise_dr.pt

REQUESTED REVIEW CONFIGURATION (default):
  Actor final latent bias = [-1,-1,-1,-1,-1,+1], following the existing repository
  code/review. It differs from the all-negative bias in RLTE paper v2. The actual
  choice is saved in metadata. --actor-initialization paper selects all -1.
  Retain whole-batch advantage normalization, separate Adam optimizers and norm
  clipping. This is actor-critic policy gradient, NOT PPO clipping.

Full training: 128 markets x 10 complete trajectories = 1280/update; G=400 updates;
F/A=100 updates each. G sees an equal mixture of noise/flow/strategic. Both F/A
are copied from selected G before fine-tuning: F on strategic BUY, A on strategic
SELL. These distribution/budget choices are explicit and are not prescribed by
RegimeMoE.pdf. G latent variance decreases linearly 1 -> 0.1; F/A hold inherited
std sqrt(0.1). Training validation is stochastic; test never selects experts.

--evaluation-mode both is the default. The stochastic router is fitted using
stochastic VALIDATION actions; the deterministic router is fitted using h(mu)
VALIDATION expert actions. Both searches start from the same default router and
have separate GP/BO histories. Experts and train-only signal statistics remain
fixed. ALL router calibration finishes BEFORE any test episodes. Each mode has
its own moe_checkpoint_stochastic.pt / moe_checkpoint_deterministic.pt. No claim
of global optimality: BO chooses the best observed validation candidate.

--evaluate never trains experts. It reuses an existing mode-matched calibrated
router when metadata proves the match; otherwise it performs that mode's BO on
validation. --recalibrate-router forces fresh mode-specific validation searches
(in a new output directory), still never using test data. Bare full-observation
LN checkpoints without a saved std require their actual --checkpoint-std.
Evaluation of bare weights records their training provenance as unverified.

Native SL and linear-submit-leave TWAP are optional. The native TWAP posts at
bid+1 after its first order, so it is labelled twap_native and not asserted to
match a best-ask TWAP at wider spreads. LN/DR baselines require supplied trained
checkpoints; missing baselines are never replaced by random networks. Published
LN scores are external descriptive references. Deterministic mode alone does
not reproduce the paper's market-specific training protocol.

Full benchmark: 10000 episodes per market/lot/policy/mode. Raw rewards/seeds,
mean, sample SD(ddof=1), SE, signed/absolute reference differences, paired old/new
comparisons and CIs, environment profiles and hashes are saved as CSV/JSON.
Two actual MoE episodes per case/mode record and verify the PDF router equations.

--check-pipeline is OPTIONAL, runs 2 tiny updates per expert and 8 test episodes
per case/mode across 20 AND 60 lots, and exercises both router calibrations and
native SL/TWAP. All outputs are labelled pipeline_check_not_research. It is a
functional check, not an estimate of model quality or a research benchmark.
Training/BO/batches support --resume with the SAME V4 source and settings.
A small check must actually be run in the installed RLTE environment before its
success can be claimed. No guarantee of positive reward or paper-level results.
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

VERSION = 4
PAPER = 'https://arxiv.org/html/2507.06345v2'
REGIME_DOCUMENT = dict(name='RegimeMoE (2).pdf',pages=13,
    sha256='22e7eaa0716f3307d9f56d03ae15a3ba3790bd600ef4cc6c5ac8f8ed72c7cf8c',
    signal_statistics='(33), train data only',memberships='(39)-(40)',
    signal_importance='(50)',evidence='(52)-(56)',routing_weights='(64)-(69)',
    action_mixture='(70), (106)',expert_training='(78)-(83)',
    router_optimization='(84)-(91)',stochastic_test='(92)-(106)',pipeline='(111)')
MARKETS = ('noise', 'flow', 'strategic')
POLICIES = ('generalist', 'favorable', 'adverse', 'moe')
LN = {('noise',20):(.61,1.03), ('flow',20):(.81,.64), ('strategic',20):(1.13,2.08),
      ('noise',60):(-.72,.90), ('flow',60):(-.25,.67), ('strategic',60):(.23,2.15)}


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


def state_fingerprint(module):
    """Stable hash of actual tensors, used to bind calibration to frozen experts."""
    import numpy as np
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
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

    def heuristic_episode(settings,market_type,seed,policy):
        # Use the native benchmark agents; a one-hot RL action would reprice orders
        # and would NOT implement submit-and-leave correctly.
        from simulation import market_gym
        execution_id={'sl':'sl_agent','twap_native':'linear_sl_agent'}[policy]
        originals={name:getattr(market_gym,name) for name in native.CONFIG_NAMES}
        env=None
        try:
            for name,value in originals.items():setattr(market_gym,name,copy.deepcopy(value))
            env=market_gym.Market(dict(market_env=market_type,execution_agent=execution_id,
                    volume=settings.num_lots,seed=int(seed),terminal_time=150,time_delta=15,drop_feature=None))
            _,info=env.reset()  # Native heuristic environments run through termination in reset().
            if not info['terminated'] or info['volume']!=0 or not math.isfinite(float(info['reward'])):
                raise AssertionError('Native heuristic did not finish with a finite reward and zero inventory.')
            agent=env.agents[execution_id]
            initial=env.agents['initial_agent']
            if (agent.initial_volume!=settings.num_lots or initial.initial_bid!=1000 or initial.initial_ask!=1001
                    or not math.isfinite(float(agent.reference_bid_price))):
                raise AssertionError('Native heuristic starting inventory/reference bid mismatch.')
            strategic=env.agents.get('strategic_agent')
            return dict(market=market_type,seed=int(seed),reward=float(info['reward']),
                        discounted_return=float(info['reward']),steps=0,remaining_volume=0,
                        strategic_direction=strategic.direction if strategic is not None else None,
                        mean_weights=[],mean_action=[],passive_fill_rate=float(info['passive_fill_rate']),
                        inventory_path=[[float(info['time']),0]],decision_trace=[],policy_rng_batch_seed=None,
                        native_reference_bid=float(agent.reference_bid_price))
        finally:
            if env is not None:env.close()
            for name,value in originals.items():setattr(market_gym,name,value)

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
        environment=environment,verify_environment=verify_environment,runtime_metadata=runtime_metadata,
        heuristic_episode=heuristic_episode)


def simulator_worker(connection, project_root, lots, backend_module=None):
    """Each process owns isolated markets; only the parent uses CUDA."""
    import importlib
    import traceback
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
            elif command == 'heuristic':
                for slot,market,seed,policy in payload:
                    result.append((slot,backend.heuristic_episode(settings,market,seed,policy)))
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
    def __init__(self, root, lots, workers, backend_module=None):
        import multiprocessing as mp
        self.connections, self.processes = [], []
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



def rollout_jobs(pool, infer, jobs, device, collect_states=False):
    """Vectorized policy inference; jobs are (market,seed,forced_direction)."""
    import numpy as np
    import torch
    active = {slot:(obs,signals,info) for slot,obs,signals,info in pool.exchange(
        'start', [(i,market,seed,direction) for i,(market,seed,direction) in enumerate(jobs)])}
    trajectories = {i:dict(states=[],actions=[],signals=[],rewards=[],routes=[],inventory=[],trace=[])
                    for i in range(len(jobs))}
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
    for slot,(market,seed,direction) in enumerate(jobs):
        t=trajectories[slot]; info=final[slot]
        if direction is not None and info['strategic_direction']!=direction:
            raise AssertionError('Specialist strategic direction mismatch.')
        t['inventory'].append([info['time'],info['volume']])
        if collect_states:
            state_data.extend(t['states']); action_data.extend(t['actions'])
            target_data.extend(returns_to_go(t['rewards'])); signal_data.extend(t['signals'])
        rows.append(dict(market=market,seed=seed,reward=sum(t['rewards']),
                         discounted_return=sum(t['rewards']),steps=len(t['rewards']),remaining_volume=info['volume'],
                         strategic_direction=info['strategic_direction'],
                         mean_weights=np.mean(t['routes'],axis=0).tolist() if t['routes'] else [],
                         mean_action=np.mean(t['actions'],axis=0).tolist(),
                         passive_fill_rate=info['passive_fill_rate'],inventory_path=t['inventory'],decision_trace=t['trace']))
    if collect_states:
        return (np.stack(state_data),np.stack(action_data),np.array(target_data,dtype=np.float32),
                np.asarray(signal_data,dtype=np.float64),rows)
    return rows


def parse_args():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--lots',type=int,nargs='+',choices=[20,60])
    p.add_argument('--evaluate',type=Path,help='Evaluate finalized checkpoints without expert training. An uncalibrated requested MoE mode is calibrated on validation first.')
    p.add_argument('--compare-checkpoint',type=Path,help='Optional previous G checkpoint evaluated on the same seeds.')
    p.add_argument('--checkpoint-std',type=float,help='Explicit std for a bare LN checkpoint without an action_std buffer.')
    p.add_argument('--evaluation-mode',choices=['stochastic','deterministic','both'],default='both',
                   help='Separate mode-matched routers are calibrated before any test episodes.')
    p.add_argument('--recalibrate-router',action='store_true',help='With --evaluate, recalibrate all requested MoE modes on validation, never test.')
    p.add_argument('--actor-initialization',choices=['repository','paper'],default='repository',
                   help='repository: final latent bias +1, as requested in review. paper: all latent biases -1.')
    p.add_argument('--include-heuristics',action='store_true',help='Also evaluate native SL and native linear-submit-leave TWAP.')
    p.add_argument('--baseline-checkpoint',nargs=4,action='append',default=[],metavar=('KIND','MARKET','LOTS','PATH'),
                   help='Optional trained ln/dr baseline for one market and lot size. Repeat for other cases.')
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
    p.add_argument('--bo-validation-episodes',type=int,default=300,help='Total across three original markets.')
    p.add_argument('--bo-initial-points',type=int,default=5)
    p.add_argument('--bo-candidates',type=int,default=512)
    p.add_argument('--specialization-episodes',type=int,default=300,help='Per forced direction, separate validation seeds.')
    p.add_argument('--test-batch',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.check_pipeline and (a.evaluate or a.compare_checkpoint or a.baseline_checkpoint):
        p.error('--check-pipeline cannot be combined with external checkpoint evaluation.')
    if a.compare_checkpoint and not a.evaluate:
        p.error('--compare-checkpoint requires --evaluate; it never changes a running training job.')
    if a.recalibrate_router and not a.evaluate:p.error('--recalibrate-router requires --evaluate.')
    if a.checkpoint_std is not None and (not math.isfinite(a.checkpoint_std) or a.checkpoint_std<=0):
        p.error('--checkpoint-std must be positive and finite.')
    a.explicit_lots=a.lots is not None
    a.lots=a.lots or [20,60]
    a.num_envs,a.trajectories_per_env,a.test_episodes=128,10,10000
    if a.check_pipeline:
        a.num_envs,a.trajectories_per_env,a.test_episodes=8,1,8
        a.generalist_updates=a.specialist_updates=2
        a.validation_episodes=a.specialization_episodes=4
        a.validate_every=1;a.bo_trials=3;a.bo_initial_points=2;a.bo_candidates=16
        a.bo_validation_episodes=6;a.test_batch=8
        a.evaluation_mode='both';a.include_heuristics=True
    if a.output_dir is None:
        a.output_dir=Path('regime_full_runs')/('pipeline_check_v4' if a.check_pipeline else
                        'evaluation_v4' if a.evaluate else 'regime_review_v4')
    seen=set()
    for kind,market,lots,path in a.baseline_checkpoint:
        if kind not in ('ln','dr') or market not in MARKETS or lots not in ('20','60'):
            p.error('Baseline specification must be: ln|dr noise|flow|strategic 20|60 PATH')
        identity=(kind,market,int(lots))
        if identity in seen:p.error('Duplicate baseline checkpoint for the same case.')
        seen.add(identity)
    if len(a.lots)!=len(set(a.lots)):
        p.error('Duplicate lot sizes.')
    if min(a.generalist_updates,a.specialist_updates)<2:
        p.error('At least two updates per training stage.')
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


def load_evaluation_checkpoint(path,base,torch,device,missing_std=None,expected_kind='ln'):
    """Load finalized tensor-only checkpoints, with no optimizer/model updates.

    Bare state_dict files do not prove their training market, horizon or seed split.
    Their provenance is explicitly marked unverified. Full-observation inputs only.
    Training-resume pickles containing NumPy objects are deliberately not loaded.
    """
    path=Path(path).resolve()
    try:
        payload=torch.load(str(path),map_location='cpu',weights_only=True)
    except Exception as exc:
        raise ValueError('Cannot safely load checkpoint. Use finalized moe_checkpoint.pt, selected.pt or generalist.pt: '+str(path)) from exc
    if not isinstance(payload,dict):raise ValueError('Checkpoint must contain a state_dict or native MoE payload.')
    if 'model_state_dict' in payload and 'architecture' in payload:
        if expected_kind!='ln':raise ValueError('Expected a Dirichlet checkpoint, received MoE.')
        model,metadata=base.RegimeMoE.load(path,device)
        inputs=int(payload['architecture']['observation_dim'])
        kind='moe'
    else:
        state=payload
        for key in ('expert','model_state_dict','state_dict'):
            if key in payload and isinstance(payload[key],dict):state=payload[key];break
        if 'actor_mean.0.weight' not in state:raise ValueError('Unsupported checkpoint architecture.')
        inputs=int(state['actor_mean.0.weight'].shape[1])
        outputs=int(state['actor_mean.4.weight'].shape[0])
        metadata=dict(payload.get('config',{})) if isinstance(payload.get('config'),dict) else {}
        metadata.update(provenance='bare_or_expert_weights; training protocol not independently verified')
        if expected_kind=='dr':
            if outputs!=7:raise ValueError('Dirichlet actor must have 7 concentration outputs.')
            from rl_files.actor_critic import DirichletAgent
            spaces=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(inputs,)),
                                   single_action_space=SimpleNamespace(shape=(7,)))
            expert=DirichletAgent(spaces).to(device)
            expert.load_state_dict(state,strict=True)
        else:
            if outputs!=6:raise ValueError('Logistic-Normal actor must have 6 latent outputs.')
            expert=base.LogisticNormalExpert(inputs,7).to(device)
            state=dict(state)
            if 'action_std' not in state:
                if missing_std is None:raise ValueError('LN checkpoint has no saved std. Supply its actual --checkpoint-std for stochastic evaluation.')
                state['action_std']=torch.full((6,),float(missing_std))
                metadata['action_std_source']='explicit --checkpoint-std'
            expert.load_state_dict(state,strict=True)
        class ExpertOnly(torch.nn.Module):
            def __init__(self,expert):
                super().__init__();self.experts=torch.nn.ModuleDict({'generalist':expert})
        model=ExpertOnly(expert);kind=expected_kind
    lots=(inputs-27)//2
    if inputs not in (67,147) or inputs!=27+2*lots:
        raise ValueError('Checkpoint is not a full-observation 20/60-lot model; input dimension='+str(inputs))
    if metadata.get('num_lots',lots)!=lots:raise ValueError('Checkpoint inventory metadata conflicts with network dimensions.')
    if metadata.get('smoke_test') or metadata.get('trainer_config',{}).get('run_kind')=='pipeline_check_not_research':
        raise ValueError('A pipeline-check checkpoint cannot be used as a research evaluation checkpoint.')
    for key,value in [('terminal_time',150),('time_delta',15),('drop_feature',None),('gamma',1.)]:
        if key in metadata and metadata[key]!=value:raise ValueError('Checkpoint environment mismatch: '+key)
    model.to(device).eval().requires_grad_(False)
    return model,dict(metadata,num_lots=lots,checkpoint_kind=kind,checkpoint_path=str(path),checkpoint_sha256=file_hash(path)),kind


def main():
    args=parse_args()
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
        _,info,_=load_evaluation_checkpoint(args.evaluate,base,torch,args.device,args.checkpoint_std)
        if args.explicit_lots and args.lots!=[info['num_lots']]:
            raise SystemExit('--evaluate accepts only its checkpoint inventory. Use a separate run for the other inventory.')
        args.lots=[info['num_lots']]
    # Fail early for missing/incompatible comparison checkpoints, before hours of training.
    if args.compare_checkpoint:
        _,info,_=load_evaluation_checkpoint(args.compare_checkpoint,base,torch,args.device,args.checkpoint_std)
        if info['num_lots']!=args.lots[0]:raise SystemExit('Comparison checkpoint inventory differs from --evaluate.')
    for kind,market,lot_text,path in args.baseline_checkpoint:
        _,info,_=load_evaluation_checkpoint(Path(path),base,torch,args.device,args.checkpoint_std,kind)
        if info['num_lots']!=int(lot_text) or int(lot_text) not in args.lots:
            raise SystemExit('Baseline inventory is inconsistent or outside the requested run.')
    runtime=base.runtime_metadata()
    runner_hash=file_hash(Path(__file__))
    config=dict(version=VERSION,runner_sha256=runner_hash,lots=args.lots,device=args.device,
                num_envs=args.num_envs,trajectories_per_env=args.trajectories_per_env,
                batch_trajectories=args.num_envs*args.trajectories_per_env,
                generalist_updates=args.generalist_updates,specialist_updates=args.specialist_updates,
                learning_rate=args.learning_rate,specialist_learning_rate=args.specialist_learning_rate,
                adam_epsilon=1e-5,max_grad_norm=args.max_grad_norm,
                validate_every=args.validate_every,validation_episodes=args.validation_episodes,
                bo_trials=args.bo_trials,bo_initial_points=args.bo_initial_points,bo_candidates=args.bo_candidates,
                bo_validation_episodes=args.bo_validation_episodes,specialization_episodes=args.specialization_episodes,
                test_episodes=args.test_episodes,test_batch=args.test_batch,seed=args.seed,
                run_kind='pipeline_check_not_research' if args.check_pipeline else 'evaluation_only' if args.evaluate else 'full_training',
                benchmark_modes=['stochastic','deterministic'] if args.evaluation_mode=='both' else [args.evaluation_mode],
                include_heuristics=args.include_heuristics,
                external_checkpoints={str(p.resolve()):file_hash(p) for p in
                    ([args.evaluate] if args.evaluate else [])+([args.compare_checkpoint] if args.compare_checkpoint else [])+
                    [Path(record[3]) for record in args.baseline_checkpoint]},
                baseline_specifications=args.baseline_checkpoint,checkpoint_std=args.checkpoint_std,
                actor_initialization='from_checkpoint_unchanged' if args.evaluate else args.actor_initialization,
                recalibrate_router=args.recalibrate_router,
                initialization_note=('evaluation only: expert weights and their original initialization are not changed' if args.evaluate else
                    'repository bias [-1,...,-1,+1] per review; differs from paper v2 all-negative bias' if args.actor_initialization=='repository'
                    else 'paper v2 all-negative latent bias'),
                router_calibration='separate validation Bayesian optimization per requested evaluation mode',
                source_sha256=runtime['source_sha256'],torch_version=str(torch.__version__),software_versions=runtime['versions'],
                advantage_normalization='whole_batch',evaluation_mode='stochastic',
                regime_document=REGIME_DOCUMENT,imports_old_trainer=False,
                policy_rng='Torch seed 50000000 + first environment seed of each fixed evaluation batch (<=128)',
                evaluation_batch_size=128,
                generalist_variance='linear_1_to_0.1_per_update',specialist_variance='fixed_0.1_no_restart',
                actor_critic_optimizers='independent_Adam',critic_loss='mean_squared_error',
                paper_reference=PAPER,paper_reference_comparison='external_deterministic_LN_reference; stochastic_test_and_mixed_G_distribution_differ',
                implementation_choices=['G mixed markets','whole-batch advantage normalization','separate gradient norm clipping',
                                        'validation-best expert selection','F/A training budgets and learning rate','validation/router budgets',
                                        'favorable=strategic BUY and adverse=strategic SELL for a selling execution agent',
                                        'G full distribution=equal mixture of three native market scenarios'],
                initial_lob_shapes_identical=runtime['source_sha256'].get('initial_shape/noise_65.npz')==runtime['source_sha256'].get('initial_shape/noise_flow_65.npz'),
                seed_offsets=dict(train_G=10000000,train_F=20000000,train_A=30000000,
                                  expert_G_selection=5000000,expert_F_selection=5100000,expert_A_selection=5200000,
                                  specialization_buy=600000,specialization_sell=800000,router_validation=1000000,
                                  test_noise=2000000,test_flow=3000000,test_strategic=4000000))
    output=args.output_dir.resolve()
    if args.resume:
        if not (output/'run_config.json').is_file():
            raise SystemExit('No run_config.json in --output-dir to resume.')
        previous=json.loads((output/'run_config.json').read_text(encoding='utf-8'))['config']
        if previous!=config:
            differences=[k for k in set(previous)|set(config) if previous.get(k)!=config.get(k)]
            raise SystemExit('Resume source/settings differ: '+', '.join(sorted(differences)))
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
            json_write(output/'run_config.json',dict(config=config,runtime=runtime))
        print('[run] RegimeMoE v4; expert validation=stochastic; routers calibrated per mode; benchmark=',args.evaluation_mode,'; actor init=',config['actor_initialization'],'; kind=',config['run_kind'],'; device=',args.device,
              '; GPU=',torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',flush=True)
        print('[budget]',args.num_envs,'environments x',args.trajectories_per_env,'trajectories =',
              config['batch_trajectories'],'/update; G=',args.generalist_updates,
              '; F/A each=',args.specialist_updates,'; test=',args.test_episodes,'episodes/case/policy',flush=True)
        execute(args,base,torch,np,config,output,runtime)
    finally:
        lock_stream.close()


def execute(args,base,torch,np,config,output,runtime):
    device=args.device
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
    def expert_infer(expert,deterministic=False,kind='ln'):
        if kind=='dr':
            def infer(states,signals):
                alpha=torch.nn.functional.softplus(expert.actor_mean(states))
                action=alpha/alpha.sum(-1,keepdim=True) if deterministic else torch.distributions.Dirichlet(alpha).sample()
                return action,None
            return infer
        return lambda states,signals:(expert.sample(states,deterministic)[0],None)
    def model_infer(model,mode,trace_seeds=(),deterministic=False,kind='ln'):
        if mode in model.experts:
            return expert_infer(model.experts[mode],deterministic,kind)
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
    def initialize(lots):
        expert=base.LogisticNormalExpert(27+2*lots,7).to(device)
        for network in [expert.actor_mean,expert.critic]:
            layers=[layer for layer in network if isinstance(layer,torch.nn.Linear)]
            if len(layers)!=3:raise AssertionError('Native architecture is not the expected 2x128 network.')
            for layer in layers:
                torch.nn.init.orthogonal_(layer.weight,gain=.01);torch.nn.init.zeros_(layer.bias)
        torch.nn.init.orthogonal_(expert.actor_mean[-1].weight,gain=1e-5)
        with torch.no_grad():
            bias=torch.full_like(expert.actor_mean[-1].bias,-1.0)
            if args.actor_initialization=='repository':bias[-1]=1.0
            expert.actor_mean[-1].bias.copy_(bias)
        expert.set_std(1.)
        return expert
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
        torch.nn.utils.clip_grad_norm_(expert.actor_mean.parameters(),args.max_grad_norm,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(expert.critic.parameters(),args.max_grad_norm,error_if_nonfinite=True)
        actor_optimizer.step();critic_optimizer.step()
        if not all(torch.isfinite(p).all() for p in expert.parameters()):raise FloatingPointError('Non-finite parameter.')
        tv=float(target.var(unbiased=False).cpu())
        with torch.no_grad():
            mean_after=expert.actor_mean(probe)
            action_after=expert.deterministic_action(probe)
            critic_after=expert.critic(x).squeeze(-1)
        return dict(actor_loss=float(actor_loss.detach().cpu()),critic_mse=float(critic_loss.detach().cpu()),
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

    def train_stage(pool,lots,stage,expert,directory):
        stage_dir=directory/stage;stage_dir.mkdir(exist_ok=True)
        last_path=stage_dir/'training_resume.pt';selected_path=stage_dir/'selected.pt'
        done_path=stage_dir/'stage_complete.json'
        if done_path.is_file():
            completed=json.loads(done_path.read_text(encoding='utf-8'))
            if file_hash(selected_path)!=completed['selected_sha256']:raise RuntimeError('Selected expert checksum mismatch.')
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
        signal_mean=np.zeros(3);signal_m2=np.zeros(3)
        history=[];validation=[];last_validation=-1
        best_score=-float('inf');best_state=None;best_update=0
        market_episodes={market:0 for market in MARKETS}
        if last_path.is_file():
            cp=torch.load(str(last_path),map_location='cpu',weights_only=False)
            if cp['stage']!=stage or cp['num_lots']!=lots:raise RuntimeError('Wrong stage resume checkpoint.')
            expert.load_state_dict(cp['expert'],strict=True);ao.load_state_dict(cp['actor_optimizer']);co.load_state_dict(cp['critic_optimizer'])
            updates,episodes,steps=cp['updates'],cp['episodes'],cp['steps']
            signal_count,signal_mean,signal_m2=cp['signal_count'],cp['signal_mean'],cp['signal_m2']
            history,validation=cp['history'],cp['validation']
            best_score,best_state,best_update=cp['best_score'],cp['best_state'],cp['best_update']
            last_validation,market_episodes=cp['last_validation'],cp['market_episodes']
            restore(cp['rng'])
            print(f'[resume] {lots} {stage}: update={updates}/{update_budget}; steps={steps}',flush=True)
        def checkpoint():
            save(last_path,dict(stage=stage,num_lots=lots,expert=expert.state_dict(),
                 actor_optimizer=ao.state_dict(),critic_optimizer=co.state_dict(),updates=updates,episodes=episodes,steps=steps,
                 signal_count=signal_count,signal_mean=signal_mean,signal_m2=signal_m2,
                 history=history,validation=validation,best_score=best_score,best_state=best_state,best_update=best_update,
                 last_validation=last_validation,market_episodes=market_episodes,rng=rng()))
        def validate():
            nonlocal best_score,best_state,best_update,last_validation
            with isolated_rng():
                candidate=copy.deepcopy(expert).eval().requires_grad_(False)
                candidate.set_std(math.sqrt(.1))
                reports=[]
                selection_start=args.seed+5000000+stage_index*100000
                for case_index,(market,direction) in enumerate([
                    ('noise',None),('flow',None),('strategic',None),('strategic','buy'),('strategic','sell')]):
                    jobs=[(market,selection_start+case_index*10000+i,direction) for i in range(args.validation_episodes)]
                    rows=evaluate(pool,expert_infer(candidate),jobs)
                    stats=summary(rows)
                    record=dict(stage=stage,updates=updates,steps=steps,market=market,direction=direction or 'random',
                                evaluation_mode='stochastic',**stats)
                    validation.append(record);reports.append(record)
                if stage=='generalist':
                    chosen=[r['mean_reward'] for r in reports if r['direction']=='random']
                else:
                    direction='buy' if stage=='favorable' else 'sell'
                    chosen=[r['mean_reward'] for r in reports if r['direction']==direction]
                score=float(np.mean(chosen))
                if score>best_score:
                    best_score,best_update=score,updates
                    best_state={k:v.detach().cpu().clone() for k,v in candidate.state_dict().items()}
                last_validation=updates
                csv_write(stage_dir/'validation_curve.csv',validation)
                print(f'[validation] lots={lots} {stage} update={updates} mean={score:.6f}; best={best_score:.6f}',flush=True)
        if last_validation!=updates:
            validate();checkpoint()
        # Rebuild logs from authoritative checkpoint when resuming after an interrupted write.
        csv_write(stage_dir/'gradient_diagnostics.csv',history)
        csv_write(stage_dir/'validation_curve.csv',validation)
        while updates<update_budget:
            source_unchanged()
            variance=variance_at(updates,update_budget) if stage=='generalist' else .1
            expert.set_std(math.sqrt(variance));expert.train().requires_grad_(True)
            started=time.monotonic()
            all_states=[];all_actions=[];all_targets=[];all_rewards=[]
            for round_index in range(args.trajectories_per_env):
                jobs=[]
                for slot in range(args.num_envs):
                    index=episodes+round_index*args.num_envs+slot
                    market=MARKETS[index%3] if stage=='generalist' else 'strategic'
                    direction=None if stage=='generalist' else ('buy' if stage=='favorable' else 'sell')
                    jobs.append((market,args.seed+10000000*(stage_index+1)+index,direction))
                infer=lambda states,signals:(expert.sample(states,False)[0],None)
                x,a,y,signals,rows=rollout_jobs(pool,infer,jobs,device,collect_states=True)
                all_states.append(x);all_actions.append(a);all_targets.append(y)
                all_rewards.extend(row['reward'] for row in rows)
                for row in rows:market_episodes[row['market']]+=1
                if stage=='generalist':
                    n=len(signals);mean=signals.mean(0);m2=((signals-mean)**2).sum(0)
                    combined=signal_count+n;delta=mean-signal_mean
                    signal_m2+=m2+delta*delta*signal_count*n/combined
                    signal_mean+=delta*n/combined;signal_count=combined
                print(f'[collect] lots={lots} {stage} update={updates+1}/{update_budget} trajectories={(round_index+1)*args.num_envs}/{config["batch_trajectories"]}',flush=True)
            states=np.concatenate(all_states);actions=np.concatenate(all_actions);targets=np.concatenate(all_targets)
            if len(all_rewards)!=config['batch_trajectories']:raise AssertionError('Incorrect complete trajectory count.')
            metrics=learn(expert,ao,co,(states,actions,targets))
            updates+=1;episodes+=config['batch_trajectories'];steps+=len(targets)
            seconds=time.monotonic()-started
            history.append(dict(stage=stage,updates=updates,steps=steps,episodes=episodes,batch_trajectories=config['batch_trajectories'],
                                batch_states=len(targets),variance=variance,action_std=math.sqrt(variance),
                                mean_training_reward=float(np.mean(all_rewards)),seconds_per_update=seconds,**metrics))
            checkpoint();csv_write(stage_dir/'gradient_diagnostics.csv',history)
            print(f'[train] lots={lots} {stage} update={updates}/{update_budget} steps={steps} '
                  f'actor_grad={metrics["actor_gradient_norm"]:.4g} critic_grad={metrics["critic_gradient_norm"]:.4g}; '
                  f'remaining_stage~{(update_budget-updates)*seconds/3600:.2f}h excluding validation',flush=True)
            if updates%args.validate_every==0:
                validate();checkpoint()
        if last_validation!=updates:
            validate();checkpoint()
        if best_state is None:raise RuntimeError('No validated expert checkpoint.')
        expert.load_state_dict(best_state,strict=True);expert.set_std(math.sqrt(.1))
        expert.eval().requires_grad_(False)
        save(selected_path,expert.state_dict())
        normalizer_state=None
        if stage=='generalist':
            if any(count==0 for count in market_episodes.values()) or signal_count!=steps:
                raise AssertionError('Incorrect G market coverage or training signal count.')
            normalizer=base.SignalNormalizer().to(device)
            normalizer.mean.copy_(torch.tensor(signal_mean,dtype=torch.float32,device=device))
            normalizer.std.copy_(torch.tensor(np.sqrt(signal_m2/signal_count),dtype=torch.float32,device=device).clamp_min(1e-6))
            normalizer.count.fill_(signal_count)
            normalizer_state=normalizer.state_dict();save(stage_dir/'normalizer.pt',normalizer_state)
        stats=dict(stage=stage,num_lots=lots,optimizer_updates=updates,episodes=episodes,actual_steps=steps,
                   episodes_per_market=market_episodes,selected_update=best_update,best_validation_mean=best_score,
                   selection_includes_untrained_or_inherited_control=True,
                   selected_sha256=file_hash(selected_path),training_complete=True,
                   budget_note='G budget follows LN reference; F/A budget and learning rate are explicit implementation choices.')
        json_write(done_path,stats)
        print(f'[stage complete] lots={lots} {stage}; selected update={best_update}; mean={best_score:.6f}',flush=True)
        return expert,stats,normalizer_state

    def specialization(pool,model,directory):
        target=directory/'specialization_report.json'
        if target.is_file():return
        report=dict(purpose='independent_specialization_validation',scenarios={})
        for direction,offset in [('buy',600000),('sell',800000)]:
            jobs=[('strategic',args.seed+offset+i,direction) for i in range(args.specialization_episodes)]
            report['scenarios'][direction]={}
            for mode in ['generalist','favorable','adverse']:
                rows=evaluate(pool,model_infer(model,mode),jobs)
                report['scenarios'][direction][mode]=summary(rows)
                csv_write(directory/f'specialization_{direction}_{mode}.csv',rows)
        report['interpretation']='Specialists must be assessed in their target directions. Mixed Strategic scores alone do not establish failed specialization.'
        json_write(target,report)

    def optimize_router(pool,model,directory,evaluation_mode='stochastic'):
        from scipy.stats import norm as gaussian
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
        frozen={k:v.detach().cpu().clone() for k,v in model.experts.state_dict().items()}
        normalizer_before={k:v.detach().cpu().clone() for k,v in model.normalizer.state_dict().items()}
        if evaluation_mode not in ('stochastic','deterministic'):raise ValueError('Unknown router calibration mode.')
        directory.mkdir(parents=True,exist_ok=True)
        search_path=directory/f'router_search_{evaluation_mode}.json'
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
        # Identical default starting point in both searches; neither inherits the
        # other mode's optimized router. Expert tensors are never reinitialized.
        default=type(model.router)().parameter_vector().copy()
        bo_rng=np.random.default_rng(args.seed+700000)
        jobs=[(MARKETS[i%3],args.seed+1000000+i,None) for i in range(args.bo_validation_episodes)]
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
            result=summary(evaluate(pool,model_infer(model,'moe',deterministic=evaluation_mode=='deterministic'),jobs))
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

    def prepare_mode_models(pool,model,metadata,parent_path,directory,kind):
        """Finish ALL validation-only calibration before starting any test case."""
        if kind!='moe':return {mode:(model,metadata,parent_path,kind) for mode in config['benchmark_modes']}
        parent_sha=file_hash(parent_path)
        expert_sha=state_fingerprint(model.experts);normalizer_sha=state_fingerprint(model.normalizer)
        result={}
        for mode in config['benchmark_modes']:
            path=directory/f'moe_checkpoint_{mode}.pt'
            if path.resolve()==Path(parent_path).resolve():
                raise ValueError('Evaluation output must not overwrite the supplied checkpoint. Choose another --output-dir.')
            if path.is_file():
                candidate,info=base.RegimeMoE.load(path,device)
                if (info.get('parent_checkpoint_sha256')!=parent_sha or info.get('calibration_run_config')!=config
                        or info.get('router_calibration_mode')!=mode):
                    raise RuntimeError('Cached mode-specific checkpoint belongs to a different calibration run.')
                if state_fingerprint(candidate.experts)!=expert_sha or state_fingerprint(candidate.normalizer)!=normalizer_sha:
                    raise RuntimeError('Mode-specific checkpoint changed frozen experts or normalization.')
                print(f'[router {mode}] reuse saved mode-specific checkpoint',flush=True)
            else:
                candidate=copy.deepcopy(model).eval().requires_grad_(False)
                known_mode=metadata.get('router_calibration_mode',metadata.get('evaluation_mode'))
                already_calibrated=(known_mode==mode and metadata.get('router_frozen_for_test',False)
                                    and 'router_best_validation_objective' in metadata)
                if already_calibrated and not args.recalibrate_router:
                    objective=metadata['router_best_validation_objective']
                    origin='reuse_existing_validation_calibration'
                    print(f'[router {mode}] reuse existing validation-calibrated router',flush=True)
                else:
                    report=optimize_router(pool,candidate,directory/'router_calibration',mode)
                    objective=report['best_validation_objective'];origin='separate_mode_validation_BO'
                if state_fingerprint(candidate.experts)!=expert_sha or state_fingerprint(candidate.normalizer)!=normalizer_sha:
                    raise AssertionError('Mode calibration changed frozen experts or training statistics.')
                info=dict(copy.deepcopy(metadata),evaluation_mode=mode,router_calibration_mode=mode,
                          deterministic_calibration=mode=='deterministic',router_frozen_for_test=True,
                          router_best_validation_objective=objective,router_calibration_origin=origin,
                          parent_checkpoint_sha256=parent_sha,frozen_experts_sha256=expert_sha,
                          frozen_normalizer_sha256=normalizer_sha,calibration_run_config=config)
                model_save(candidate,path,info)
                json_write(directory/f'router_calibration_{mode}.json',dict(evaluation_mode=mode,
                    checkpoint=str(path),checkpoint_sha256=file_hash(path),parent_checkpoint_sha256=parent_sha,
                    origin=origin,validation_objective=objective,experts_unchanged=True,
                    normalizer_unchanged=True,validation_seed_start=args.seed+1000000,
                    validation_seed_end=args.seed+1000000+args.bo_validation_episodes-1,
                    test_used_for_calibration=False))
            candidate.eval().requires_grad_(False)
            result[mode]=(candidate,info,path,'moe')
        return result

    all_summaries=[];all_comparisons=[];all_profiles=[]
    for lots in args.lots:
        directory=output/f'lots_{lots}';directory.mkdir(exist_ok=True)
        torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        source_unchanged()
        pool=CpuMarketPool(root=base.PROJECT_ROOT,lots=lots,workers=min(args.workers,args.num_envs))
        try:
            checkpoint_path=directory/'moe_checkpoint.pt'
            model_config=None
            main_kind='moe'
            if args.evaluate:
                checkpoint_path=args.evaluate.resolve()
                model,model_config,main_kind=load_evaluation_checkpoint(checkpoint_path,base,torch,device,args.checkpoint_std)
                if model_config['num_lots']!=lots:raise ValueError('Evaluation checkpoint lot size differs.')
                json_write(directory/'evaluation_checkpoint.json',model_config)
            elif checkpoint_path.is_file():
                model,model_config=base.RegimeMoE.load(checkpoint_path,device)
                if model_config.get('num_lots') != lots or model_config.get('trainer_config') != config:
                    raise RuntimeError('Frozen checkpoint does not match this lot size/run configuration.')
                json_write(directory/'training_config.json',model_config)
                print('[resume] frozen checkpoint',lots,flush=True)
            else:
                generalist=initialize(lots)
                generalist,stats_g,normalizer_state=train_stage(pool,lots,'generalist',generalist,directory)
                # Copies are made BEFORE either specialist is fine-tuned.
                favorable=copy.deepcopy(generalist);adverse=copy.deepcopy(generalist)
                favorable,stats_f,_=train_stage(pool,lots,'favorable',favorable,directory)
                adverse,stats_a,_=train_stage(pool,lots,'adverse',adverse,directory)
                normalizer=base.SignalNormalizer().to(device);normalizer.load_state_dict(normalizer_state,strict=True)
                model=base.RegimeMoE(dict(favorable=favorable,generalist=generalist,adverse=adverse),normalizer).to(device)
                model.freeze_experts()
                model_config=dict(protocol='regime_review_v4',num_lots=lots,terminal_time=150,time_delta=15,
                                  drop_feature=None,gamma=1.,seed=args.seed,market_types=list(MARKETS),
                                  specialization='full_episode_strategic_direction',direction_adapter='native_constructor_parameter',
                                  deterministic_calibration=False,evaluation_mode='stochastic',smoke_test=args.check_pipeline,
                                  normalizer_source='generalist_training_states_only',training_stats=dict(generalist=stats_g,favorable=stats_f,adverse=stats_a),
                                  regime_document=REGIME_DOCUMENT,
                                  training_profiles=dict(generalist='equal noise/flow/strategic mixture',
                                                         favorable='strategic BUY full episodes',adverse='strategic SELL full episodes'),
                                  specialist_data_definition='implementation choice for a selling execution agent; not specified by PDF',
                                  trainer_config=config,runtime=runtime)
                before_path=directory/'experts_before_router.pt'
                model_save(model,before_path,model_config)
                specialization(pool,model,directory)
                bo=optimize_router(pool,model,directory)
                model_config.update(router_best_validation_objective=bo['best_validation_objective'],router_trials=args.bo_trials,
                                    router_validation_episodes=args.bo_validation_episodes,experts_frozen=True,router_frozen_for_test=True,
                                    router_calibration_mode='stochastic')
                source_unchanged()
                model_save(model,checkpoint_path,model_config)
                json_write(directory/'training_config.json',model_config)
            # Mode-specific validation BO happens before the first test episode.
            mode_models=prepare_mode_models(pool,model,model_config,checkpoint_path,directory,main_kind)
            # Test never updates models, selects checkpoints, or calibrates a router.
            model.eval().requires_grad_(False)
            if any(p.requires_grad for p in model.parameters()):raise AssertionError('Unfrozen test parameter.')
            policies=list(POLICIES) if main_kind=='moe' else ['generalist']
            owners={policy:(model,model_config,checkpoint_path,main_kind) for policy in policies}
            if args.compare_checkpoint:
                previous,previous_info,previous_kind=load_evaluation_checkpoint(args.compare_checkpoint,base,torch,device,args.checkpoint_std)
                if previous_info['num_lots']!=lots:raise ValueError('Previous checkpoint uses a different inventory size.')
                owners['previous_generalist']=(previous,previous_info,args.compare_checkpoint.resolve(),previous_kind)
                policies.append('previous_generalist')
            baseline_models={}
            for kind,market,lot_text,path in args.baseline_checkpoint:
                if int(lot_text)!=lots:continue
                baseline,baseline_info,baseline_kind=load_evaluation_checkpoint(Path(path),base,torch,device,args.checkpoint_std,kind)
                if baseline_info['num_lots']!=lots:raise ValueError('Baseline checkpoint inventory mismatch.')
                baseline_info['market_scope']=market
                baseline_info['market_scope_source']='user supplied; verify original training configuration'
                baseline_models[(market,'baseline_'+kind)]=(baseline,baseline_info,Path(path).resolve(),baseline_kind)
            unique={id(value[0]):value for value in list(owners.values())+list(baseline_models.values())+list(mode_models.values())}
            frozen={identity:{key:value.detach().cpu().clone() for key,value in item[0].state_dict().items()}
                    for identity,item in unique.items()}
            checkpoint_hashes={str(item[2]):file_hash(item[2]) for item in unique.values()}
            benchmark_dir=directory/'benchmark';benchmark_dir.mkdir(exist_ok=True)
            checkpoint_sha=file_hash(checkpoint_path)
            modes=config['benchmark_modes']
            profiles=[]
            for market_index,market in enumerate(MARKETS):
                seed_start=args.seed+2000000+market_index*1000000
                profiles.append(dict(case=f'{market}_{lots}',market=market,num_lots=lots,execution='SELL',
                    terminal_time=150,time_delta=15,max_decisions=10,initial_bid=1000,initial_ask=1001,
                    drop_feature=None,forced_liquidation=True,strategic_direction='random_equal_probability',
                    initial_lob_file='noise_65.npz' if market=='noise' else 'noise_flow_65.npz',
                    seed_start=seed_start,seed_end=seed_start+args.test_episodes-1))
            json_write(directory/'environment_profiles.json',profiles)
            all_profiles.extend(profiles);json_write(output/'environment_profiles.json',all_profiles)
            json_write(directory/'baseline_availability.json',[
                dict(market=market,sl='enabled' if args.include_heuristics else 'not_requested',
                     twap_native='enabled' if args.include_heuristics else 'not_requested',
                     ln='checkpoint_provided' if (market,'baseline_ln') in baseline_models else 'no_trained_checkpoint',
                     dr='checkpoint_provided' if (market,'baseline_dr') in baseline_models else 'no_trained_checkpoint')
                for market in MARKETS])
            json_write(benchmark_dir/'benchmark_metadata.json',dict(checkpoint_sha256=checkpoint_sha,
                checkpoint_training_config=model_config,run_kind=config['run_kind'],evaluation_modes=modes,
                episodes_per_case_per_policy=args.test_episodes,standard_deviation_ddof=1,
                policy_rng='fixed batches up to 128; exact results depend on batch configuration',
                heuristic_notes='Native SL; native linear-submit-leave TWAP uses bid+1 after its initial order. This may differ from best-ask TWAP when spread exceeds one tick.',
                deterministic_moe='Mix h(mu) expert actions with a router calibrated on deterministic validation; frozen before testing.',
                mode_specific_routers={mode:dict(checkpoint=str(item[2]),checkpoint_sha256=file_hash(item[2]),
                    calibration_mode=item[1].get('router_calibration_mode'),
                    calibration_origin=item[1].get('router_calibration_origin')) for mode,item in mode_models.items()},
                published_ln_comparison='descriptive_only; deterministic evaluation alone does not match training distribution or reproduce LN',
                checkpoint_sources=[dict(label=label,metadata=item[1]) for label,item in owners.items()]+
                                   [dict(label=label,market=market,metadata=item[1]) for (market,label),item in baseline_models.items()],runtime=runtime))
            for profile in profiles:
                market,case,seed_start=profile['market'],profile['case'],profile['seed_start']
                market_owners=dict(owners)
                market_owners.update({label:item for (scope,label),item in baseline_models.items() if scope==market})
                case_policies=list(market_owners)+(['sl','twap_native'] if args.include_heuristics else [])
                for evaluation_mode in modes:
                    if 'moe' in market_owners:market_owners['moe']=mode_models[evaluation_mode]
                    rewards_by_policy={}
                    for mode in case_policies:
                        source_unchanged()
                        heuristic=mode in ('sl','twap_native')
                        actual_mode='deterministic' if heuristic else evaluation_mode
                        policy_model,policy_config,policy_path,kind=market_owners.get(mode,(None,{},None,'heuristic'))
                        policy_sha=file_hash(policy_path) if policy_path else 'native_heuristic_'+mode
                        if heuristic:infer=None
                        else:
                            native_policy='generalist' if mode=='previous_generalist' or mode.startswith('baseline_') else mode
                            infer=model_infer(policy_model,native_policy,
                                trace_seeds=(seed_start,seed_start+1) if mode=='moe' else (),
                                deterministic=evaluation_mode=='deterministic',kind=kind)
                        batch_dir=benchmark_dir/'batches'/f'{case}_{evaluation_mode}_{mode}'
                        batch_dir.mkdir(parents=True,exist_ok=True)
                        rows=[]
                        for start in range(0,args.test_episodes,args.test_batch):
                            count=min(args.test_batch,args.test_episodes-start)
                            batch_path=batch_dir/f'{start:06d}.json'
                            identity=dict(checkpoint_sha256=policy_sha,case=case,policy=mode,
                                seed_start=seed_start+start,episodes=count,evaluation_mode=actual_mode,
                                benchmark_mode=evaluation_mode,source_sha256=config['source_sha256'],runner_sha256=config['runner_sha256'])
                            if batch_path.is_file():
                                record=json.loads(batch_path.read_text(encoding='utf-8'))
                                if record['identity']!=identity:raise RuntimeError('Benchmark batch identity differs.')
                                part=record['rows']
                            elif heuristic:
                                part=[row for _,row in pool.exchange('heuristic',
                                    [(i,market,seed_start+start+i,mode) for i in range(count)])]
                                json_write(batch_path,dict(identity=identity,rows=part))
                            else:
                                jobs=[(market,seed_start+start+i,None) for i in range(count)]
                                part=evaluate(pool,infer,jobs,verbose=True)
                                json_write(batch_path,dict(identity=identity,rows=part))
                            if len(part)!=count or [r['seed'] for r in part]!=list(range(seed_start+start,seed_start+start+count)):
                                raise AssertionError('Benchmark batch count/seeds mismatch.')
                            if any(r['remaining_volume']!=0 or r['market']!=market or not math.isfinite(r['reward']) for r in part):
                                raise AssertionError('Invalid benchmark episode.')
                            rows.extend(part)
                            print(f'[test] {case} {evaluation_mode} {mode}: {len(rows)}/{args.test_episodes}',flush=True)
                        stats=summary(rows)
                        if stats['episodes']!=args.test_episodes:raise AssertionError('Incorrect benchmark episode count.')
                        stem=f'{case}_{evaluation_mode}_{mode}'
                        csv_write(benchmark_dir/f'{stem}_episodes.csv',rows)
                        if mode=='moe':
                            traces=[dict(case=case,seed=episode['seed'],evaluation_mode=evaluation_mode,**trace)
                                    for episode in rows for trace in episode['decision_trace']]
                            for trace in traces:audit_router_trace(trace)
                            if len({r['seed'] for r in traces})!=2:raise AssertionError('Missing two MoE trace episodes.')
                            csv_write(benchmark_dir/f'{stem}_router_trace.csv',traces)
                            json_write(benchmark_dir/f'{stem}_router_trace_checks.json',dict(status='passed',
                                actual_test_decisions=len(traces),test_episodes=2,evaluation_mode=evaluation_mode,
                                document=REGIME_DOCUMENT))
                        reward_array=np.asarray([r['reward'] for r in rows],dtype=float)
                        temporary=benchmark_dir/f'{stem}_rewards.tmp.npz'
                        np.savez_compressed(temporary,rewards=reward_array,seeds=np.asarray([r['seed'] for r in rows],dtype=np.int64))
                        temporary.replace(benchmark_dir/f'{stem}_rewards.npz')
                        rewards_by_policy[mode]=reward_array
                        published_mean,published_std=LN[(market,lots)]
                        row=dict(case=case,market=market,num_lots=lots,policy=mode,**stats,
                            published_ln_mean=published_mean,published_ln_std=published_std,
                            mean_minus_published_ln=stats['mean_reward']-published_mean,
                            absolute_reward_difference=abs(stats['mean_reward']-published_mean),
                            published_ln_evaluation_mode='deterministic',published_ln_comparison='descriptive_not_protocol_matched',
                            evaluation_mode=actual_mode,benchmark_mode=evaluation_mode,run_kind=config['run_kind'],
                            checkpoint_sha256=policy_sha,seed_start=seed_start,seed_end=seed_start+args.test_episodes-1)
                        all_summaries.append(row)
                        csv_write(output/'benchmark_summary.csv',all_summaries)
                        json_write(output/'benchmark_summary.json',dict(rows=all_summaries,config=config,runtime=runtime))
                        print(f'[result] {case} {evaluation_mode} {mode}: E[R]={stats["mean_reward"]:.6f} sigma[R]={stats["std_reward"]:.6f} n={args.test_episodes}',flush=True)
                    comparison=dict(case=case,num_lots=lots,market=market,episodes_per_policy=args.test_episodes,
                        evaluation_mode=evaluation_mode,run_kind=config['run_kind'])
                    for mode in case_policies:
                        comparison[mode+'_mean']=float(rewards_by_policy[mode].mean())
                        comparison[mode+'_std']=float(rewards_by_policy[mode].std(ddof=1))
                    for candidate,reference,label in [('moe','generalist','moe_minus_generalist'),
                                                      ('generalist','previous_generalist','new_minus_previous_generalist')]:
                        if candidate in rewards_by_policy and reference in rewards_by_policy:
                            diff=rewards_by_policy[candidate]-rewards_by_policy[reference]
                            se=float(diff.std(ddof=1)/math.sqrt(len(diff)))
                            comparison.update({label:float(diff.mean()),label+'_paired_standard_error':se,
                                label+'_paired_ci95_low':float(diff.mean())-1.96*se,
                                label+'_paired_ci95_high':float(diff.mean())+1.96*se})
                    comparison.update(published_ln_mean=LN[(market,lots)][0],published_ln_std=LN[(market,lots)][1],
                        published_ln_comparison='descriptive_not_protocol_matched')
                    all_comparisons.append(comparison)
                    # Baseline availability can differ by market; use the union of columns.
                    keys=list(dict.fromkeys(key for item in all_comparisons for key in item))
                    csv_write(output/'comparison_six_cases.csv',[{k:item.get(k,'') for k in keys} for item in all_comparisons])
                    json_write(output/'comparison_six_cases.json',all_comparisons)
            for identity,item in unique.items():
                if any(not torch.equal(v,item[0].state_dict()[key].detach().cpu()) for key,v in frozen[identity].items()):
                    raise AssertionError('A model changed during test.')
            if any(file_hash(Path(path))!=digest for path,digest in checkpoint_hashes.items()):
                raise AssertionError('A checkpoint file changed during test.')
            json_write(directory/'complete.json',dict(status='complete',num_lots=lots,
                run_kind=config['run_kind'],model_unchanged_during_test=True,
                test_policy_cases=sum(r['num_lots']==lots for r in all_summaries),episodes_per_policy_case=args.test_episodes))

        finally:
            pool.close()
    source_unchanged()
    if len(all_comparisons)!=len(args.lots)*3*len(config['benchmark_modes']):
        raise AssertionError('Missing benchmark market/mode cases.')
    completion=dict(status='complete',run_kind=config['run_kind'],lot_sizes=args.lots,
        policy_cases=len(all_summaries),episodes_per_policy_case=args.test_episodes,
        total_test_episodes=len(all_summaries)*args.test_episodes,model_unchanged_during_test=True,
        summary='benchmark_summary.csv',comparison='comparison_six_cases.csv')
    json_write(output/'complete.json',completion)
    if args.check_pipeline:
        json_write(output/'pipeline_check_results.json',dict(completion,training_and_bo_completed=True,
            stochastic_and_deterministic_completed=True,heuristics_completed=True,
            actor_initialization=config['actor_initialization'],mode_matched_routers_completed=True,
            warning='Small end-to-end functional check only. Not a performance estimate or research benchmark.'))
    print('PIPELINE CHECK COMPLETE:' if args.check_pipeline else 'EVALUATION COMPLETE:' if args.evaluate else 'FULL PIPELINE COMPLETE:',output,flush=True)



if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
