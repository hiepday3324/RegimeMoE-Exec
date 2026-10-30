"""A3: reproduce the pinned RLTE continuous-stream evaluation, without training.

One persistent Market per Sync/AsyncVectorEnv slot, constructor seeds 100..227,
reset() WITHOUT episode reseeding, same-step autoreset, terminal info['reward'],
and append the ENTIRE final completion batch (possibly >10000 episodes).
This is protocol reproduction, NOT a new confirmatory held-out test. Policies
can consume RNG differently; shared constructor seeds do NOT imply paired data.

Only Gymnasium 0.29.1's tested autoreset contract is supported. The original
requirements do not pin Gymnasium/PyTorch, so historical runtime parity is not
claimed. Pinned text references are verification artifacts, not modified source.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import io
import json
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time
import unittest
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def initial_runtime_logs():
    """Capture empty/new stdout/stderr or explicitly declared logs before imports."""
    paths={}
    for name,stream in (('stdout',sys.stdout),('stderr',sys.stderr)):
        try:
            fd=stream.fileno()
            if os.name=='nt':
                import ctypes,msvcrt
                kernel=ctypes.WinDLL('kernel32',use_last_error=True)
                function=kernel.GetFinalPathNameByHandleW
                function.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint,ctypes.c_uint]
                buffer=ctypes.create_unicode_buffer(32768)
                length=function(msvcrt.get_osfhandle(fd),buffer,len(buffer),0)
                path=Path(buffer.value.removeprefix('\\\\?\\')) if length else None
            else:path=Path(os.readlink('/proc/self/fd/'+str(fd)))
            if path is not None and path.is_absolute() and path.is_file():
                paths.setdefault(str(path.resolve()),[]).append(name)
        except (OSError,ValueError,AttributeError):pass
    for index,arg in enumerate(sys.argv[1:],1):
        if arg=='--runtime-log' and index+1<len(sys.argv):
            paths.setdefault(str(Path(sys.argv[index+1]).resolve()),[]).append('explicit')
        elif arg.startswith('--runtime-log='):
            paths.setdefault(str(Path(arg.split('=',1)[1]).resolve()),[]).append('explicit')
    return {name:dict(origins=origins,existed=Path(name).exists(),
                     initial_bytes=Path(name).stat().st_size if Path(name).is_file() else None)
            for name,origins in paths.items()}


INITIAL_RUNTIME_LOGS=initial_runtime_logs()

import gymnasium as gym
import numpy as np
import torch

import evaluate_generalist_ablation_a2 as previous
from simulation import market_gym

ROOT = Path(__file__).resolve().parent
COMMIT = '1d0f5d3a096ca4616d6114c5855156a862a51fbf'
DEFAULT_REFERENCE = ROOT/'regime_market_runs/flow20_A3_checks_20261027/reference'
PINNED_SHA256 = {
    'rl_files/evaluate.py':'26b8a8e6966ce00b11602c9cd32ba849305a54958a783d6bcce209e8020ea967',
    'rl_files/actor_critic.py':'0815d5d51225d34329e6a36ca30e4640922176c935472046527dde4cabd68362',
    'rl_files/runner.sh':'a7dc7a7279809f35fc7e6cb4b24cb7b8682c679bbf808e8ed1fecd45f1eb2f1a',
    'simulation/market_gym.py':'906358d2be7b03d7625b944d48e3b40f37df9d0072e51ff097a2cbf0cc855c01',
    'simulation/agents.py':'6543e79c575cec767b1ab0e1c08b9f1cd1e63526cfd15321f5c139dd99357c26',
    'config/config.py':'7487bfe629d5da762015a56c260c4c025bf6417f3f917597dc453d51b018af18',
    'limit_order_book/limit_order_book.py':'26994ee3d05ae204ce467ee8ac84b16b8960bf945620138719263d5cd1cd1aac',
    'requirements.txt':'d83bbbaed3b0b7072f01737186550cde6d9ee1df06a4a2c0bc4c8b75f0dda4c8',
}
CONFIG_NAMES = ('noise_agent_config','strategic_agent_config','sl_agent_config',
    'linear_sl_agent_config','market_agent_config','initial_agent_config',
    'observation_agent_config','rl_agent_config')
ACTION_NAMES = ('market','limit_1','limit_2','limit_3','limit_4','limit_5','inactive','limit_total')
require = previous.a1.require
read_json = previous.a1.read_json
write_json = previous.a1.write_json
write_csv = previous.a1.write_csv
file_hash = previous.a2.file_hash


def reference_text(directory, relative):
    path = Path(directory)/(relative.replace('/','__')+'.txt')
    require(path.is_file() and file_hash(path) == PINNED_SHA256[relative], 'Pinned reference missing/changed: '+relative)
    return path.read_text(encoding='utf-8')


def ast_code(node):
    return ast.dump(node, include_attributes=False)


def source_audit(directory):
    references = {name:ast.parse(reference_text(directory,name)) for name in PINNED_SHA256 if name.endswith('.py')}
    for name in ('rl_files/evaluate.py','rl_files/actor_critic.py','config/config.py','limit_order_book/limit_order_book.py'):
        require(ast_code(references[name]) == ast_code(ast.parse((ROOT/name).read_text(encoding='utf-8'))),
                'Native implementation differs from pinned reference: '+name)
    def classes(tree):return {n.name:n for n in tree.body if isinstance(n,ast.ClassDef)}
    original_agents = classes(references['simulation/agents.py'])
    native_agents = classes(ast.parse((ROOT/'simulation/agents.py').read_text(encoding='utf-8')))
    for name in original_agents.keys()-{'StrategicAgent'}:
        require(ast_code(original_agents[name]) == ast_code(native_agents[name]), 'Flow agent differs: '+name)
    original = classes(references['simulation/market_gym.py'])['Market']
    native = classes(ast.parse((ROOT/'simulation/market_gym.py').read_text(encoding='utf-8')))['Market']
    methods = lambda cls:{n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    old,new = methods(original),methods(native)
    require(old.keys() == new.keys(), 'Market method set differs.')
    for name in old.keys()-{'__init__'}:
        require(ast_code(old[name]) == ast_code(new[name]), 'Market method differs: '+name)
    # The only constructor differences allowed are the known Strategic override.
    # Drop its inactive branch and the no-op forced_direction lookup/check for Flow.
    class FlowProjection(ast.NodeTransformer):
        def visit_Assign(self,node):
            if any(isinstance(t,ast.Name) and t.id=='forced_direction' for t in node.targets):return None
            return self.generic_visit(node)
        def visit_If(self,node):
            if (isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Name)
                    and node.test.left.id=='forced_direction'):return None
            if ast.unparse(node.test) in ("config['market_env'] == 'strategic'", 'config["market_env"] == "strategic"'):
                return [self.visit(n) for n in node.orelse]
            return self.generic_visit(node)
    require(ast_code(FlowProjection().visit(copy.deepcopy(old['__init__']))) ==
            ast_code(FlowProjection().visit(copy.deepcopy(new['__init__']))), 'Flow constructor differs beyond Strategic override.')
    requirements = reference_text(directory,'requirements.txt')
    reference_text(directory,'rl_files/runner.sh')
    return dict(commit=COMMIT, pinned_text_sha256=PINNED_SHA256, flow_executable_ast_matches=True,
        gymnasium_pinned_in_original_requirements=any(l.lower().startswith('gymnasium') for l in requirements.splitlines()),
        torch_pinned_in_original_requirements=any(l.lower().startswith('torch==') for l in requirements.splitlines()),
        initial_lob_local_sha256=file_hash(ROOT/'initial_shape/noise_flow_65.npz'),
        original_initial_lob_binary_at_commit_verified=False,
        limitations=['Historical Gymnasium/PyTorch versions are not pinned in original requirements.',
                     'Original binary initial LOB could not be verified through the text-only connector; local A1/A2 asset is unchanged.',
                     'Parity tests use pinned original code and the same local initial LOB/runtime.',
                     'A1-I/A2 have different training and checkpoint selection from the paper LN model.'])


def runtime_info():
    require(gym.__version__ == '0.29.1', 'Requires tested Gymnasium 0.29.1 same-step autoreset; no silent 1.x adaptation.')
    from gymnasium.vector import async_vector_env
    worker_sources = {name:inspect.getsource(getattr(async_vector_env,name))
                      for name in ('_worker','_worker_shared_memory')}
    for source in worker_sources.values():
        require('observation, info = env.reset()' in source and 'info["final_info"] = old_info' in source,
                'Unexpected Gymnasium autoreset implementation.')
    sync_source=inspect.getsource(gym.vector.SyncVectorEnv.step_wait)
    require('observation, info = env.reset()' in sync_source and 'info["final_info"] = old_info' in sync_source,
            'Unexpected SyncVectorEnv autoreset implementation.')
    info = previous.a2.load_backend(ROOT).runtime_metadata()
    return dict(info, gymnasium=gym.__version__, autoreset='same-step; reset() without seed',
        async_vector_worker_sha256={name:hashlib.sha256(s.encode()).hexdigest() for name,s in worker_sources.items()},
        sync_vector_step_sha256=hashlib.sha256(sync_source.encode()).hexdigest(),
        thread_environment={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        torch_threads=torch.get_num_threads(), platform_default_start_method=mp.get_context().get_start_method())


def rng_hash(env):
    state = env.agents['noise_agent'].np_random.bit_generator.state
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


class StreamAudit(gym.Wrapper):
    """Observe hashes only; no RNG draws, new seeds, or changes to observations."""
    def __init__(self,env,seed):
        super().__init__(env);self.constructor_seed=seed;self.episode=0
        self.generator=env.agents['noise_agent'].np_random
        require(env.observation_space.shape == (67,) and env.action_space.shape == (7,), 'Unexpected Flow/20 dimensions.')
        execution=env.agents[env.execution_agent_id]
        require(execution.initial_volume==20 and execution.terminal_time==150 and execution.time_delta==15
                and execution.drop_feature is None and 'strategic_agent' not in env.agents, 'Wrong Flow configuration.')
        require(rng_hash(env)==hashlib.sha256(json.dumps(np.random.default_rng(seed).bit_generator.state,sort_keys=True).encode()).hexdigest(),
                'Constructor RNG was advanced before the first reset.')

    def reset(self,*,seed=None,options=None):
        require(seed is None and options is None, 'RLTE protocol resets without reseeding.')
        require(self.generator is self.env.agents['noise_agent'].np_random, 'RNG object replaced across episodes.')
        self.before=rng_hash(self.env);self.episode+=1
        obs,info=self.env.reset()
        self.after=rng_hash(self.env)
        require(info['time']==0 and info['volume']==20 and info['reward']==0, 'Incorrect episode start.')
        return obs,dict(info,a3_reset_before_rng=self.before,a3_reset_after_rng=self.after)

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        if terminated or truncated:
            info=dict(info,a3_episode_start_rng=self.before,a3_episode_warm_rng=self.after,
                      a3_terminal_rng=rng_hash(self.env),a3_stream_episode=self.episode)
        return obs,reward,terminated,truncated,info


def original_market_class(reference_directory):
    tree=ast.parse(reference_text(reference_directory,'simulation/market_gym.py'))
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Market')
    scope=dict(vars(market_gym))
    # Separate config dictionaries, identical AST to the pinned config. Flow
    # agents/order book are AST-identical, verified before these tests/run.
    for name in CONFIG_NAMES:scope[name]=copy.deepcopy(getattr(market_gym,name))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned_RLTE_Market','exec'),scope)
    return scope['Market']


@dataclass
class MarketFactory:
    seed:int
    audit:bool=True
    reference_directory:str|None=None

    def __call__(self):
        cls=market_gym.Market if self.reference_directory is None else original_market_class(self.reference_directory)
        env=cls(dict(market_env='flow',execution_agent='rl_agent',volume=20,seed=self.seed,
                     terminal_time=150,time_delta=15,drop_feature=None))
        return StreamAudit(env,self.seed) if self.audit else env


def vector_env(count=128,context=None,*,audit=True,original=None,backend='async'):
    require(count>0 and backend in ('sync','async'),'Invalid vector backend/environment count.')
    factories=[MarketFactory(100+s,audit,original) for s in range(count)]
    if backend=='sync':
        require(context is None,'--context applies only to the async backend.')
        envs=gym.vector.SyncVectorEnv(factories)
    else:envs=gym.vector.AsyncVectorEnv(factories,context=context)
    envs.a3_vector_backend=backend
    return envs


def collect(envs,model,target,device,*,policy_label='test',progress_every=500,trace=None):
    """Same stopping/append order as both original evaluation loops; NO slicing."""
    require(progress_every>0,'Progress interval must be positive.')
    backend=getattr(envs,'a3_vector_backend',type(envs).__name__)
    started=time.monotonic();next_progress=progress_every
    print(f'[A3:init] policy={policy_label} backend={backend} resetting {envs.num_envs} environments',flush=True)
    obs,_=envs.reset()  # one initial reset; subsequent resets belong to Gym vector implementation
    print(f'[A3:init] policy={policy_label} backend={backend} reset complete; observation_shape={obs.shape}',flush=True)
    count=envs.num_envs;steps=np.zeros(count,dtype=int);reward_sums=np.zeros(count)
    totals=np.zeros((count,8));squares=np.zeros((count,8));rows=[];vector_steps=0
    while len(rows)<target:
        with torch.no_grad():
            actions=model.deterministic_action(torch.Tensor(obs).to(device))
        data=actions.detach().cpu().numpy()
        require(data.shape==(count,7) and np.isfinite(data).all() and (data>=0).all()
                and np.allclose(data.sum(1),1,atol=1e-6), 'Invalid deterministic action.')
        extended=np.column_stack((data.astype(float),data[:,1:6].astype(float).sum(1)))
        totals+=extended;squares+=extended**2;steps+=1
        next_obs,rewards,terminated,truncated,infos=envs.step(data)
        if trace is not None:
            trace.append(json.loads(json.dumps(dict(actions=data.tolist(),rewards=np.asarray(rewards).tolist(),
                terminated=np.asarray(terminated).tolist(),truncated=np.asarray(truncated).tolist(),
                final_info=list(infos.get('final_info',[None]*count))),
                default=lambda value:value.item() if isinstance(value,np.generic) else value.tolist())))
        vector_steps+=1;reward_sums+=rewards
        done=np.logical_or(terminated,truncated)
        final=infos.get('final_info',[None]*count)
        require(np.array_equal(done,np.array([x is not None for x in final])), 'Unexpected final_info/autoreset contract.')
        for slot,info in enumerate(final):
            if info is None:continue
            require(info['volume']==0 and np.isfinite(info['reward']) and 1<=steps[slot]<=10, 'Incomplete/invalid episode.')
            require(np.isclose(info['reward'],reward_sums[slot],atol=1e-6), 'Terminal reward differs from summed execution rewards.')
            require(info['a3_terminal_rng']==infos['a3_reset_before_rng'][slot], 'Autoreset reseeded or altered the stream.')
            rows.append(dict(collection_index=len(rows),environment_slot=slot,constructor_seed=100+slot,
                stream_episode_index=int(info['a3_stream_episode']),vector_step=vector_steps,
                reward=float(info['reward']),steps=int(steps[slot]),remaining_volume=float(info['volume']),
                terminal_time=float(info['time']),rng_episode_start=info['a3_episode_start_rng'],
                rng_after_warmup=info['a3_episode_warm_rng'],rng_terminal=info['a3_terminal_rng'],
                mean_action=(totals[slot,:7]/steps[slot]).tolist(),action_sum=totals[slot].tolist(),
                action_square_sum=squares[slot].tolist()))
            steps[slot]=0;reward_sums[slot]=0;totals[slot]=0;squares[slot]=0
        obs=next_obs
        while len(rows)>=next_progress:
            print(f'[A3:progress] policy={policy_label} backend={backend} episodes={len(rows)}/{target} '
                  f'threshold={next_progress} vector_steps={vector_steps} elapsed_s={time.monotonic()-started:.1f}',flush=True)
            next_progress+=progress_every
    require(target<=len(rows)<=target+count-1,'Incorrect final-batch episode count.')
    return rows,dict(vector_steps=vector_steps,target_episodes=target,collected_episodes=len(rows),
        overshoot=len(rows)-target,unfinished_episode_decisions=int(steps.sum()),
        all_vector_decisions=vector_steps*count,per_stream_completed=np.bincount([r['environment_slot'] for r in rows],minlength=count).tolist(),
        final_batch_retained_in_full=True,per_episode_reseeding=False)


def summaries(rows):
    rewards=np.array([r['reward'] for r in rows],dtype=float)
    total=np.array([r['action_sum'] for r in rows]).sum(0)
    square=np.array([r['action_square_sum'] for r in rows]).sum(0)
    decisions=sum(r['steps'] for r in rows)
    episode=np.array([r['mean_action'] for r in rows]);episode=np.column_stack((episode,episode[:,1:6].sum(1)))
    return dict(expected_reward=float(rewards.mean()),std_reward=float(rewards.std(ddof=0)),
        std_ddof=0,std_reward_sample=float(rewards.std(ddof=1)) if len(rows)>1 else None,
        collected_episodes=len(rows),paper_reference=dict(mean=.81,std=.64,reference_only=True)),dict(
        semantics='intended action fractions, not executed lots; completed episodes including overshoot',
        decisions_in_completed_episodes=decisions,
        allocations={name:dict(mean_episode_weighted=float(episode[:,i].mean()),
            std_episode_means=float(episode[:,i].std(ddof=0)),mean_decision_weighted=float(total[i]/decisions),
            std_decision_weighted=float(np.sqrt(max(0.,square[i]/decisions-(total[i]/decisions)**2))))
            for i,name in enumerate(ACTION_NAMES)})


class RestrictedUnpickler(pickle.Unpickler):
    """Torch's tensor allowlist plus ONLY the numeric NumPy RNG reconstruction."""
    def find_class(self,module,name):
        allowed=torch._weights_only_unpickler._get_allowed_globals()
        key=module+'.'+name
        if key in allowed:return allowed[key]
        numeric={('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
                 ('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
                 ('_codecs','encode'):restricted_latin1}
        if (module,name) in numeric:return numeric[(module,name)]
        raise pickle.UnpicklingError('Disallowed pickle global: '+key)


def restricted_latin1(value,encoding='latin1'):
    require(encoding in ('latin1','latin-1') and isinstance(value,str),'Only numeric-array latin1 byte payloads are allowed.')
    return value.encode('latin1')


class RestrictedPickle:
    __name__='a3_numeric_tensor_pickle'
    Unpickler=RestrictedUnpickler


def load_policies(include_final=False):
    base=previous.a2.load_backend(ROOT)
    baseline,info_i=previous.a1.load_generalist(ROOT/'regime_market_runs/flow20_I_seed0/flow_lots_20/generalist_checkpoint.pt',base,'cpu','rlte-gains')
    selected,info_a=previous.load_a2_generalist(ROOT/'regime_market_runs/flow20_A2_linear_seed0/flow_lots_20/generalist_checkpoint.pt',base,'cpu')
    previous.check_schedule_ablation(info_i['training_config'],info_a['training_config'])
    require(info_i['training_stats']['selected_update']==400 and info_a['training_stats']['selected_update']==320,
            'These are not the requested A1-I/update400 and A2/update320 checkpoints.')
    policies={'A1_I':(baseline,info_i),'A2_selected320':(selected,info_a)}
    if include_final:
        path=ROOT/'regime_market_runs/flow20_A2_linear_seed0/flow_lots_20/generalist/training_resume.pt'
        digest=file_hash(path)
        require(path.stat().st_size<64*1024*1024 and zipfile.is_zipfile(path),'Unsupported/oversized final-state checkpoint.')
        with zipfile.ZipFile(path) as archive:
            require(sum(i.file_size for i in archive.infolist())<256*1024*1024,'Oversized pickle archive.')
        cp=torch.load(str(path),map_location='cpu',pickle_module=RestrictedPickle,weights_only=False)
        require(file_hash(path)==digest and cp['updates']==400 and cp['episodes']==512000
                and cp['training_config']==info_a['training_config'],'Final-400 checkpoint config/budget mismatch.')
        require(cp['provenance']==info_a['training_stats']['provenance'] and cp['best_update']==320
                and previous.a2.tensor_state_fingerprint(cp['best_state'])==info_a['expert_sha256'],
                'Final checkpoint is not tied to the selected A2 experiment.')
        model=base.LogisticNormalExpert(67,7);model.load_state_dict(cp['expert'],strict=True)
        require(all(torch.isfinite(v).all() for v in model.state_dict().values()),'Non-finite final weights.')
        require(torch.allclose(model.action_std,torch.full_like(model.action_std,.32),rtol=0,atol=1e-7),'Wrong final training scale.')
        model.eval().requires_grad_(False);fingerprint=previous.a2.state_fingerprint(model)
        info=dict(checkpoint=str(path),checkpoint_sha256=digest,expert_sha256=fingerprint,update=400,
            state_key='expert',validation_selected=False,training_config=info_a['training_config'],
            config_sha256=info_a['config_sha256'],checked_artifacts=dict(info_a['checked_artifacts'],**{str(path):digest}),
            load_method='restricted tensor/numeric NumPy globals; optimizer/RNG are not applied')
        previous.a1.freeze_check(model,fingerprint);policies['A2_final400']=(model,info)
    return policies


def original_oracle(directory,which='evaluate'):
    relative='rl_files/evaluate.py' if which=='evaluate' else 'rl_files/actor_critic.py'
    tree=ast.parse(reference_text(directory,relative))
    loop=next(n for n in ast.walk(tree) if isinstance(n,ast.While) and 'episodic_returns' in ast.unparse(n.test))
    # Preserve the original loop AST, including terminal-info iteration and append.
    fn=ast.parse('def oracle(envs,agent,device,n_eval_episodes):\n obs,_=envs.reset()\n episodic_returns=[]\n return np.array(episodic_returns)').body[0]
    fn.body.insert(2,copy.deepcopy(loop))
    scope=dict(torch=torch,np=np,deterministic_action=True,args=SimpleNamespace(n_eval_episodes=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'pinned_RLTE_evaluation_loop','exec'),scope)
    def call(envs,model,device,target):
        scope['args'].n_eval_episodes=target
        return scope['oracle'](envs,model,device,target)
    return call


def original_agent(directory):
    tree=ast.parse(reference_text(directory,'rl_files/actor_critic.py'))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('layer_init','AgentLogisticNormal')]
    scope=dict(torch=torch,np=np,nn=torch.nn,Normal=torch.distributions.Normal)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned_RLTE_Agent','exec'),scope)
    spaces=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(67,)),single_action_space=SimpleNamespace(shape=(7,)))
    return scope['AgentLogisticNormal'](spaces).eval().requires_grad_(False)


def integrity_exclusions(output,runtime_logs=(),*,root=ROOT,initial_logs=None):
    """Never exclude old nonempty artifacts or an entire log directory."""
    root=Path(root).resolve();output=Path(output).resolve()
    initial_logs=INITIAL_RUNTIME_LOGS if initial_logs is None else initial_logs
    requested={str(Path(p).resolve()) for p in runtime_logs}
    records=[]
    for name,record in initial_logs.items():
        path=Path(name).resolve()
        if not path.is_relative_to(root):
            require(name not in requested,'Runtime log must be inside the project.')
            continue
        require(path.suffix.lower()=='.log','Only an active .log file may be excluded: '+str(path))
        require(not path.is_relative_to(root/'regime_market_runs'),
                'Runtime log cannot be an existing experiment artifact; use logs/ with a new filename.')
        require(not record['existed'] or record['initial_bytes']==0,
                'Refusing to exclude a pre-existing nonempty runtime log; choose a NEW log: '+str(path))
        records.append(dict(path=str(path),initial_state=record,
                            reason='current invocation runtime log, absent/empty before heavy imports'))
        requested.discard(name)
    require(not requested,'Runtime log was not declared/captured at process startup: '+str(sorted(requested)))
    return [output]+[Path(r['path']) for r in records],records


def snapshot(exclude=(),*,root=ROOT):
    root=Path(root).resolve();exclude=[Path(p).resolve() for p in exclude]
    return {str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*'))
            if p.is_file() and not any(part in ('.git','__pycache__') for part in p.parts)
            and not any(p.resolve().is_relative_to(skip) for skip in exclude)}


def verify_snapshot(before,*,root=ROOT):
    root=Path(root)
    after={name:file_hash(root/name) if (root/name).is_file() else None for name in before}
    changed=[name for name in before if before[name]!=after[name]]
    require(not changed,'Existing files changed: '+str(changed))
    return dict(protected_files=len(before),changed_files=changed,all_unchanged=True,
                files={name:dict(before_sha256=digest,after_sha256=after[name]) for name,digest in before.items()})


def process_memory(pid=None):
    """Standard-library RSS/HWM/PSS measurements; no psutil dependency."""
    pid=os.getpid() if pid is None else pid
    if os.name!='nt':
        fields={}
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            parts=line.split()
            if parts and parts[0] in ('VmRSS:','VmHWM:','VmSwap:'):fields[parts[0]]=int(parts[1])*1024
        result=dict(pid=pid,rss_bytes=fields.get('VmRSS:',0),peak_rss_bytes=fields.get('VmHWM:',0),swap_bytes=fields.get('VmSwap:',0))
        try:
            rollup={line.split(':',1)[0]:int(line.split()[1])*1024
                    for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()[1:] if ':' in line}
            result['pss_bytes']=rollup.get('Pss',0)
        except (OSError,ValueError):result['pss_bytes']=None
        return result
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    handle=kernel.OpenProcess(0x0410,False,pid)
    if not handle:raise OSError('Cannot query process memory.')
    try:
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),counters.cb):raise OSError('Memory query failed.')
        return dict(pid=pid,rss_bytes=int(counters.WorkingSetSize),peak_rss_bytes=int(counters.PeakWorkingSetSize),
                    pss_bytes=None,swap_bytes=None)
    finally:kernel.CloseHandle(handle)


class MemorySampler:
    def __init__(self):
        self.samples=0;self.peak_rss=0;self.peak_pss=0;self.peak_processes=0;self.min_available=None
    def sample(self,child_pid):
        pids={os.getpid(),child_pid}
        if os.name!='nt':
            parents={}
            for p in Path('/proc').iterdir():
                if p.name.isdigit():
                    try:parents[int(p.name)]=int((p/'stat').read_text().rpartition(')')[2].split()[1])
                    except (OSError,IndexError,ValueError):pass
            while True:
                added={pid for pid,parent in parents.items() if parent in pids}-pids
                if not added:break
                pids.update(added)
            try:
                available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                               if line.startswith('MemAvailable:'))
                self.min_available=available if self.min_available is None else min(self.min_available,available)
            except (OSError,StopIteration):pass
        values=[]
        for pid in pids:
            try:values.append(process_memory(pid))
            except (OSError,ProcessLookupError):pass
        self.samples+=1;self.peak_processes=max(self.peak_processes,len(values))
        self.peak_rss=max(self.peak_rss,sum(v['rss_bytes'] for v in values))
        if values and all(v['pss_bytes'] is not None for v in values):
            self.peak_pss=max(self.peak_pss,sum(v['pss_bytes'] for v in values))
    def summary(self):
        return dict(samples=self.samples,sample_interval_seconds=.25,peak_job_rss_sum_bytes=self.peak_rss,
            peak_job_pss_sum_bytes=self.peak_pss or None,peak_process_count=self.peak_processes,
            minimum_system_memavailable_bytes=self.min_available,
            scope='orchestrator + policy worker + descendants on Linux; orchestrator + policy worker on Windows',
            note='RSS sum can double-count shared pages; Linux PSS sum is preferred. Sampling may miss brief peaks; policy VmHWM is also saved.')


def policy_entry(label,output,device,context,target,num_envs,include_final,backend='async'):
    """Fresh parent per policy: create CPU environments BEFORE initializing CUDA."""
    torch.set_num_threads(1)
    started=time.monotonic()
    print(f'[A3:init] policy={label} backend={backend} loading frozen checkpoint; pid={os.getpid()}',flush=True)
    model,info=load_policies(include_final)[label]
    before_memory=process_memory()
    print(f'[A3:init] policy={label} backend={backend} creating {num_envs} independent environments; '
          f'constructor_seeds=100..{99+num_envs}; target={target}; device={device}',flush=True)
    envs=vector_env(num_envs,context,backend=backend)
    initialized_memory=process_memory()
    env_processes=len(envs.processes) if backend=='async' else 0
    print(f'[A3:init] policy={label} backend={backend} ready; env_subprocesses={env_processes}; '
          f'init_s={time.monotonic()-started:.1f}; rss_mib={initialized_memory["rss_bytes"]/1024**2:.1f}',flush=True)
    try:
        model.to(device).eval().requires_grad_(False)
        previous.a1.freeze_check(model,info['expert_sha256'])
        rows,stream=collect(envs,model,target,device,policy_label=label)
        collected_memory=process_memory()
        previous.a1.freeze_check(model,info['expert_sha256'])
    finally:envs.close()
    previous.a1.check_unchanged(info['checked_artifacts'])
    directory=Path(output)/label;directory.mkdir()
    summary,allocations=summaries(rows)
    stream.update(vector_backend=backend,num_envs=num_envs,environment_subprocesses=env_processes)
    write_csv(directory/'episodes.csv',rows)
    with (directory/'rewards.npz').open('xb') as file:np.savez(file,rewards=np.array([r['reward'] for r in rows]))
    write_json(directory/'summary.json',summary);write_json(directory/'stream_protocol.json',stream)
    write_json(directory/'action_allocations.json',allocations);write_json(directory/'checkpoint_provenance.json',info)
    write_json(directory/'memory_usage.json',dict(before_env_init=before_memory,after_env_init=initialized_memory,
        after_collection=collected_memory,peak_policy_rss_bytes=collected_memory['peak_rss_bytes'],
        environment_subprocesses=env_processes,vector_backend=backend))
    print(f"{label} backend={backend}: Expected Reward {summary['expected_reward']:.6f} +/- {summary['std_reward']:.6f}; "
          f"collected={len(rows)}, target={target}, overshoot={stream['overshoot']}",flush=True)


def self_tests(directory,reference_directory):
    policies=load_policies(True)
    class Tests(unittest.TestCase):
        def test_pinned_sources(self):
            self.assertTrue(source_audit(reference_directory)['flow_executable_ast_matches'])
        def test_128_constructor_seeds(self):
            factories=[MarketFactory(100+i) for i in range(128)]
            self.assertEqual([f.seed for f in factories],list(range(100,228)))
        def test_rng_survives_multiple_resets(self):
            env=MarketFactory(100)()
            try:
                obs,info=env.reset();first=obs.copy();first_after=env.after
                for episode in range(3):
                    before=env.after
                    action=np.array([1.,0,0,0,0,0,0],dtype=np.float32)
                    _,_,done,_,terminal=env.step(action)
                    self.assertTrue(done);last=terminal['a3_terminal_rng']
                    obs,info=env.reset();self.assertEqual(last,env.before)
                    self.assertIs(env.generator,env.env.agents['noise_agent'].np_random)
                    self.assertNotEqual(env.before,env.after)
                fresh=MarketFactory(100)();fresh_obs,_=fresh.reset()
                np.testing.assert_array_equal(first,fresh_obs);self.assertEqual(first_after,fresh.after);fresh.close()
                with self.assertRaises(ValueError):env.reset(seed=100)
            finally:env.close()
        def test_policy_dependent_rng_prevents_pairing(self):
            def sequence(action):
                env=MarketFactory(118)()
                try:
                    env.reset();start=env.before
                    for _ in range(10):
                        _,_,done,_,info=env.step(action)
                        if done:break
                    self.assertTrue(done);terminal=info['a3_terminal_rng']
                    env.reset()
                    return dict(initial_rng=start,terminal_rng=terminal,next_episode_rng=env.before)
                finally:env.close()
            market=sequence(np.array([1.,0,0,0,0,0,0],dtype=np.float32))
            inactive=sequence(np.array([0.,0,0,0,0,0,1.],dtype=np.float32))
            self.assertEqual(market['initial_rng'],inactive['initial_rng'])
            self.assertNotEqual(market['terminal_rng'],inactive['terminal_rng'])
            self.assertNotEqual(market['next_episode_rng'],inactive['next_episode_rng'])
            write_json(Path(directory)/'policy_rng_divergence.json',dict(passed=True,
                constructor_seed=118,market_policy=market,inactive_policy=inactive,
                matching_constructor_seeds_do_not_establish_pairing=True))
        def test_unsupported_gym_fails_closed(self):
            with patch.object(gym,'__version__','1.1.0'):
                with self.assertRaisesRegex(ValueError,'Gymnasium 0.29.1'):runtime_info()
        def test_deterministic_actions_original_class(self):
            original=original_agent(reference_directory)
            observations=torch.linspace(-1,1,5*67).reshape(5,67)
            for model,info in policies.values():
                state={k:v for k,v in model.state_dict().items() if k!='action_std'}
                original.load_state_dict(state,strict=True)
                rng=torch.get_rng_state().clone()
                with torch.no_grad():
                    torch.testing.assert_close(original.deterministic_action(observations),model.deterministic_action(observations),rtol=0,atol=0)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                previous.a1.freeze_check(model,info['expert_sha256'])
        def test_original_evaluate_and_actor_critic_reward_parity(self):
            torch.manual_seed(14)
            model=original_agent(reference_directory)
            # Test policy, not checkpoint selection: match native adapter weights.
            adapter=previous.a2.load_backend(ROOT).LogisticNormalExpert(67,7)
            adapter.load_state_dict(dict(model.state_dict(),action_std=adapter.action_std.clone()),strict=True)
            adapter.eval().requires_grad_(False)
            envs=vector_env(4,'spawn')
            try:rows,stream=collect(envs,adapter,9,'cpu')
            finally:envs.close()
            actual=np.array([r['reward'] for r in rows])
            parity={}
            for which in ('evaluate','actor_critic'):
                envs=vector_env(4,'spawn',audit=False,original=str(reference_directory))
                try:expected=original_oracle(reference_directory,which)(envs,model,'cpu',9)
                finally:envs.close()
                np.testing.assert_array_equal(actual,expected)
                parity[which]=dict(exact_episode_rewards=True,collected=len(expected))
            write_json(Path(directory)/'original_loop_parity.json',dict(parity=parity,stream=stream,
                test_policy_only=True,local_initial_lob_and_runtime=True))
        def test_overshoot_keeps_entire_final_batch(self):
            class Toy:
                num_envs=3
                def reset(self):return np.zeros((3,67),dtype=np.float32),{}
                def step(self,actions):
                    info=[dict(reward=float(i),volume=0,time=15,a3_episode_start_rng='x',a3_episode_warm_rng='y',
                          a3_terminal_rng='z',a3_stream_episode=1) for i in range(3)]
                    return np.zeros((3,67)),np.arange(3),np.ones(3,dtype=bool),np.zeros(3,dtype=bool),dict(final_info=info,a3_reset_before_rng=['z']*3)
            class Policy:
                def deterministic_action(self,obs):return torch.tensor([[1.,0,0,0,0,0,0]]).expand(3,-1)
            rows,stream=collect(Toy(),Policy(),4,'cpu')
            self.assertEqual(len(rows),6);self.assertEqual(stream['overshoot'],2)
            self.assertEqual([r['reward'] for r in rows],[0.,1.,2.,0.,1.,2.])
        def test_final400_extraction_uses_expert_not_best(self):
            selected=policies['A2_selected320'][1];final=policies['A2_final400'][1]
            self.assertEqual(final['state_key'],'expert');self.assertEqual(final['update'],400)
            self.assertFalse(final['validation_selected']);self.assertNotEqual(selected['expert_sha256'],final['expert_sha256'])
        def test_restricted_pickle_blocks_code_execution(self):
            class Forbidden:
                def __reduce__(self):return eval,('1+1',)
            with self.assertRaises(pickle.UnpicklingError):RestrictedUnpickler(io.BytesIO(pickle.dumps(Forbidden()))).load()
        def test_checkpoint_strict_and_no_mix(self):
            first,second=policies['A1_I'][0],policies['A2_selected320'][0]
            for model,info in policies.values():
                previous.a1.freeze_check(model,info['expert_sha256'])
            self.assertNotEqual(previous.a2.state_fingerprint(first),previous.a2.state_fingerprint(second))
            malformed=copy.deepcopy(first.state_dict());malformed.pop('actor_mean.4.bias')
            with self.assertRaises(RuntimeError):first.load_state_dict(malformed,strict=True)
            previous.a1.freeze_check(first,policies['A1_I'][1]['expert_sha256'])
        def test_population_and_sample_std(self):
            rows=[dict(reward=r,steps=1,action_sum=[1.,0,0,0,0,0,0,0],
                       action_square_sum=[1.,0,0,0,0,0,0,0],mean_action=[1.,0,0,0,0,0,0]) for r in (-1.,0.,1.)]
            summary,allocations=summaries(rows)
            self.assertEqual(summary['std_reward'],float(np.std([-1.,0.,1.])))
            self.assertEqual(summary['std_reward_sample'],1.)
            self.assertEqual(allocations['allocations']['market']['mean_episode_weighted'],1.)
        def test_no_overwrite(self):
            path=Path(directory)/'exclusive_test.json';write_json(path,dict(value=1))
            with self.assertRaises(FileExistsError):write_json(path,dict(value=2))
        def test_same_step_autoreset_continuity(self):
            model=original_agent(reference_directory)
            envs=vector_env(2,'spawn')
            try:rows,stream=collect(envs,model,5,'cpu')
            finally:envs.close()
            for slot in range(2):
                sequence=[r for r in rows if r['environment_slot']==slot]
                for a,b in zip(sequence,sequence[1:]):self.assertEqual(a['rng_terminal'],b['rng_episode_start'])
            self.assertGreaterEqual(len(rows),5)
        def test_sync_async_frozen_checkpoint_parity_8_environments(self):
            reports={}
            for label in ('A1_I','A2_selected320'):
                model,info=policies[label];observed={}
                for backend in ('sync','async'):
                    trace=[]
                    envs=vector_env(8,'spawn' if backend=='async' else None,backend=backend)
                    try:rows,stream=collect(envs,model,33,'cpu',policy_label=label,trace=trace)
                    finally:envs.close()
                    observed[backend]=(rows,stream,trace)
                    previous.a1.freeze_check(model,info['expert_sha256'])
                self.assertEqual(observed['sync'],observed['async'])
                rows,stream,trace=observed['sync']
                self.assertGreaterEqual(min(stream['per_stream_completed']),2)
                for slot in range(8):
                    sequence=[r for r in rows if r['environment_slot']==slot]
                    for a,b in zip(sequence,sequence[1:]):self.assertEqual(a['rng_terminal'],b['rng_episode_start'])
                reports[label]=dict(passed=True,num_envs=8,target=33,collected=len(rows),
                    vector_steps=stream['vector_steps'],per_stream_completed=stream['per_stream_completed'],
                    per_slot_rewards_exact=True,terminal_info_exact=True,per_step_actions_exact=True,
                    rng_hashes_and_continuity_exact=True,collection_order_exact=True,checkpoint_unchanged=True)
            write_json(Path(directory)/'sync_async_parity.json',dict(device='cpu',policies=reports))
        def test_sync_rng_objects_are_independent(self):
            envs=vector_env(8,backend='sync')
            try:
                self.assertEqual([env.constructor_seed for env in envs.envs],list(range(100,108)))
                self.assertEqual(len({id(env.generator) for env in envs.envs}),8)
                before=[rng_hash(env.env) for env in envs.envs]
                envs.envs[0].reset()
                after=[rng_hash(env.env) for env in envs.envs]
                self.assertNotEqual(before[0],after[0]);self.assertEqual(before[1:],after[1:])
            finally:envs.close()
        def test_runtime_log_exclusion_preserves_old_files(self):
            with tempfile.TemporaryDirectory(prefix='a3_integrity_') as temp:
                root=Path(temp);(root/'logs').mkdir();current=root/'logs/current.log'
                current.write_text('',encoding='utf-8')
                for name in ('source.py','checkpoint.pt','logs/old.log'):
                    (root/name).write_text('old immutable bytes',encoding='utf-8')
                initial={str(current):dict(existed=True,initial_bytes=0,origins=['explicit'])}
                exclude,records=integrity_exclusions(root/'new_output',[current],root=root,initial_logs=initial)
                before=snapshot(exclude,root=root)
                current.write_text('new runtime output\n',encoding='utf-8')
                self.assertTrue(verify_snapshot(before,root=root)['all_unchanged'])
                self.assertEqual(len(records),1);self.assertNotIn('logs/current.log',before)
                for name in ('source.py','checkpoint.pt','logs/old.log'):
                    original=(root/name).read_bytes();(root/name).write_text('changed',encoding='utf-8')
                    with self.assertRaises(ValueError):verify_snapshot(before,root=root)
                    (root/name).write_bytes(original)
                old=root/'logs/old.log'
                with self.assertRaisesRegex(ValueError,'pre-existing nonempty'):
                    integrity_exclusions(root/'new_output',[old],root=root,initial_logs={str(old):dict(existed=True,initial_bytes=19)})
        def test_runtime_log_cannot_exclude_source_or_old_experiment(self):
            with tempfile.TemporaryDirectory(prefix='a3_exclusion_') as temp:
                root=Path(temp)
                for name in ('source.py','checkpoint.pt','regime_market_runs/old/log.log'):
                    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
                    with self.assertRaises(ValueError):
                        integrity_exclusions(root/'new',[path],root=root,initial_logs={str(path):dict(existed=True,initial_bytes=0)})
        def test_progress_is_flushed_at_500_episode_thresholds(self):
            class Toy:
                num_envs=3;a3_vector_backend='sync'
                def reset(self):return np.zeros((3,67),dtype=np.float32),{}
                def step(self,actions):
                    infos=[dict(reward=1.,volume=0,time=15,a3_episode_start_rng='x',a3_episode_warm_rng='y',
                           a3_terminal_rng='z',a3_stream_episode=1) for _ in range(3)]
                    return np.zeros((3,67)),np.ones(3),np.ones(3,dtype=bool),np.zeros(3,dtype=bool),dict(final_info=infos,a3_reset_before_rng=['z']*3)
            class Policy:
                def deterministic_action(self,obs):return torch.tensor([[1.,0,0,0,0,0,0]]).expand(3,-1)
            with patch('builtins.print') as printed:rows,_=collect(Toy(),Policy(),1001,'cpu',policy_label='A2_selected320')
            progress=[call for call in printed.call_args_list if '[A3:progress]' in str(call.args[0])]
            self.assertEqual(len(progress),2)
            self.assertIn('threshold=500',progress[0].args[0]);self.assertIn('threshold=1000',progress[1].args[0])
            self.assertTrue(all(call.kwargs.get('flush') is True for call in progress))
            self.assertTrue(all('policy=A2_selected320 backend=sync' in call.args[0] for call in progress))
            self.assertEqual(len(rows),1002)
        def test_memory_measurement_available(self):
            measured=process_memory();self.assertGreater(measured['rss_bytes'],0)
            self.assertGreaterEqual(measured['peak_rss_bytes'],measured['rss_bytes'])
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(tests_run=result.testsRun,passed=result.wasSuccessful(),
                failures=[dict(test=str(t),detail=m) for t,m in result.errors+result.failures],
                full_evaluation_run=False,training_run=False)
    write_json(Path(directory)/'unit_tests.json',report)
    require(result.wasSuccessful(),'A3 tests failed.')


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','smoke-test','run-evaluation'):mode.add_argument('--'+flag,action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--reference-dir',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--device',default='cuda',help='Torch device, e.g. cpu, cuda, cuda:0.')
    parser.add_argument('--vector-backend',choices=('sync','async'),default='async',
                        help='async preserves original subprocesses; sync keeps the same independent streams in one policy process.')
    parser.add_argument('--context',choices=('spawn','fork','forkserver'),default=None,
                        help='Async only. Default is Gym/platform default, matching original AsyncVectorEnv.')
    parser.add_argument('--smoke-num-envs',type=int,choices=(4,8,128),default=4,
                        help='Smoke only: 128 validates full environment count without running 10000 episodes.')
    parser.add_argument('--runtime-log',type=Path,action='append',default=[],
                        help='Current new/empty .log file (e.g. tee output). Never an old nonempty log or experiment artifact.')
    parser.add_argument('--include-a2-final400',action='store_true')
    return parser.parse_args()


def main():
    args=parse_args();output=args.output_dir.resolve()
    require(not output.exists(),'Output already exists; use a new directory. No resume/reseed of partial streams.')
    for name in ('flow20_I_seed0','flow20_L_seed0','flow20_A2_linear_seed0'):
        require(not output.is_relative_to(ROOT/'regime_market_runs'/name),'Output must be outside checkpoint runs.')
    require(args.context is None or args.context in mp.get_all_start_methods(),'Unsupported process start method.')
    require(args.vector_backend!='sync' or args.context is None,'--context applies only to --vector-backend async.')
    require(args.smoke_test or args.smoke_num_envs==4,'--smoke-num-envs is only for --smoke-test; full evaluation always has 128 envs.')
    device=torch.device(args.device)
    require(device.type in ('cpu','cuda'),'Only CPU/CUDA inference is supported.')
    require(args.self_test or device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; no silent fallback.')
    torch.set_num_threads(1)
    runtime=runtime_info();audit=source_audit(args.reference_dir)
    policies=load_policies(args.include_a2_final400)
    excludes,log_records=integrity_exclusions(output,args.runtime_log)
    before=snapshot(excludes);output.mkdir(parents=True,exist_ok=False)
    count=128 if args.run_evaluation else args.smoke_num_envs
    target=10000 if args.run_evaluation else max(9,count*3)
    write_json(output/'immutable_before.json',before)
    write_json(output/'integrity_policy.json',dict(excluded_current_output=str(output),runtime_logs=log_records,
        all_other_preexisting_files_protected=True,old_nonempty_logs_may_not_be_excluded=True))
    write_json(output/'evaluation_config.json',dict(protocol='RLTE_continuous_stream_reproduction',confirmatory_heldout=False,
        reference_commit=COMMIT,reference_source_audit=audit,runtime=runtime,device=str(device),
        market='flow',lots=20,terminal_time=150,time_delta=15,drop_feature=None,deterministic=True,
        vector_backend=args.vector_backend,original_vector_backend='async',
        backend_parity_requires_tests=True,num_envs=count,constructor_seeds=list(range(100,100+count)),
        target_episodes=target,same_step_autoreset=True,progress_interval_episodes=500,
        retain_final_completion_batch=True,per_episode_reseeding=False,
        context=(args.context or mp.get_context().get_start_method()) if args.vector_backend=='async' else None,
        policies={label:info for label,(_,info) in policies.items()},
        evaluator_sha256=file_hash(__file__),checkpoint_selection_note='A1-I and A2 selected by unchanged deterministic validation; optional A2 final400 is separate.'))
    if args.self_test:
        self_tests(output,args.reference_dir)
    else:
        # Sequential fresh parents prevent CUDA-initialized parent state leaking
        # into later policies' forked environment workers.
        context=mp.get_context('spawn')
        resource_usage={}
        for label in policies:
            print(f'[A3:launch] policy={label} backend={args.vector_backend} num_envs={count} target={target}',flush=True)
            process=context.Process(target=policy_entry,args=(label,str(output),str(device),args.context,target,count,
                                                            args.include_a2_final400,args.vector_backend))
            monitor=MemorySampler();process.start()
            while process.is_alive():
                monitor.sample(process.pid);process.join(timeout=.25)
            process.join();monitor.sample(process.pid)
            require(process.exitcode==0,'Policy evaluation failed: '+label)
            resource_usage[label]=monitor.summary()
            print(f'[A3:memory] policy={label} backend={args.vector_backend} '
                  f'peak_job_rss_sum_mib={monitor.peak_rss/1024**2:.1f} '
                  f'peak_job_pss_sum_mib={monitor.peak_pss/1024**2:.1f}',flush=True)
        write_json(output/'resource_usage.json',resource_usage)
        summaries_by_policy={label:read_json(output/label/'summary.json') for label in policies}
        write_json(output/'comparison.json',dict(paired_evaluation=False,
            reason='Policy-dependent order-book state, early termination and random draw counts change subsequent stream episodes; matching slot/index is not a verified one-to-one coupling.',
            summaries=summaries_by_policy,mean_difference_A2_selected_minus_A1_I=
            summaries_by_policy['A2_selected320']['expected_reward']-summaries_by_policy['A1_I']['expected_reward'],
            difference_is_descriptive_only=True,paired_ci_or_win_rate_reported=False))
    for model,info in policies.values():
        previous.a1.freeze_check(model,info['expert_sha256']);previous.a1.check_unchanged(info['checked_artifacts'])
    write_json(output/'immutable_after.json',verify_snapshot(before))
    write_json(output/'complete.json',dict(passed=True,mode='self_test' if args.self_test else 'smoke_test' if args.smoke_test else 'evaluation',
        training_run=False,full_evaluation_run=args.run_evaluation,paired_evaluation=False,original_files_unchanged=True))
    print('A3 complete:',output,flush=True)


if __name__=='__main__':
    mp.freeze_support()
    main()
