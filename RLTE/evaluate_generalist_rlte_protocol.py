"""A3: reproduce the pinned RLTE continuous-stream evaluation, without training.

One persistent Market per AsyncVectorEnv slot, constructor seeds 100..227,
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
import unittest
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    info = previous.a2.load_backend(ROOT).runtime_metadata()
    return dict(info, gymnasium=gym.__version__, autoreset='same-step; reset() without seed',
        async_vector_worker_sha256={name:hashlib.sha256(s.encode()).hexdigest() for name,s in worker_sources.items()},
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


def vector_env(count=128,context=None,*,audit=True,original=None):
    return gym.vector.AsyncVectorEnv([MarketFactory(100+s,audit,original) for s in range(count)],context=context)


def collect(envs,model,target,device):
    """Same stopping/append order as both original evaluation loops; NO slicing."""
    obs,_=envs.reset()  # one initial reset; subsequent resets belong to Gym worker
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


def snapshot():
    return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and not any(part in ('.git','__pycache__') for part in p.parts)}


def verify_snapshot(before):
    after={name:file_hash(ROOT/name) if (ROOT/name).is_file() else None for name in before}
    changed=[name for name in before if before[name]!=after[name]]
    require(not changed,'Existing files changed: '+str(changed))
    return dict(protected_files=len(before),changed_files=changed,all_unchanged=True,
                files={name:dict(before_sha256=digest,after_sha256=after[name]) for name,digest in before.items()})


def policy_entry(label,output,device,context,target,num_envs,include_final):
    """Fresh parent per policy: create CPU environments BEFORE initializing CUDA."""
    torch.set_num_threads(1)
    model,info=load_policies(include_final)[label]
    envs=vector_env(num_envs,context)
    try:
        model.to(device).eval().requires_grad_(False)
        previous.a1.freeze_check(model,info['expert_sha256'])
        rows,stream=collect(envs,model,target,device)
        previous.a1.freeze_check(model,info['expert_sha256'])
    finally:envs.close()
    previous.a1.check_unchanged(info['checked_artifacts'])
    directory=Path(output)/label;directory.mkdir()
    summary,allocations=summaries(rows)
    write_csv(directory/'episodes.csv',rows)
    with (directory/'rewards.npz').open('xb') as file:np.savez(file,rewards=np.array([r['reward'] for r in rows]))
    write_json(directory/'summary.json',summary);write_json(directory/'stream_protocol.json',stream)
    write_json(directory/'action_allocations.json',allocations);write_json(directory/'checkpoint_provenance.json',info)
    print(f"{label}: Expected Reward {summary['expected_reward']:.6f} +/- {summary['std_reward']:.6f}; "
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
    parser.add_argument('--context',choices=('spawn','fork','forkserver'),default=None,
                        help='Default is Gym/platform default, matching original AsyncVectorEnv.')
    parser.add_argument('--include-a2-final400',action='store_true')
    return parser.parse_args()


def main():
    args=parse_args();output=args.output_dir.resolve()
    require(not output.exists(),'Output already exists; use a new directory. No resume/reseed of partial streams.')
    for name in ('flow20_I_seed0','flow20_L_seed0','flow20_A2_linear_seed0'):
        require(not output.is_relative_to(ROOT/'regime_market_runs'/name),'Output must be outside checkpoint runs.')
    require(args.context is None or args.context in mp.get_all_start_methods(),'Unsupported process start method.')
    device=torch.device(args.device)
    require(device.type in ('cpu','cuda'),'Only CPU/CUDA inference is supported.')
    require(args.self_test or device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; no silent fallback.')
    torch.set_num_threads(1)
    runtime=runtime_info();audit=source_audit(args.reference_dir)
    policies=load_policies(args.include_a2_final400)
    before=snapshot();output.mkdir(parents=True,exist_ok=False)
    write_json(output/'immutable_before.json',before)
    write_json(output/'evaluation_config.json',dict(protocol='RLTE_continuous_stream_reproduction',confirmatory_heldout=False,
        reference_commit=COMMIT,reference_source_audit=audit,runtime=runtime,device=str(device),
        market='flow',lots=20,terminal_time=150,time_delta=15,drop_feature=None,deterministic=True,
        num_envs=128 if args.run_evaluation else 4,constructor_seeds=list(range(100,228)) if args.run_evaluation else list(range(100,104)),
        target_episodes=10000 if args.run_evaluation else 9,same_step_autoreset=True,
        retain_final_completion_batch=True,per_episode_reseeding=False,
        context=args.context or mp.get_context().get_start_method(),
        policies={label:info for label,(_,info) in policies.items()},
        evaluator_sha256=file_hash(__file__),checkpoint_selection_note='A1-I and A2 selected by unchanged deterministic validation; optional A2 final400 is separate.'))
    if args.self_test:
        self_tests(output,args.reference_dir)
    else:
        target,count=(10000,128) if args.run_evaluation else (9,4)
        # Sequential fresh parents prevent CUDA-initialized parent state leaking
        # into later policies' forked environment workers.
        context=mp.get_context('spawn')
        for label in policies:
            process=context.Process(target=policy_entry,args=(label,str(output),str(device),args.context,target,count,args.include_a2_final400))
            process.start();process.join()
            require(process.exitcode==0,'Policy evaluation failed: '+label)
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
