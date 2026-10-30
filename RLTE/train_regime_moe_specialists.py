"""Train independent F/A clones of the frozen A1-I Flow20 Generalist.

Research defaults: 300 updates/expert, 1280 accepted full episodes/update,
Adam lr=1e-4, Normal std=sqrt(.1), validation every 20 on 300 episodes/regime.
No G training, router, BO or final test is entered. Evaluation is a separate CLI.
V6's nested learn/norm functions are compiled unchanged from its pinned source;
the original main/execute/train_stage are never invoked by this pipeline.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evaluate_generalist_ablation_v6 as original

v6=original.v6
ROOT=Path(__file__).resolve().parent
GENERALIST=ROOT/'regime_market_runs/flow20_I_seed0/flow_lots_20/generalist_checkpoint.pt'
G_FILE_SHA='20c3b38fc777d45f2e605c0193df8d7a8a9880c0a1344b3d4cf0e7798975d587'
V6_SHA='3ff1bf3c898a1d176aefa8ab3e90ac183a2b94560f54322c8407c3945ee2b246'
LOADER_SHA='89407daa5eaa482fdc4428afbd709dc2b2c6f75bd789c9c9563beb7812e203f8'
REGIMES=('favorable','adverse')
STD=math.sqrt(.1)
require=original.require
read_json=original.read_json
hash_file=v6.file_hash
state_hash=v6.state_fingerprint
tensor_hash=v6.tensor_state_fingerprint


def atomic_json(path,value):v6.json_write(Path(path),value)
def atomic_save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,str(temporary));temporary.replace(path)


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def tree_hash(value):
    digest=hashlib.sha256()
    def visit(item):
        if isinstance(item,torch.Tensor):
            array=np.ascontiguousarray(item.detach().cpu().numpy())
            digest.update(b'tensor');digest.update(str(array.dtype).encode());digest.update(str(array.shape).encode());digest.update(array.tobytes())
        elif isinstance(item,dict):
            digest.update(b'dict')
            for key in sorted(item,key=lambda k:(type(k).__name__,str(k))):visit(key);visit(item[key])
        elif isinstance(item,(list,tuple)):
            digest.update(type(item).__name__.encode());digest.update(str(len(item)).encode())
            for part in item:visit(part)
        else:digest.update((type(item).__name__+':'+json.dumps(item,allow_nan=False)).encode())
    visit(value);return digest.hexdigest()


@contextmanager
def output_lock(output):
    stream=(Path(output)/'run.lock').open('a+b');stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:stream.close()


def capture_rng():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=dict(name=n[0],keys=n[1].tolist(),position=n[2],has_gauss=n[3],cached_gaussian=n[4]),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    n=state['numpy'];random.setstate(state['python'])
    np.random.set_state((n['name'],np.array(n['keys'],dtype=np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


@contextmanager
def isolated_rng():
    state=capture_rng()
    try:yield
    finally:restore_rng(state)


def learning_kernels(args):
    require(hash_file(v6.__file__)==V6_SHA,'Immutable V6 training source changed.')
    tree=ast.parse(Path(v6.__file__).read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    names={'norm','norm_change','learn'}
    nodes=[copy.deepcopy(n) for n in execute.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes}==names,'V6 learning kernel structure changed.')
    namespace=dict(vars(v6),torch=torch,np=np,args=args,device=args.device)
    module=ast.Module(body=nodes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(v6.__file__),'exec'),namespace)
    return SimpleNamespace(learn=namespace['learn'],ast_sha256=hashlib.sha256(ast.dump(module).encode()).hexdigest())


def seed_plan(seed=0,smoke=False):
    # Disjoint bounded candidate streams, not accepted-episode indices.
    offset=400000000 if smoke else 0
    bases={'train_favorable':(200000000,9000000),'train_adverse':(220000000,9000000),
           'validation_favorable':(240000000,100000),'validation_adverse':(250000000,100000),
           'test_favorable':(260000000,1000000),'test_adverse':(270000000,1000000)}
    return {k:dict(start=b+seed+offset,capacity=n) for k,(b,n) in bases.items()}


def check_seed_plan(plan,g_info):
    spans=[]
    for name,record in plan.items():
        a,n=record['start'],record['capacity'];require(0<=a<a+n<=2**32 and n>0,'Invalid seed block.')
        spans.append((a,a+n-1,name))
    cfg=g_info['training_config'];stats=g_info['training_stats']
    spans += [(cfg['seed']+10000000,cfg['seed']+10000000+stats['episodes']-1,'G_train'),
              (cfg['seed']+5000000,cfg['seed']+5000000+cfg['validation_episodes']-1,'G_validation')]
    for i,(a,b,name) in enumerate(spans):
        for c,d,other in spans[i+1:]:require(b<c or d<a,'Seed overlap: '+name+' / '+other)
    return spans


def load_generalist(path=GENERALIST,device='cpu'):
    require(hash_file(original.__file__)==LOADER_SHA,'Immutable A1 checkpoint loader source changed.')
    base=v6.load_backend(ROOT)
    model,info=original.load_generalist(path,base,device,'rlte-gains')
    require(info['checkpoint_sha256']==G_FILE_SHA and info['training_stats']['selected_update']==400,
            'Expected the immutable A1-I validation-selected update400.')
    calibration=copy.deepcopy(info['training_stats']['start_signal_calibration'])
    require(calibration['count']==512000 and calibration['source']=='G_train_episode_starts_only','Wrong calibration source.')
    require(np.isfinite(calibration['mean']).all() and np.isfinite(calibration['std']).all()
            and (np.asarray(calibration['std'])>0).all(),'Invalid calibration.')
    payload=torch.load(str(path),map_location='cpu',weights_only=True)
    info=dict(info,regime_calibration=calibration,router_normalizer_state=payload['normalizer_state_dict'])
    return base,model,info


def assert_sources(config,g,g_info):
    original.freeze_check(g,g_info['expert_sha256'])
    original.check_unchanged(g_info['checked_artifacts'])
    require(hash_file(__file__)==config['runner_sha256'],'Specialist trainer source changed; do not mix runs.')
    require(hash_file(original.__file__)==config['loader_sha256']==LOADER_SHA,'A1 checkpoint loader source changed.')


def router_audit():
    tree=ast.parse(Path(v6.__file__).read_text(encoding='utf-8'))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    router=next(n for n in execute.body if isinstance(n,ast.FunctionDef) and n.name=='optimize_router')
    assignment=next(n for n in ast.walk(router) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='jobs' for t in n.targets))
    scope=dict(MARKETS=('flow',),args=SimpleNamespace(seed=0,bo_validation_episodes=300))
    jobs=eval(compile(ast.Expression(assignment.value),str(v6.__file__),'eval'),scope)
    require({job[0] for job in jobs}=={'flow'},'Router CLI audit is not Flow-only.')
    return dict(source_sha256=V6_SHA,main_line=main.lineno,router_jobs_line=assignment.lineno,
        cli_main_sets_MARKETS='(args.market,)',flow_cli_router_jobs=300,markets=sorted({j[0] for j in jobs}),
        direct_execute_caveat='Calling execute without main can retain the module default three-market tuple; the V6 allowed_market pool guard rejects cross-market starts.',
        new_pipeline_uses_literal_flow=True,router_or_bo_executed=False,
        mismatch_note='Training uses t0 initial-pressure calibration; symbolic routing uses instantaneous signals normalized with G all-step statistics. Diagnostic proxies are not actual BO router decisions.')


def create_config(args,g_info):
    kernels=learning_kernels(args)
    config=dict(schema=1,experiment='Flow20_FA300_from_frozen_A1I',mode='pipeline_check' if args.check_pipeline else 'research',
        market='flow',lots=20,seed=args.seed,device=args.device,workers=args.workers,
        updates_per_expert=args.updates_per_expert,num_envs=args.num_envs,trajectories_per_env=args.trajectories_per_env,
        accepted_per_update=args.num_envs*args.trajectories_per_env,learning_rate=args.learning_rate,adam_epsilon=1e-5,
        adam_betas=[.9,.999],optimizer_state_inheritance='fresh independent actor/critic Adam per clone',
        expert_rng_seeds={stage:args.seed+index*200000 for index,stage in enumerate(REGIMES,1)},
        terminal_time=150,time_delta=15,drop_feature=None,forced_liquidation=True,
        architecture=dict(observation_dim=67,action_dim=7,hidden_dim=128),
        action_std=STD,gamma=1.,max_grad_norm=1.,training_diagnostics=True,
        validation_every=args.validate_every,validation_episodes=args.validation_episodes,selection='deterministic own-regime validation; includes inherited G at update0',
        training_regime='immutable G-train t0 calibration; strict pressure >0 or <0',regime_threshold=0.,
        calibration=g_info['regime_calibration'],seed_plan=seed_plan(args.seed,args.check_pipeline),
        regime_max_batches=100,training_gradient_kernel_ast_sha256=kernels.ast_sha256,
        generalist_file_sha256=g_info['checkpoint_sha256'],generalist_state_sha256=g_info['expert_sha256'],
        generalist_config_sha256=g_info['config_sha256'],native_source_sha256=g_info['training_config']['source_sha256'],
        v6_runner_sha256=V6_SHA,loader_sha256=LOADER_SHA,runner_sha256=hash_file(__file__),versions=v6.load_backend(ROOT).runtime_metadata()['versions'],
        no_generalist_training=True,no_router_or_bo=True,final_test_used_for_selection=False)
    check_seed_plan(config['seed_plan'],g_info)
    return config


def infer(model,deterministic=False):return lambda states,signals:(model.sample(states,deterministic)[0],None)


def evaluate_jobs(pool,model,jobs,device):
    rows=[]
    with isolated_rng():
        for offset in range(0,len(jobs),128):
            chunk=jobs[offset:offset+128];torch.manual_seed(50000000+chunk[0][1])
            rows.extend(v6.rollout_jobs(pool,infer(model,True),chunk,device))
    return rows


def selected_jobs(pool,regime,count,block,calibration,chunk=128):
    return v6.select_regime_jobs(pool,'flow',regime,count,block['start'],calibration,0.,candidate_limit=block['capacity'],chunk_size=chunk)


def verify_rows(rows,regime,calibration):
    require(all(r['market']=='flow' and r['remaining_volume']==0 and math.isfinite(r['reward'])
                and v6.matches_regime(float(v6.start_pressure(r['initial_signals'],calibration)),regime,0.) for r in rows),
            'Invalid Flow regime episode.')


class Stopped(Exception):pass


def save_export(path,model_state,stage,selection,update,score,config,identity):
    sha=tensor_hash(model_state)
    payload=dict(checkpoint_kind='specialist',format_version=1,architecture=dict(observation_dim=67,action_dim=7,hidden_dim=128),
        stage=stage,selection=selection,selected_update=update,validation_score=score,model_state_dict=model_state,
        model_state_sha256=sha,training_config=config,provenance=identity,training_complete=True)
    if path.exists():
        old=torch.load(str(path),map_location='cpu',weights_only=True)
        require({k:v for k,v in old.items() if k!='model_state_dict'}=={k:v for k,v in payload.items() if k!='model_state_dict'}
                and tensor_hash(old['model_state_dict'])==sha,'Existing specialist export differs; never overwrite it.')
    else:atomic_save(path,payload)


def stage_training(pool,expert,g,g_info,config,stage,directory,*,stop_total=None,completed_before=0):
    require(stage in REGIMES,'Only F/A stages are supported.')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    config_sha=v6.configuration_fingerprint(config)
    identity=dict(schema=1,config_sha256=config_sha,stage=stage,parent_generalist_sha256=g_info['expert_sha256'])
    last=directory/'training_resume.pt';done=directory/'stage_complete.json'
    if done.exists():
        record=read_json(done);require(record['provenance']==identity,'Completed stage provenance mismatch.')
        for name,digest in record['artifact_sha256'].items():require(hash_file(directory/name)==digest,'Completed stage artifact changed: '+name)
        return record
    stage_index=1 if stage=='favorable' else 2
    torch.manual_seed(config['seed']+stage_index*200000);np.random.seed(config['seed']+stage_index*200000);random.seed(config['seed']+stage_index*200000)
    expert.train().requires_grad_(True)
    ao=torch.optim.Adam(expert.actor_mean.parameters(),lr=config['learning_rate'],eps=1e-5)
    co=torch.optim.Adam(expert.critic.parameters(),lr=config['learning_rate'],eps=1e-5)
    state=dict(updates=0,episodes=0,steps=0,candidate_cursor=0,history=[],validation=[],best_state=None,best_score=None,best_update=0,last_validation=-1)
    if last.exists():
        cp=torch.load(str(last),map_location='cpu',weights_only=True)
        require(cp.get('payload_sha256')==tree_hash({k:v for k,v in cp.items() if k!='payload_sha256'}),'Resume payload/optimizer/RNG checksum mismatch.')
        require(cp['provenance']==identity and cp['training_config']==config,'Resume source/config/G/regime mismatch.')
        state=cp['state']
        require(0<=state['updates']<=config['updates_per_expert'] and state['episodes']==state['updates']*config['accepted_per_update']
                and len(state['history'])==state['updates'] and 0<=state['candidate_cursor']<=config['seed_plan']['train_'+stage]['capacity'],
                'Resume budget/cursor/history mismatch.')
        require(tensor_hash(cp['expert'])==cp['expert_sha256'],'Resume expert checksum mismatch.')
        expert.load_state_dict(cp['expert'],strict=True);ao.load_state_dict(cp['actor_optimizer']);co.load_state_dict(cp['critic_optimizer'])
        restore_rng(cp['rng'])
    args=SimpleNamespace(device=config['device'],training_diagnostics=True,max_grad_norm=config['max_grad_norm'])
    learn=learning_kernels(args).learn
    def checkpoint():
        payload=dict(provenance=identity,training_config=config,state=state,expert=cpu_state(expert),expert_sha256=state_hash(expert),
            actor_optimizer=ao.state_dict(),critic_optimizer=co.state_dict(),rng=capture_rng())
        payload['payload_sha256']=tree_hash(payload);atomic_save(last,payload)
    def batch_audit():
        record=state.get('last_regime_batch')
        if record is None:return
        audit=directory/'regime_batches';audit.mkdir(exist_ok=True);path=audit/f'{record["update"]:06d}.json'
        if path.exists():require(read_json(path)==record,'Committed regime batch audit differs.')
        else:atomic_json(path,record)
    def validation_manifest():
        record=state.get('validation_seed_manifest')
        if record is None:return
        path=directory/'validation_seed_manifest.json'
        if path.exists():require(read_json(path)==record,'Committed validation seed manifest differs.')
        else:atomic_json(path,record)
    def curves():
        v6.csv_write(directory/'training_history.csv',state['history'])
        v6.csv_write(directory/'gradient_diagnostics.csv',state['history'])
        v6.csv_write(directory/'validation_curve.csv',state['validation'])
    def validate():
        with isolated_rng():
            model=copy.deepcopy(expert).eval().requires_grad_(False);model.set_std(STD)
            jobs=selected_jobs(pool,stage,config['validation_episodes'],config['seed_plan']['validation_'+stage],config['calibration'],config['num_envs'])
            manifest=dict(stage=stage,seeds=[j[1] for j in jobs],candidate_block=config['seed_plan']['validation_'+stage],
                calibration_sha256=v6.configuration_fingerprint(config['calibration']),
                selection='fixed t0 pressure only, before any action; reused at every validation')
            require(state.get('validation_seed_manifest',manifest)==manifest,'Validation seed selection changed.')
            state['validation_seed_manifest']=manifest;validation_manifest()
            rows=evaluate_jobs(pool,model,jobs,config['device']);verify_rows(rows,stage,config['calibration'])
            stats=original.reward_summary(rows);score=stats['mean_reward']
            state['validation'].append(dict(stage=stage,updates=state['updates'],steps=state['steps'],market='flow',scenario=stage,
                evaluation_mode='deterministic',**{k:v for k,v in stats.items() if k!='standard_deviation_ddof'}))
            if state['best_score'] is None or score>state['best_score']:
                state.update(best_score=score,best_update=state['updates'],best_state=cpu_state(model))
            state['last_validation']=state['updates']
            print(f'[validation] {stage} update={state["updates"]} mean={score:.6f}; best={state["best_score"]:.6f}',flush=True)
    budget=config['updates_per_expert']
    if state['last_validation']!=state['updates'] and (state['updates']==0 or state['updates']%config['validation_every']==0 or state['updates']==budget):
        validate();checkpoint()
    curves();batch_audit();validation_manifest()
    while state['updates']<budget:
        if stop_total is not None and completed_before+state['updates']>=stop_total:raise Stopped(stage)
        assert_sources(config,g,g_info);started=time.monotonic();expert.set_std(STD);expert.train().requires_grad_(True)
        states=[];actions=[];targets=[];rows=[];cursor_before=state['candidate_cursor']
        block=config['seed_plan']['train_'+stage]
        for _ in range(config['trajectories_per_env']):
            data,cursor=v6.regime_training_rollout(pool,infer(expert), 'flow',stage,config['num_envs'],block['start'],
                state['candidate_cursor'],config['calibration'],0.,config['device'],max_batches=config['regime_max_batches'],chunk_size=config['num_envs'])
            require(cursor<=block['capacity'],'Training candidates escaped seed reservation.')
            x,a,y,z,part=data;verify_rows(part,stage,config['calibration'])
            states.append(x);actions.append(a);targets.append(y);rows.extend(part);state['candidate_cursor']=cursor
        require(len(rows)==config['accepted_per_update'],'Wrong accepted full episode count.')
        data=(np.concatenate(states),np.concatenate(actions),np.concatenate(targets))
        metrics=learn(expert,ao,co,data)
        state['updates']+=1;state['episodes']+=len(rows);state['steps']+=len(data[2])
        state['history'].append(dict(stage=stage,updates=state['updates'],steps=state['steps'],episodes=state['episodes'],
            batch_trajectories=len(rows),batch_states=len(data[2]),variance=.1,action_std=STD,
            mean_training_reward=float(np.mean([r['reward'] for r in rows])),seconds_per_update=time.monotonic()-started,
            regime_candidates=state['candidate_cursor']-cursor_before,**metrics))
        state['last_regime_batch']=dict(stage=stage,update=state['updates'],candidate_cursor_before=cursor_before,
            candidate_cursor_after=state['candidate_cursor'],accepted=[dict(seed=r['seed'],initial_signals=r['initial_signals'],
                pressure=r['start_pressure_score'],steps=r['steps'],reward=r['reward']) for r in rows])
        checkpoint()
        if state['updates']%config['validation_every']==0:validate();checkpoint()
        curves()
        batch_audit()
        print(f'[train] {stage} {state["updates"]}/{budget}; accepted={state["episodes"]}; candidates={state["candidate_cursor"]}',flush=True)
    if state['last_validation']!=budget:validate();checkpoint();curves()
    assert_sources(config,g,g_info)
    save_export(directory/'best_checkpoint.pt',state['best_state'],stage,'validation_best',state['best_update'],state['best_score'],config,identity)
    save_export(directory/'final_checkpoint.pt',cpu_state(expert),stage,'final_update',budget,None,config,identity)
    record=dict(provenance=identity,updates=budget,episodes=state['episodes'],actual_steps=state['steps'],
        candidate_cursor=state['candidate_cursor'],best_update=state['best_update'],best_validation_mean=state['best_score'],
        artifact_sha256={name:hash_file(directory/name) for name in ('training_resume.pt','best_checkpoint.pt','final_checkpoint.pt',
            'training_history.csv','gradient_diagnostics.csv','validation_curve.csv','validation_seed_manifest.json')})
    record['artifact_sha256'].update({path.relative_to(directory).as_posix():hash_file(path) for path in sorted((directory/'regime_batches').glob('*.json'))})
    atomic_json(done,record);return record


def load_specialist(path,config,stage,selection,base,device='cpu'):
    path=Path(path);payload=torch.load(str(path),map_location='cpu',weights_only=True)
    identity=dict(schema=1,config_sha256=v6.configuration_fingerprint(config),stage=stage,parent_generalist_sha256=config['generalist_state_sha256'])
    require(payload.get('checkpoint_kind')=='specialist' and payload.get('format_version')==1 and payload.get('training_complete') is True
        and payload.get('training_config')==config and payload.get('provenance')==identity and payload.get('stage')==stage
        and payload.get('selection')==selection,'Specialist checkpoint config/stage/selection/G mismatch.')
    require(payload.get('architecture')==dict(observation_dim=67,action_dim=7,hidden_dim=128),'Specialist architecture mismatch.')
    require(tensor_hash(payload['model_state_dict'])==payload['model_state_sha256'],'Specialist tensor checksum mismatch.')
    require(0<=payload['selected_update']<=config['updates_per_expert'] and
        (selection!='final_update' or payload['selected_update']==config['updates_per_expert']),'Wrong specialist update.')
    model=base.LogisticNormalExpert(67,7);model.load_state_dict(payload['model_state_dict'],strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()) and
        torch.equal(model.action_std,torch.full_like(model.action_std,STD)),'Invalid specialist weights/std.')
    model.to(device).eval().requires_grad_(False)
    return model,payload


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--generalist-checkpoint',type=Path,default=GENERALIST)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--updates-per-expert',type=int,default=300)
    parser.add_argument('--episodes-per-update',type=int,default=1280);parser.add_argument('--learning-rate',type=float,default=1e-4)
    parser.add_argument('--validate-every',type=int,default=20);parser.add_argument('--validation-episodes',type=int,default=300)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--check-pipeline',action='store_true')
    parser.add_argument('--stop-after-updates',type=int,help='Operational total committed F+A updates; omit on resume to continue.')
    args=parser.parse_args();require(0<=args.seed<100000 and args.workers>0,'Invalid seed/workers.')
    if args.check_pipeline:
        args.updates_per_expert=2;args.num_envs=4;args.trajectories_per_env=1;args.validate_every=1;args.validation_episodes=4
    else:
        require((args.updates_per_expert,args.episodes_per_update,args.learning_rate,args.validate_every,args.validation_episodes)==
                (300,1280,1e-4,20,300),'This registered research configuration is fixed; use --check-pipeline for functional tests.')
        args.num_envs=128;args.trajectories_per_env=10
    require(args.stop_after_updates is None or 1<=args.stop_after_updates<=2*args.updates_per_expert,'Invalid operational stop.')
    return args


def main():
    args=parse_args();output=args.output_dir.resolve()
    require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable; no silent fallback.')
    require(args.resume or not output.exists(),'Use a new output directory or explicit --resume for the identical run.')
    require(not output.is_relative_to(args.generalist_checkpoint.resolve().parent.parent),'Cannot write inside the G experiment.')
    torch.set_num_threads(1);base,g,g_info=load_generalist(args.generalist_checkpoint,args.device)
    config=create_config(args,g_info);sha=v6.configuration_fingerprint(config)
    if args.resume:
        previous=read_json(output/'run_config.json')
        require(previous['config']==config and previous['config_sha256']==sha,'Resume scientific configuration/source/G differs.')
    else:
        output.mkdir(parents=True,exist_ok=False)
        original.write_json(output/'router_validation_audit.json',router_audit())
        if not args.check_pipeline:
            audit=original.audit_seed_history([ROOT],starts=tuple(v['start'] for v in config['seed_plan'].values()),episodes=9000000,exclude=[output])
            original.write_json(output/'seed_provenance.json',audit)
            require(not any(e['kind'].startswith('observed') for c in audit['candidates'] for e in c['local_interval_hits']),
                    'An allocated seed block overlaps recorded episodes; review provenance in a NEW plan.')
        original.write_json(output/'run_config.json',dict(config=config,config_sha256=sha,generalist=g_info['checkpoint'],runtime=base.runtime_metadata()))
    # Both are cloned before either stage starts; no model is reinitialized.
    experts={stage:copy.deepcopy(g).train().requires_grad_(True) for stage in REGIMES}
    require(all(state_hash(expert)==g_info['expert_sha256'] for expert in experts.values()),'Initial clone mismatch.')
    require(all(p.data_ptr()!=q.data_ptr() for p,q in zip(experts['favorable'].parameters(),experts['adverse'].parameters())), 'Shared expert storage.')
    pool=v6.CpuMarketPool(ROOT,20,min(args.workers,args.num_envs),allowed_market='flow')
    try:
        with output_lock(output):
            try:
                records={}
                for index,stage in enumerate(REGIMES):
                    if args.stop_after_updates is not None and index*config['updates_per_expert']>=args.stop_after_updates:raise Stopped(stage)
                    records[stage]=stage_training(pool,experts[stage],g,g_info,config,stage,output/stage,
                        stop_total=args.stop_after_updates,completed_before=index*config['updates_per_expert'])
                atomic_json(output/'complete.json',dict(status='complete',config_sha256=sha,generalist_unchanged=True,stages=records,
                    router_trained=False,bo_run=False,final_test_run=False))
            except Stopped as stopped:
                atomic_json(output/'run_status.json',dict(status='stopped',stage=str(stopped),config_sha256=sha,
                    note='Committed update saved. Repeat the identical command with --resume and omit stop flag.'))
    finally:pool.close()
    assert_sources(config,g,g_info)
    print('Specialist training invocation complete:',output,flush=True)


if __name__=='__main__':
    mp_safe=__import__('multiprocessing');mp_safe.freeze_support();main()
