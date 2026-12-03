"""Strategic-only adapters around immutable, completed Flow training kernels.

G's entire native V6 stage is compiled unchanged except explicit seed lookups
and safe checkpoint IO. F/A's completed stage changes market and reset selector
only. Neither Flow weights nor a router are loaded by this pipeline.
"""
from __future__ import annotations

from regimemoe.common.paths import source_path, verify_recorded_files
from regimemoe.common.publication import load_protocol, require_unreserved, seed_registration_lock

from regimemoe.common.paths import ROOT as PROJECT_ROOT
import argparse
import ast
import copy
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from regimemoe.training.expert_configuration import (
    configuration_reference, expert_seed_plan, load_published_parent, published_generalist_path, verify_kernel,
)
from regimemoe.training.legacy import train_regime_moe_specialists as old
from experiments.stationary import evaluate_regime_moe_specialists_v2 as audit_tools

v6=old.v6
ROOT = PROJECT_ROOT
REF_G=ROOT/'regime_market_runs/flow20_I_seed0/run_config.json'
REF_FA=ROOT/'regime_market_runs/flow20_FA300_from_A1I_seed0/run_config.json'
G_OUTPUT=ROOT/'regime_market_runs/strategic20_G400_seed0'
FA_OUTPUT=ROOT/'regime_market_runs/strategic20_FA300_from_G400_seed0'
require=old.require
STOP_REQUESTED=False


def seed_plan(smoke=False, seed_offset=0):
    return expert_seed_plan(20, smoke, seed_offset)


def check_plan(plan):
    spans=[(v['start'],v['start']+v['capacity']-1,k) for k,v in plan.items()]
    for i,(a,b,k) in enumerate(spans):
        require(0<=a<=b<2**32,'Invalid seed capacity.')
        for c,e,n in spans[i+1:]:require(b<c or e<a,'Seed collision: '+k+' / '+n)
    return spans


def source_hashes():
    names=('strategic_training_common.py','train_strategic_generalist.py','train_strategic_specialists.py',
           'train_regime_moe_market_v6.py','train_regime_moe_specialists.py',
           'evaluate_regime_moe_specialists_v2.py','evaluate_generalist_ablation_v6.py','regimemoe/common/paths.py',
           'regimemoe/common/publication.py','regimemoe/training/expert_configuration.py')
    return {str(path):old.hash_file(path) for path in map(source_path,names)}


def guard_sources(config, *, frozen=False):
    if frozen:
        verify_recorded_files(config['bundle_sha256'], old.hash_file)
    else:
        old.original.check_unchanged(config['bundle_sha256'])
    verify_recorded_files(config['reference_metadata_sha256'], old.hash_file)
    old.original.check_unchanged({str(ROOT/k):v for k,v in config['source_sha256'].items()})


def guard_parent(config,g,g_info, *, frozen=False):
    guard_sources(config, frozen=frozen)
    old.original.freeze_check(g,g_info['expert_sha256'])
    old.original.check_unchanged(g_info['checked_artifacts'])


def encode(value):
    if isinstance(value,np.ndarray):return dict(_strategic_ndarray=True,dtype=str(value.dtype),shape=list(value.shape),data=value.tolist())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,list):return [encode(v) for v in value]
    if isinstance(value,tuple):return tuple(encode(v) for v in value)
    return value


def decode(value):
    if isinstance(value,dict):
        if value.get('_strategic_ndarray') is True:return np.asarray(value['data'],dtype=value['dtype']).reshape(value['shape'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    if isinstance(value,tuple):return tuple(decode(v) for v in value)
    return value


def safe_save(path,value):
    packed=encode(value)
    old.atomic_save(path,dict(codec='strategic_safe_v1',payload=packed,payload_sha256=old.tree_hash(packed)))


def safe_load(path,**kwargs):
    packed=torch.load(str(path),map_location='cpu',weights_only=True)
    require(packed.get('codec')=='strategic_safe_v1' and old.tree_hash(packed['payload'])==packed['payload_sha256'],
            'Strategic checkpoint payload checksum/codec mismatch.')
    return decode(packed['payload'])


def validation_summary(rows):
    def summary(part):
        if not part:return dict(episodes=0,mean_reward=None,std_reward=None)
        reward=np.asarray([r['reward'] for r in part],dtype=float)
        return dict(episodes=len(part),mean_reward=float(reward.mean()),std_reward=float(reward.std(ddof=1)) if len(part)>1 else 0.,
            passive_fill_share=float(np.mean([r['passive_fill_rate'] for r in part])),
            mean_completion_time=float(np.mean([r['inventory_path'][-1][0] for r in part])),
            max_remaining_inventory=max(r['remaining_volume'] for r in part))
    result=summary(rows)
    result['standard_error']=result['std_reward']/math.sqrt(len(rows))
    result['direction_subsets']={direction:summary([r for r in rows if r['strategic_direction']==direction]) for direction in ('buy','sell')}
    return result


def direction_matches(info,stage):
    require(stage in old.REGIMES,'Unknown specialist stage.')
    require(info['strategic_direction'] in ('buy','sell'),'Missing native reset direction.')
    return info['strategic_direction']==('buy' if stage=='favorable' else 'sell')


def verify_rows(rows,stage,calibration=None):
    require(all(r['market']=='strategic' and r['remaining_volume']==0 and math.isfinite(r['reward'])
        and r['reward']==r['discounted_return'] and direction_matches(r,stage) for r in rows),'Invalid complete natural-direction episode.')
    # Native choice returns np.str_; use safe scalar metadata, without changing
    # simulator direction, policy inputs, returns or the collected trajectories.
    for row in rows:row['strategic_direction']=str(row['strategic_direction'])


def selected_jobs(pool,stage,count,block,calibration=None,chunk=128):
    selected=[];cursor=0
    while len(selected)<count:
        require(cursor<block['capacity'],'Validation candidates exhausted.')
        n=min(chunk,block['capacity']-cursor)
        jobs=[('strategic',block['start']+cursor+i,None) for i in range(n)]
        starts=pool.exchange('start',[(i,*job) for i,job in enumerate(jobs)])
        for slot,obs,signals,info in starts:
            if direction_matches(info,stage):selected.append(jobs[slot])
            if len(selected)==count:break
        cursor+=n
    return selected


def direction_rollout(pool,infer,market,stage,count,first_seed,cursor,calibration,threshold,device,max_batches=100,chunk_size=128):
    require(market=='strategic' and stage in old.REGIMES,'Strategic natural selection only.')
    batches=[];rows=[]
    for attempt in range(max_batches):
        if len(rows)==count:break
        require(cursor+chunk_size<=9000000,'Candidate capacity exceeded.')
        jobs=[('strategic',first_seed+cursor+i,None) for i in range(chunk_size)]
        starts=pool.exchange('start',[(i,*j) for i,j in enumerate(jobs)])
        keep=[];accepted={};needed=count-len(rows)
        for item in starts:
            slot,obs,signals,info=item
            if direction_matches(info,stage):keep.append(item);accepted[slot]=jobs[slot]
            if len(keep)==needed:break
        cursor+=chunk_size
        if keep:
            data=v6.rollout_jobs(pool,infer,accepted,device,collect_states=True,initial_rows=keep)
            verify_rows(data[-1],stage)
            require(all(r['strategic_direction']==next(item[3]['strategic_direction'] for item in keep if accepted[item[0]][1]==r['seed'])
                        for r in data[-1]),'Reset/terminal direction changed.')
            batches.append(data);rows.extend(data[-1])
    require(len(rows)==count,'Not enough accepted natural-direction episodes.')
    return tuple(np.concatenate([b[i] for b in batches]) for i in range(4))+(rows,),cursor


class GAdapter(ast.NodeTransformer):
    """Only seed expressions and checkpoint loader names change in native G stage."""
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=='selection_start' for t in node.targets):
            node.value=ast.parse("config['seed_plan']['validation_generalist']['start']",mode='eval').body
        return node
    def visit_BinOp(self,node):
        expression=ast.unparse(node)
        if expression=='args.seed + 10000000 * (stage_index + 1) + index':
            return ast.copy_location(ast.parse("config['seed_plan']['train_generalist']['start'] + index",mode='eval').body,node)
        return self.generic_visit(node)
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='load':
            node.func=ast.Name(id='safe_load',ctx=ast.Load())
        return node


def generalist_kernel(args,base,config):
    tree=ast.parse(Path(v6.__file__).read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    names={'rng','restore','isolated_rng','expert_infer','evaluate','norm','norm_change','learn','train_stage'}
    nodes=[copy.deepcopy(n) for n in execute.body if isinstance(n,ast.FunctionDef) and n.name in names]
    source_ast=hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()
    nodes=[GAdapter().visit(n) if n.name=='train_stage' else n for n in nodes]
    pending=[]
    def collect(*positional,**keywords):
        data=v6.rollout_jobs(*positional,**keywords)
        if keywords.get('collect_states'):
            pending.extend(dict(seed=r['seed'],direction=str(r['strategic_direction']),steps=r['steps'],
                reward=r['reward'],complete_episode=r['remaining_volume']==0) for r in data[-1])
        return data
    def write_batch(path,record):
        if not record:return
        audit=Path(path).parent/'direction_batches';audit.mkdir(exist_ok=True)
        target=audit/f'{record["update"]:06d}.json'
        if target.exists():require(old.read_json(target)==record,'Committed G direction audit changed.')
        else:old.atomic_json(target,record)
    def save(path,value):
        if isinstance(value,dict) and value.get('stage')=='generalist' and 'updates' in value:
            if value['updates'] and 'training_directions' not in value['history'][-1]:
                require(len(pending)==config['batch_trajectories'],'Wrong G audit episode count.')
                value['history'][-1]['training_directions']={name:sum(r['direction']==name for r in pending) for name in ('buy','sell')}
                value['last_direction_batch']=dict(update=value['updates'],accepted=list(pending),forced_direction=None)
                pending.clear()
            elif value['updates']:
                batch_path=Path(path).parent/'direction_batches'/f'{value["updates"]:06d}.json'
                if batch_path.exists():value['last_direction_batch']=old.read_json(batch_path)
            safe_save(path,value)
            write_batch(path,value.get('last_direction_batch'))
        else:safe_save(path,value)
    def load(path,**keywords):
        value=safe_load(path,**keywords)
        if isinstance(value,dict) and 'last_direction_batch' in value:write_batch(path,value['last_direction_batch'])
        return value
    scope=dict(vars(v6),torch=torch,np=np,args=args,base=base,device=args.device,config=config,
               config_sha=v6.configuration_fingerprint(config),safe_load=safe_load,save=safe_save,
               summary=validation_summary,source_unchanged=lambda:guard_sources(config))
    scope.update(rollout_jobs=collect,save=save,safe_load=load)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(v6.__file__),'exec'),scope)
    return SimpleNamespace(train=scope['train_stage'],learn=scope['learn'],source_ast_sha256=source_ast)


class SpecialistAdapter(ast.NodeTransformer):
    def visit_Constant(self,node):
        replacements={'flow':'strategic','start_pressure_score':'strategic_direction',
            'fixed t0 pressure only, before any action; reused at every validation':'native direction at reset, before actions; fixed validation seeds'}
        if isinstance(node.value,str) and node.value in replacements:node.value=replacements[node.value]
        return node
    def visit_keyword(self,node):
        if node.arg=='pressure':node.arg='direction'
        if node.arg=='calibration_sha256':node.arg='conditioning_sha256'
        return self.generic_visit(node)


def specialist_kernel():
    tree=ast.parse(Path(old.__file__).read_text(encoding='utf-8'))
    node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage_training'))
    node=SpecialistAdapter().visit(node)
    proxy=SimpleNamespace(**vars(v6));proxy.regime_training_rollout=direction_rollout
    scope=dict(vars(old),v6=proxy,assert_sources=guard_parent,selected_jobs=selected_jobs,verify_rows=verify_rows)
    # Add directional validation diagnostics without changing its selection mean.
    original_eval=old.evaluate_jobs
    def evaluate(pool,model,jobs,device):
        return original_eval(pool,model,jobs,device)
    summary_proxy=SimpleNamespace(**vars(old.original));summary_proxy.reward_summary=validation_summary
    scope.update(evaluate_jobs=evaluate,original=summary_proxy)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(old.__file__),'exec'),scope)
    return scope['stage_training']


def configuration(args,stage,g_info=None):
    require(stage in ('generalist', 'specialists'), 'Unknown training stage.')
    protocol = load_protocol('expert_training')
    base=v6.load_backend(ROOT);runtime=base.runtime_metadata();plan=seed_plan(args.check_pipeline, getattr(args, 'seed_offset', 0));check_plan(plan)
    config = protocol['templates'][stage]
    if stage=='generalist':
        config.update(target_market='strategic',generalist_markets=['strategic'],specialist_markets='strategic',
            device=args.device,workers=args.workers,effective_workers=args.workers,seed=args.seed,
            source_sha256=runtime['source_sha256'],runner_sha256=old.hash_file(__file__),
            strategic_regime='natural sampled direction; F buy / A sell; no P0 filtering',
            noise_flow_regime='not used in this experiment',run_kind='strategic_generalist_from_scratch',
            initialization_parent_checkpoint=None,forced_direction=None,
            seed_offsets=dict(train_G=plan['train_generalist']['start']-args.seed,expert_G_selection=plan['validation_generalist']['start']-args.seed))
        config.update(regime_protocol='strategic_natural_direction_v1',regime_threshold=None,specialist_updates=300,
            implementation_choices=['Strategic-only G from scratch; no Flow weights',
                'Unchanged V6 actor/critic update, optimizers, return-to-go, clipping and exploration',
                'Deterministic overall natural-direction G validation selection',
                'F/A use natural reset-time BUY/SELL direction; no pressure threshold or forced override',
                'No router optimization or final held-out evaluation in this pipeline'])
        if args.check_pipeline:config.update(num_envs=4,trajectories_per_env=1,batch_trajectories=4,generalist_updates=2,validation_episodes=4,validate_every=1)
        config['generalist_exploration']['horizon']=config['generalist_updates']
    else:
        require(g_info is not None, 'A completed G20 parent is required.')
        config.update(experiment='Strategic20_FA300_from_StrategicG400',market='strategic',seed=args.seed,device=args.device,workers=args.workers,
            generalist_file_sha256=g_info['checkpoint_sha256'],generalist_state_sha256=g_info['expert_sha256'],
            generalist_config_sha256=g_info['config_sha256'],native_source_sha256=runtime['source_sha256'],
            source_sha256=runtime['source_sha256'],runner_sha256=old.hash_file(__file__),
            calibration=dict(protocol='natural native reset-time direction only',favorable='buy',adverse='sell',future_information=False),
            regime_threshold=None,
            training_regime='natural native StrategicAgent direction at reset; accept complete trajectories',
            selection='deterministic natural direction-conditioned validation; inherited G included at update0')
        if args.check_pipeline:config.update(updates_per_expert=2,num_envs=4,trajectories_per_env=1,accepted_per_update=4,validation_episodes=4,validation_every=1)
    config.update(protocol='strategic_natural_direction_v1',mode='pipeline_check' if args.check_pipeline else 'research',
        seed_plan=plan,bundle_sha256=source_hashes(),reference_metadata_sha256=configuration_reference(),
        direction_label_note='Latent trader direction is persistent; observable OBI/MOF/drift may reverse sign.',
        forced_direction=None,final_test_used_for_selection=False,no_router_or_bo=True,versions=runtime['versions'])
    config['training_gradient_kernel_ast_sha256']=old.learning_kernels(SimpleNamespace(
        device=args.device,training_diagnostics=True,max_grad_norm=1.)).ast_sha256
    verify_kernel(config['training_gradient_kernel_ast_sha256'], protocol)
    return config


def prepare(output,config,resume=False,parent=None,audit=True):
    if audit:
        with seed_registration_lock(ROOT / 'regime_market_runs'):
            return _prepare(output, config, resume, parent, audit)
    return _prepare(output, config, resume, parent, audit)


def _prepare(output, config, resume, parent, audit):
    output=Path(output).resolve();fingerprint=v6.configuration_fingerprint(config)
    exclusions=[];owners=[]
    if output.exists():
        require(resume,'Output exists; explicit identical-config --resume required.')
        previous=old.read_json(output/'run_config.json')
        require(previous['config']==config and previous['config_sha256']==fingerprint,'Resume source/config/checkpoint mismatch.')
        exclusions.append(output);owners.append(dict(path=str(output),reason='Verified identical same-run resume',config_sha256=fingerprint))
    if parent is not None:
        parent = Path(parent).resolve()
        require(not output.is_relative_to(parent) and not parent.is_relative_to(output),
                'G and F/A outputs must be separate, non-nested owners.')
        exclusions.append(parent);owners.append(dict(path=str(parent),reason='Verified completed parent G; same-pipeline reservations'))
    guard_sources(config)
    if audit:
        require_unreserved(config['seed_plan'])
        print('[preflight] full Strategic seed capacities; global history remains unverified',flush=True)
        report=audit_tools.audit_seed_history([ROOT],config['seed_plan'],exclude=exclusions)
        report['verified_owner_exclusions']=owners
        audit_tools.require_clean_audit(report)
    else:report=dict(audit_schema='functional_seed_preflight',note='Private functional verification; complete capacities preaudited by test suite.')
    if not output.exists():
        output.mkdir(parents=True,exist_ok=False)
        old.atomic_json(output/'run_config.json',dict(config=config,config_sha256=fingerprint,runtime=v6.load_backend(ROOT).runtime_metadata()))
        old.atomic_json(output/'seed_reservations.json',dict(seed_plan=config['seed_plan'],global_history='unverified'))
        old.atomic_json(output/'seed_provenance.json',report)
    return output


def load_strategic_g(checkpoint,device='cpu',allow_smoke=False):
    path=Path(checkpoint).resolve();payload=torch.load(str(path),map_location='cpu',weights_only=True)
    require(payload.get('checkpoint_kind')=='strategic_generalist','Flow or other-market G checkpoints are not accepted.')
    config=payload['training_config'];guard_sources(config, frozen=True)
    require(payload['checkpoint_kind']=='strategic_generalist' and payload['training_complete'] is True
        and config['target_market']=='strategic' and config['initialization_parent_checkpoint'] is None
        and payload['config_sha256']==v6.configuration_fingerprint(config)
        and payload['selection']=='validation_best'
        and payload['selected_update']==payload['training_stats']['selected_update'],'Not a completed validation-selected scratch Strategic G.')
    require(config['mode']=='research' or allow_smoke,'Pipeline-check G cannot seed research F/A.')
    require(old.tensor_hash(payload['model_state_dict'])==payload['expert_sha256'],'G state checksum mismatch.')
    require(payload['training_stats']['optimizer_updates']==config['generalist_updates'],'G training incomplete.')
    owner=path.parent.parent
    record=old.read_json(owner/'complete.json')
    for name,value in record['artifact_sha256'].items():require(old.hash_file(owner/name)==value,'Parent G artifact changed: '+name)
    base=v6.load_backend(ROOT)
    with old.isolated_rng():
        g=base.LogisticNormalExpert(67,7);g.load_state_dict(payload['model_state_dict'],strict=True)
    g.to(device).eval().requires_grad_(False)
    return base,g,dict(checkpoint=str(path),checkpoint_sha256=old.hash_file(path),expert_sha256=old.state_hash(g),
        config_sha256=payload['config_sha256'],checked_artifacts={str(owner/name):value for name,value in record['artifact_sha256'].items()},
        owner=str(owner),training_config=config,router_normalizer_state=payload['normalizer_state_dict'])


def arguments(kind):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--output-dir',type=Path,default=G_OUTPUT if kind=='generalist' else FA_OUTPUT)
    parser.add_argument('--generalist-checkpoint',type=Path,
        help='Completed selected G20 export. With no path, use the authenticated publication G20.')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--seed-offset', type=int, default=0,
        help='Translate all reserved seed blocks for a fresh run; the seed auditor rejects collisions.')
    parser.add_argument('--check-pipeline',action='store_true');parser.add_argument('--stop-after-updates',type=int)
    parser.add_argument('--then-specialists',action='store_true',help='After completed G, invoke the separately registered F/A stage.')
    args=parser.parse_args();require(args.seed==0 and args.workers>0,'Registered seed0 only; use a new registered plan for other seeds.')
    require(kind == 'generalist' or not args.then_specialists, '--then-specialists is a G20 option.')
    require(args.stop_after_updates is None or args.stop_after_updates>=1,'Invalid operational stop.')
    require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable; no fallback.')
    return args


def generalist(args,audit=True):
    torch.set_num_threads(1);config=configuration(args,'generalist')
    if (args.output_dir/'complete.json').exists():
        require(args.resume,'Completed output requires explicit --resume.')
        require(old.read_json(args.output_dir/'run_config.json')['config']==config,'Completed G configuration mismatch.')
        checkpoint=args.output_dir/'strategic_lots_20/generalist_checkpoint.pt'
        load_strategic_g(checkpoint,args.device,args.check_pipeline)
        return checkpoint
    output=prepare(args.output_dir,config,args.resume,audit=audit)
    base=v6.load_backend(ROOT)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    model=v6.initialize_generalist(base,torch,20,args.device,'rlte-gains','paper')
    initial=old.state_hash(model)
    require(initial != load_protocol('expert_training')['excluded_flow_parent']['state_sha256'],
            'Scratch G equals completed Flow G unexpectedly.')
    evidence=dict(initialization='fresh native constructor and V6 gains/bias adapter',parent_checkpoint=None,
        initial_model_sha256=initial,actor_final_bias=model.actor_mean[-1].bias.detach().cpu().tolist(),
        model_rng_seed=args.seed,flow_weights_loaded=False,architecture=dict(observation_dim=67,action_dim=7,hidden_dim=128))
    if (output/'initialization.json').exists():require(old.read_json(output/'initialization.json')==evidence,'Initialization changed on resume.')
    else:old.atomic_json(output/'initialization.json',evidence)
    namespace=SimpleNamespace(**config)
    namespace.market='strategic';namespace.stop_at_generalist_update=args.stop_after_updates
    namespace.specialist_updates=300;namespace.regime_threshold=0.;namespace.regime_max_batches=100
    kernel=generalist_kernel(namespace,base,config)
    pool=v6.CpuMarketPool(ROOT,20,min(args.workers,config['num_envs']),allowed_market='strategic')
    directory=output/'strategic_lots_20';directory.mkdir(exist_ok=True)
    try:
        with old.output_lock(output):
            try:
                selected,stats,normalizer=kernel.train(pool,20,'generalist',model,directory)
            except v6.GeneralistTrainingStopped as stopped:
                old.atomic_json(output/'run_status.json',stopped.progress);return None
            state=safe_load(directory/'generalist/training_resume.pt')
            for name,weights,update,selection in [('generalist_checkpoint.pt',old.cpu_state(selected),stats['selected_update'],'validation_best'),
                    ('generalist_final_checkpoint.pt',state['expert'],config['generalist_updates'],'final_update')]:
                path=directory/name
                payload=dict(checkpoint_kind='strategic_generalist',format_version=1,training_complete=True,
                    architecture=evidence['architecture'],model_state_dict=weights,expert_sha256=old.tensor_hash(weights),
                    normalizer_state_dict=normalizer,training_config=config,config_sha256=v6.configuration_fingerprint(config),
                    training_stats=stats,selected_update=update,selection=selection,initialization=evidence)
                if not path.exists():old.atomic_save(path,payload)
                else:require(old.tensor_hash(torch.load(path,weights_only=True)['model_state_dict'])==payload['expert_sha256'],'Existing G export differs.')
            files=[p for p in directory.rglob('*') if p.is_file()]
            old.atomic_json(output/'complete.json',dict(training_complete=True,config_sha256=v6.configuration_fingerprint(config),
                selected_update=stats['selected_update'],updates=stats['optimizer_updates'],episodes=stats['episodes'],
                artifact_sha256={str(p.relative_to(output)):old.hash_file(p) for p in files},bo=False,final_test=False))
            guard_sources(config)
            print('[Strategic G complete]',stats,flush=True)
            return directory/'generalist_checkpoint.pt'
    finally:pool.close()


def specialists(args,audit=True):
    torch.set_num_threads(1)
    checkpoint = args.generalist_checkpoint or published_generalist_path(20)
    base, g, info = (load_published_parent(20, checkpoint, args.device, v6.load_backend(ROOT))
                     or load_strategic_g(checkpoint, args.device, args.check_pipeline))
    config=configuration(args,'specialists',info)
    # A different seed plan must be audited against the parent as well.
    parent=info['owner'] if info['training_config']['seed_plan']==config['seed_plan'] else None
    output=prepare(args.output_dir,config,args.resume,parent=parent,audit=audit)
    experts={stage:copy.deepcopy(g).train().requires_grad_(True) for stage in old.REGIMES}
    require(all(old.state_hash(e)==info['expert_sha256'] for e in experts.values()),'Initial F/A parent mismatch.')
    require(all(a.data_ptr()!=b.data_ptr() and a.data_ptr()!=c.data_ptr() for a,b,c in
        zip(experts['favorable'].parameters(),experts['adverse'].parameters(),g.parameters())),'Shared clone storage.')
    evidence=dict(parent_generalist_sha256=info['expert_sha256'],initial_clone_sha256={k:old.state_hash(v) for k,v in experts.items()},
        optimizer_state='fresh independent actor/critic Adam',direction_protocol='natural reset-time selection',forced_direction=None)
    if not (output/'initialization.json').exists():old.atomic_json(output/'initialization.json',evidence)
    kernel=specialist_kernel();pool=v6.CpuMarketPool(ROOT,20,min(args.workers,config['num_envs']),allowed_market='strategic')
    records={}
    try:
        with old.output_lock(output):
            try:
                for index,stage in enumerate(old.REGIMES):
                    if args.stop_after_updates is not None and index*config['updates_per_expert']>=args.stop_after_updates:raise old.Stopped(stage)
                    records[stage]=kernel(pool,experts[stage],g,info,config,stage,output/stage,
                        stop_total=args.stop_after_updates,completed_before=index*config['updates_per_expert'])
                old.atomic_json(output/'complete.json',dict(training_complete=True,config_sha256=v6.configuration_fingerprint(config),
                    generalist_unchanged=True,stages=records,bo=False,final_test=False))
            except old.Stopped as stopped:old.atomic_json(output/'run_status.json',dict(status='stopped_at_committed_update',stage=str(stopped)))
        guard_parent(config,g,info)
        return records
    finally:pool.close()
