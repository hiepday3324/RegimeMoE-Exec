"""Isolated R1-Total assembly, native worker backend and strict artifact loader.

No optimizer, BO implementation, expert update or R0 serialization is used.
"""
from __future__ import annotations

from regimemoe.common.paths import ROOT, source_path, verify_recorded_files
import copy
import hashlib
import importlib
import io
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from regimemoe.training.strategic20 import strategic_training_common as training
from regimemoe.routing.r1.strategic_router_r1_signals import (SCHEMA_ID, MARKET, FEATURE_NAMES, STD_FLOOR,
    signal_schema, validate_schema, extract_r1_total, StreamingMoments)

ARCHITECTURE=dict(observation_dim=67,action_dim=7,hidden_dim=128)
EXPERT_ORDER=('favorable','generalist','adverse')
DEFAULT_PARAMETERS=[0.,0.,0.,.5,.5,.5,.5,.5,.5]
NEW_SOURCES=('strategic_router_r1_signals.py','strategic_router_r1_common.py',
             'check_strategic_router_r1.py','tests/test_strategic_router_r1.py')
RETIRED_PREFLIGHT_SOURCES = ('optimize_regime_moe_router.py', 'evaluate_regime_moe_router.py')
PINS={
    'generalist':dict(path='regime_market_runs/strategic20_G400_seed0/strategic_lots_20/generalist_checkpoint.pt',
        selected_update=280,file_sha256='3253b0e0e9e0c01b0b081619eb15f028b3ceb1505bb9a468b7f5685bc7eb3b4b',
        state_sha256='9de3c884cd3aecb71fa83505b112a8be8e87ceff982a6327a38dee93446b7f22'),
    'favorable':dict(path='regime_market_runs/strategic20_FA300_from_G400_seed0/favorable/best_checkpoint.pt',
        selected_update=140,file_sha256='8542bdfc25c48116e0cb7d1889a9d8f9192515c6480c652e5f00e91643e61e34',
        state_sha256='9b5ac13582c1cda92deeff86b170ea9e147883659cc0d22d7dd34531d1595051'),
    'adverse':dict(path='regime_market_runs/strategic20_FA300_from_G400_seed0/adverse/best_checkpoint.pt',
        selected_update=260,file_sha256='532f59ad3842495bf920c75dd0f47d293b1656f4b3334ce2c2a88592cc441860',
        state_sha256='d014a7a789595ba4229d84b8cb0a4e2db5ff56767976421a6e5d1cbedc7d3396')}


def require(value,message):
    if not value:raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def hash_file(path):return training.old.hash_file(Path(path))
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def state_hash(model):return training.old.state_hash(model)


def write_bytes_new(path,data):
    """Atomic exclusive publication; existing artifacts are never replaced."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),'Refusing to overwrite '+str(path))
    name=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.r1-',delete=False) as f:
            name=Path(f.name);f.write(data);f.flush();os.fsync(f.fileno())
        os.link(name,path) # exclusive, same filesystem; cannot clobber an old file
    finally:
        if name is not None:name.unlink(missing_ok=True)


def write_json_new(path,value):
    write_bytes_new(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))


def save_torch_new(path,value):
    data=io.BytesIO();torch.save(value,data);write_bytes_new(path,data.getvalue())


def verify_sources(record):
    require(isinstance(record,dict) and bool(record),'Missing source provenance.')
    for name,digest in record.items():
        path = source_path(name)
        if path.is_file() or name not in RETIRED_PREFLIGHT_SOURCES:
            require(hash_file(path)==digest,'Source hash mismatch: '+name)


def verify_frozen_sources(record, expected):
    """Check sealed source coverage and native inputs without requiring old Python bytes."""
    expected = set(expected)
    actual = set(record)
    require(expected <= actual <= expected | {'regimemoe/common/paths.py'}, 'Incomplete source provenance.')
    verify_recorded_files(record, hash_file)


def source_identity():
    original=read_json(ROOT/'regime_market_runs/strategic_router_r1_preflight/experiment_config.json')['source_sha256']
    verify_recorded_files(original, hash_file)
    # Retain metadata for retired inputs and record the code and native files in use.
    current = dict(original)
    for name in (*original, *NEW_SOURCES, 'regimemoe/common/paths.py'):
        path = source_path(name)
        if path.is_file() or name not in RETIRED_PREFLIGHT_SOURCES:
            current[name] = hash_file(path)
    return current


@lru_cache(maxsize=1)
def backend():
    base=training.v6.load_backend(ROOT)
    return base,importlib.import_module('rl_files.MOE')


def environment(settings,market_type,seed,forced_direction=None):
    require(market_type=='strategic' and forced_direction is None,'R1-Total uses natural Strategic20 only.')
    require(all(getattr(settings,k)==v for k,v in dict(num_lots=20,terminal_time=150,time_delta=15,drop_feature=None).items()),
            'Wrong native R1 environment settings.')
    return backend()[0].environment(settings,market_type,seed,None)


def verify_environment(env,settings,market_type,forced_direction=None):
    require(market_type=='strategic' and forced_direction is None,'Wrong R1 market or direction override.')
    backend()[0].verify_environment(env,settings,market_type,None)


def extract_router_signals(env,time,observation=None):
    """Explicit R1 worker backend entry; never falls back to R0 signals/log reads."""
    require(observation is not None,'R1 requires the already-returned native observation.')
    require(env.agents[env.execution_agent_id].drop_feature is None,'R1 requires drop_feature=None.')
    require(np.isclose(float(observation[0])*150,float(time),atol=1e-5),'Slot observation/time mismatch.')
    return extract_r1_total(observation)


def seed_blocks(calibration_start=380000000,verification_start=390000000):
    result=dict(training_side_calibration=dict(start=calibration_start,capacity=10000),
                functional_verification=dict(start=verification_start,capacity=10000))
    a,b=result.values()
    require(all(type(v['start']) is int and 0<=v['start']<v['start']+v['capacity']<=2**32 for v in result.values()),'Invalid seed range.')
    require(a['start']+a['capacity']<=b['start'] or b['start']+b['capacity']<=a['start'],'Calibration/verification seeds overlap.')
    return result


def seed_preflight(blocks,owner=None):
    # owner exclusion is allowed only for this exact new experiment or identical
    # config resume; its reservation remains visible to all future experiments.
    result=training.audit_tools.audit_seed_history([ROOT],blocks,exclude=[] if owner is None else [owner])
    training.audit_tools.require_clean_audit(result)
    result['owner_exclusion_reason']='New Phase1 owner, or strict same-config continuation; no other experiment excluded.'
    return result


def load_experts(device='cpu'):
    torch.set_num_threads(1)
    for pin in PINS.values():require(hash_file(ROOT/pin['path'])==pin['file_sha256'],'Pinned Strategic checkpoint file changed.')
    base,g,info=training.load_strategic_g(ROOT/PINS['generalist']['path'],'cpu')
    cfg_record=read_json(ROOT/'regime_market_runs/strategic20_FA300_from_G400_seed0/run_config.json')
    cfg=cfg_record['config']
    require(cfg_record['config_sha256']==training.v6.configuration_fingerprint(cfg),'FA config fingerprint mismatch.')
    require(cfg['generalist_state_sha256']==PINS['generalist']['state_sha256'] and cfg['market']=='strategic','Wrong specialist parent or market.')
    training.guard_parent(cfg,g,info, frozen=True)
    complete=read_json(ROOT/'regime_market_runs/strategic20_FA300_from_G400_seed0/complete.json')
    require(complete['training_complete'] and complete['generalist_unchanged'],'Incomplete F/A run.')
    models={'generalist':g}
    for name in ('favorable','adverse'):
        stage=complete['stages'][name];require(stage['updates']==300,'Wrong F/A training horizon.')
        directory=(ROOT/PINS[name]['path']).parent
        for relative,sha in stage['artifact_sha256'].items():
            require(hash_file(directory/relative)==sha,'Specialist training provenance changed: '+relative)
        with training.old.isolated_rng():
            model,payload=training.old.load_specialist(ROOT/PINS[name]['path'],cfg,name,'validation_best',base,'cpu')
        require(payload['selected_update']==PINS[name]['selected_update'],'Wrong selected specialist update.')
        models[name]=model
    gp=torch.load(ROOT/PINS['generalist']['path'],map_location='cpu',weights_only=True)
    require(gp['selected_update']==280 and gp['architecture']==ARCHITECTURE,'Wrong selected G/architecture.')
    require(gp['training_stats']['optimizer_updates']==400,'Wrong G training horizon.')
    for name,model in models.items():
        model.to(device).eval().requires_grad_(False)
        require((model.observation_dim,model.action_dim,model.hidden_dim)==(67,7,128),'Wrong expert architecture.')
        require(state_hash(model)==PINS[name]['state_sha256'],'Wrong Strategic expert tensor state.')
    return SimpleNamespace(experts=models,base=base,g_info=info,device=device,
                           identity={name:state_hash(model) for name,model in models.items()})


def guard_experts(inputs):
    for name,model in inputs.experts.items():
        require(not model.training and all(not p.requires_grad for p in model.parameters()),'Experts must remain frozen/eval.')
        require(state_hash(model)==inputs.identity[name]==PINS[name]['state_sha256'],'Expert weights or buffers changed.')


def rounded_lots(action,inventory):
    """Diagnostic replica of native targets; never used to alter submitted action."""
    x=np.asarray(action);require(x.shape==(7,) and np.isfinite(x).all() and (x>=0).all() and abs(x.sum()-1)<1e-6,'Invalid action.')
    require(inventory>=0 and int(inventory)==inventory,'Native inventory must be integer lots.')
    available=int(inventory);out=[]
    for value in x:
        n=min(int(np.round(value*inventory)),available);available-=n;out.append(n)
    out[-1]+=available
    return out


def validate_actions(actions):
    require(actions.ndim==2 and actions.shape[1]==7 and torch.isfinite(actions).all()
        and (actions>=0).all() and torch.allclose(actions.sum(-1),torch.ones(len(actions),device=actions.device),atol=1e-6,rtol=0),
        'Invalid fused native simplex action.')


def normalizer_from_statistics(stats,device='cpu'):
    require(stats.get('count',0)>=2 and stats.get('signs')==[1.,1.,1.] and stats.get('ddof')==0
        and stats.get('std_floor')==STD_FLOOR,'Invalid normalizer statistical contract.')
    mean=np.asarray(stats['mean'],dtype=float);raw=np.asarray(stats['population_std'],dtype=float)
    std=np.asarray(stats['effective_std'],dtype=float)
    require(mean.shape==raw.shape==std.shape==(3,) and np.isfinite([mean,raw,std]).all()
        and (raw>=0).all() and np.array_equal(std,np.maximum(raw,STD_FLOOR)),'Invalid normalization moments.')
    normal=backend()[0].SignalNormalizer().to(device)
    normal.mean.copy_(torch.tensor(mean,dtype=torch.float32,device=device))
    normal.std.copy_(torch.tensor(std,dtype=torch.float32,device=device))
    normal.count.fill_(int(stats['count']));normal.eval().requires_grad_(False)
    return normal


class R1Policy:
    """Observation-only inference wrapper around unchanged native RegimeMoE."""
    def __init__(self,inputs,normalizer,parameters=DEFAULT_PARAMETERS):
        require(list(parameters)==DEFAULT_PARAMETERS,'Phase1 permits only the unselected native default Router.')
        self.inputs=inputs
        self.model=backend()[0].RegimeMoE(inputs.experts,normalizer).to(inputs.device).eval().requires_grad_(False)
        self.normalizer_hash=state_hash(normalizer)
        self.router_hash=state_hash(self.model.router)
        require(self.model.router.parameter_vector().tolist()==DEFAULT_PARAMETERS,'Native defaults changed.')

    def __call__(self,observations):
        require(state_hash(self.model.normalizer)==self.normalizer_hash,'Frozen R1 normalization changed.')
        require(state_hash(self.model.router)==self.router_hash,'Phase1 Router parameters changed.')
        x=torch.as_tensor(observations,dtype=torch.float32,device=self.inputs.device)
        require(x.ndim==2,'Pass batched native observations.')
        with torch.inference_mode():
            raw=extract_r1_total(x)
            action,details=self.model(x,raw,deterministic=True)
            details.update(raw_signals=raw,normalized_signals=self.model.normalizer(raw))
        validate_actions(action)
        return action,details

    def guard(self):
        guard_experts(self.inputs)
        require(state_hash(self.model.normalizer)==self.normalizer_hash and state_hash(self.model.router)==self.router_hash,
                'Frozen normalizer/default Router changed.')


def collect_jobs(pool,inputs,seeds,policy=None,trace=False):
    """Native complete episodes, per-slot state, no selection and no padding.

    policy=None means selected frozen G (calibration). Policy APIs receive only
    observations; worker direction/reward metadata never enters action inference.
    """
    require(len(seeds)==len(set(seeds)),'Duplicate episode seeds in a collection batch.')
    jobs=dict(enumerate(seeds))
    starts=pool.exchange('start',[(slot,'strategic',seed,None) for slot,seed in jobs.items()])
    require({r[0] for r in starts}==set(jobs),'Worker reset slots differ.')
    active={slot:(obs,raw,info) for slot,obs,raw,info in starts}
    data={slot:dict(obs=[],signals=[],actions=[],times=[],inventory=[],rewards=[],traces=[]) for slot in jobs}
    final={}
    for _ in range(10):
        if not active:break
        slots=sorted(active);x=np.stack([active[i][0] for i in slots]);raw=extract_r1_total(x)
        for k,slot in enumerate(slots):
            require(np.array_equal(raw[k],active[slot][1]),'R0 or wrong-slot signal supplied to R1 collector.')
            require(active[slot][2]['volume']>0,'Terminal state included in calibration/inference.')
        if policy is None:
            with torch.inference_mode():
                actions=inputs.experts['generalist'].sample(torch.as_tensor(x,dtype=torch.float32,device=inputs.device),True)[0]
            details=None
        else:actions,details=policy(x)
        validate_actions(actions);actions=actions.detach().cpu().numpy()
        requests=[]
        for k,slot in enumerate(slots):
            item=data[slot];info=active[slot][2]
            item['obs'].append(x[k].copy());item['signals'].append(raw[k].copy());item['actions'].append(actions[k].copy())
            item['times'].append(float(info['time']));item['inventory'].append(float(info['volume']))
            if trace:
                row=dict(seed=jobs[slot],decision=len(item['times'])-1,time=float(info['time']),inventory=float(info['volume']),
                    raw_signals=raw[k].tolist(),action=actions[k].tolist(),rounded_target_lots=rounded_lots(actions[k],info['volume']))
                if details is not None:
                    row.update({key:details[key][k].cpu().tolist() for key in
                        ['normalized_signals','favorable_membership','adverse_membership','evidence','weights','expert_actions']})
                item['traces'].append(row)
            requests.append((slot,actions[k]))
        next_active={}
        for slot,obs,reward,done,raw,info in pool.exchange('step',requests):
            data[slot]['rewards'].append(float(reward))
            if done:final[slot]=info
            else:next_active[slot]=(obs,raw,info)
        active=next_active
    require(not active and len(final)==len(jobs),'Incomplete native episodes or invalid decision horizon.')
    episodes=[];arrays={key:[] for key in ['observations','signals','seeds','times','inventory']};traces=[]
    for slot,seed in jobs.items():
        item=data[slot];info=final[slot];n=len(item['times'])
        require(info['volume']==0 and np.isclose(sum(item['rewards']),info['reward'],atol=1e-6),'Native reward/inventory mismatch.')
        episodes.append(dict(seed=seed,steps=n,completion_time=float(info['time']),remaining_inventory=float(info['volume']),
            reward=float(info['reward']),passive_fill_share=float(info['passive_fill_rate']),
            native_direction_for_diagnostics_only=str(info['strategic_direction']),
            mean_action=np.mean(item['actions'],axis=0).tolist()))
        arrays['observations'].extend(item['obs']);arrays['signals'].extend(item['signals']);arrays['seeds'].extend([seed]*n)
        arrays['times'].extend(item['times']);arrays['inventory'].extend(item['inventory']);traces.extend(item['traces'])
    guard_experts(inputs)
    if policy is not None:policy.guard()
    return {k:np.asarray(v,dtype=np.int64 if k=='seeds' else np.float32) for k,v in arrays.items()},episodes,traces


def calibration_record(output,inputs,config,manifest,stats):
    return dict(kind='r1_total_normalizer',schema=SCHEMA_ID,format_version=1,signal_schema=signal_schema(),
        architecture=ARCHITECTURE,market=MARKET,statistics=stats,
        state_dict={k:v.detach().cpu().clone() for k,v in normalizer_from_statistics(stats).state_dict().items()},
        population=dict(role='training_side_calibration',policy='frozen_selected_generalist',
            policy_pin=copy.deepcopy(PINS['generalist']),deterministic=True,forced_direction=None,
            selection='All manifest episodes and every valid observed pre-termination decision; no direction/reward selection.',
            original_G400_moments_reconstructed=False),
        calibration_config=copy.deepcopy(config),config_sha256=fingerprint(config),
        seed_manifest=copy.deepcopy(manifest),manifest_sha256=hash_file(Path(output)/'calibration_seed_manifest.json'),
        source_sha256=config['source_sha256'],calibration_statistics_sha256=hash_file(Path(output)/'calibration_statistics.json'),
        calibration_data_manifest_sha256=hash_file(Path(output)/'calibration_data_manifest.json'))


def validate_normalizer_record(record,config,manifest,statistics):
    """Semantic validation independent of tensor shape or caller-provided labels."""
    require(record.get('kind')=='r1_total_normalizer' and record.get('schema')==SCHEMA_ID and record.get('format_version')==1,'R0/unknown normalizer rejected.')
    validate_schema(record.get('signal_schema'))
    require(record.get('architecture')==ARCHITECTURE and record.get('market')==MARKET,'Wrong normalizer architecture/market.')
    require(record.get('calibration_config')==config and record.get('config_sha256')==fingerprint(config),'Calibration configuration mismatch.')
    require(config.get('schema')==SCHEMA_ID and config.get('market')==MARKET and config.get('policy_pin')==PINS['generalist'],
            'Wrong calibration policy or native configuration.')
    require(config.get('episodes')==1024 and config.get('deterministic') is True
        and config.get('selection')=='all_predeclared_natural_episodes'
        and config.get('direction_filter') is None and config.get('reward_filter') is None
        and config.get('signs')==[1.,1.,1.] and config.get('std_floor')==STD_FLOOR and config.get('ddof')==0,
        'Unapproved calibration protocol or filtering.')
    require(isinstance(manifest.get('seed_start'),int) and manifest.get('capacity')==10000,
        'Missing calibration seed extent.')
    blocks=config.get('seed_blocks',{})
    require(blocks.get('training_side_calibration')==dict(start=manifest['seed_start'],capacity=10000)
        and 'functional_verification' in blocks,'Calibration reservation does not match configuration.')
    expected_blocks=seed_blocks(manifest['seed_start'],blocks['functional_verification']['start'])
    require(blocks==expected_blocks and manifest.get('global_history')=='unverified'
        and manifest.get('no_audit_validation_or_test_reuse') is True,'Invalid seed-role/provenance contract.')
    require(record.get('seed_manifest')==manifest and manifest.get('role')=='training_side_calibration'
        and manifest.get('selection')=='all_predeclared_natural_episodes' and manifest.get('episodes')==config.get('episodes')
        and manifest.get('seeds')==list(range(manifest['seed_start'],manifest['seed_start']+config['episodes'])),
        'Missing, filtered or incompatible calibration seed provenance.')
    require(record.get('statistics')==statistics,'Calibration statistics mismatch.')
    require(statistics.get('episodes')==config['episodes'] and statistics.get('count',0)>=config['episodes'],
        'Invalid calibration counts.')
    population=record.get('population',{})
    require(population.get('role')=='training_side_calibration' and population.get('policy')=='frozen_selected_generalist'
        and population.get('policy_pin')==PINS['generalist'] and population.get('deterministic') is True
        and population.get('forced_direction') is None and population.get('original_G400_moments_reconstructed') is False,
        'Invalid normalization source population.')
    expected=normalizer_from_statistics(statistics).state_dict()
    actual=record.get('state_dict',{})
    require(set(actual)==set(expected) and all(torch.equal(actual[k].cpu(),expected[k]) for k in expected),
            'R0/wrong normalizer buffers; statistics do not match serialized state.')
    require(record.get('source_sha256')==config.get('source_sha256'),'Missing normalization source hashes.')
    verify_frozen_sources(record['source_sha256'], set(source_identity()) - {'regimemoe/common/paths.py'})


def load_normalizer(output,inputs):
    output=Path(output);seal=read_json(output/'calibration_complete.json')
    require(seal.get('kind')=='r1_total_calibration_complete' and seal.get('schema')==SCHEMA_ID,'Missing R1 calibration seal.')
    required={'calibration_config.json','calibration_seed_manifest.json','calibration_statistics.json',
        'calibration_data_manifest.json','r1_normalizer.pt','r1_signal_schema.json','seed_provenance.json'}
    require(required<=set(seal.get('artifact_sha256',{})),'Calibration seal missing required provenance files.')
    for relative,sha in seal['artifact_sha256'].items():
        path=output/relative
        require(path.resolve().is_relative_to(output.resolve()),'Calibration path escapes owner.')
        require(hash_file(path)==sha,'Immutable calibration artifact changed: '+relative)
    validate_schema(read_json(output/'r1_signal_schema.json'))
    audit=read_json(output/'seed_provenance.json')
    training.audit_tools.require_clean_audit(audit)
    config=read_json(output/'calibration_config.json');manifest=read_json(output/'calibration_seed_manifest.json')
    stats=read_json(output/'calibration_statistics.json')
    require(set(audit.get('candidates',{}))==set(config.get('seed_blocks',{})),'Seed audit does not cover calibration configuration.')
    for name,block in config['seed_blocks'].items():
        audited=audit['candidates'][name]
        require(audited['seed_start']==block['start'] and audited['seed_end']==block['start']+block['capacity']-1,
            'Seed preflight extent mismatch.')
    record=torch.load(output/'r1_normalizer.pt',map_location='cpu',weights_only=True)
    validate_normalizer_record(record,config,manifest,stats)
    for field,relative in [('manifest_sha256','calibration_seed_manifest.json'),('calibration_statistics_sha256','calibration_statistics.json'),
                           ('calibration_data_manifest_sha256','calibration_data_manifest.json')]:
        require(record.get(field)==hash_file(output/relative),'Normalizer provenance hash mismatch: '+field)
    guard_experts(inputs)
    normal=normalizer_from_statistics(stats,inputs.device)
    return normal,record


def router_record(output,inputs,normalizer):
    return dict(kind='strategic_r1_total_initial_router',schema=SCHEMA_ID,format_version=1,
        status='default_unoptimized_phase1',bo_optimized=False,final_selected=False,final_evaluated=False,
        signal_schema=signal_schema(),market=MARKET,architecture=ARCHITECTURE,expert_order=list(EXPERT_ORDER),
        experts=copy.deepcopy(PINS),normalizer_sha256=hash_file(Path(output)/'r1_normalizer.pt'),
        calibration_complete_sha256=hash_file(Path(output)/'calibration_complete.json'),
        normalizer_state_sha256=state_hash(normalizer),parameters=DEFAULT_PARAMETERS.copy(),
        parameter_constraints=dict(beta='finite',theta='strictly_positive',tau='strictly_positive',shape=9),
        aggregation='Native RegimeMoE convex fusion of deterministic actions in F,G,A order; native RLAgent lot rounding.',
        source_sha256=read_json(Path(output)/'calibration_config.json')['source_sha256'])


def validate_router_record(record,output,inputs,normalizer):
    require(record.get('kind')=='strategic_r1_total_initial_router' and record.get('schema')==SCHEMA_ID
        and record.get('format_version')==1,'R0/unknown Router rejected.')
    validate_schema(record.get('signal_schema'))
    require(record.get('market')==MARKET and record.get('architecture')==ARCHITECTURE,'Wrong Router market/architecture.')
    require(record.get('expert_order')==list(EXPERT_ORDER) and record.get('experts')==PINS,'Wrong expert order/checkpoint hashes.')
    require(record.get('status')=='default_unoptimized_phase1' and record.get('bo_optimized') is False
        and record.get('final_selected') is False and record.get('final_evaluated') is False,'Wrong Phase1 status.')
    require(record.get('parameters')==DEFAULT_PARAMETERS,'Malformed or nondefault Phase1 Router parameters.')
    require(record.get('parameter_constraints')==dict(beta='finite',theta='strictly_positive',tau='strictly_positive',shape=9),
        'Missing Router parameter constraints.')
    require(record.get('aggregation')=='Native RegimeMoE convex fusion of deterministic actions in F,G,A order; native RLAgent lot rounding.',
        'Wrong action aggregation semantics.')
    require(record.get('normalizer_sha256')==hash_file(Path(output)/'r1_normalizer.pt')
        and record.get('calibration_complete_sha256')==hash_file(Path(output)/'calibration_complete.json')
        and record.get('normalizer_state_sha256')==state_hash(normalizer),'Wrong normalizer/calibration provenance.')
    source = read_json(Path(output)/'calibration_config.json')['source_sha256']
    require(record.get('source_sha256')==source,'Router and calibration provenance differ.')
    verify_frozen_sources(source, set(source_identity()) - {'regimemoe/common/paths.py'})
    guard_experts(inputs)


def load_router(output,inputs=None,device='cpu'):
    inputs=load_experts(device) if inputs is None else inputs
    normal,calibration=load_normalizer(output,inputs)
    record=torch.load(Path(output)/'r1_router_initial.pt',map_location='cpu',weights_only=True)
    validate_router_record(record,output,inputs,normal)
    return R1Policy(inputs,normal),record
