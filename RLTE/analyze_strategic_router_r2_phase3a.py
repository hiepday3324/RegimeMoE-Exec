"""Independent offline Phase3A audit. No project imports, networks or simulation.

Reads sealed JSON/CSV and CPU tensors with weights_only=True. Router equations
are checked algebraically on saved signals; no expert inference or GP fitting.
Only a fresh analysis output may be written. Existing research is read-only.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr, kendalltau

ROOT = Path(__file__).resolve().parent
DEFAULT_OWNER = ROOT/'regime_market_runs/strategic20_R2_total_BO96'
DEFAULT_OUTPUT = ROOT/'regime_market_runs/strategic20_R2_phase3a_evaluation_v2'
EXPERTS = ('favorable','generalist','adverse')
FEATURES = ('total_mof','short_term_price_drift','cumulative_price_change')
PARAMETERS = ['b_F','b_A','u_F1','u_F2','u_F3','u_A1','u_A2','u_A3','T']
EP_FIELDS = ('seed','market','reward','native_direction','steps','completion_time','remaining_inventory',
    'passive_fill_share','action_market_mean','action_limit_mean','action_inactive_mean','wF_mean','wG_mean','wA_mean')
DEC_FIELDS = ('seed','time','native_direction','inventory_before','inventory_after','step_reward','raw_signals',
    'normalized_signals','weights','scores','logits','action','generalist_action','target_lots','G_target_lots')
ARTIFACTS = ('episode_csv','decisions_csv','routing_trace','routing_diagnostics','attempt_proposal')
MANIFEST_ROLES = {'validation_seed_manifest.json':'bo_validation','confirmation_seed_manifest.json':'bo_confirmation',
                  'final_test_reservation.json':'final_test_reserved'}
CHECKS = []
INPUT_HASHES = {}


def require(condition, message):
    if not condition:raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read_json(path):
    path=Path(path); INPUT_HASHES[str(path.resolve())]=sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def sealed(path):
    obj=read_json(path); body={k:v for k,v in obj.items() if k!='payload_sha256'}
    require(obj.get('payload_sha256')==fingerprint(body),'Sealed checksum mismatch: '+str(path))
    return body


def check(name,function):
    try:value=function()
    except Exception as error:
        CHECKS.append(dict(check=name,status='FAIL',error=str(error))); raise
    CHECKS.append(dict(check=name,status='PASS'));return value


def protect(path):
    path=Path(path)
    files=path.rglob('*') if path.is_dir() else [path]
    for file in files:
        if file.is_file() and file.name not in ('.run.lock','run.lock'):INPUT_HASHES[str(file.resolve())]=sha(file)


def unchanged():
    bad=[name for name,digest in INPUT_HASHES.items() if not Path(name).is_file() or sha(name)!=digest]
    require(not bad,'Protected inputs changed: '+repr(bad))


def inside(owner,relative):
    file=(Path(owner)/relative).resolve(); require(file.is_relative_to(Path(owner).resolve()),'Artifact escapes owner.')
    return file


def tensor_hash(state):
    digest=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        require(isinstance(tensor,torch.Tensor) and torch.isfinite(tensor).all(),'Invalid checkpoint tensor: '+name)
        array=np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(name.encode());digest.update(str(array.shape).encode());digest.update(str(array.dtype).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def read_tensor(path):
    INPUT_HASHES[str(Path(path).resolve())]=sha(path)
    return torch.load(path,map_location='cpu',weights_only=True)


def numbers_close(a,b,label,atol=5e-6,rtol=1e-5):
    aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float)
    require(aa.shape==bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all()
        and np.allclose(aa,bb,atol=atol,rtol=rtol),'Numeric mismatch: '+label)


def parse_csv(path,seeds=None,decisions=False):
    INPUT_HASHES[str(Path(path).resolve())]=sha(path)
    fields=DEC_FIELDS if decisions else EP_FIELDS
    with Path(path).open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream);require(reader.fieldnames==list(fields),'CSV schema mismatch: '+str(path));rows=[]
        for raw in reader:
            require(None not in raw and all(v is not None for v in raw.values()),'Truncated CSV.')
            row={k:json.loads(raw[k]) if decisions and k in DEC_FIELDS[6:] else raw[k] if k in ('market','native_direction')
                else int(raw[k]) if k in ('seed','steps') else float(raw[k]) for k in fields}
            rows.append(row)
    if decisions:return rows
    require(len(rows)==len(seeds) and len({r['seed'] for r in rows})==len(seeds),'Duplicate/missing episode seeds.')
    by_seed={r['seed']:r for r in rows};require(set(by_seed)==set(seeds),'Wrong episode population.')
    rows=[by_seed[s] for s in seeds]
    for row in rows:
        require(row['market']=='strategic' and row['native_direction'] in ('buy','sell'),'Wrong market/direction.')
        require(all(math.isfinite(row[k]) for k in fields if k not in ('seed','market','native_direction')),'Nonfinite episode.')
        require(row['remaining_inventory']==0 and 1<=row['steps']<=10 and 0<=row['completion_time']<=150,'Incomplete episode.')
        require(0<=row['passive_fill_share']<=1,'Invalid passive fill share.')
        for keys in (('action_market_mean','action_limit_mean','action_inactive_mean'),('wF_mean','wG_mean','wA_mean')):
            require(all(0<=row[k]<=1+1e-6 for k in keys) and abs(sum(row[k] for k in keys)-1)<1e-6,'Invalid saved simplex.')
    return rows


def legacy_summary(rows):
    def part(group):
        if not group:return dict(episodes=0,mean_reward=None,std_reward=None)
        reward=np.array([r['reward'] for r in group]);completion=np.array([r['completion_time'] for r in group])
        return dict(episodes=len(group),mean_reward=float(reward.mean()),std_reward=float(reward.std(ddof=1)) if len(group)>1 else 0.,
            mean_completion_time=float(completion.mean()),completion_time_quantiles=np.quantile(completion,[0,.25,.5,.75,1]).tolist(),
            passive_fill_share=float(np.mean([r['passive_fill_share'] for r in group])),
            mean_action_allocations={k:float(np.mean([r[k] for r in group])) for k in ('action_market_mean','action_limit_mean','action_inactive_mean')})
    result=part(rows);result['standard_error']=result['std_reward']/math.sqrt(len(rows))
    result['direction_subsets']={d:part([r for r in rows if r['native_direction']==d]) for d in ('buy','sell')}
    return result


def pure_source_reducers():
    """Compile only the two pure reducers to check every persisted field exactly.

    No imports or other module statements execute. Independent algebra, pairing,
    tensor and reward checks below do not rely on those reducers.
    """
    source=(ROOT/'strategic_router_r2.py').read_text(encoding='utf-8'); tree=ast.parse(source)
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('distribution','routing_diagnostics')]
    require(len(nodes)==2,'Expected pure reducer source contracts.')
    namespace=dict(np=np,math=math,EXPERT_ORDER=EXPERTS,r=SimpleNamespace(FEATURE_NAMES=FEATURES))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<verified pure stored-data reducers>','exec'),namespace)
    return namespace['routing_diagnostics']


def rounded(action,inventory):
    a=np.asarray(action,dtype=np.float32); require(a.shape==(7,) and np.isfinite(a).all() and (a>=0).all() and abs(a.sum()-1)<1e-6,'Invalid action.')
    remaining=int(inventory);out=[]
    for value in a:
        lots=min(int(np.round(value*inventory)),remaining);out.append(lots);remaining-=lots
    out[-1]+=remaining;return out


def algebra(z,p,r1=False):
    p=np.asarray(p,dtype=float)
    if r1:
        alpha=np.exp(p[:3]-max(p[:3]));alpha/=alpha.sum()
        f=np.exp(-np.logaddexp(0.,-(z-p[3:6])/p[6:]));a=np.exp(-np.logaddexp(0.,-(-z-p[3:6])/p[6:]))
        ef=f@alpha;ea=a@alpha;eg=1-np.abs(ef-ea);e=np.stack((ef,eg,ea),-1)
        return e/e.sum(-1,keepdims=True),None,None
    scores=np.stack((p[0]+z@p[2:5],np.zeros(len(z)),p[1]+z@p[5:8]),-1);logits=scores/p[8]
    exponential=np.exp(logits-logits.max(-1,keepdims=True));return exponential/exponential.sum(-1,keepdims=True),scores,logits


def verify_decisions(rows,episodes,ev,cfg):
    ep={r['seed']:r for r in episodes};groups={s:[] for s in ep};seen=set()
    raw=np.array([r['raw_signals'] for r in rows]);z=np.array([r['normalized_signals'] for r in rows]);w=np.array([r['weights'] for r in rows])
    require(len(rows)>0 and raw.shape==z.shape==w.shape==(len(rows),3),'Wrong decision dimensions.')
    require(np.isfinite([raw,z,w]).all() and (np.abs(raw[:,0])<=1+1e-6).all(),'Invalid decision signals.')
    require((w>=0).all() and np.max(abs(w.sum(1)-1))<1e-6,'Invalid weights.')
    normal=cfg['frozen_normalizer'];numbers_close(z,(raw-normal['mean'])/normal['std'],'frozen normalization')
    if ev['policy']=='G':expected=np.tile([0.,1.,0.],(len(rows),1));scores=logits=None
    else:expected,scores,logits=algebra(z,ev['applied_parameters'],ev['policy']=='R1_optimized')
    numbers_close(w,expected,'independent routing algebra')
    if scores is None:require(all(r['scores'] is None and r['logits'] is None for r in rows),'Invented control scores.')
    else:
        numbers_close([r['scores'] for r in rows],scores,'scores',atol=1e-6,rtol=1e-8)
        numbers_close([r['logits'] for r in rows],logits,'logits',atol=1e-6,rtol=1e-8)
        require((scores[:,1]==0).all(),'G reference logit not zero.')
    for row in rows:
        seed=row['seed'];key=(seed,row['time'])
        require(seed in ep and key not in seen and row['native_direction']==ep[seed]['native_direction'],'Duplicate/wrong decision seed/direction.')
        require(all(math.isfinite(row[k]) for k in ('time','inventory_before','inventory_after','step_reward')),'Nonfinite decision scalar.')
        inv=row['inventory_before'];after=row['inventory_after']
        require(0<inv<=20 and inv==int(inv) and 0<=after<=inv and after==int(after),'Invalid inventory path.')
        require(rounded(row['action'],inv)==row['target_lots'] and rounded(row['generalist_action'],inv)==row['G_target_lots'],'Native target replica mismatch.')
        if row['time']==0:require(row['raw_signals'][2]==0.,'C0 raw mismatch.')
        groups[seed].append(row);seen.add(key)
    for seed,group in groups.items():
        group.sort(key=lambda r:r['time']);episode=ep[seed]
        require([r['time'] for r in group]==[15.*i for i in range(episode['steps'])],'Incomplete decision sequence.')
        require(group[0]['inventory_before']==20 and group[-1]['inventory_after']==0,'Incomplete inventory evidence.')
        require(all(a['inventory_after']==b['inventory_before'] for a,b in zip(group,group[1:])),'Broken inventory linkage.')
        require(math.isclose(sum(r['step_reward'] for r in group),episode['reward'],abs_tol=1e-8,rel_tol=0),'Step/terminal reward mismatch.')
        numbers_close(np.mean([r['weights'] for r in group],0),[episode[k] for k in ('wF_mean','wG_mean','wA_mean')],'episode weights')
        actions=np.array([r['action'] for r in group],dtype=np.float32)
        numbers_close([actions[:,0].mean(),actions[:,1:6].sum(1).mean(),actions[:,6].mean()],
            [episode[k] for k in ('action_market_mean','action_limit_mean','action_inactive_mean')],'episode allocations')
    return groups


def verify_evaluation(owner,file,cfg,seeds,expected,reducer):
    record=sealed(file)
    for key,value in expected.items():require(record.get(key)==value,'Result descriptor mismatch: '+str(file)+' '+key)
    require(record['config_sha256']==fingerprint(cfg) and record['frozen_identity']==cfg['frozen_identity'] and record['r1_reference']==cfg['r1_reference'],'Result frozen provenance mismatch.')
    for field in ARTIFACTS:
        path=inside(owner,record[field]);require(sha(path)==record[field+'_sha256'],'Artifact hash mismatch: '+str(path));INPUT_HASHES[str(path)]=sha(path)
    spec=sealed(inside(owner,record['attempt_proposal']));require(spec==record['attempt_spec'],'Attempt specification mismatch.')
    require(spec['config_sha256']==record['config_sha256'] and spec['frozen_identity']==record['frozen_identity'] and spec['r1_reference']==record['r1_reference'],'Attempt identity mismatch.')
    for key,value in spec['descriptor'].items():require(record.get(key)==value,'Attempt descriptor mismatch.')
    ev=record['evaluation'];require(ev==spec['evaluation'],'Attempt parameters mismatch.')
    if ev['policy'] in ('R2_candidate','R2_neutral'):
        p=np.array(ev['requested_parameters']);require(p.shape==(9,) and np.isfinite(p).all() and (p>=cfg['parameter_spec']['lower']).all() and (p<=cfg['parameter_spec']['upper']).all(),'Invalid parameter bounds.')
        require(p.astype(np.float32).astype(float).tolist()==ev['applied_parameters'] and ev['schema']==cfg['schema'],'Wrong applied R2 parameters.')
        if ev['policy']=='R2_neutral':require(ev['requested_parameters']==cfg['parameter_spec']['neutral'],'Wrong neutral control.')
    elif ev['policy']=='G':require(ev==dict(policy='G',schema='frozen_selected_generalist',requested_parameters=None,applied_parameters=None),'Wrong G control.')
    elif ev['policy']=='R1_optimized':require({k:ev[k] for k in ('requested_parameters','applied_parameters')}==cfg['r1_reference_parameters'],'Wrong R1 control.')
    else:raise ValueError('Unknown policy type.')
    episodes=parse_csv(inside(owner,record['episode_csv']),seeds)
    require(record['summary']==legacy_summary(episodes) and record['native_execution_errors']==[],'Native reward summary mismatch/failure.')
    decisions=parse_csv(inside(owner,record['decisions_csv']),decisions=True);verify_decisions(decisions,episodes,ev,cfg)
    diag=read_json(inside(owner,record['routing_diagnostics']));require(diag==reducer(decisions,cfg),'Saved aggregate diagnostics do not reproduce.')
    trace=read_json(inside(owner,record['routing_trace']));prefix=seeds[:cfg['trace_episodes_per_evaluation']]
    require(trace['predeclared_seeds']==prefix,'Wrong trace population.');details={(r['seed'],r['time']):r for r in decisions if r['seed'] in prefix}
    require(len(trace['decisions'])==len(details) and {(r['seed'],r['time']) for r in trace['decisions']}==set(details),'Trace coverage mismatch.')
    for entry in trace['decisions']:
        require({k:entry[k] for k in DEC_FIELDS}==details[(entry['seed'],entry['time'])],'Trace/full decision mismatch.')
        if entry['trace_expert_actions'] is None:require(ev['policy']=='G','Missing fused expert trace.')
        else:
            expert=np.array(entry['trace_expert_actions'],dtype=np.float32);require(expert.shape==(3,7) and np.isfinite(expert).all() and (expert>=0).all(),'Invalid trace expert actions.')
            numbers_close(expert.sum(1),np.ones(3),'expert simplex',atol=1e-6,rtol=0)
            numbers_close(entry['action'],(np.array(entry['weights'],dtype=np.float32)[:,None]*expert).sum(0),'native F,G,A continuous fusion')
            numbers_close(entry['generalist_action'],expert[1],'same-state G action',atol=1e-7,rtol=0)
    return dict(record=record,episodes=episodes,decisions=decisions,diagnostics=diag,trace=trace)


def verify_inputs(cfg):
    for relative,digest in cfg['source_sha256'].items():
        require(sha(ROOT/relative)==digest,'Pinned source changed: '+relative);protect(ROOT/relative)
    identity=cfg['frozen_identity'];arch=cfg['architecture'];states={};payloads={}
    expected_shapes={'action_std':(6,),'actor_mean.0.weight':(128,67),'actor_mean.0.bias':(128,),
        'actor_mean.2.weight':(128,128),'actor_mean.2.bias':(128,),'actor_mean.4.weight':(6,128),'actor_mean.4.bias':(6,),
        'critic.0.weight':(128,67),'critic.0.bias':(128,),'critic.2.weight':(128,128),'critic.2.bias':(128,),
        'critic.4.weight':(1,128),'critic.4.bias':(1,)}
    for expert,pin in identity['experts'].items():
        file=ROOT/pin['path'];require(sha(file)==pin['file_sha256'],'Expert file changed: '+expert);p=read_tensor(file);state=p['model_state_dict']
        require(p['selected_update']==pin['selected_update'] and p['training_complete'] is True and p['architecture']==arch,'Wrong selected expert.')
        require({k:tuple(v.shape) for k,v in state.items()}==expected_shapes and all(v.dtype==torch.float32 for v in state.values()),'Wrong architecture/dtype.')
        require(tensor_hash(state)==pin['state_sha256'],'Expert state/buffers changed.');states[expert]=tensor_hash(state);payloads[expert]=p
        require(p['training_config']['target_market']=='strategic' if expert=='generalist' else p['training_config']['market']=='strategic','Wrong training market.')
    g=payloads['generalist'];require(g['selection']=='validation_best' and g['training_config']['initialization_parent_checkpoint'] is None
        and g['training_stats']['optimizer_updates']==400 and g['expert_sha256']==states['generalist'],'Wrong scratch G lineage.')
    gowner=(ROOT/identity['experts']['generalist']['path']).parent.parent;gd=read_json(gowner/'complete.json')
    for rel,digest in gd['artifact_sha256'].items():require(sha(inside(gowner,rel))==digest,'G provenance artifact changed: '+rel);protect(gowner/rel)
    for expert in ('favorable','adverse'):
        p=payloads[expert];require(p['stage']==expert and p['selection']=='validation_best' and p['provenance']['parent_generalist_sha256']==states['generalist'],'Wrong F/A lineage.')
        require(p['model_state_sha256']==states[expert],'Wrong specialist state checksum.')
        directory=(ROOT/identity['experts'][expert]['path']).parent
        complete=read_json(directory.parent/'complete.json');require(complete['generalist_unchanged'] and complete['training_complete'],'F/A training incomplete.')
        for rel,digest in complete['stages'][expert]['artifact_sha256'].items():require(sha(inside(directory,rel))==digest,'F/A artifact changed: '+rel);protect(directory/rel)
    p1=Path(cfg['phase1_dir']);protect(p1);seal=read_json(p1/'calibration_complete.json')
    for rel,digest in seal['artifact_sha256'].items():require(sha(inside(p1,rel))==digest,'Calibration seal mismatch: '+rel)
    normal=read_tensor(p1/'r1_normalizer.pt');require(sha(p1/'r1_normalizer.pt')==identity['normalizer_file_sha256'],'Wrong normalizer file.')
    require(tensor_hash(normal['state_dict'])==identity['normalizer_state_sha256'],'Wrong frozen normalizer tensors.')
    state=normal['state_dict'];moments=dict(mean=state['mean'].tolist(),std=state['std'].tolist(),signs=state['signs'].tolist(),count=int(state['count']))
    require(moments==cfg['frozen_normalizer'] and normal['signal_schema']==cfg['signal_schema'] and moments['count']==7167,'Wrong normalizer source semantics.')
    cal=normal['calibration_config'];require(normal['config_sha256']==fingerprint(cal)==identity['calibration_config_sha256'] and cal['episodes']==1024
        and cal['direction_filter'] is None and cal['reward_filter'] is None and cal['selection']=='all_predeclared_natural_episodes','Invalid normalization population.')
    for key,file in [('calibration_complete_sha256','calibration_complete.json'),('calibration_manifest_sha256','calibration_seed_manifest.json'),('phase1_verification_sha256','verification_results.json')]:
        require(sha(p1/file)==identity[key],'Changed Phase1 identity: '+file)
    p2=Path(cfg['phase2_dir']);protect(p2);pin=cfg['r1_reference'];cp=read_tensor(p2/'selected_router.pt');meta=cp['metadata']
    require(sha(p2/'selected_router.pt')==pin['selected_checkpoint_sha256'] and sealed(p2/'run_config.json')['config_sha256']==pin['config_sha256']
        and sha(p2/'PHASE2_RESULTS.json')==pin['report_sha256'],'R1 reference hashes changed.')
    require(fingerprint(meta)==cp['metadata_sha256']==pin['metadata_sha256'] and meta['selected_bo_trial']==pin['selected_trial']
        and meta['frozen_identity']==identity,'R1 reference metadata mismatch.')
    actual=torch.cat([cp['router_state_dict'][k] for k in ('beta','theta','tau')]).tolist()
    require(actual==cfg['r1_reference_parameters']['applied_parameters']==meta['applied_parameters'],'Wrong R1 buffers.')
    return dict(expert_states=states,normalizer_state=identity['normalizer_state_sha256'],R1_reference_sha256=pin['selected_checkpoint_sha256'])


def verify(owner):
    owner=Path(owner).resolve();protect(owner);run=check('run_config_seal',lambda:sealed(owner/'run_config.json'));cfg=run['config']
    require(run['config_sha256']==fingerprint(cfg),'Configuration fingerprint mismatch.')
    def scientific():
        require((cfg['n_trials'],cfg['n_initial'],cfg['episodes_per_trial'],cfg['top_k'],cfg['confirmation_episodes'])==(96,16,256,5,512),'Not official BO96 population.')
        require(cfg['mode']=='research' and cfg['router_variant']=='gfa' and cfg['parameter_spec']['names']==PARAMETERS,'Wrong R2 scientific variant.')
        require(cfg['market']==dict(market='strategic',execution_direction='sell',num_lots=20,terminal_time=150,time_delta=15,drop_feature=None,
            forced_direction=None,observation_dim=67,action_dim=7,hidden_dim=128),'Wrong native market config.')
        require(cfg['signal_schema']['ordered_signal_names']==list(FEATURES) and cfg['expert_order']==list(EXPERTS)
            and [(f['observation_index'],f['multiplier']) for f in cfg['signal_schema']['features']]==[(63,1.),(66,10.),(3,10.)],'Wrong features/order/units.')
        require(cfg['final_test_run'] is False and cfg['normalizer_refitted'] is False and cfg['privileged_router_inputs']==[],'Wrong data/inference protocol.')
    check('scientific_protocol',scientific);frozen=check('sources_experts_calibration_R1_tensors_and_lineage',lambda:verify_inputs(cfg))
    seeds={}
    for name,role in MANIFEST_ROLES.items():
        m=read_json(owner/name);block=cfg['seed_blocks'][role]
        require(m['candidate_block']==block and m['role']==role and m['config_sha256']==fingerprint(cfg) and m['schema']==cfg['schema'],'Manifest identity mismatch.')
        if role=='final_test_reserved':require(m.get('executable') is False and 'seeds' not in m,'Final role is executable.')
        else:
            n=256 if role=='bo_validation' else 512;seeds[role]=list(range(block['start'],block['start']+n))
            require(m['seeds']==seeds[role] and len(set(m['seeds']))==n,'Wrong declared seeds.')
    blocks=list(cfg['seed_blocks'].values())
    require(all(a['start']+a['capacity']<=b['start'] or b['start']+b['capacity']<=a['start'] for i,a in enumerate(blocks) for b in blocks[i+1:]),'Role capacities overlap.')
    audit=read_json(owner/'seed_provenance.json')
    require(all(not v['overlaps'] for v in audit['candidates'].values()),'Recorded seed audit had collisions.')
    for role,block in cfg['seed_blocks'].items():require(audit['candidates'][role]['seed_start']==block['start'] and audit['candidates'][role]['seed_end']==block['start']+block['capacity']-1,'Audit capacity mismatch.')
    CHECKS.append(dict(check='seed_manifests_full_capacity_preflight_and_final_reservation',status='PASS'))
    reducer=pure_source_reducers();trials=[];previous=fingerprint(cfg);initial_rng=np.random.default_rng(cfg['bo_seed']+700000).bit_generator.state
    for index in range(96):
        data=check(f'validation_trial_{index:02d}',lambda index=index:verify_evaluation(owner,owner/'trials'/f'trial_{index:04d}'/'result.json',cfg,seeds['bo_validation'],
            dict(kind='r2_bo_validation_result',role='bo_validation',trial=index,previous_result_sha256=previous,manifest_sha256=sha(owner/'validation_seed_manifest.json')),reducer))
        record=data['record'];proposal=record['proposal']
        require(proposal==record['attempt_spec']['proposal'] and proposal['evaluation']==record['evaluation'],'Proposal identity mismatch.')
        require(proposal['bo_rng_before']==(trials[-1]['record']['proposal']['bo_rng_after'] if trials else initial_rng),'RNG chain mismatch.')
        require(proposal['origin']==('neutral_reference' if index==0 else 'uniform_initial' if index<16 else 'GP_expected_improvement'),'BO origin/budget mismatch.')
        if index==0:require(record['evaluation']['applied_parameters']==cfg['parameter_spec']['neutral'],'Wrong neutral trial0.')
        # Verify random candidate draws/hash/index without GP prediction/fit.
        rng=np.random.default_rng(0);rng.bit_generator.state=proposal['bo_rng_before'];p=np.array(record['evaluation']['requested_parameters'])
        low=np.array(cfg['parameter_spec']['lower']);span=np.array(cfg['parameter_spec']['upper'])-low
        if 0<index<16:require(np.array_equal(p,rng.uniform(low,low+span)),'Uniform proposal draw mismatch.')
        elif index>=16:
            candidates=rng.uniform(0.,1.,size=(cfg['bo_candidates'],9));gp=proposal['fitted_gp']
            require(fingerprint(candidates.tolist())==gp['candidate_set_sha256'],'Acquisition candidate-set hash mismatch.')
            numbers_close(p,low+candidates[gp['selected_candidate_index']]*span,'persisted acquisition candidate',atol=0,rtol=0)
            require(gp['rewards']==[v['record']['summary']['mean_reward'] for v in trials],'Foreign rewards entered GP.')
        require(rng.bit_generator.state==proposal['bo_rng_after'],'BO RNG state mismatch.')
        previous=fingerprint(record);trials.append(data)
        if (index+1)%16==0:print(f'[offline integrity] {index+1}/96 trial datasets verified',flush=True)
    require(len(list((owner/'trials').glob('trial_*/result.json')))==96,'Unexpected trial count.')
    snapshots=list((owner/'optimizer_state').glob('state_*.json'))
    for file in snapshots:
        state=sealed(file);n=state['completed_trials'];require(0<=n<=96 and file.name==f'state_{n:04d}.json','Invalid optimizer snapshot.')
        require(state==dict(kind='r2_optimizer_state',config_sha256=fingerprint(cfg),completed_trials=n,
            result_sha256=[fingerprint(v['record']) for v in trials[:n]],bo_rng_state=trials[n-1]['record']['proposal']['bo_rng_after'] if n else initial_rng),'Snapshot prefix mismatch.')
    CHECKS.append(dict(check='96_trial_ledger_RNG_candidate_draws_and_snapshots_no_GP_fit',status='PASS'))
    plan=sealed(owner/'confirmation_plan.json');top=sorted(trials,key=lambda v:(-v['record']['summary']['mean_reward'],v['record']['trial']))[:5]
    require(plan==dict(config_sha256=fingerprint(cfg),trials=[v['record']['trial'] for v in top],
        validation_result_sha256=[fingerprint(v['record']) for v in top],confirmation_manifest_sha256=sha(owner/'confirmation_seed_manifest.json')),'Wrong validation top5.')
    confirmation=[]
    for rank,trial in enumerate(plan['trials']):
        data=check(f'confirmation_rank_{rank}',lambda rank=rank,trial=trial:verify_evaluation(owner,owner/'confirmation'/f'rank_{rank:02d}'/'result.json',cfg,seeds['bo_confirmation'],
            dict(kind='r2_confirmation_result',role='bo_confirmation',rank=rank,trial=trial,manifest_sha256=sha(owner/'confirmation_seed_manifest.json')),reducer))
        require(data['record']['evaluation']==trials[trial]['record']['evaluation'],'Confirmation candidate changed.');confirmation.append(data)
    controls={}
    for label in ('G','R1_optimized','R2_neutral'):
        controls[label]=check('control_'+label,lambda label=label:verify_evaluation(owner,owner/'controls'/label/'result.json',cfg,seeds['bo_confirmation'],
            dict(kind='r2_confirmation_control',role='bo_confirmation',control=label,manifest_sha256=sha(owner/'confirmation_seed_manifest.json')),reducer))
    for data in confirmation+list(controls.values()):
        require([v['native_direction'] for v in data['episodes']]==[v['native_direction'] for v in controls['G']['episodes']],'Native direction differs for matched seeds.')
    CHECKS.append(dict(check='all8_confirmation_policies_exact_seed_and_direction_pairing',status='PASS'))
    chosen=min(confirmation,key=lambda v:(-v['record']['summary']['mean_reward'],v['record']['trial']));record=chosen['record'];trial=record['trial']
    payload=read_tensor(owner/'selected_router.pt');meta=payload['metadata']
    require(set(payload)=={'metadata','metadata_sha256','router_state_dict'} and fingerprint(meta)==payload['metadata_sha256'],'Selected checkpoint schema/hash mismatch.')
    expected=dict(kind='strategic_r2_selected_router',schema=cfg['schema'],format_version=1,router_variant='gfa',parameter_spec=cfg['parameter_spec'],
        signal_schema=cfg['signal_schema'],market=cfg['market'],architecture=cfg['architecture'],expert_order=list(EXPERTS),fusion=cfg['fusion'],
        frozen_identity=cfg['frozen_identity'],r1_reference=cfg['r1_reference'],frozen_normalizer=cfg['frozen_normalizer'],config_sha256=fingerprint(cfg),
        source_sha256=cfg['source_sha256'],selected_bo_trial=trial,evaluation=record['evaluation'],selection_method=cfg['selection_method'],
        confirmation_plan_sha256=fingerprint(plan),validation_result_sha256=fingerprint(trials[trial]['record']),confirmation_result_sha256=fingerprint(record),
        validation_summary=trials[trial]['record']['summary'],confirmation_summary=record['summary'],mode='research',bo_optimized=True,final_test_run=False,final_evaluated=False,normalizer_refitted=False)
    require(meta==expected,'Selected Router metadata/selection mismatch.')
    state=payload['router_state_dict'];require(set(state)=={'psi'} and state['psi'].dtype==torch.float32 and tuple(state['psi'].shape)==(9,)
        and state['psi'].tolist()==record['evaluation']['applied_parameters'],'Saved Router buffer mismatch.')
    report=sealed(owner/'PHASE3_R2_RESULTS.json');done=sealed(owner/'complete.json')
    require(report['selected_trial']==trial and report['selected_evaluation']==record['evaluation'] and report['confirmation_summary']==record['summary']
        and report['validation_summary']==trials[trial]['record']['summary'] and report['confirmation_controls']=={k:v['record']['summary'] for k,v in controls.items()},'Persisted report summary mismatch.')
    require(report['routing_diagnostics']=={**{k:v['diagnostics'] for k,v in controls.items()},'selected':chosen['diagnostics']},'Report routing evidence differs.')
    require(done==dict(kind='strategic_r2_phase3_complete',config_sha256=fingerprint(cfg),selected_trial=trial,selected_checkpoint_sha256=sha(owner/'selected_router.pt'),
        validation_results=[fingerprint(v['record']) for v in trials],confirmation_results=[fingerprint(v['record']) for v in confirmation],
        control_results={k:fingerprint(v['record']) for k,v in controls.items()},report_sha256=sha(owner/'PHASE3_R2_RESULTS.json'),
        report_markdown_sha256=sha(owner/'PHASE3_R2_RESULTS.md'),frozen_identity=cfg['frozen_identity'],r1_reference=cfg['r1_reference'],final_test_run=False),'Completion evidence mismatch.')
    CHECKS.append(dict(check='selected_checkpoint_all_buffers_metadata_official_winner_and_complete',status='PASS'))
    final=cfg['seed_blocks']['final_test_reserved'];uncommitted=[]
    for file in owner.rglob('episodes.csv'):
        with file.open(newline='',encoding='utf-8') as stream:
            for row in csv.DictReader(stream):require(not final['start']<=int(row['seed'])<final['start']+final['capacity'],'Final-test episode evidence found.')
    for file in owner.rglob('attempt_*/proposal.json'):
        if not (file.parent.parent/'result.json').exists():uncommitted.append(str(file.relative_to(owner)))
    csv_inventory=0
    for file in (ROOT/'regime_market_runs').rglob('*.csv'):
        if file.is_relative_to(DEFAULT_OUTPUT):continue
        with file.open(newline='',encoding='utf-8-sig') as stream:
            reader=csv.DictReader(stream);names=reader.fieldnames or []
            columns=[k for k in ('seed','episode_seed','test_seed','eval_seed','environment_seed') if k in names]
            if not columns:continue
            csv_inventory+=1
            for row in reader:
                for key in columns:
                    value=row.get(key,'')
                    try:number=float(value)
                    except (TypeError,ValueError):continue
                    if math.isfinite(number) and number.is_integer():require(not final['start']<=int(number)<final['start']+final['capacity'],'Final-block seed found in local CSV: '+str(file))
    CHECKS.append(dict(check='no_final_block_episode_seed_in_local_CSV_inventory',status='PASS',csv_files_scanned=csv_inventory,
        limitation='JSON/NPZ archives and unrecorded external runs are not exhaustively re-audited; global history remains unverified.'))
    check('protected_inputs_unchanged_after_verification',unchanged)
    return dict(owner=owner,cfg=cfg,trials=trials,confirmation=confirmation,controls=controls,chosen=chosen,meta=meta,report=report,
        plan=plan,frozen=frozen,seeds=seeds,snapshots=len(snapshots),uncommitted_attempts=uncommitted,seed_gaps=audit.get('coverage_gaps',[]),csv_inventory=csv_inventory)


def stat(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return dict(n=0)
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else None,median=float(np.median(x)),
        quantiles={str(q):float(v) for q,v in zip((0,.01,.05,.25,.5,.75,.95,.99,1),np.quantile(x,[0,.01,.05,.25,.5,.75,.95,.99,1]))})


def bootstrap(delta,seed,replicates=20000):
    delta=np.asarray(delta);rng=np.random.default_rng(seed);means=[]
    for first in range(0,replicates,128):
        count=min(128,replicates-first);means.extend(delta[rng.integers(len(delta),size=(count,len(delta)))].mean(1).tolist())
    return np.quantile(means,[.025,.975]).tolist()


def paired(candidate,reference,label,replicates=20000):
    a={r['seed']:r for r in candidate};b={r['seed']:r for r in reference};require(set(a)==set(b),'Paired population mismatch.');out={}
    for scope in ('ALL','BUY','SELL'):
        ids=[s for s in sorted(a) if scope=='ALL' or a[s]['native_direction']==scope.lower()]
        require(all(a[s]['native_direction']==b[s]['native_direction'] for s in ids),'Paired direction mismatch.')
        if not ids:out[scope]=dict(n=0);continue
        delta=np.array([a[s]['reward']-b[s]['reward'] for s in ids]);n=len(delta);seed=int(fingerprint(dict(base=20261104,label=label,scope=scope))[:16],16)
        tail=max(1,math.ceil(.05*n));ordered=np.argsort(delta,kind='stable')
        out[scope]=dict(**stat(delta),standard_error=float(delta.std(ddof=1)/math.sqrt(n)) if n>1 else None,ci95=bootstrap(delta,seed,replicates),
            win=float((delta>1e-12).mean()),loss=float((delta<-1e-12).mean()),tie=float((abs(delta)<=1e-12).mean()),
            worst5_mean=float(delta[ordered[:tail]].mean()),worst5_count=tail,worst5_seeds=[ids[i] for i in ordered[:tail]],
            bootstrap_seed=seed,bootstrap_replicates=replicates)
    return out


def auc(values,buy):
    values=np.asarray(values);buy=np.asarray(buy,dtype=bool);n1=int(buy.sum());n0=len(buy)-n1
    return None if n1==0 or n0==0 else float((rankdata(values)[buy].sum()-n1*(n1+1)/2)/(n1*n0))


def routing_stats(rows,episodes):
    out={}
    for scope in ('ALL','BUY','SELL'):
        group=[r for r in rows if scope=='ALL' or r['native_direction']==scope.lower()]
        if not group:out[scope]=dict(n=0);continue
        w=np.array([r['weights'] for r in group]);ids=sorted({r['seed'] for r in group});by_seed={s:[r for r in group if r['seed']==s] for s in ids}
        ep=np.array([np.mean([r['weights'] for r in by_seed[s]],0) for s in ids]);ent=-(w*np.log(np.maximum(w,1e-300))).sum(1)
        mask=w==w.max(1,keepdims=True);unique=mask.sum(1)==1;index=w.argmax(1)
        action=np.array([r['action'] for r in group]);g=np.array([r['generalist_action'] for r in group]);lots=np.array([r['target_lots'] for r in group]);glots=np.array([r['G_target_lots'] for r in group])
        lot_same=(lots==glots).all(1);l1=np.abs(action-g).sum(1)
        out[scope]=dict(episodes=len(ids),decisions=len(group),decision_mean=w.mean(0).tolist(),episode_mean=ep.mean(0).tolist(),
            weight_quantiles=np.quantile(w,[.01,.05,.25,.5,.75,.95,.99],axis=0).tolist(),argmax=[float((index==i).mean()) for i in range(3)],
            unique_max=[float(((index==i)&unique).mean()) for i in range(3)],ties=float((~unique).mean()),
            weight_ge_09=(w>=.9).mean(0).tolist(),entropy=stat(ent),lot_agreement=float(lot_same.mean()),L1_action=stat(l1),
            lot_L1=stat(abs(lots-glots).sum(1)),same_lots_nonzero_L1=float(((l1>1e-6)&lot_same).mean()),
            action_mean=action.mean(0).tolist(),G_same_state_action_mean=g.mean(0).tolist(),target_mean=lots.mean(0).tolist(),G_target_mean=glots.mean(0).tolist(),
            episode_lot_agreement=stat([np.mean([r['target_lots']==r['G_target_lots'] for r in by_seed[s]]) for s in ids]))
    return out


def analyze(context,replicates):
    cfg=context['cfg'];chosen=context['chosen'];models=dict(context['controls'],R2_optimized=chosen)
    performance=[];routing={};fusion_bins=[];per_time=[];execution=[]
    for name,data in models.items():
        routing[name]=routing_stats(data['decisions'],data['episodes'])
        for scope in ('ALL','BUY','SELL'):
            ep=[r for r in data['episodes'] if scope=='ALL' or r['native_direction']==scope.lower()]
            performance.append(dict(policy=name,scope=scope,**stat([r['reward'] for r in ep]),completion=stat([r['completion_time'] for r in ep]),
                passive_fill=stat([r['passive_fill_share'] for r in ep]),action_mean=[float(np.mean([r[k] for r in ep])) for k in ('action_market_mean','action_limit_mean','action_inactive_mean')],
                worst5_reward=float(np.mean(np.sort([r['reward'] for r in ep])[:max(1,math.ceil(.05*len(ep)))]))))
            ep_details=[]
            for episode in ep:
                decisions=sorted([r for r in data['decisions'] if r['seed']==episode['seed']],key=lambda r:r['time'])
                passive_lots=20*episode['passive_fill_share'];requested_market=sum(r['target_lots'][0] for r in decisions)
                lower_bound=max(0.,20-passive_lots-requested_market)
                if episode['completion_time']<150:require(lower_bound<1e-5,'Terminal-volume bound inconsistent with early completion.')
                ep_details.append(dict(seed=episode['seed'],deadline=episode['completion_time']==150,
                    last_inventory=decisions[-1]['inventory_before'],last_time=decisions[-1]['time'],
                    passive_lots=passive_lots,requested_market_lots=requested_market,forced_volume_lower_bound=lower_bound))
            execution.append(dict(policy=name,scope=scope,episodes=len(ep),deadline_fraction=float(np.mean([r['deadline'] for r in ep_details])),
                inventory_at_last_decision=stat([r['last_inventory'] for r in ep_details]),
                requested_market_lots=stat([r['requested_market_lots'] for r in ep_details]),
                passive_lots=stat([r['passive_lots'] for r in ep_details]),
                forced_volume_lower_bound=stat([r['forced_volume_lower_bound'] for r in ep_details]),
                forced_volume_lower_bound_share=float(np.mean([r['forced_volume_lower_bound']/20 for r in ep_details])),
                interpretation='Lower bound=max(0,20-total passive filled lots-sum(nonterminal market target lots)); requested market volume >= ordinary actual market fills. No exact forced volume inferred.'))
        for t in sorted({r['time'] for r in data['decisions']}):
            rr=[r for r in data['decisions'] if r['time']==t]
            per_time.append(dict(policy=name,time=t,**routing_stats(rr,data['episodes'])['ALL']))
        for scope in ('ALL','BUY','SELL'):
            rr=[r for r in data['decisions'] if scope=='ALL' or r['native_direction']==scope.lower()]
            for low,high in ((0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,.9),(.9,1.000001)):
                group=[r for r in rr if low<=r['weights'][0]+r['weights'][2]<high]
                if group:
                    fusion_bins.append(dict(policy=name,scope=scope,specialist_weight_interval=[low,min(high,1)],decisions=len(group),
                        episodes=len({r['seed'] for r in group}),L1_mean=float(np.mean([np.abs(np.array(r['action'])-r['generalist_action']).sum() for r in group])),
                        target_agreement=float(np.mean([r['target_lots']==r['G_target_lots'] for r in group]))))
    comparisons={label:paired(chosen['episodes'],context['controls'][label]['episodes'],'R2_minus_'+label,replicates) for label in context['controls']}
    auxiliary_R1_G=paired(context['controls']['R1_optimized']['episodes'],context['controls']['G']['episodes'],'R1_minus_G',replicates)
    # Reproduce persisted bootstrap exactly, independently, before fresh intervals.
    old_comparisons=context['report']['paired_confirmation_comparisons']
    for label in old_comparisons:
        by_seed={r['seed']:r for r in context['controls'][label]['episodes']}
        for scope,old in old_comparisons[label].items():
            delta=np.array([r['reward']-by_seed[r['seed']]['reward'] for r in chosen['episodes'] if scope=='ALL' or r['native_direction']==scope.lower()])
            numbers_close(old['ci95'],bootstrap(delta,old['bootstrap_seed'],old['bootstrap_replicates']),'persisted paired bootstrap',atol=0,rtol=0)
    CHECKS.append(dict(check='all9_persisted_paired_bootstrap_CIs_reproduced_from_CSV',status='PASS'))
    parameter_rows=[];p=np.array(chosen['record']['evaluation']['applied_parameters']);requested=chosen['record']['evaluation']['requested_parameters']
    lower=np.array(cfg['parameter_spec']['lower']);upper=np.array(cfg['parameter_spec']['upper']);effective=np.r_[p[:8]/p[8],1.]
    for i,name in enumerate(PARAMETERS):parameter_rows.append(dict(parameter=name,requested=requested[i],applied=float(p[i]),effective=float(effective[i]),
        lower=float(lower[i]),upper=float(upper[i]),fraction_to_nearest_boundary=float(min(p[i]-lower[i],upper[i]-p[i])/(upper[i]-lower[i]))))
    score_groups=[];signal_correlations=[];discrimination=[];contributions=[];rr=chosen['decisions']
    for scope in ('ALL','BUY','SELL'):
        group=[r for r in rr if scope=='ALL' or r['native_direction']==scope.lower()];z=np.array([r['normalized_signals'] for r in group]);scores=np.array([r['scores'] for r in group]);logits=np.array([r['logits'] for r in group])
        score_groups.append(dict(scope=scope,decisions=len(group),scores=[stat(scores[:,i]) for i in range(3)],logits=[stat(logits[:,i]) for i in range(3)],
            both_specialists_negative=float(((scores[:,0]<0)&(scores[:,2]<0)).mean()),F_score_positive=float((scores[:,0]>0).mean()),A_score_positive=float((scores[:,2]>0).mean())))
        for i in range(3):
            for j in range(i+1,3):signal_correlations.append(dict(scope=scope,x=FEATURES[i],y=FEATURES[j],pearson=float(np.corrcoef(z[:,i],z[:,j])[0,1]),spearman=float(spearmanr(z[:,i],z[:,j]).statistic)))
        for expert,coef,bias in [('F',p[2:5]/p[8],p[0]/p[8]),('A',p[5:8]/p[8],p[1]/p[8])]:
            component=z*coef
            contributions.append(dict(scope=scope,expert=expert,effective_bias=float(bias),feature_contributions=[stat(component[:,i]) for i in range(3)],
                covariance_contribution_matrix=np.cov(component,rowvar=False,ddof=0).tolist(),logit_variance=float(np.var(component.sum(1)))))
    for t in sorted({r['time'] for r in rr}):
        group=[r for r in rr if r['time']==t];buy=np.array([r['native_direction']=='buy' for r in group]);z=np.array([r['normalized_signals'] for r in group])
        for j,name in enumerate(FEATURES):discrimination.append(dict(time=t,signal=name,decisions=len(group),buy=int(buy.sum()),sell=int((~buy).sum()),auc_for_BUY=auc(z[:,j],buy)))
        for j,name in [(0,'F_score'),(2,'A_score')]:discrimination.append(dict(time=t,signal=name,decisions=len(group),buy=int(buy.sum()),sell=int((~buy).sum()),auc_for_BUY=auc([r['scores'][j] for r in group],buy)))
    trial_table=[];best=None
    for index,data in enumerate(context['trials']):
        record=data['record'];diagnostic=data['diagnostics'];all_d=diagnostic['all_decisions'];mean=record['summary']['mean_reward']
        reward_values=np.sort([r['reward'] for r in data['episodes']]);trim=math.floor(.1*len(reward_values))
        if best is None or mean>best['mean']:best=dict(trial=index,mean=mean)
        trial_table.append(dict(trial=index,phase='initial' if index<16 else 'GP',validation_mean=mean,validation_std=record['summary']['std_reward'],
            best_so_far=best['mean'],best_trial_so_far=best['trial'],decision_weights=all_d['weights']['mean'],
            episode_weights=all_d['episode_mean_weights']['mean'],BUY_weights=diagnostic['by_native_direction']['buy']['weights']['mean'],
            SELL_weights=diagnostic['by_native_direction']['sell']['weights']['mean'],entropy=all_d['entropy']['mean'],lot_agreement=all_d['target_lot_agreement_G'],
            BUY_reward=record['summary']['direction_subsets']['buy']['mean_reward'],SELL_reward=record['summary']['direction_subsets']['sell']['mean_reward'],
            reward_min=float(reward_values[0]),reward_max=float(reward_values[-1]),trimmed10_mean=float(reward_values[trim:-trim].mean()),
            applied_parameters=record['evaluation']['applied_parameters'],duration_seconds=record['duration_seconds'],
            median_reward=float(np.median([r['reward'] for r in data['episodes']]))))
    confirmation=[]
    for rank,data in enumerate(context['confirmation']):
        record=data['record'];trial=record['trial'];val=context['trials'][trial]['record']['summary'];conf=record['summary'];pv=val['direction_subsets']['buy']['episodes']/256;pc=conf['direction_subsets']['buy']['episodes']/512
        mix=(pc-pv)*(val['direction_subsets']['buy']['mean_reward']-val['direction_subsets']['sell']['mean_reward'])
        confirmation.append(dict(validation_rank=rank+1,trial=trial,validation_mean=val['mean_reward'],confirmation_mean=conf['mean_reward'],
            gap=conf['mean_reward']-val['mean_reward'],mix_composition_component=mix,within_direction_component=conf['mean_reward']-val['mean_reward']-mix,
            confirmation_BUY=conf['direction_subsets']['buy']['mean_reward'],confirmation_SELL=conf['direction_subsets']['sell']['mean_reward'],
            decision_weights=data['diagnostics']['all_decisions']['weights']['mean']))
    ranks=sorted(confirmation,key=lambda v:(-v['confirmation_mean'],v['trial']))
    for row in confirmation:row['confirmation_rank']=next(i+1 for i,r in enumerate(ranks) if r['trial']==row['trial'])
    bo_corr=[]
    for phase in ('ALL','initial','GP'):
        subset=[r for r in trial_table if phase=='ALL' or r['phase']==phase];reward=np.array([r['validation_mean'] for r in subset])
        for i,name in enumerate(EXPERTS):bo_corr.append(dict(phase=phase,metric=name,Spearman=float(spearmanr([r['decision_weights'][i] for r in subset],reward).statistic)))
    case_correlations=[]
    for phase in ('ALL','initial','GP'):
        subset=[r for r in trial_table if phase=='ALL' or r['phase']==phase]
        for scope in ('BUY','SELL'):
            for i,name in enumerate(EXPERTS):case_correlations.append(dict(phase=phase,scope=scope,expert=name,
                Spearman=float(spearmanr([r[scope+'_weights'][i] for r in subset],[r[scope+'_reward'] for r in subset]).statistic)))
    threshold_counts={}
    for threshold in (.8,.9,.95):threshold_counts[f'G_decision_mean_ge_{threshold}']=sum(r['decision_weights'][1]>=threshold for r in trial_table)
    for threshold in (.25,.5,.75):threshold_counts[f'specialist_decision_mean_ge_{threshold}']=sum(r['decision_weights'][0]+r['decision_weights'][2]>=threshold for r in trial_table)
    threshold_counts['target_agreement_same_state_G_ge_0.9']=sum(r['lot_agreement']>=.9 for r in trial_table)
    bo_summary=dict(validation_mean_distribution=stat([r['validation_mean'] for r in trial_table]),
        initial_mean_distribution=stat([r['validation_mean'] for r in trial_table[:16]]),GP_mean_distribution=stat([r['validation_mean'] for r in trial_table[16:]]),
        best_trial=best['trial'],best_mean=best['mean'],last_best_improvement=next(r['trial'] for r in trial_table if r['best_so_far']==best['mean']),
        best_initial=max(trial_table[:16],key=lambda r:r['validation_mean']),best_GP=max(trial_table[16:],key=lambda r:r['validation_mean']),
        competitive_with_best_005=[r['trial'] for r in trial_table if r['validation_mean']>=best['mean']-.05],
        competitive_with_best_010=[r['trial'] for r in trial_table if r['validation_mean']>=best['mean']-.10],
        initial_weights_mean=np.mean([r['decision_weights'] for r in trial_table[:16]],axis=0).tolist(),
        GP_weights_mean=np.mean([r['decision_weights'] for r in trial_table[16:]],axis=0).tolist())
    bo_summary['mean_vs_trimmed10_rank_Spearman']=float(spearmanr([r['validation_mean'] for r in trial_table],[r['trimmed10_mean'] for r in trial_table]).statistic)
    runnerup=next(v for v in context['confirmation'] if v['record']['trial']==ranks[1]['trial'])
    winning_margin=paired(chosen['episodes'],runnerup['episodes'],'selected_minus_confirmation_runnerup',replicates)
    scale=.5 if ((p*.5>=lower).all() and (p*.5<=upper).all()) else (max(lower[8]/p[8],0.)+1)/2
    scaled=p*scale
    boundary_equivalence=dict(scale=scale,equivalent_parameter_vector=scaled.tolist(),
        same_effective_coefficients=bool(np.array_equal(scaled[:8]/scaled[8],p[:8]/p[8])),
        scope='Algebra only, no router parameters changed or policy replay. A near-bound stored bias need not imply a boundary-limited effective policy.')
    # Correlations are episode-level association, never statewise advantage labels.
    episode_associations=[]
    for label,data in models.items():
        reference={r['seed']:r for r in context['controls']['G']['episodes']}
        for scope in ('ALL','BUY','SELL'):
            group=[r for r in data['episodes'] if scope=='ALL' or r['native_direction']==scope.lower()]
            delta=[r['reward']-reference[r['seed']]['reward'] for r in group]
            for name,key in [('F','wF_mean'),('A','wA_mean')]:
                values=[r[key] for r in group]
                corr=None if np.ptp(values)==0 or np.ptp(delta)==0 else float(spearmanr(values,delta).statistic)
                episode_associations.append(dict(policy=label,scope=scope,expert=name,episodes=len(group),Spearman_weight_vs_paired_reward_delta=corr))
    return dict(performance=performance,paired=comparisons,auxiliary_R1_minus_G=auxiliary_R1_G,execution=execution,
        routing=routing,per_time=per_time,fusion_bins=fusion_bins,parameters=parameter_rows,
        selected_scores=score_groups,signal_correlations=signal_correlations,contributions=contributions,signal_auc_by_time=discrimination,
        trials=trial_table,confirmation=confirmation,bo_correlations=bo_corr,threshold_counts=threshold_counts,
        top5_rank_Spearman=float(spearmanr([r['validation_rank'] for r in confirmation],[r['confirmation_rank'] for r in confirmation]).statistic),
        top5_rank_Kendall=float(kendalltau([r['validation_rank'] for r in confirmation],[r['confirmation_rank'] for r in confirmation]).statistic),
        episode_associations=episode_associations,bootstrap_replicates=replicates,bo_summary=bo_summary,boundary_equivalence=boundary_equivalence,
        BO_case_correlations=case_correlations,confirmation_winner_margin=winning_margin,confirmation_runnerup_trial=runnerup['record']['trial'])


def write_json_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv_new(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])


def f(value,digits=6):return 'N/A' if value is None else f'{value:.{digits}f}'
def pct(value):return f(100*value,2)+'%'
def vec(values,digits=4):return '['+', '.join(f(v,digits) for v in values)+']'


def report_markdown(c,a):
    require(fingerprint(c['cfg'])=='a69440fafc34cff82451e56bf5794215509ecd03e7bad5be762002a0772dc9df',
        'This research narrative is scoped to the official Phase3 BO96 configuration; do not reuse it for a different study.')
    perf={(r['policy'],r['scope']):r for r in a['performance']};rr=a['routing'];comp=a['paired'];bo=a['bo_summary']
    names=['G','R1_optimized','R2_neutral','R2_optimized'];p=perf[('R2_optimized','ALL')];r2=rr['R2_optimized'];r1=rr['R1_optimized']
    def paired_table(scopes):
        return table(['R2 minus / subset','N','Mean Δ','Median','Std Δ','SE','CI95 descriptive','Win/loss/tie','Lowest5% Δ'],
            [[label+' / '+scope,row['n'],f(row['mean']),f(row['median']),f(row['std']),f(row['standard_error']),vec(row['ci95']),
              '/'.join(pct(row[k]) for k in ('win','loss','tie')),f(row['worst5_mean'])] for label in names[:3] for scope in scopes for row in [comp[label][scope]]])
    rewards=table(['Policy','N','Mean ± std','Median','Mean completion(s)','Passive fill share','BUY mean','SELL mean','Lowest5% reward'],
        [[name,perf[(name,'ALL')]['n'],f(perf[(name,'ALL')]['mean'])+' ± '+f(perf[(name,'ALL')]['std']),f(perf[(name,'ALL')]['median']),
          f(perf[(name,'ALL')]['completion']['mean'],3),pct(perf[(name,'ALL')]['passive_fill']['mean']),f(perf[(name,'BUY')]['mean']),
          f(perf[(name,'SELL')]['mean']),f(perf[(name,'ALL')]['worst5_reward'])] for name in names])
    utilization=table(['Policy/subset','Episodes / decisions','Decision mean F/G/A','Episode mean F/G/A','Unique-max F/G/A','Entropy(nats)'],
        [[name+' / '+scope,str(rr[name][scope]['episodes'])+' / '+str(rr[name][scope]['decisions']),vec(rr[name][scope]['decision_mean']),
          vec(rr[name][scope]['episode_mean']),vec(rr[name][scope]['unique_max']),f(rr[name][scope]['entropy']['mean'])]
         for name in ('R1_optimized','R2_optimized') for scope in ('ALL','BUY','SELL')])
    collapse=table(['Policy/subset','Argmax F/G/A (first tie)','Tie fraction','P(wF/wG/wA≥0.9)','Median weights','q.05 weights','q.95 weights'],
        [[name+' / '+scope,vec(rr[name][scope]['argmax']),pct(rr[name][scope]['ties']),vec(rr[name][scope]['weight_ge_09']),
          vec(rr[name][scope]['weight_quantiles'][3]),vec(rr[name][scope]['weight_quantiles'][1]),vec(rr[name][scope]['weight_quantiles'][5])]
         for name in ('R1_optimized','R2_optimized') for scope in ('ALL','BUY','SELL')])
    contrasts=table(['Scope','Δ decision mean F/G/A, R2−R1','Δ episode mean F/G/A, R2−R1'],
        [[scope,vec(np.array(r2[scope]['decision_mean'])-r1[scope]['decision_mean']),vec(np.array(r2[scope]['episode_mean'])-r1[scope]['episode_mean'])]
         for scope in ('ALL','BUY','SELL')])
    params=table(['Parameter','Exact applied float32 value','Requested double','Effective (divide by T; T→1)','Nearest bound/range'],
        [[r['parameter'],repr(r['applied']),repr(r['requested']),f(r['effective']),pct(r['fraction_to_nearest_boundary'])] for r in a['parameters']])
    scores=table(['Subset','Mean sF / sA','Median sF / sA','P(sF>0)','P(sA>0)','P(sF<0 & sA<0)','sF q.05/q.95','sA q.05/q.95'],
        [[r['scope'],vec([r['scores'][0]['mean'],r['scores'][2]['mean']]),vec([r['scores'][0]['median'],r['scores'][2]['median']]),pct(r['F_score_positive']),
          pct(r['A_score_positive']),pct(r['both_specialists_negative']),vec([r['scores'][0]['quantiles']['0.05'],r['scores'][0]['quantiles']['0.95']]),
          vec([r['scores'][2]['quantiles']['0.05'],r['scores'][2]['quantiles']['0.95']])] for r in a['selected_scores']])
    contrib=table(['Subset/expert','Effective bias','Mean component MOF/D/C','SD component MOF/D/C','Logit variance'],
        [[r['scope']+'/'+r['expert'],f(r['effective_bias']),vec([v['mean'] for v in r['feature_contributions']]),
          vec([v['std'] for v in r['feature_contributions']]),f(r['logit_variance'])] for r in a['contributions'] if r['scope']!='ALL'])
    corrs=table(['Subset','Feature pair','Pearson','Spearman'],[[r['scope'],r['x']+' / '+r['y'],f(r['pearson']),f(r['spearman'])] for r in a['signal_correlations']])
    auc_rows=table(['Time','N BUY/SELL','MOF AUC BUY','D AUC BUY','C AUC BUY','F-score AUC BUY','A-score AUC SELL'],
        [[t,str(next(r for r in a['signal_auc_by_time'] if r['time']==t)['buy'])+'/'+str(next(r for r in a['signal_auc_by_time'] if r['time']==t)['sell'])]+
         [f(next(r for r in a['signal_auc_by_time'] if r['time']==t and r['signal']==s)['auc_for_BUY'],4) for s in FEATURES+('F_score',)]+
         [f(1-next(r for r in a['signal_auc_by_time'] if r['time']==t and r['signal']=='A_score')['auc_for_BUY'],4)]
         for t in (0.,15.,30.,60.,90.,135.)])
    top=table(['Trial','Validation rank','Confirmation rank','Validation mean','Confirmation mean','Raw gap','Composition component','Within-direction component'],
        [[r['trial'],r['validation_rank'],r['confirmation_rank'],f(r['validation_mean']),f(r['confirmation_mean']),f(r['gap']),f(r['mix_composition_component']),f(r['within_direction_component'])]
         for r in a['confirmation']])
    phases=table(['Phase','Trials','Mean of trial means','Median trial mean','Worst','Best','Mean F/G/A across candidates'],
        [[name,dist['n'],f(dist['mean']),f(dist['median']),f(dist['quantiles']['0']),f(dist['quantiles']['1']),vec(weights)]
         for name,dist,weights in [('Initial16',bo['initial_mean_distribution'],bo['initial_weights_mean']),('GP80',bo['GP_mean_distribution'],bo['GP_weights_mean'])]])
    conditional_bo=table(['Search population','Reward / weight scope','Expert mean weight','Spearman with subset reward'],
        [[r['phase'],r['scope'],r['expert'],f(r['Spearman'])] for r in a['BO_case_correlations'] if r['phase']=='ALL'])
    fusion=table(['Policy/subset','Mean L1(action−G)','Same target lots as G','Mean target-lot L1','Episode mean target agreement','Action mean market / limit / inactive'],
        [[name+'/'+scope,f(rr[name][scope]['L1_action']['mean']),pct(rr[name][scope]['lot_agreement']),f(rr[name][scope]['lot_L1']['mean']),
          pct(rr[name][scope]['episode_lot_agreement']['mean']),vec([rr[name][scope]['action_mean'][0],sum(rr[name][scope]['action_mean'][1:6]),rr[name][scope]['action_mean'][6]])]
         for name in ('R1_optimized','R2_optimized') for scope in ('ALL','BUY','SELL')])
    execution=table(['Policy/subset','Completed exactly T150','Mean inventory at last decision','Ordinary market target lots, sum/ep','Passive filled lots/ep','Forced volume lower bound/20'],
        [[r['policy']+'/'+r['scope'],pct(r['deadline_fraction']),f(r['inventory_at_last_decision']['mean'],3),f(r['requested_market_lots']['mean'],3),
          f(r['passive_lots']['mean'],3),pct(r['forced_volume_lower_bound_share'])] for r in a['execution'] if r['policy']!='R2_neutral' and r['scope']!='ALL'])
    selected_gap=next(r for r in a['confirmation'] if r['trial']==c['chosen']['record']['trial'])
    evidence=[
        ['R1 structural G-bias giới hạn reward (nhân quả)','INCONCLUSIVE','R1 có eG heuristic; thay scoring giảm mean G rõ rệt.','R2 không vượt R1/G rõ; khác search space, initialization và development seeds.','Giữ matched frozen baselines; không quy causal effect cho riêng eG.'],
        ['R2 vẫn dựa quá nhiều vào G','PARTIALLY SUPPORTED','SELL và episode weighting vẫn G-heavy; A target-use giảm.','Toàn decision population F mean > G; không còn global G-only routing.','G/A arm và A-only control để phân biệt có/routable A advantage.'],
        ['Causal signals không nhận diện useful specialist states','INCONCLUSIVE','A ít kích hoạt; discrimination direction không đủ cho action advantage.','Observable direction information còn tồn tại; không có counterfactual expert returns.','Cùng G/A experiment đo A-only target advantage và causal gate performance.'],
        ['R2 dùng F/A sai regime','PARTIALLY SUPPORTED','F exposure trong SELL tăng so với R1; A ít tận dụng SELL.','A exposure BUY thấp; target label không chứng minh expert kém ở mọi state.','Đo downside BUY và benefit SELL trên cùng seeds trong G/A arm.'],
        ['BO objective hội tụ global G-only','CONTRADICTED','Có preference G ở SELL, không đủ để khẳng định global convergence.','0/96 candidates có mean G≥0.9; GP best và selected đều specialist-heavy.','Đánh giá objective tradeoff BUY/SELL thay vì ép giảm G.'],
        ['Soft blending làm mất specialist effect','INCONCLUSIVE','Có same-target decisions và soft fusion chưa phải pure expert.','Đa số R2 target vectors khác G; không phải rounding xóa mọi action changes.','Theo dõi realized fills/inventory trong G/A arm; không suy counterfactual reward từ target replicas.'],
        ['F/A thiếu actionable advantage','INCONCLUSIVE','R2 gain nhỏ; BUY thường chờ deadline.','Phase2A từng có target-mean advantage; Phase3 không có F/A-only controls.','A-only control cùng fresh G/A confirmation để kiểm tra current advantage.'],
        ['Search bounds chặn R2','INCONCLUSIVE','Stored bA gần lower bound.','T không ở biên; scale-equivalent vector cùng policy nằm sâu hơn trong bounds.','Fixed-T four-parameter G/A giảm redundancy; không tự mở bounds.'],
        ['Selection/validation overfitting ảnh hưởng kết luận','PARTIALLY SUPPORTED','96×same256, top5×same512 chọn winner; ranking đổi.','Raw gap phần lớn do BUY/SELL case mix; không đo được overfit magnitude từ một split.','Predeclare fresh development/confirmation; final reservation vẫn giữ nguyên.'],
    ]
    cfg=c['cfg']; selected=c['chosen']['record']['trial']
    return f'''# PHASE3A — R2 PERFORMANCE EVALUATION & ROOT-CAUSE DIAGNOSIS

## 1. Executive Summary

**Official BO96 COMPLETE, integrity PASS. Chưa có bằng chứng descriptive rõ rằng R2 vượt G hoặc optimized R1.** Selected trial{selected}; mean reward R2={f(p['mean'])}, G={f(perf[('G','ALL')]['mean'])}, R1={f(perf[('R1_optimized','ALL')]['mean'])}, neutral={f(perf[('R2_neutral','ALL')]['mean'])}.

- R2−G={f(comp['G']['ALL']['mean'])}, CI95={vec(comp['G']['ALL']['ci95'])}; R2−R1={f(comp['R1_optimized']['ALL']['mean'])}, CI95={vec(comp['R1_optimized']['ALL']['ci95'])}. Cả hai interval chứa0, không chứng minh equivalence.
- BO cải thiện rõ so với neutral trên confirmation: Δ={f(comp['R2_neutral']['ALL']['mean'])}, CI95={vec(comp['R2_neutral']['ALL']['ci95'])}. Đây không đồng nghĩa MoE vượt G.
- **Global decision-weighted G giảm** {pct(r1['ALL']['decision_mean'][1])}→{pct(r2['ALL']['decision_mean'][1])}; F trên BUY tăng {pct(r1['BUY']['decision_mean'][0])}→{pct(r2['BUY']['decision_mean'][0])}. **A trên SELL giảm** {pct(r1['SELL']['decision_mean'][2])}→{pct(r2['SELL']['decision_mean'][2])}. R2 chủ yếu là **F-on-BUY / G-on-SELL**, chưa phải tận dụng cân bằng3experts.
- R2 SELL kém R1: Δ={f(comp['R1_optimized']['SELL']['mean'])}, CI95={vec(comp['R1_optimized']['SELL']['ci95'])}. Đây là subgroup descriptive, không độc lập final-test significance.

**One primary next experiment:** controlled **G/A-only fixed-T=1 ablation**, kèm matched A-only/G/frozen R1/frozen R2 controls trên fresh development/confirmation. Không chạy experiment đó trong Phase3A.

## 2. Experiment Integrity

Owner authoritative: `{c['owner']}`. Paths thực tế khớp task. Source/artifact format xác định từ `strategic_router_r2.py` và `optimize_strategic_router_r2.py`, không đoán attempt names. Verifier không import project modules, không tạo nn.Module, không infer experts, không GP fit hoặc simulator. Tensor chỉ `torch.load(...,map_location='cpu',weights_only=True)` để inspect/hash.

| Check group | Evidence verified |
| --- | --- |
| Completion/budget | 96 committed trials; 16initial +80GP; no ledger gap |
| Validation | 96×256=24.576 complete episode records; fixed seeds430000000–430000255 |
| Confirmation | top5×512=2.560 complete episode records |
| Controls | G, R1_optimized, R2_neutral; 3×512=1.536 records |
| Exact pairing | 512unique seeds440000000–440000511, all8policies;234BUY /278SELL |
| Total | 28.672 complete records;768unique market seeds across development/confirmation |
| RNG/proposals | Full persisted chain, acquisition candidate-set hashes/draws/selected indices; no GP/EI refit |
| Optimizer snapshots | {c['snapshots']} verified prefix snapshots |
| Selected checkpoint | trial{selected}, full metadata +float32 psi9, official top5/winner/tie rule verified |
| Frozen inputs | G280/F140/A260 file+state hashes/shapes/lineage; normalizer7167decisions/1024episodes; unchanged Phase1/R1 identities |
| Native evidence | finite rewards, step sum=terminal reward, inventory0, native times/allocations/target replica, all routing math and full aggregates verified |
| Incomplete attempts | {len(c['uncommitted_attempts'])} uncommitted attempts found |
| Final role | 450000000–450009999 is reservation only, executable=False; no episodes from it in Phase3 or {c['csv_inventory']}local seed-bearing CSV files scanned |

Detailed checks: `integrity_verification.json`; file references/digests: `input_sha256.json`. No silent row dropping, intersections or data repair. Pure reducers `distribution/routing_diagnostics` were AST-extracted from hash-verified source for exact field reproduction; scoring/reward/seed/tensor checks are independently implemented. GP candidate-index maximization itself was not recomputed with a fitted surrogate.

Global external history remains **unverified**; recorded seed-audit coverage gaps={len(c['seed_gaps'])}. CSV negative evidence does not prove no unrecorded external execution. New analysis generates0market episodes; final-test reservation remains untouched by this task.

## 3. Reward Performance

{rewards}

{paired_table(['ALL'])}

Units are native RLTE SELL execution reward, not weighted expert reward. Sample std uses ddof1. Median R2−G and R2−R1 are0; R2 is worse than G on {pct(comp['G']['ALL']['loss'])}episodes and better on {pct(comp['G']['ALL']['win'])}; positive point mean is not stable episodewise superiority. Reward std R2 ({f(p['std'])}) is slightly higher than G ({f(perf[('G','ALL')]['std'])}); raw lowest5% reward is {f(p['worst5_reward'])} versus G {f(perf[('G','ALL')]['worst5_reward'])}, but lowest5% **paired deltas** remain negative. Raw tail and paired tail are different populations/statistics.

No predeclared practical reward margin exists: do not call +{f(comp['G']['ALL']['mean'])} economically meaningful. All selected-R2 intervals are descriptive on confirmation selection data. {a['bootstrap_replicates']}-resample intervals use fixed RNG seed base20261104 plus comparison/scope hash; all9original10000-resample intervals were independently reproduced exactly before this fresh calculation.

![Paired reward differences](plots/paired_reward_CIs.png)

## 4. BUY/SELL Subgroup Analysis

{paired_table(['BUY','SELL'])}

F target regime gets much more routing weight, but BUY R2−G mean is only {f(comp['G']['BUY']['mean'])} with interval containing0. SELL R2−G also uncertain. R2−R1 SELL interval is negative while BUY interval contains0: there is no strong observed BUY compensation for the SELL deficit. Neutral has weaker BUY but better SELL than selected R2, demonstrating the global objective tradeoff; equal expert use is not a solution.

Phase2A F−G|BUY=+0.139768, A−G|SELL=+0.298024 and privileged oracle+0.217969 are **historical** from410M population, not current paired effects. Current Phase3 has no F-only/A-only trajectory controls; their advantages and oracle cannot be recomputed on440M without new episodes, which were not run. Native direction is diagnostic only, never a deployed input.

## 5. Routing Weight Analysis

{utilization}

{contrasts}

{collapse}

**Weighting matters:** BUY usually survives longer, so decision weighting overrepresents its F-heavy states. Global decision mean G is {pct(r2['ALL']['decision_mean'][1])}, while episode mean G is {pct(r2['ALL']['episode_mean'][1])}. SELL G remains {pct(r2['SELL']['decision_mean'][1])}. Thus “G-bias disappeared” is too broad: the old equation is gone, global G-heavy utilization falls, but learned G reliance persists in SELL. F is exposed to the opposite SELL label at mean {pct(r2['SELL']['decision_mean'][0])}; A BUY exposure is {pct(r2['BUY']['decision_mean'][2])}. These label mismatches are not proof the expert is wrong for every state.

No universal F-only/G-only/A-only approximation fits all episodes. It is predominantly a **two-expert F/G switch with soft blending**, A mean only {pct(r2['ALL']['decision_mean'][2])}. Detailed quantiles q.01/.05/.25/.50/.75/.95/.99 and episode distributions are in JSON. Neutral equal weights have ties, not a true F preference. Entropy and unique argmax use all saved decisions, not inferred means.

![Routing usage](plots/routing_weights.png)
![Native decision-time routing](plots/routing_by_time.png)

## 6. Selected Parameter Analysis

{params}

{scores}

Temperature={f(a['parameters'][-1]['applied'])} is inside[0.25,3], not near an endpoint. bA is close to−4 and its negative effective bias suppresses A in both directions; sG=0 then naturally wins where both specialist scores are negative. Positive effective F coefficients on MOF, drift and cumulative change create upward-pressure F preference. A uses positive MOF and cumulative coefficients but negative drift coefficient; this is a learned linear rule, not a built-in SELL-direction score.

{contrib}

{corrs}

Feature contribution dispersions/covariances must accompany coefficients: correlated prices and total-flow signals mean |u|/T alone is not predictive importance or a causal effect. Full contribution covariance matrices are in JSON.

{auc_rows}

AUC is direction discrimination on saved R2-induced states, not expert-advantage prediction or routing reward. At t0 C is constant0, AUC=.5; later AUC/survivors may differ because policies complete early. No classifier fitting or feature tuning was performed. Even strong native-direction observability does not identify the best expert at a given state.

**Boundary caveat:** stored bA near a bound does not prove the effective policy was clipped. Multiplying all8score coefficients and T by {a['boundary_equivalence']['scale']} gives `{a['boundary_equivalence']['equivalent_parameter_vector']}`, inside the approved bounds with identical effective ratios. This is algebra only; no Router buffer was changed. Nine stored parameters have scale redundancy; parameter-bound proximity is representation dependent. Search limitations remain possible, not established.

## 7. BO Convergence

Best validation trial={bo['best_trial']}, reward={f(bo['best_mean'])}; selected confirmation winner={selected}, validation={f(c['trials'][selected]['record']['summary']['mean_reward'])}, confirmation={f(p['mean'])}. Across96means: median={f(bo['validation_mean_distribution']['median'])}, worst={f(bo['validation_mean_distribution']['quantiles']['0'])}, best={f(bo['best_mean'])}. Last new best was trial{bo['last_best_improvement']}; remaining trials did not improve it, which does not prove convergence to a global optimum.

{phases}

{top}

Top5 rank Spearman={f(a['top5_rank_Spearman'],3)}, Kendall={f(a['top5_rank_Kendall'],3)}, N=5: ranking is unstable between populations; small shortlist differences should not be overinterpreted. Official winner is preserved, not selected again by this analysis.

Winner trial{selected} exceeds confirmation runner-up trial{a['confirmation_runnerup_trial']} by only {f(a['confirmation_winner_margin']['ALL']['mean'],9)}, paired descriptive CI95={vec(a['confirmation_winner_margin']['ALL']['ci95'])}. The ranking is not evidence of a clearly separated optimum. Mean-vs-symmetric10%-trimmed validation ranking Spearman={f(bo['mean_vs_trimmed10_rank_Spearman'])}; this outlier-sensitivity diagnostic never changes official selection. Per-trial raw ranges, medians and trimmed means are in trials.csv. No numerical GP instability can be inferred from ranking changes alone.

{conditional_bo}

These are adaptive cross-candidate associations, not isolated expert effects. Conditional SELL benefit and BUY downside can coexist; do not interpret the negative global A-weight association as proof A is harmful in every SELL state.

For selected trial, raw confirmation−validation gap={f(selected_gap['gap'])}; descriptive BUY/SELL mix component={f(selected_gap['mix_composition_component'])}, within-direction component={f(selected_gap['within_direction_component'])}. Decomposition is `(p_conf−p_val)·mu_val + p_conf·(mu_conf−mu_val)`; not a causal/overfit estimator. Much of the raw gap comes from case mix, so raw drop alone is not evidence of severe overfitting.

Operational sensitivity counts (not statistical equivalence): mean G≥.8/.9/.95 gives **{a['threshold_counts']['G_decision_mean_ge_0.8']}/{a['threshold_counts']['G_decision_mean_ge_0.9']}/{a['threshold_counts']['G_decision_mean_ge_0.95']} of96**; specialist mean≥.25/.5/.75 gives **{a['threshold_counts']['specialist_decision_mean_ge_0.25']}/{a['threshold_counts']['specialist_decision_mean_ge_0.5']}/{a['threshold_counts']['specialist_decision_mean_ge_0.75']}**; no candidate has same-state G target agreement≥.9. G-only validation returns are unavailable, so these proxies cannot prove performance equivalence to G.

GP80 mean routing F/G/A={vec(bo['GP_weights_mean'])}, versus initial16={vec(bo['initial_weights_mean'])}. BO did not globally converge to G-only. Across96candidate means, Spearman reward vs A mean={f(next(r for r in a['bo_correlations'] if r['phase']=='ALL' and r['metric']=='adverse')['Spearman'])}; vs F mean={f(next(r for r in a['bo_correlations'] if r['phase']=='ALL' and r['metric']=='favorable')['Spearman'])}. A-heavy candidates tended to fare poorly; this is adaptive-search correlation, not proof all A use is harmful. {len(bo['competitive_with_best_005'])}candidates are within0.05 of best validation mean, so specialist-heavy competitive alternatives exist. No threshold was used to change official selection.

![BO progression and specialist usage](plots/BO_diagnostics.png)

## 8. Action Fusion Diagnostics

{fusion}

R2 target allocation differs from same-state G in {pct(1-r2['ALL']['lot_agreement'])}decisions, versus R1 {pct(1-r1['ALL']['lot_agreement'])}. Continuous effects clearly survive native integer-lot rounding in many states. Therefore “rounding erased all specialist action effects” is contradicted. Some changes are erased; quantiles, allocation-level means and specialist-weight bins are saved separately, but this does not quantify counterfactual economic effects.

{execution}

**Execution relevance:** BUY policies often finish exactly at150 with large remaining inventory just before the terminal step and few passive fills. Distinct passive targets can therefore produce similar realized timing/reward. Source `simulation/agents.py:988–998` performs sequential native rounding; `RLAgent.generate_order:1024–1038` uses market plus limits at best_bid+level; `1051–1052` calls terminal liquidation, and `ExecutionAgent.sell_remaining_position:698–707` cancels asks and submits remaining volume as market SELL. `simulation/market_gym.py:271–273` defines passive fill share as limit_sells/initial_volume.

The reported forced-volume quantity is a **lower bound**, `max(0,20-passive_filled_lots-sum(nonterminal_market_target_lots))`. Ordinary requested market lots may exceed actual fills; subtracting requests makes this conservative, without assuming requested=filled. It is not exact forced volume or a causal reward attribution. Full event-level fill decomposition was not saved. Same-state G actions are evaluated on R2-created states, not a counterfactual G trajectory; paired seeds do not imply identical market paths. Orders can influence the book even if not filled.

![Continuous changes and native lot agreement](plots/fusion_vs_lots.png)

## 9. Root-Cause Assessment

{table(['Hypothesis','Status','Supporting evidence','Counterevidence / scope','Next diagnostic'],evidence)}

Mathematical facts: no R1 evidence equation in R2; reference G logit0; scale redundancy. Established observations: F/G-heavy two-branch use, A suppression, different continuous/lot allocations, same-seed reward contrasts. Statistical estimates: bootstrap CIs and trial/population summaries. Hypotheses not established: whether low A usage is economically excessive, whether causal signals identify statewise advantage, or blending/rounding caused the missing gain.

## 10. Research Conclusions

R2 achieved a utilization change, not demonstrated system-level superiority. It recovered much of the loss of equal mixing, and reallocated BUY to F, while routing SELL mostly to G and losing ground to the matched R1 baseline there. This is consistent with **Outcome B plus a SELL-specific learned-G/A-suppression problem**, not global Outcome C. Historical specialist advantages remain motivation, not proof of exploitable advantage on these new states/seeds. Claims that all specialist-heavy policies fail, that R2 remains globally G-only, or that rounding deletes all changes are contradicted by saved data.

BUY economic differentiation appears limited for this frozen policy set because executions often wait for the deadline; that observation is supported by inventory/fill evidence but does not establish a universal performance ceiling. The main unresolved opportunity is whether a causal low-dimensional gate can use A without BUY downside. No expert retraining or utilization quota is justified automatically.

## 11. Next Experiment — one primary recommendation

**Controlled G/A-only fixed-temperature ablation (4parameters), with matched frozen controls.** Hypothesis: A's native SELL advantage can be used by a simpler causal gate without incurring its BUY penalty, while full9D BO suppressed A during the global BUY/SELL tradeoff.

Minimal predeclared design: freeze the same G/A, Phase1 normalizer and3signals; sG=0, wA=sigmoid(bA+uA·z), T=1, wF=0; natural unconditioned Strategic20. Use the already declared optional32trials/8initial,256validation episodes/trial, top3×512independent confirmation. Candidate capacities460M/470M/480M require a **new audit** before ownership; no claim they are currently fresh. 480M remains reservation, no final test. Add A-only and frozen selected R2-GFA controls alongside G and frozen R1 on the same confirmation seeds through a separate approved adapter, leaving sealed sources/results unchanged. No direction input or direction-filtering during inference.

Expected diagnostic value: A-only current subset returns test whether historical advantage persists; G/A gate tests whether that advantage is causally routable with less search redundancy/competition. A mean should rise specifically where it helps, not through quotas. Primary endpoint is paired native reward G/A−G; comparisons to frozen R1/R2 and BUY downside are diagnostics. Confirmation is still selection data, not final superiority evidence.

Falsification: if A-only has no current SELL advantage, the “reliably actionable A” premise fails on the new population; if A-only retains advantage but the gate remains G-like or fails paired reward, the simple-causal-routing hypothesis is not supported. If the gate gains on SELL but sacrifices enough BUY to lose overall, the unconditional reward objective rejects it. A positive descriptive interval alone still requires later independent replication. This arm changes dimension/T/F availability together, so a gain would not isolate one causal architecture component. **Do not execute this proposal automatically.**

## 12. Reproducibility and Limitations

Reproduce offline only:

```bash
cd /mnt/d/RegimeMoE-Exec/RLTE
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
  /home/hiepday3324/miniforge3/envs/rlte/bin/python -u -B analyze_strategic_router_r2_phase3a.py \\
  --analyze --bootstrap-replicates {a['bootstrap_replicates']} --output-dir regime_market_runs/strategic20_R2_phase3a_evaluation_v3
```

Existing output is rejected; choose a new directory, do not overwrite v1/v2. v1 is retained as the first analysis draft; v2 improves figure layout and adds conditional BO/outlier-sensitivity diagnostics. Metadata: `analysis_config.json`; all computational tables: `analysis_results.json` and CSVs; preservation hashes: `input_sha256.json`; checksum receipt: `complete.json`.

Actual input paths follow each result's episode_csv/decisions_csv/routing_diagnostics references. Selected checkpoint config fingerprint `{fingerprint(cfg)}`, checkpoint SHA `{sha(c['owner']/'selected_router.pt')}`, recorded BO Git commit `{cfg['git_commit']}`; runtime versions in original run_config. Live Git was not queried or modified by this analysis. The Phase3 handoff's old UNVERIFIED status describes implementation-time authorization; this report verifies persisted BO evidence, not new simulation.

Pairing is exact seed plus native-direction consistency; episodes are statistical units. Full decision distributions are descriptive and correlated. No independent training-seed replication, no multiple-testing correction, no predeclared practical effect margin, confirmation selection bias and policy-induced occupancy shift remain. No F/A-only Phase3 rewards or current privileged oracle; no counterfactual simulation or exact event-level forced-fill attribution. Source/formula verification cannot prove missing external executions never happened. All final-test reservations and existing research assets remain unmodified; no new market episodes were generated.
'''


def make_plots(output,a,context):
    import os
    plots=output/'plots';plots.mkdir(exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(plots/'.mplcache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#d58318','#3573ab','#ab3f50'];labels=['F','G','A']
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,scope in zip(axes,('ALL','BUY','SELL')):
        for i,label in enumerate(('G','R1_optimized','R2_neutral')):
            row=a['paired'][label][scope];mean=row['mean'];lo,hi=row['ci95']
            ax.errorbar(mean,2-i,xerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4,color=colors[i])
        ax.set(yticks=[0,1,2],yticklabels=['R2 - Neutral','R2 - R1','R2 - G'],title=scope,xlabel='Mean difference (95% descriptive CI)');ax.axvline(0,color='gray',ls='--')
    fig.suptitle(f'Phase3 matched confirmation; {a["bootstrap_replicates"]:,} episode-paired bootstrap resamples');fig.savefig(plots/'paired_reward_CIs.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,kind in zip(axes,('decision_mean','episode_mean')):
        rows=[a['routing'][name][scope][kind] for scope in ('BUY','SELL') for name in ('R1_optimized','R2_optimized')];bottom=np.zeros(4)
        for j in range(3):
            value=np.array(rows)[:,j];ax.bar(range(4),value,bottom=bottom,label=labels[j],color=colors[j]);bottom+=value
        ax.set(xticks=range(4),xticklabels=['R1 BUY','R2 BUY','R1 SELL','R2 SELL'],ylim=(0,1),ylabel='Mean routing weight',title=kind.replace('_',' '));ax.legend()
    fig.savefig(plots/'routing_weights.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for i,name in enumerate(('R1_optimized','R2_optimized')):
        for j,scope in enumerate(('BUY','SELL')):
            # Direction-specific full population means at each time are read
            # from authoritative diagnostic files, not independent samples.
            record=context['controls']['R1_optimized'] if name=='R1_optimized' else context['chosen']
            times=sorted({r['time'] for r in record['decisions']});points=[];counts=[]
            for t in times:
                group=[r for r in record['decisions'] if r['time']==t and r['native_direction']==scope.lower()]
                points.append(np.mean([r['weights'] for r in group],axis=0) if group else [np.nan]*3);counts.append(len(group))
            for k in range(3):axes[i,j].plot(times,np.array(points)[:,k],label=labels[k],color=colors[k])
            axes[i,j].set(ylim=(0,1),xlabel='Native decision time',ylabel='Mean weight',title=name.replace('_optimized','')+' / '+scope)
            axes[i,j].text(.03,.025,f'Survivors: N(0)={counts[0]}, N(135)={counts[-1]}',transform=axes[i,j].transAxes,fontsize=8,
                bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
            axes[i,j].legend(loc='center right')
    fig.savefig(plots/'routing_by_time.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');trials=a['trials']
    scatter=axes[0].scatter([r['trial'] for r in trials],[r['validation_mean'] for r in trials],c=[r['decision_weights'][2] for r in trials],cmap='viridis',s=25)
    axes[0].plot([r['trial'] for r in trials],[r['best_so_far'] for r in trials],color='black',label='Best so far');axes[0].axvline(15.5,color='gray',ls='--');axes[0].set(xlabel='Trial (zero-based)',ylabel='Validation mean native reward');axes[0].legend();fig.colorbar(scatter,ax=axes[0],label='Mean A weight')
    for row in a['confirmation']:axes[1].plot([0,1],[row['validation_mean'],row['confirmation_mean']],marker='o',label='trial '+str(row['trial']))
    axes[1].set(xticks=[0,1],xticklabels=['Validation (256)','Confirmation (512)'],ylabel='Native reward; different populations');axes[1].legend()
    fig.savefig(plots/'BO_diagnostics.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for scope,color in zip(('BUY','SELL'),('#d58318','#3573ab')):
        rows=[r for r in a['fusion_bins'] if r['policy']=='R2_optimized' and r['scope']==scope];x=[np.mean(r['specialist_weight_interval']) for r in rows]
        axes[0].plot(x,[r['L1_mean'] for r in rows],marker='o',label=scope,color=color)
        axes[1].plot(x,[r['target_agreement'] for r in rows],marker='o',label=scope,color=color)
        for value,row in zip(x,rows):axes[1].annotate('n='+str(row['decisions']),(value,row['target_agreement']),xytext=(2,-12),textcoords='offset points',fontsize=7,color=color)
    axes[0].set(xlabel='F+A weight bin midpoint',ylabel='Mean L1(fused action - same-state G)');axes[1].set(xlabel='F+A weight bin midpoint',ylabel='Target-lot agreement with same-state G',ylim=(0,1))
    axes[0].legend();axes[1].legend();fig.suptitle('Observed associations, not counterfactual or causal reward effects');fig.savefig(plots/'fusion_vs_lots.png',dpi=170);plt.close(fig)


def save_output(output,context,analysis,elapsed):
    output=Path(output).resolve();require(output.parent==(ROOT/'regime_market_runs').resolve() and not output.exists(),'Need fresh independent diagnostic owner.')
    unchanged();output.mkdir(exist_ok=False)
    for name,value in [('integrity_verification.json',dict(status='PASS',checks=CHECKS,snapshot_count=context['snapshots'],uncommitted_attempts=context['uncommitted_attempts'],
        trials=96,validation_episode_records=24576,confirmation_candidates=5,controls=3,matched_confirmation_seeds=512,
        total_episode_records=28672,total_decision_records=sum(len(v['decisions']) for v in context['trials']+context['confirmation']+list(context['controls'].values())),
        final_test_evidence='No final seeds in any saved Phase3 episode file; reservation non-executable. Global external history remains unverified.',
        tensor_inspection_only=True,no_project_modules_imported=True,no_GP_fit=True,no_expert_inference=True,no_simulator=True)),
        ('analysis_results.json',analysis),('input_sha256.json',INPUT_HASHES),
        ('analysis_config.json',dict(source_sha256=sha(__file__),bootstrap_replicates=analysis['bootstrap_replicates'],bootstrap_base_seed=20261104,
            python=sys.version,numpy=np.__version__,torch=str(torch.__version__),elapsed_seconds=elapsed,confirmation_is_selection_data=True,
            new_market_episodes=0,owner=str(context['owner']),config_sha256=fingerprint(context['cfg']),git_commit_recorded=context['cfg']['git_commit']))]:write_json_new(output/name,value)
    for key in ('performance','execution','parameters','per_time','fusion_bins','selected_scores','signal_correlations','contributions','signal_auc_by_time','trials','confirmation','bo_correlations','BO_case_correlations','episode_associations'):
        write_csv_new(output/(key+'.csv'),analysis[key])
    write_csv_new(output/'paired_comparisons.csv',[dict(reference=label,scope=scope,**row) for label,scopes in analysis['paired'].items() for scope,row in scopes.items()])
    make_plots(output,analysis,context)
    with (output/'PHASE3A_R2_EVALUATION_REPORT.md').open('x',encoding='utf-8') as stream:stream.write(report_markdown(context,analysis))
    unchanged()
    write_json_new(output/'complete.json',dict(kind='offline_phase3a_evaluation_complete',status='PASS',new_market_episodes=0,
        protected_input_files=len(INPUT_HASHES),inputs_unchanged=True,final_test_run=False,
        artifact_sha256={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only',action='store_true');mode.add_argument('--preview',action='store_true');mode.add_argument('--analyze',action='store_true')
    parser.add_argument('--owner',type=Path,default=DEFAULT_OWNER);parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--bootstrap-replicates',type=int,default=20000);args=parser.parse_args()
    require(args.bootstrap_replicates>=10000,'At least10000bootstrap replicates required.');torch.set_num_threads(1);started=time.monotonic()
    if args.analyze:require(not args.output_dir.exists(),'Refusing existing output.')
    try:
        context=verify(args.owner)
        if args.verify_only:
            print(json.dumps(dict(status='PASS',checks=CHECKS,selected_trial=context['chosen']['record']['trial'],trials=96,confirmation_seeds=512,files_written=0),indent=2));return
        analysis=analyze(context,args.bootstrap_replicates);unchanged()
        if args.preview:
            print(json.dumps(dict(
                performance=[{k:v for k,v in r.items() if k in ('policy','scope','n','mean','std','median','worst5_reward')} for r in analysis['performance']],
                paired={label:{scope:{k:r[k] for k in ('n','mean','std','standard_error','ci95','win','loss','tie','worst5_mean')} for scope,r in scopes.items()} for label,scopes in analysis['paired'].items()},
                routing={label:{scope:{k:r[k] for k in ('episodes','decisions','decision_mean','episode_mean','argmax','unique_max','weight_ge_09','lot_agreement')} for scope,r in scopes.items()} for label,scopes in analysis['routing'].items()},
                scores=[dict(scope=r['scope'],means=[s['mean'] for s in r['scores']],positive_F=r['F_score_positive'],positive_A=r['A_score_positive'],both_negative=r['both_specialists_negative']) for r in analysis['selected_scores']],
                parameters=analysis['parameters'],confirmation=analysis['confirmation'],bo_summary=analysis['bo_summary'],threshold_counts=analysis['threshold_counts'],
                bo_correlations=analysis['bo_correlations'],top5_rank_Spearman=analysis['top5_rank_Spearman'],top5_rank_Kendall=analysis['top5_rank_Kendall']),indent=2));return
        save_output(args.output_dir,context,analysis,time.monotonic()-started)
        print(json.dumps(dict(status='offline_analysis_saved',output=str(args.output_dir),new_market_episodes=0),indent=2))
    except Exception as error:
        print(json.dumps(dict(status='FAIL',error=type(error).__name__,message=str(error),checks=CHECKS),indent=2),file=sys.stderr);raise


if __name__=='__main__':main()
