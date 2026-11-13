"""Phase2 primitives for Strategic R1-Total; importing never starts a workload.

Phase1's default-only R1Policy is deliberately not changed or subclassed.
No Flow optimizer, calibration fitter or expert optimizer is imported here.
"""
from __future__ import annotations

from regimemoe.common.paths import recorded_location

import contextlib
import copy
import csv
import io
import math
import os
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from regimemoe.routing.r1 import strategic_router_r1_common as r

LOWER=np.array([-2.]*3+[.05]*6,dtype=np.float64)
UPPER=np.array([2.]*9,dtype=np.float64)
PARAMETER_NAMES=tuple(f'{name}_{i+1}' for name in ('beta','theta','tau') for i in range(3))
CONTROLS=('G','F','A','R1_default')
PHASE2_SOURCES=('strategic_router_r1_bo.py','optimize_strategic_router_r1.py','tests/test_strategic_router_r1_bo.py')
CSV_FIELDS=('seed','market','reward','native_direction','steps','completion_time','remaining_inventory',
    'passive_fill_share','action_market_mean','action_limit_mean','action_inactive_mean',
    'wF_mean','wG_mean','wA_mean')
SELECTION_METHOD='Top-k by fixed BO-validation mean (earlier trial breaks ties); best independent confirmation mean (earlier BO trial breaks ties).'


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def sealed(value):
    value=plain(value)
    return dict(value,payload_sha256=r.fingerprint(value))


def unseal(value):
    r.require(isinstance(value,dict),'Expected sealed JSON mapping.')
    data={k:v for k,v in value.items() if k!='payload_sha256'}
    r.require(value.get('payload_sha256')==r.fingerprint(data),'Payload checksum mismatch.')
    return data


def write_sealed(path,value):r.write_json_new(path,sealed(value))
def read_sealed(path):return unseal(r.read_json(path))


def validate_parameters(values):
    p=np.asarray(values,dtype=np.float64)
    r.require(p.shape==(9,) and np.isfinite(p).all(),'Expected nine finite Router parameters.')
    r.require(bool((p>=LOWER).all() and (p<=UPPER).all()),'Router parameters outside approved nine-dimensional bounds.')
    return p


def applied_parameters(values):
    return validate_parameters(validate_parameters(values).astype(np.float32)).tolist()


def initial_rng(config):
    return plain(np.random.default_rng(config['bo_seed']+700000).bit_generator.state)


def propose(records,state,config):
    """V6 GP/EI in the full9D cube, including the redundant beta offset.

    Only committed BO-validation records enter this function. Confirmation and
    controls have no path into the surrogate or proposal RNG.
    """
    r.require(all(v.get('kind')=='bo_validation_result' and v.get('role')=='bo_validation'
        and v.get('trial')==i for i,v in enumerate(records)),
        'Only the committed BO-validation prefix may enter GP proposals; controls/confirmation are excluded.')
    rng=np.random.default_rng(0);rng.bit_generator.state=copy.deepcopy(state)
    index=len(records);gp_state=None;messages=[]
    if index==0:
        requested=np.asarray(r.DEFAULT_PARAMETERS,dtype=float);origin='native_default'
    elif index<config['n_initial']:
        requested=rng.uniform(LOWER,UPPER);origin='uniform_initial'
    else:
        from scipy.stats import norm
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
        xs=(np.asarray([v['requested_parameters'] for v in records])-LOWER)/(UPPER-LOWER)
        ys=np.asarray([v['summary']['mean_reward'] for v in records],dtype=float)
        r.require(np.isfinite(xs).all() and np.isfinite(ys).all(),'Nonfinite committed GP inputs.')
        kernel=ConstantKernel(1.,(.01,100))*Matern(np.ones(9),(.05,10),nu=2.5)+WhiteKernel(.01,(1e-6,1))
        gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,random_state=config['bo_seed'],alpha=1e-6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');gp.fit(xs,ys)
        messages=[str(w.message) for w in caught]
        candidates=rng.uniform(0.,1.,size=(config['bo_candidates'],9))
        mean,sd=gp.predict(candidates,return_std=True)
        improvement=mean-max(ys)-config['ei_xi']
        z=improvement/np.maximum(sd,1e-12)
        ei=improvement*norm.cdf(z)+sd*norm.pdf(z);ei[sd<1e-12]=0.
        r.require(np.isfinite(ei).all(),'Nonfinite acquisition values.')
        chosen=int(np.argmax(ei)) # first index breaks acquisition ties
        requested=LOWER+candidates[chosen]*(UPPER-LOWER);origin='GP_expected_improvement'
        gp_state=dict(x_normalized=xs.tolist(),rewards=ys.tolist(),kernel=str(gp.kernel_),
            kernel_log_theta=gp.kernel_.theta.tolist(),selected_candidate_index=chosen,
            selected_ei=float(ei[chosen]),candidate_set_sha256=r.fingerprint(candidates.tolist()))
    validate_parameters(requested)
    return dict(requested_parameters=requested.tolist(),applied_parameters=applied_parameters(requested),
        origin=origin,bo_rng_before=plain(state),bo_rng_after=plain(rng.bit_generator.state),
        fitted_gp=gp_state,gp_warnings=messages)


def replay_proposals(records,config):
    state=initial_rng(config);prefix=[]
    for record in records:
        expected=propose(prefix,state,config)
        r.require(record['proposal']==expected,'Deterministic proposal replay changed; refusing further evaluation.')
        r.require(record['requested_parameters']==expected['requested_parameters']
            and record['applied_parameters']==expected['applied_parameters'],'Persisted candidate differs from replay.')
        prefix.append(record);state=expected['bo_rng_after']
    return state


def top_candidates(records,k):
    r.require(len(records)>=k>=1,'Invalid confirmation candidate count.')
    return sorted(records,key=lambda v:(-v['summary']['mean_reward'],v['trial']))[:k]


def choose_confirmation(records):
    r.require(bool(records),'No completed confirmation candidates.')
    return min(records,key=lambda v:(-v['summary']['mean_reward'],v['trial']))


def make_blocks(validation_start,confirmation_start,final_start):
    spans=dict(bo_validation=dict(start=validation_start,capacity=10000),
        bo_confirmation=dict(start=confirmation_start,capacity=10000),
        final_test_reserved=dict(start=final_start,capacity=10000))
    for name,v in spans.items():
        r.require(type(v['start']) is int and 0<=v['start']<v['start']+v['capacity']<=2**32,'Invalid seed block: '+name)
    values=list(spans.items())
    for i,(name,a) in enumerate(values):
        for other,b in values[i+1:]:
            r.require(a['start']+a['capacity']<=b['start'] or b['start']+b['capacity']<=a['start'],
                'Seed capacities overlap: '+name+' / '+other)
    return spans


def role_seeds(config,role):
    r.require(role in ('bo_validation','bo_confirmation'),'Final-test reservation is never executable in Phase2.')
    n=config['episodes_per_trial'] if role=='bo_validation' else config['confirmation_episodes']
    first=config['seed_blocks'][role]['start']
    return list(range(first,first+n))


def phase1_files(directory):
    directory=Path(directory).resolve()
    return {str(p):r.hash_file(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def load_inputs(phase1_dir,device='cpu'):
    phase1_dir=Path(phase1_dir).resolve()
    completion=r.read_json(phase1_dir/'verification_results.json')
    r.require(completion.get('passed') is True and completion.get('schema')==r.SCHEMA_ID,'Phase1 not complete/verified.')
    inputs=r.load_experts(device)
    normalizer,calibration=r.load_normalizer(phase1_dir,inputs) # does not recalibrate
    # Verify default artifact without calling/reinterpreting it as an optimized loader.
    initial=torch.load(phase1_dir/'r1_router_initial.pt',map_location='cpu',weights_only=True)
    r.validate_router_record(initial,phase1_dir,inputs,normalizer)
    files=phase1_files(phase1_dir)
    files.update({str(r.ROOT/v['path']):v['file_sha256'] for v in r.PINS.values()})
    identity=dict(experts=copy.deepcopy(r.PINS),normalizer_state_sha256=r.state_hash(normalizer),
        normalizer_file_sha256=r.hash_file(phase1_dir/'r1_normalizer.pt'),
        calibration_complete_sha256=r.hash_file(phase1_dir/'calibration_complete.json'),
        calibration_manifest_sha256=r.hash_file(phase1_dir/'calibration_seed_manifest.json'),
        calibration_config_sha256=calibration['config_sha256'],
        phase1_verification_sha256=r.hash_file(phase1_dir/'verification_results.json'))
    return SimpleNamespace(inputs=inputs,normalizer=normalizer,phase1_dir=phase1_dir,
        identity=identity,input_file_sha256=files,variance={n:float(e.variance) for n,e in inputs.experts.items()})


class Phase2Policy:
    """Separate adapter; only native Router buffers may change between trials."""
    def __init__(self,bundle):
        self.bundle=bundle;self.inputs=bundle.inputs
        self.model=r.backend()[0].RegimeMoE(self.inputs.experts,bundle.normalizer).to(self.inputs.device).eval().requires_grad_(False)
        self.normalizer_hash=r.state_hash(self.model.normalizer)
        self.control=None;self.set_parameters(r.DEFAULT_PARAMETERS)

    def set_parameters(self,values):
        expected=applied_parameters(values)
        self.model.router.set_parameters(values)
        r.require(self.model.router.parameter_vector().tolist()==expected,'Native applied parameters differ.')
        self.expected_parameters=expected;self.router_hash=r.state_hash(self.model.router)
        self.control=None

    def set_control(self,label):
        r.require(label in CONTROLS,'Unknown frozen confirmation control.')
        self.set_parameters(r.DEFAULT_PARAMETERS);self.control=label

    def __call__(self,observations):
        r.require(r.state_hash(self.model.normalizer)==self.normalizer_hash,'Frozen normalization changed.')
        r.require(r.state_hash(self.model.router)==self.router_hash,'Router changed during evaluation.')
        x=torch.as_tensor(observations,dtype=torch.float32,device=self.inputs.device)
        r.require(x.ndim==2,'Expected batched native observations.')
        with torch.inference_mode():
            raw=r.extract_r1_total(x)
            if self.control in ('G','F','A'):
                name={'G':'generalist','F':'favorable','A':'adverse'}[self.control]
                action=self.model.experts[name].sample(x,True)[0]
                weights=torch.zeros((len(x),3),dtype=x.dtype,device=x.device)
                weights[:,r.EXPERT_ORDER.index(name)]=1.
                details=dict(weights=weights)
            else:
                action,details=self.model(x,raw,deterministic=True)
            details.update(raw_signals=raw,normalized_signals=self.model.normalizer(raw))
        r.validate_actions(action)
        return action,details

    def guard(self,files=False):
        r.guard_experts(self.inputs)
        r.require(all(float(e.variance)==self.bundle.variance[n] for n,e in self.inputs.experts.items()),'Expert scale changed.')
        r.require(not self.model.training and not self.model.normalizer.training
            and not any(p.requires_grad for p in self.model.parameters()),'Trainable/training MoE detected.')
        r.require(r.state_hash(self.model.normalizer)==self.normalizer_hash==self.bundle.identity['normalizer_state_sha256'],
            'Normalizer tensors changed.')
        r.require(r.state_hash(self.model.router)==self.router_hash,'Unexpected Router mutation.')
        if files:
            for name,sha in self.bundle.input_file_sha256.items():
                r.require(r.hash_file(name)==sha,'Frozen input file changed: '+name)


def csv_bytes(rows):
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=CSV_FIELDS)
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def validate_rows(rows,seeds):
    r.require(len(rows)==len(seeds) and len({v['seed'] for v in rows})==len(seeds),'Wrong/duplicate episode count.')
    by_seed={v['seed']:v for v in rows}
    r.require(set(by_seed)==set(seeds),'Wrong seed pairing/population.')
    ordered=[by_seed[seed] for seed in seeds]
    for row in ordered:
        r.require(row['market']=='strategic' and row['native_direction'] in ('buy','sell'),'Wrong market/diagnostic direction.')
        r.require(all(math.isfinite(float(row[k])) for k in CSV_FIELDS if k not in ('seed','market','native_direction')),'Nonfinite episode data.')
        r.require(type(row['steps']) is int and 1<=row['steps']<=10 and row['remaining_inventory']==0
            and 0<=row['completion_time']<=150 and 0<=row['passive_fill_share']<=1,'Incomplete/invalid native episode.')
        r.require(all(0<=row[k]<=1+1e-6 for k in ('action_market_mean','action_limit_mean','action_inactive_mean','wF_mean','wG_mean','wA_mean')),
            'Invalid allocation/weight diagnostics.')
        r.require(abs(sum(row[k] for k in ('wF_mean','wG_mean','wA_mean'))-1)<1e-6
            and abs(sum(row[k] for k in ('action_market_mean','action_limit_mean','action_inactive_mean'))-1)<1e-6,'Invalid diagnostic simplex.')
    return ordered


def read_episode_csv(path,seeds):
    with Path(path).open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream)
        r.require(reader.fieldnames==list(CSV_FIELDS),'Wrong reward CSV schema.')
        rows=[]
        for row in reader:
            r.require(None not in row and all(v is not None for v in row.values()),'Incomplete committed CSV row.')
            rows.append({k:row[k] if k in ('market','native_direction') else int(row[k]) if k in ('seed','steps') else float(row[k]) for k in CSV_FIELDS})
    return validate_rows(rows,seeds)


def summary(rows):
    r.require(bool(rows),'No complete native rewards.')
    def part(group):
        if not group:return dict(episodes=0,mean_reward=None,std_reward=None)
        values=np.asarray([v['reward'] for v in group],dtype=float)
        completion=np.asarray([v['completion_time'] for v in group],dtype=float)
        return dict(episodes=len(group),mean_reward=float(values.mean()),std_reward=float(values.std(ddof=1)) if len(group)>1 else 0.,
            mean_completion_time=float(completion.mean()),completion_time_quantiles=np.quantile(completion,[0,.25,.5,.75,1]).tolist(),
            passive_fill_share=float(np.mean([v['passive_fill_share'] for v in group])),
            mean_action_allocations={key:float(np.mean([v[key] for v in group])) for key in
                ('action_market_mean','action_limit_mean','action_inactive_mean')})
    result=part(rows);result['standard_error']=result['std_reward']/math.sqrt(len(rows))
    result['direction_subsets']={direction:part([v for v in rows if v['native_direction']==direction]) for direction in ('buy','sell')}
    return result


def inside(owner,relative):
    owner=Path(owner).resolve();path=(owner/relative).resolve()
    r.require(path.is_relative_to(owner),'Artifact path escapes experiment owner.')
    return path


def result_digest(record):return r.fingerprint(record)


def validate_result(owner,record,expected,config):
    for key,value in expected.items():r.require(record.get(key)==value,'Result provenance mismatch: '+key)
    r.require(record.get('config_sha256')==r.fingerprint(config) and record.get('frozen_identity')==config['frozen_identity'],
        'Result config/frozen identity mismatch.')
    for key in ('episode_csv','routing_trace','routing_diagnostics','attempt_proposal'):
        path=inside(owner,record[key]);r.require(r.hash_file(path)==record[key+'_sha256'],'Changed committed artifact: '+key)
    r.require(read_sealed(inside(owner,record['attempt_proposal']))==record['attempt_spec'],'Committed attempt parameters changed.')
    spec=record['attempt_spec']
    r.require(spec.get('config_sha256')==record['config_sha256'] and spec.get('frozen_identity')==record['frozen_identity']
        and spec.get('requested_parameters')==record['requested_parameters']
        and spec.get('applied_parameters')==record['applied_parameters'],'Attempt/result identity mismatch.')
    for key,value in spec.get('descriptor',{}).items():r.require(record.get(key)==value,'Attempt/result descriptor mismatch.')
    role=record['role'];rows=read_episode_csv(inside(owner,record['episode_csv']),role_seeds(config,role))
    r.require(record['summary']==summary(rows),'Persisted native rewards/summary mismatch.')
    r.require(record.get('native_execution_errors')==[],'A failed evaluation cannot be committed.')
    validate_parameters(record['requested_parameters'])
    r.require(record['applied_parameters']==applied_parameters(record['requested_parameters']),'Applied-parameter mismatch.')
    return rows


def read_trials(owner,config):
    owner=Path(owner);records=[];previous=r.fingerprint(config);missing=False
    for i in range(config['n_trials']):
        path=owner/'trials'/f'trial_{i:04d}'/'result.json'
        if not path.exists():missing=True;continue
        r.require(not missing,'Committed BO ledger has a gap.')
        record=read_sealed(path)
        validate_result(owner,record,dict(kind='bo_validation_result',role='bo_validation',trial=i,
            previous_result_sha256=previous,manifest_sha256=r.hash_file(owner/'validation_seed_manifest.json')),config)
        r.require(record['proposal']['bo_rng_before']==(records[-1]['proposal']['bo_rng_after'] if records else initial_rng(config)),
            'Persisted RNG chain mismatch.')
        records.append(record);previous=result_digest(record)
    for path in (owner/'trials').glob('trial_*/result.json'):
        r.require(path.parent.name in {f'trial_{i:04d}' for i in range(config['n_trials'])},'BO ledger exceeds configured budget.')
    return records


def optimizer_snapshot(owner,config,records):
    value=dict(kind='bo_optimizer_state',config_sha256=r.fingerprint(config),completed_trials=len(records),
        completed_result_sha256=[result_digest(v) for v in records],
        bo_rng_state=records[-1]['proposal']['bo_rng_after'] if records else initial_rng(config))
    path=Path(owner)/'optimizer_state'/f'state_{len(records):04d}.json'
    if path.exists():r.require(read_sealed(path)==value,'Optimizer snapshot differs from authoritative commits.')
    else:write_sealed(path,value)
    return value


def validate_snapshots(owner,config,records):
    for path in sorted((Path(owner)/'optimizer_state').glob('state_*.json')):
        value=read_sealed(path);n=value['completed_trials']
        r.require(path.name==f'state_{n:04d}.json' and 0<=n<=len(records),'Invalid optimizer snapshot prefix.')
        expected=dict(kind='bo_optimizer_state',config_sha256=r.fingerprint(config),completed_trials=n,
            completed_result_sha256=[result_digest(v) for v in records[:n]],
            bo_rng_state=records[n-1]['proposal']['bo_rng_after'] if n else initial_rng(config))
        r.require(value==expected,'Changed optimizer snapshot/RNG state.')


@contextlib.contextmanager
def exclusive_lock(owner):
    """OS lock is released on interruption; lock file is never a stale PID gate."""
    path=Path(owner)/'.run.lock';stream=path.open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error:raise RuntimeError('Another process owns this experiment.') from error
        else:
            import fcntl
            try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as error:raise RuntimeError('Another process owns this experiment.') from error
        yield
    finally:
        stream.close()


def audit_seeds(config,owner=None):
    """No blanket owner exclusion: allow only recognized same-run role evidence."""
    report=r.training.audit_tools.audit_seed_history([r.ROOT],config['seed_blocks'])
    accepted=[]
    for role,candidate in report['candidates'].items():
        remaining=[];block=config['seed_blocks'][role]
        for hit in candidate['overlaps']:
            own=False
            if owner is not None:
                path=Path(hit['source']);owner_path=Path(owner).resolve()
                if path.is_relative_to(owner_path):
                    rel=path.relative_to(owner_path).as_posix();kind=hit['evidence_type'];context=hit['context']
                    whole=hit['seed_start']==block['start'] and hit['seed_end']==block['start']+block['capacity']-1
                    manifests={'validation_seed_manifest.json':'bo_validation','confirmation_seed_manifest.json':'bo_confirmation',
                               'final_test_reservation.json':'final_test_reserved'}
                    core=rel in ('run_config.json','seed_reservations.json','selected_router.pt')
                    if kind=='reserved_configured' and whole:
                        own=(core and (context.endswith('/seed_blocks/'+role) or context.endswith('/seed_plan/'+role)))
                        own=own or (rel in manifests and manifests[rel]==role and context.endswith('/candidate_block'))
                    if role in ('bo_validation','bo_confirmation'):
                        first=block['start'];n=config['episodes_per_trial'] if role=='bo_validation' else config['confirmation_episodes']
                        small=first<=hit['seed_start']<=hit['seed_end']<first+n
                        if small and kind=='selected_manifest' and manifests.get(rel)==role:own=True
                        pattern=(r'trials/trial_\d{4}/attempt_\d{4}/(episodes\.csv|routing_trace\.json)' if role=='bo_validation' else
                            r'(confirmation/rank_\d{2}|controls/(G|F|A|R1_default))/attempt_\d{4}/(episodes\.csv|routing_trace\.json)')
                        known_index=True
                        if rel.startswith('trials/trial_'):
                            match=re.match(r'trials/trial_(\d{4})/',rel)
                            known_index=match is not None and int(match.group(1))<config['n_trials']
                        if rel.startswith('confirmation/rank_'):
                            match=re.match(r'confirmation/rank_(\d{2})/',rel)
                            known_index=match is not None and int(match.group(1))<config['top_k']
                        if small and known_index and re.fullmatch(pattern,rel) and kind in ('executed_episode_reward','configured_seed_without_reward','candidate_reset_exposure'):
                            own=True
            if own:accepted.append(dict(hit,reason='Strict same-config resume; known same-run role artifact only.'))
            else:remaining.append(hit)
        candidate['overlaps']=remaining
        candidate['local_status']='collision' if remaining else 'no_unapproved_local_collision_found'
    report['accepted_same_run_evidence']=accepted
    r.training.audit_tools.require_clean_audit(report)
    return report


def paired_comparison(candidate,control,replicates,seed):
    r.require([v['seed'] for v in candidate]==[v['seed'] for v in control],'Unpaired confirmation rows.')
    delta=np.array([a['reward']-b['reward'] for a,b in zip(candidate,control)],dtype=float)
    rng=np.random.default_rng(seed);means=[]
    for start in range(0,replicates,128):
        n=min(128,replicates-start)
        means.extend(delta[rng.integers(len(delta),size=(n,len(delta)))].mean(1).tolist())
    lo,hi=np.quantile(means,[.025,.975]);tol=1e-12
    return dict(episodes=len(delta),mean_difference=float(delta.mean()),ci95=[float(lo),float(hi)],
        win_rate=float((delta>tol).mean()),tie_rate=float((np.abs(delta)<=tol).mean()),
        caveat='Descriptive paired episode bootstrap on confirmation selection data; not an unbiased held-out significance claim.')


def load_selected(owner,phase1_dir=None,device='cpu'):
    """Strict deployment loader: checks evidence, never refits a GP or simulates."""
    owner=Path(owner).resolve();config=read_sealed(owner/'run_config.json')['config']
    r.require(read_sealed(owner/'run_config.json')['config_sha256']==r.fingerprint(config),'Run configuration hash mismatch.')
    r.require(config['schema']==r.SCHEMA_ID and config['kind']=='strategic_r1_total_phase2_bo'
        and config['market']==r.MARKET and config['signal_schema']==r.signal_schema(),'Wrong Phase2 market/schema.')
    r.require(config['architecture']==r.ARCHITECTURE and config['expert_order']==list(r.EXPERT_ORDER)
        and config['lower']==LOWER.tolist() and config['upper']==UPPER.tolist()
        and config['parameter_names']==list(PARAMETER_NAMES) and config['controls']==list(CONTROLS)
        and config['selection_method']==SELECTION_METHOD and config['final_test_run'] is False,
        'Wrong Phase2 architecture, search/selection contract or final-test status.')
    r.require(config['mode'] in ('research','pipeline_check') and 1<=config['top_k']<=config['n_trials']
        and 2<=config['n_initial']<=config['n_trials'],'Invalid Phase2 mode/budget.')
    blocks=config['seed_blocks']
    r.require(blocks==make_blocks(blocks['bo_validation']['start'],blocks['bo_confirmation']['start'],
        blocks['final_test_reserved']['start']),'Wrong Phase2 seed capacities.')
    r.verify_frozen_sources(config['source_sha256'], (set(r.source_identity()) | set(PHASE2_SOURCES))
                            - {'regimemoe/common/paths.py'})
    recorded_phase1=recorded_location(config['phase1_dir'])
    selected_phase1=recorded_phase1 if phase1_dir is None else Path(phase1_dir).resolve()
    r.require(selected_phase1==recorded_phase1,'Different Phase1 directory.')
    bundle=load_inputs(selected_phase1,device)
    r.require(bundle.identity==config['frozen_identity'],'Wrong frozen expert/normalizer identity.')
    complete=read_sealed(owner/'complete.json')
    r.require(complete['config_sha256']==r.fingerprint(config) and complete['final_test_run'] is False,'Invalid Phase2 completion.')
    r.require(complete['selected_checkpoint_sha256']==r.hash_file(owner/'selected_router.pt'),'Selected checkpoint changed.')
    records=read_trials(owner,config)
    r.require(len(records)==config['n_trials'],'BO ledger incomplete.')
    for filename,role in [('validation_seed_manifest.json','bo_validation'),('confirmation_seed_manifest.json','bo_confirmation'),
                          ('final_test_reservation.json','final_test_reserved')]:
        item=r.read_json(owner/filename)
        r.require(item.get('role')==role and item.get('config_sha256')==r.fingerprint(config)
            and item.get('candidate_block')==config['seed_blocks'][role]
            and item.get('schema')==r.SCHEMA_ID and item.get('mode')==config['mode'],'Wrong selected-run seed manifest.')
        if role=='final_test_reserved':r.require(item.get('executable') is False and 'seeds' not in item,'Final test must remain a reservation.')
        else:r.require(item.get('seeds')==role_seeds(config,role),'Wrong selected-run seed list.')
    plan=read_sealed(owner/'confirmation_plan.json')
    expected_top=[v['trial'] for v in top_candidates(records,config['top_k'])]
    r.require(plan['trials']==expected_top and plan['config_sha256']==r.fingerprint(config),'Confirmation plan/ranking changed.')
    r.require(plan['validation_result_sha256']==[result_digest(records[i]) for i in expected_top]
        and plan['confirmation_manifest_sha256']==r.hash_file(owner/'confirmation_seed_manifest.json'),'Confirmation plan evidence changed.')
    confirmations=[]
    for rank,trial in enumerate(expected_top):
        value=read_sealed(owner/'confirmation'/f'rank_{rank:02d}'/'result.json')
        validate_result(owner,value,dict(kind='confirmation_result',role='bo_confirmation',trial=trial,
            rank=rank,manifest_sha256=r.hash_file(owner/'confirmation_seed_manifest.json')),config)
        r.require(value['requested_parameters']==records[trial]['requested_parameters']
            and value['applied_parameters']==records[trial]['applied_parameters'],'Confirmation candidate changed.')
        confirmations.append(value)
    controls={}
    for label in CONTROLS:
        value=read_sealed(owner/'controls'/label/'result.json')
        validate_result(owner,value,dict(kind='confirmation_control',role='bo_confirmation',control=label,
            manifest_sha256=r.hash_file(owner/'confirmation_seed_manifest.json')),config)
        r.require(value['requested_parameters']==r.DEFAULT_PARAMETERS,'Control Router configuration changed.')
        controls[label]=value
    chosen=choose_confirmation(confirmations)
    payload=torch.load(owner/'selected_router.pt',map_location='cpu',weights_only=True)
    r.require(isinstance(payload,dict) and set(payload)=={'metadata','metadata_sha256','router_state_dict'},'Missing/malformed optimized checkpoint fields.')
    record=payload['metadata'];r.require(payload['metadata_sha256']==r.fingerprint(record),'Selected metadata checksum mismatch.')
    expected=dict(kind='strategic_r1_total_optimized_router',schema=r.SCHEMA_ID,format_version=2,
        market=r.MARKET,architecture=r.ARCHITECTURE,signal_schema=r.signal_schema(),expert_order=list(r.EXPERT_ORDER),
        frozen_identity=bundle.identity,config_sha256=r.fingerprint(config),selection_method=SELECTION_METHOD,
        selected_bo_trial=chosen['trial'],requested_parameters=chosen['requested_parameters'],
        applied_parameters=chosen['applied_parameters'],validation_result_sha256=result_digest(records[chosen['trial']]),
        confirmation_result_sha256=result_digest(chosen),validation_summary=records[chosen['trial']]['summary'],
        confirmation_summary=chosen['summary'],confirmation_plan_sha256=r.hash_file(owner/'confirmation_plan.json'),
        final_test_run=False,final_evaluated=False,
        bo_optimized=config['mode']=='research',mode=config['mode'],source_sha256=config['source_sha256'])
    r.require(record==expected,'Wrong optimized Router/provenance/selection metadata.')
    r.require(complete['selected_trial']==chosen['trial'] and complete['validation_results']==[result_digest(v) for v in records]
        and complete['confirmation_results']==[result_digest(v) for v in confirmations],'Completion evidence mismatch.')
    r.require(complete['frozen_identity']==bundle.identity and complete['control_results']=={k:result_digest(v) for k,v in controls.items()}
        and complete['report_sha256']==r.hash_file(owner/'PHASE2_RESULTS.json'),'Control/report completion evidence changed.')
    policy=Phase2Policy(bundle);policy.set_parameters(record['requested_parameters'])
    state=payload['router_state_dict'];expected_state=policy.model.router.state_dict()
    r.require(set(state)==set(expected_state) and all(isinstance(state[k],torch.Tensor)
        and state[k].dtype==expected_state[k].dtype and state[k].shape==expected_state[k].shape
        and torch.equal(state[k].cpu(),expected_state[k].cpu()) for k in expected_state),
        'Malformed or mismatched Router buffers.')
    policy.model.router.load_state_dict(state,strict=True);policy.guard(files=True)
    return policy,record
