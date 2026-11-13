"""User-invoked Phase2 full9D BO for frozen Strategic20 R1-Total.

Implementation is unverified until the user runs the supplied tests. Importing
this module does not calibrate, simulate, optimize or write experiment outputs.
"""
from __future__ import annotations

from regimemoe.common.paths import source_path

import argparse
import csv
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from regimemoe.routing.r1 import strategic_router_r1_bo as b

r=b.r
RESEARCH_DEFAULTS=dict(n_trials=96,n_initial=16,episodes_per_trial=256,confirmation_episodes=512,top_k=5,bo_candidates=512)
SMOKE_DEFAULTS=dict(n_trials=4,n_initial=2,episodes_per_trial=8,confirmation_episodes=8,top_k=2,bo_candidates=16)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-pipeline',action='store_true',help='Small BO check on a separate private seed allocation.')
    mode.add_argument('--run-optimization',action='store_true',help='Explicitly authorize the configured research BO workload.')
    mode.add_argument('--preflight-only',action='store_true',help='Read-only input/seed audit; allocate no experiment owner.')
    mode.add_argument('--inspect-selected',action='store_true',help='Strict-load completed selection; no GP fit or simulation.')
    p.add_argument('--phase1-dir',type=Path,default=r.ROOT/'regime_market_runs/strategic20_R1_total_phase1')
    p.add_argument('--output-dir',type=Path,required=True)
    for flag in ('n-trials','n-initial','episodes-per-trial','confirmation-episodes','top-k','bo-candidates'):
        p.add_argument('--'+flag,type=int,default=None)
    p.add_argument('--bo-seed',type=int,default=0)
    p.add_argument('--validation-seed-start',type=int,default=400000000)
    p.add_argument('--confirmation-seed-start',type=int,default=410000000)
    p.add_argument('--final-test-seed-start',type=int,default=420000000)
    p.add_argument('--smoke-seed-start',type=int,default=2340000000,
                   help='Candidate private base; smoke reserves3adjacent10000-seed capacities, never research blocks.')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after-trials',type=int,default=None,
                   help='Absolute committed-trial target; when specified, stop before confirmation even at n-trials.')
    p.add_argument('--bootstrap-replicates',type=int,default=2000)
    args=p.parse_args(argv)
    defaults=SMOKE_DEFAULTS if args.check_pipeline else RESEARCH_DEFAULTS
    for key,value in defaults.items():
        if getattr(args,key) is None:setattr(args,key,value)
    r.require(2<=args.n_initial<=args.n_trials<=9999,'Need2<=n-initial<=n-trials<=9999.')
    r.require(1<=args.top_k<=args.n_trials and 1<=args.episodes_per_trial<=10000
        and 1<=args.confirmation_episodes<=10000 and args.bo_candidates>=1,'Invalid candidate/episode budget.')
    r.require(0<=args.bo_seed<2**32-900000 and 1<=args.workers<=8 and args.bootstrap_replicates>=100,'Invalid seed/workers/bootstrap budget.')
    r.require(args.stop_after_trials is None or 0<=args.stop_after_trials<=args.n_trials,'Invalid stop-after-trials.')
    if args.check_pipeline:
        r.require(args.n_trials<=8 and args.n_initial<=4 and args.top_k<=3 and args.episodes_per_trial<=16
            and args.confirmation_episodes<=16 and args.bo_candidates<=64,'Pipeline check budget must remain small.')
        r.require('smoke' in args.output_dir.name.lower(),'Pipeline check requires a separate directory named with smoke.')
    return args


def make_config(args,bundle):
    research=b.make_blocks(args.validation_seed_start,args.confirmation_seed_start,args.final_test_seed_start)
    if args.check_pipeline:
        blocks=b.make_blocks(args.smoke_seed_start,args.smoke_seed_start+10000,args.smoke_seed_start+20000)
        for private in blocks.values():
            for other in research.values():
                r.require(private['start']+private['capacity']<=other['start'] or other['start']+other['capacity']<=private['start'],
                    'Smoke cannot use any research validation/confirmation/final capacity.')
    else:blocks=research
    runtime=r.backend()[0].runtime_metadata()
    sources=dict(r.source_identity(),**{name:r.hash_file(source_path(name)) for name in b.PHASE2_SOURCES})
    gpu=None
    if args.device=='cuda':
        r.require(torch.cuda.is_available(),'CUDA unavailable.')
        gpu=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
            tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),tf32_cudnn=bool(torch.backends.cudnn.allow_tf32))
    return dict(kind='strategic_r1_total_phase2_bo',schema=r.SCHEMA_ID,mode='pipeline_check' if args.check_pipeline else 'research',
        market=r.MARKET,architecture=r.ARCHITECTURE,signal_schema=r.signal_schema(),expert_order=list(r.EXPERT_ORDER),
        phase1_dir=str(bundle.phase1_dir),frozen_identity=bundle.identity,
        **{key:getattr(args,key) for key in RESEARCH_DEFAULTS},
        bo_seed=args.bo_seed,lower=b.LOWER.tolist(),upper=b.UPPER.tolist(),parameter_names=list(b.PARAMETER_NAMES),
        bo_algorithm='V6 ConstantKernel*Matern(nu=2.5)+WhiteKernel; normalized inputs; EI; fixed reproducible uniform candidate sets',
        ei_xi=.01,gp_alpha=1e-6,trial0='native_default',n_initial_includes_default=True,
        seed_blocks=blocks,population='Unconditioned natural Strategic20; complete SELL20 episodes; no direction/reward filtering.',
        deterministic=True,batch_episodes=64,trace_episodes_per_evaluation=2,collapse_threshold=.9,
        device=args.device,workers=args.workers,worker_change_on_resume='rejected',gpu=gpu,
        versions=runtime['versions'],git_commit=runtime['git_commit'],source_sha256=sources,
        thread_environment={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        torch_num_threads=torch.get_num_threads(),selection_method=b.SELECTION_METHOD,
        controls=list(b.CONTROLS),bootstrap_replicates=args.bootstrap_replicates,bootstrap_seed=args.bo_seed+900000,
        reward_tie_tolerance=1e-12,reward_std_ddof=1,objective='Mean terminal native execution reward of the actual fused policy.',
        confirmation_is_selection_data=True,final_test_run=False,global_history='unverified')


def manifest(config,role):
    value=dict(schema=r.SCHEMA_ID,role=role,config_sha256=r.fingerprint(config),candidate_block=config['seed_blocks'][role],
        population=config['population'],mode=config['mode'],global_history='unverified')
    if role=='final_test_reserved':value.update(executable=False,purpose='Reservation only; Phase2 has no final-test evaluator.')
    else:value.update(seeds=b.role_seeds(config,role),evidence_type='selected_manifest')
    return value


def verify_manifests(owner,config):
    for name,role in [('validation_seed_manifest.json','bo_validation'),('confirmation_seed_manifest.json','bo_confirmation'),
                      ('final_test_reservation.json','final_test_reserved')]:
        r.require(r.read_json(Path(owner)/name)==manifest(config,role),'Changed seed manifest: '+name)


def create_owner(owner,config,audit):
    owner.mkdir(parents=True,exist_ok=False)
    # mkdir is the new-owner claim after successful preflight; a concurrent new
    # process cannot claim it. No existing directory is adopted as a fresh run.
    b.write_sealed(owner/'run_config.json',dict(config=config,config_sha256=r.fingerprint(config)))
    r.write_json_new(owner/'seed_provenance.json',audit)
    r.write_json_new(owner/'seed_reservations.json',dict(owner=str(owner),seed_blocks=config['seed_blocks'],
        mode=config['mode'],schema=r.SCHEMA_ID,global_history='unverified',final_test_run=False))
    for name,role in [('validation_seed_manifest.json','bo_validation'),('confirmation_seed_manifest.json','bo_confirmation'),
                      ('final_test_reservation.json','final_test_reserved')]:r.write_json_new(owner/name,manifest(config,role))


class EpisodeJournal:
    def __init__(self,path):
        self.stream=Path(path).open('x',encoding='utf-8',newline='')
        self.writer=csv.DictWriter(self.stream,fieldnames=b.CSV_FIELDS);self.writer.writeheader();self.flush()
    def flush(self):self.stream.flush();os.fsync(self.stream.fileno())
    def append(self,row):self.writer.writerow(row);self.flush()
    def close(self):self.stream.close()


def routing_diagnostics(rows,config):
    def describe(group):
        w=np.array([v['weights'] for v in group]);raw=np.array([v['raw'] for v in group]);z=np.array([v['z'] for v in group])
        return dict(decisions=len(group),weights_mean=w.mean(0).tolist(),weights_std=w.std(0).tolist(),
            weights_quantiles=np.quantile(w,[.05,.5,.95],axis=0).tolist(),collapse_fraction=float((w.max(1)>=config['collapse_threshold']).mean()),
            raw_signal_mean=raw.mean(0).tolist(),raw_signal_std=raw.std(0).tolist(),
            normalized_signal_mean=z.mean(0).tolist(),normalized_signal_std=z.std(0).tolist())
    return dict(expert_order=list(r.EXPERT_ORDER),feature_names=list(r.FEATURE_NAMES),
        all_decisions=describe(rows),by_decision_time={str(t):describe([v for v in rows if v['time']==t]) for t in sorted({v['time'] for v in rows})},
        by_native_direction={d:describe([v for v in rows if v['direction']==d]) for d in ('buy','sell') if any(v['direction']==d for v in rows)},
        interpretation='Available pre-termination decisions, not independent samples. Late-time survivor denominators differ. Own-order/price endogeneity remains.')


def evaluate_policy(pool,policy,seeds,config,journal):
    """Lean native collector: no full observation archive for BO trials."""
    policy.guard(files=True);episodes=[];trace=[];diagnostics=[]
    trace_seeds=set(seeds[:config['trace_episodes_per_evaluation']])
    for first in range(0,len(seeds),config['batch_episodes']):
        jobs=dict(enumerate(seeds[first:first+config['batch_episodes']]))
        starts=pool.exchange('start',[(slot,'strategic',seed,None) for slot,seed in jobs.items()])
        r.require({v[0] for v in starts}==set(jobs),'Worker reset slot mismatch.')
        active={slot:(obs,raw,info) for slot,obs,raw,info in starts}
        accum={slot:dict(rewards=[],actions=[],weights=[],decisions=[],traces=[]) for slot in jobs}
        for _ in range(10):
            if not active:break
            slots=sorted(active);states=np.stack([active[slot][0] for slot in slots]);expected_raw=r.extract_r1_total(states)
            for index,slot in enumerate(slots):
                r.require(np.array_equal(active[slot][1],expected_raw[index]),'R0/wrong-slot data in R1 evaluation.')
                r.require(active[slot][2]['volume']>0,'Terminal observation supplied to policy.')
            actions,details=policy(states) # only observations, never private direction/info/reward
            actions=actions.cpu().numpy();weights=details['weights'].cpu().numpy()
            raw=details['raw_signals'].cpu().numpy();z=details['normalized_signals'].cpu().numpy()
            requests=[]
            for index,slot in enumerate(slots):
                item=accum[slot];info=active[slot][2];time_now=float(info['time'])
                item['actions'].append(actions[index].copy());item['weights'].append(weights[index].copy())
                item['decisions'].append(dict(time=time_now,raw=raw[index].tolist(),z=z[index].tolist(),weights=weights[index].tolist()))
                if jobs[slot] in trace_seeds:
                    row=dict(seed=jobs[slot],time=time_now,inventory_before=float(info['volume']),
                        raw_signals=raw[index].tolist(),normalized_signals=z[index].tolist(),weights=weights[index].tolist(),
                        fused_action=actions[index].tolist(),rounded_target_lots=r.rounded_lots(actions[index],info['volume']))
                    if 'expert_actions' in details:row['expert_actions']=details['expert_actions'][index].cpu().tolist()
                    item['traces'].append(row)
                requests.append((slot,actions[index]))
            next_active={}
            for slot,obs,reward,done,raw,info in pool.exchange('step',requests):
                item=accum[slot];item['rewards'].append(float(reward))
                if item['traces']:
                    item['traces'][-1].update(step_reward=float(reward),inventory_after=float(info['volume']))
                if done:
                    r.require(info['volume']==0 and math.isclose(sum(item['rewards']),float(info['reward']),rel_tol=0,abs_tol=1e-8),
                        'Native reward/terminal inventory reconciliation failed.')
                    mean_action=np.mean(item['actions'],axis=0);mean_weights=np.mean(item['weights'],axis=0)
                    row=dict(seed=jobs[slot],market='strategic',reward=float(info['reward']),native_direction=str(info['strategic_direction']),
                        steps=len(item['rewards']),completion_time=float(info['time']),remaining_inventory=float(info['volume']),
                        passive_fill_share=float(info['passive_fill_rate']),action_market_mean=float(mean_action[0]),
                        action_limit_mean=float(mean_action[1:6].sum()),action_inactive_mean=float(mean_action[6]),
                        wF_mean=float(mean_weights[0]),wG_mean=float(mean_weights[1]),wA_mean=float(mean_weights[2]))
                    journal.append(row);episodes.append(row);trace.extend(item['traces'])
                    diagnostics.extend(dict(v,direction=row['native_direction']) for v in item['decisions'])
                else:next_active[slot]=(obs,raw,info)
            active=next_active
        r.require(not active,'Native episodes exceeded10decisions or did not complete.')
        print(f'[evaluation] {len(episodes)}/{len(seeds)} complete natural Strategic20 episodes',flush=True)
    policy.guard(files=True)
    return b.validate_rows(episodes,seeds),trace,routing_diagnostics(diagnostics,config)


def evaluate_once(owner,config,policy,pool,parent,descriptor,requested,proposal=None,previous=None):
    parent=Path(parent);role=descriptor['role'];seeds=b.role_seeds(config,role)
    manifest_name='validation_seed_manifest.json' if role=='bo_validation' else 'confirmation_seed_manifest.json'
    expected=dict(descriptor,manifest_sha256=r.hash_file(owner/manifest_name))
    if previous is not None:expected['previous_result_sha256']=previous
    spec=dict(descriptor=expected,config_sha256=r.fingerprint(config),frozen_identity=config['frozen_identity'],
        requested_parameters=list(requested),applied_parameters=b.applied_parameters(requested),proposal=proposal)
    committed=parent/'result.json'
    if committed.exists():
        record=b.read_sealed(committed);b.validate_result(owner,record,expected,config)
        r.require(record['attempt_spec']==spec,'Persisted evaluation candidate/config differs.')
        return record
    parent.mkdir(parents=True,exist_ok=True)
    for path in sorted(parent.glob('attempt_*/proposal.json')):
        r.require(b.read_sealed(path)==spec,'Interrupted attempt proposal differs from deterministic replay.')
    old=[int(p.name[8:]) for p in parent.glob('attempt_[0-9][0-9][0-9][0-9]') if p.is_dir()]
    attempt=parent/f'attempt_{max(old,default=-1)+1:04d}';attempt.mkdir(exist_ok=False)
    b.write_sealed(attempt/'proposal.json',spec)
    started=time.monotonic();journal=EpisodeJournal(attempt/'episodes.csv')
    try:
        _,trace,diagnostics=evaluate_policy(pool,policy,seeds,config,journal)
        journal.close()
        rows=b.read_episode_csv(attempt/'episodes.csv',seeds)
        r.write_json_new(attempt/'routing_trace.json',dict(predeclared_seeds=seeds[:config['trace_episodes_per_evaluation']],decisions=trace))
        r.write_json_new(attempt/'routing_diagnostics.json',diagnostics)
        policy.guard(files=True);r.verify_sources(config['source_sha256'])
        record=dict(expected,config_sha256=r.fingerprint(config),frozen_identity=config['frozen_identity'],
            requested_parameters=list(requested),applied_parameters=b.applied_parameters(requested),
            summary=b.summary(rows),duration_seconds=time.monotonic()-started,native_execution_errors=[],attempt_spec=spec)
        if proposal is not None:record['proposal']=proposal
        for key,name in [('episode_csv','episodes.csv'),('routing_trace','routing_trace.json'),
                         ('routing_diagnostics','routing_diagnostics.json'),('attempt_proposal','proposal.json')]:
            record[key]=(attempt/name).relative_to(owner).as_posix();record[key+'_sha256']=r.hash_file(attempt/name)
        b.validate_result(owner,record,expected,config)
        b.write_sealed(committed,record) # only authoritative evaluation commit
        return record
    except BaseException as error:
        journal.close()
        r.write_json_new(attempt/'error.json',dict(kind='incomplete_attempt_error',error_type=type(error).__name__,
            message=str(error),counted_as_completed=False,seconds=time.monotonic()-started))
        raise


def finish(owner,config,policy,records,confirmations,controls):
    selected=b.choose_confirmation(confirmations);trial=selected['trial']
    policy.set_parameters(selected['requested_parameters']);policy.guard(files=True)
    metadata=dict(kind='strategic_r1_total_optimized_router',schema=r.SCHEMA_ID,format_version=2,
        market=r.MARKET,architecture=r.ARCHITECTURE,signal_schema=r.signal_schema(),expert_order=list(r.EXPERT_ORDER),
        frozen_identity=policy.bundle.identity,config_sha256=r.fingerprint(config),selection_method=b.SELECTION_METHOD,
        selected_bo_trial=trial,requested_parameters=selected['requested_parameters'],applied_parameters=selected['applied_parameters'],
        validation_result_sha256=b.result_digest(records[trial]),confirmation_result_sha256=b.result_digest(selected),
        validation_summary=records[trial]['summary'],confirmation_summary=selected['summary'],
        confirmation_plan_sha256=r.hash_file(owner/'confirmation_plan.json'),
        final_test_run=False,final_evaluated=False,bo_optimized=config['mode']=='research',mode=config['mode'],source_sha256=config['source_sha256'])
    artifact=dict(metadata=metadata,metadata_sha256=r.fingerprint(metadata),
        router_state_dict={k:v.detach().cpu().clone() for k,v in policy.model.router.state_dict().items()})
    checkpoint=owner/'selected_router.pt'
    if checkpoint.exists():
        old=torch.load(checkpoint,map_location='cpu',weights_only=True)
        r.require(old['metadata']==metadata and old['metadata_sha256']==artifact['metadata_sha256']
            and set(old['router_state_dict'])==set(artifact['router_state_dict'])
            and all(torch.equal(old['router_state_dict'][k],v) for k,v in artifact['router_state_dict'].items()),'Existing selection differs.')
    else:r.save_torch_new(checkpoint,artifact)
    selected_rows=b.read_episode_csv(b.inside(owner,selected['episode_csv']),b.role_seeds(config,'bo_confirmation'))
    comparisons={}
    for i,label in enumerate(b.CONTROLS):
        control_rows=b.read_episode_csv(b.inside(owner,controls[label]['episode_csv']),b.role_seeds(config,'bo_confirmation'))
        comparisons[label]=b.paired_comparison(selected_rows,control_rows,config['bootstrap_replicates'],config['bootstrap_seed']+i)
    progression=[]
    for i,value in enumerate(records):
        best=min(records[:i+1],key=lambda v:(-v['summary']['mean_reward'],v['trial']))
        progression.append(dict(trial=i,mean_reward=value['summary']['mean_reward'],std_reward=value['summary']['std_reward'],
            best_trial_so_far=best['trial'],best_validation_mean=best['summary']['mean_reward'],duration_seconds=value['duration_seconds']))
    alpha=torch.softmax(policy.model.router.beta,-1).cpu().tolist()
    report=dict(schema=r.SCHEMA_ID,mode=config['mode'],selected_trial=trial,selection_method=b.SELECTION_METHOD,
        validation_progression=progression,validation_summary=records[trial]['summary'],confirmation_summary=selected['summary'],
        confirmation_controls={k:v['summary'] for k,v in controls.items()},paired_confirmation_comparisons=comparisons,
        parameters=dict(zip(b.PARAMETER_NAMES,selected['applied_parameters'])),alpha=alpha,
        per_signal=[dict(signal=name,beta=selected['applied_parameters'][i],alpha=alpha[i],
            theta=selected['applied_parameters'][i+3],tau=selected['applied_parameters'][i+6]) for i,name in enumerate(r.FEATURE_NAMES)],
        selected_routing_diagnostics=r.read_json(b.inside(owner,selected['routing_diagnostics'])),
        frozen_inputs_unchanged=True,normalizer_refitted=False,final_test_run=False,global_seed_history='unverified',
        seed_preflight_sha256=r.hash_file(owner/'seed_provenance.json'),
        limitations=['Confirmation is used to select among top-k; paired intervals are descriptive, not fresh held-out significance.',
            'Total MOF contains own orders; price/flow are endogenous to the fused policy.',
            'Normalizer population is selected-G calibration, not optimized-MoE occupancy.',
            'One set of frozen experts/training seed; no claim about training-seed robustness.'])
    for name,value in [('PHASE2_RESULTS.json',report)]:
        if (owner/name).exists():r.require(b.read_sealed(owner/name)==value,'Existing final report differs.')
        else:b.write_sealed(owner/name,value)
    done=dict(kind='strategic_r1_total_phase2_complete',config_sha256=r.fingerprint(config),
        selected_trial=trial,selected_checkpoint_sha256=r.hash_file(checkpoint),
        validation_results=[b.result_digest(v) for v in records],confirmation_results=[b.result_digest(v) for v in confirmations],
        control_results={k:b.result_digest(v) for k,v in controls.items()},report_sha256=r.hash_file(owner/'PHASE2_RESULTS.json'),
        frozen_identity=policy.bundle.identity,final_test_run=False)
    if (owner/'complete.json').exists():r.require(b.read_sealed(owner/'complete.json')==done,'Existing completion differs.')
    else:b.write_sealed(owner/'complete.json',done)


def run(args):
    if args.inspect_selected:
        policy,record=b.load_selected(args.output_dir,args.phase1_dir,args.device)
        print(json.dumps(dict(selection=record,report=b.read_sealed(args.output_dir/'PHASE2_RESULTS.json')),indent=2),flush=True)
        policy.guard(files=True);return
    torch.set_num_threads(1)
    owner=args.output_dir.resolve();base=(r.ROOT/'regime_market_runs').resolve()
    r.require(owner.parent==base,'Output must be a new direct child of regime_market_runs, never inside an old experiment.')
    r.require(args.resume or not owner.exists(),'Output already exists; use a NEW name or exact --resume.')
    bundle=b.load_inputs(args.phase1_dir,args.device);config=make_config(args,bundle)
    if args.resume:
        saved=b.read_sealed(owner/'run_config.json')
        r.require(saved==dict(config=config,config_sha256=r.fingerprint(config)),
            'Resume source/config/runtime/checkpoint mismatch; worker/device changes are not supported.')
        verify_manifests(owner,config)
        records=b.read_trials(owner,config);b.validate_snapshots(owner,config,records);b.replay_proposals(records,config)
    try:audit=b.audit_seeds(config,owner=owner if args.resume else None)
    except r.training.audit_tools.SeedCollisionError as error:
        print(str(error),flush=True)
        print(json.dumps(dict(audit_schema='rejected_phase2_seed_preflight',candidates=error.report['candidates'],
            coverage_gaps=error.report.get('coverage_gaps',[]),global_history='unverified',ownership_created=False),indent=2),flush=True)
        raise # no owner/ownership files created on failure
    if args.preflight_only:
        print(json.dumps(dict(audit_schema=audit['audit_schema'],candidates=audit['candidates'],coverage_gaps=audit['coverage_gaps'],
            global_history='unverified',ownership_created=False),indent=2),flush=True);return
    if not args.resume:create_owner(owner,config,audit)
    with b.exclusive_lock(owner):
        r.require(b.read_sealed(owner/'run_config.json')==dict(config=config,config_sha256=r.fingerprint(config)),'Owner configuration changed.')
        verify_manifests(owner,config)
        records=b.read_trials(owner,config);b.validate_snapshots(owner,config,records)
        state=b.replay_proposals(records,config);b.optimizer_snapshot(owner,config,records)
        if (owner/'complete.json').exists():
            policy,_=b.load_selected(owner,args.phase1_dir,args.device);policy.guard(files=True)
            print('[Phase2] already complete; no evaluations repeated',flush=True);return
        if args.stop_after_trials is not None and len(records)>=args.stop_after_trials:
            print(f'[Phase2] stopped with {len(records)} committed trials; confirmation not started',flush=True);return
        policy=b.Phase2Policy(bundle)
        pool=r.training.v6.CpuMarketPool(r.ROOT,20,args.workers,backend_module='regimemoe.routing.r1.strategic_router_r1_common',allowed_market='strategic')
        try:
            for index in range(len(records),config['n_trials']):
                proposal=b.propose(records,state,config);policy.set_parameters(proposal['requested_parameters'])
                previous=b.result_digest(records[-1]) if records else r.fingerprint(config)
                value=evaluate_once(owner,config,policy,pool,owner/'trials'/f'trial_{index:04d}',
                    dict(kind='bo_validation_result',role='bo_validation',trial=index),proposal['requested_parameters'],proposal,previous)
                records.append(value);state=proposal['bo_rng_after'];b.optimizer_snapshot(owner,config,records)
                print(f'[BO] {index+1}/{config["n_trials"]}: mean={value["summary"]["mean_reward"]:.6f}',flush=True)
                if args.stop_after_trials is not None and len(records)>=args.stop_after_trials:
                    print('[Phase2] explicit trial stop reached; resume without stop flag for confirmation',flush=True);return
            top=b.top_candidates(records,config['top_k'])
            plan=dict(config_sha256=r.fingerprint(config),trials=[v['trial'] for v in top],
                validation_result_sha256=[b.result_digest(v) for v in top],
                confirmation_manifest_sha256=r.hash_file(owner/'confirmation_seed_manifest.json'))
            if (owner/'confirmation_plan.json').exists():r.require(b.read_sealed(owner/'confirmation_plan.json')==plan,'Confirmation plan changed.')
            else:b.write_sealed(owner/'confirmation_plan.json',plan)
            controls={}
            for label in b.CONTROLS:
                policy.set_control(label)
                controls[label]=evaluate_once(owner,config,policy,pool,owner/'controls'/label,
                    dict(kind='confirmation_control',role='bo_confirmation',control=label),r.DEFAULT_PARAMETERS)
            confirmations=[]
            for rank,value in enumerate(top):
                policy.set_parameters(value['requested_parameters'])
                confirmations.append(evaluate_once(owner,config,policy,pool,owner/'confirmation'/f'rank_{rank:02d}',
                    dict(kind='confirmation_result',role='bo_confirmation',rank=rank,trial=value['trial']),value['requested_parameters']))
            finish(owner,config,policy,records,confirmations,controls)
            print('[Phase2] BO + confirmation complete; final-test reservation was NOT executed',flush=True)
        finally:
            pool.close();policy.guard(files=True)


if __name__=='__main__':run(parse_args())
