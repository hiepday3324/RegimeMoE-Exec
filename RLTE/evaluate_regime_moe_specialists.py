"""Held-out causal-regime specialization diagnostics; no router, BO or training.

G/F-best/A-best/F-final/A-final share the SAME fresh episode seeds within each
regime. This is seed-paired V6 evaluation, not continuous-stream A3 evaluation.
Checkpoint choices are fixed by validation/final-update before any test reward.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_regime_moe_specialists as training

ROOT=training.ROOT
require=training.require
read_json=training.read_json
v6=training.v6
write_json=training.original.write_json
write_csv=training.original.write_csv


class DiagnosticPool:
    """Observe existing worker messages; never alter actions, seeds or responses."""
    def __init__(self,pool):self.pool=pool;self.current={};self.paths={}
    def exchange(self,command,entries):
        if command=='step':
            for slot,action in entries:
                signals,info=self.current[slot]
                self.paths[slot].append(dict(raw_signals=np.asarray(signals,dtype=float).tolist(),time=info['time'],
                    inventory=info['volume'],action=np.asarray(action,dtype=float).tolist()))
        result=self.pool.exchange(command,entries)
        if command=='start':
            self.current={slot:(signals,info) for slot,obs,signals,info in result};self.paths={slot:[] for slot in self.current}
        elif command=='step':
            for slot,obs,reward,done,signals,info in result:
                if not done:self.current[slot]=(signals,info)
        return result


def routing_mismatch(path,regime,calibration,normalizer):
    raw=np.array([r['raw_signals'] for r in path],dtype=float)
    pressure=np.asarray(v6.start_pressure(raw,calibration))
    router_std=normalizer['std'].cpu()
    require((router_std>0).all() and int(normalizer['count'])>=2,'Invalid frozen router normalization.')
    # Match SignalNormalizer.forward float32 arithmetic; this never fits statistics.
    router_z=((torch.as_tensor(raw,dtype=torch.float32)*normalizer['signs'].cpu()
               -normalizer['mean'].cpu())/router_std).numpy()
    expected=1 if regime=='favorable' else -1
    return dict(decisions=len(path),instantaneous_pressure_opposite_fraction=float((pressure*expected<0).mean()),
        instantaneous_pressure_neutral_fraction=float((pressure==0).mean()),
        any_pressure_sign_flip=bool((pressure*expected<0).any()),
        router_standardized_equal_weight_proxy_opposite_fraction=float((router_z.mean(1)*expected<0).mean()),
        initial_pressure=float(pressure[0]),initial_router_standardized_equal_weight_proxy=float(router_z[0].mean()),
        router_z_mean=router_z.mean(0).tolist(),
        interpretation='Diagnostic proxies only. No symbolic router prediction, BO, regime relabeling or normalizer fitting.')


def diagnostic_evaluate(pool,model,jobs,device,regime,calibration,normalizer):
    rows=[]
    with training.isolated_rng():
        for start in range(0,len(jobs),128):
            chunk=jobs[start:start+128];trace=DiagnosticPool(pool);torch.manual_seed(50000000+chunk[0][1])
            part=v6.rollout_jobs(trace,training.infer(model,True),chunk,device)
            for slot,row in enumerate(part):
                path=trace.paths[slot];require(len(path)==row['steps'],'Trace/episode length mismatch.')
                row['routing_mismatch']=routing_mismatch(path,regime,calibration,normalizer)
            rows.extend(part)
    training.verify_rows(rows,regime,calibration)
    return rows


def policy_summary(rows):
    summary=training.original.reward_summary(rows)
    fills=np.array([r['passive_fill_rate'] for r in rows],dtype=float)
    actions=np.array([r['mean_action'] for r in rows],dtype=float)
    names=['market','L1','L2','L3','L4','L5','inactive']
    summary.update(passive_fill_rate_mean=float(fills.mean()),passive_fill_rate_std=float(fills.std(ddof=1)),
        action_allocations={name:dict(mean=float(actions[:,i].mean()),std_episode_means=float(actions[:,i].std(ddof=1))) for i,name in enumerate(names)},
        allocations_semantics='equal episode weight; intended fractions, not rounded/executed volumes')
    mismatch=[r['routing_mismatch'] for r in rows];steps=np.array([r['steps'] for r in rows],dtype=float)
    summary['training_routing_mismatch']=dict(
        episode_fraction_with_pressure_sign_flip=float(np.mean([m['any_pressure_sign_flip'] for m in mismatch])),
        decision_weighted_pressure_opposite_fraction=float(np.average([m['instantaneous_pressure_opposite_fraction'] for m in mismatch],weights=steps)),
        decision_weighted_router_proxy_opposite_fraction=float(np.average([m['router_standardized_equal_weight_proxy_opposite_fraction'] for m in mismatch],weights=steps)),
        note='Training conditions on t0, while routing would use instantaneous signals and all-step G normalization. Proxies do not certify actual routing decisions.')
    return summary


def compare(reference,candidate,reference_label,candidate_label,seed,replicates):
    stats,rows=training.original.paired_statistics(reference,candidate,seed,replicates)
    stats['difference_definition']=candidate_label+' minus '+reference_label
    stats['candidate_win_rate']=stats.pop('i_win_rate');stats['reference_win_rate']=stats.pop('l_win_rate')
    stats['pairing_unit']='same independent fresh episode seed and t0 stratum across policies; not continuous RNG stream ordinal'
    rows=[dict(seed=r['seed'],reward_reference=r['reward_L'],reward_candidate=r['reward_I'],difference=r['difference_I_minus_L']) for r in rows]
    return stats,rows


def verify_training_run(directory,config,g_info):
    require(config['runner_sha256']==training.hash_file(training.__file__) and config['v6_runner_sha256']==training.V6_SHA,
            'Trainer/source hash changed.')
    require(config['loader_sha256']==training.hash_file(training.original.__file__)==training.LOADER_SHA,'Checkpoint loader source changed.')
    require(config['generalist_file_sha256']==g_info['checkpoint_sha256'] and config['generalist_state_sha256']==g_info['expert_sha256']
            and config['generalist_config_sha256']==g_info['config_sha256'] and config['calibration']==g_info['regime_calibration'],
            'Different G or regime calibration.')
    require(config['native_source_sha256']==g_info['training_config']['source_sha256'],'Native source mismatch.')
    require(config['market']=='flow' and config['lots']==20 and config['action_std']==training.STD and config['learning_rate']==1e-4,
            'Wrong specialist experiment.')
    if config['mode']=='research':
        require((config['updates_per_expert'],config['accepted_per_update'],config['validation_every'],config['validation_episodes'])==
                (300,1280,20,300),'Research training budget/validation differs from the registered protocol.')
    else:require(config['mode']=='pipeline_check','Unknown training mode.')
    training.check_seed_plan(config['seed_plan'],g_info)
    complete=read_json(directory/'complete.json');require(complete['config_sha256']==v6.configuration_fingerprint(config),'Training completion config mismatch.')
    hashes={str(directory/'run_config.json'):training.hash_file(directory/'run_config.json'),str(directory/'complete.json'):training.hash_file(directory/'complete.json')}
    for stage in training.REGIMES:
        record=read_json(directory/stage/'stage_complete.json')
        require(record==complete['stages'][stage] and record['updates']==config['updates_per_expert']
                and record['episodes']==config['updates_per_expert']*config['accepted_per_update'],'Incomplete training stage.')
        for name,digest in record['artifact_sha256'].items():
            path=directory/stage/name;require(training.hash_file(path)==digest,'Stage artifact checksum changed: '+str(path));hashes[str(path)]=digest
    return hashes


def run_evaluation(train_dir,output,device='cpu',workers=2,*,check_pipeline=False,episodes=10000,
                   bootstrap_seed=20261031,replicates=10000,seed_status='unverified',history_note='',protocol_note=''):
    train_dir=Path(train_dir).resolve();output=Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(train_dir),'Use a NEW output outside training artifacts.')
    require(not output.is_relative_to(training.GENERALIST.parent.parent),'Cannot write into the G experiment.')
    run=read_json(train_dir/'run_config.json');config=run['config']
    require(run['config_sha256']==v6.configuration_fingerprint(config),'Run config fingerprint mismatch.')
    require((config['mode']=='pipeline_check')==check_pipeline,'Smoke/research mode mismatch.')
    require(check_pipeline or bool(protocol_note.strip()),'Agree an evaluation protocol before running final held-out data.')
    require(episodes>=2 and workers>0 and replicates>=100,'Invalid evaluation settings.')
    torch.set_num_threads(1);base,g,g_info=training.load_generalist(training.GENERALIST,device)
    hashes=verify_training_run(train_dir,config,g_info)
    hashes.update(g_info['checked_artifacts']);hashes[str(Path(__file__).resolve())]=training.hash_file(__file__)
    hashes[str(Path(training.__file__).resolve())]=training.hash_file(training.__file__)
    models={'G':g};provenance={'G':dict(checkpoint=g_info['checkpoint'],state_sha256=g_info['expert_sha256'],selected_update=400)}
    for stage,prefix in [('favorable','F'),('adverse','A')]:
        for suffix,selection in [('best','validation_best'),('final','final_update')]:
            path=train_dir/stage/(suffix+'_checkpoint.pt')
            model,meta=training.load_specialist(path,config,stage,selection,base,device)
            label=prefix+'_'+suffix;models[label]=model
            provenance[label]=dict(checkpoint=str(path),file_sha256=training.hash_file(path),state_sha256=state_hash(model),
                                   selected_update=meta['selected_update'],selection=selection)
    output.mkdir(parents=True,exist_ok=False)
    if not check_pipeline:
        audit=training.original.audit_seed_history([ROOT],starts=tuple(config['seed_plan']['test_'+r]['start'] for r in training.REGIMES),episodes=1000000,exclude=[output])
        write_json(output/'seed_provenance.json',audit)
        observed=[e for c in audit['candidates'] for e in c['local_interval_hits'] if e['kind'].startswith('observed')]
        require(not observed or seed_status=='historical','Previously recorded test episodes require historical status or a new approved block.')
        require(seed_status!='confirmatory' or (not observed and bool(history_note.strip())),'Confirmatory status requires an explicit history declaration.')
    else:seed_status='functional_check_only'
    write_json(output/'evaluation_config.json',dict(training_config=config,policies=provenance,device=device,workers=workers,
        episodes_per_regime=episodes,bootstrap_seed=bootstrap_seed,bootstrap_replicates=replicates,deterministic=True,
        seed_status=seed_status,external_history_note=history_note,protocol_note=protocol_note,
        checkpoint_selection_uses_validation_only=True,test_used_for_tuning=False,router_or_bo_run=False,
        calibration=config['calibration'],all_step_router_normalizer={k:v.cpu().tolist() for k,v in g_info['router_normalizer_state'].items()},
        source_sha256=hashes))
    pool=v6.CpuMarketPool(ROOT,20,workers,allowed_market='flow');report=dict(scenarios={},comparisons={},best_vs_final={})
    try:
        for index,regime in enumerate(training.REGIMES):
            jobs=training.selected_jobs(pool,regime,episodes,config['seed_plan']['test_'+regime],config['calibration'])
            write_json(output/(regime+'_seed_manifest.json'),dict(regime=regime,candidate_block=config['seed_plan']['test_'+regime],
                seeds=[j[1] for j in jobs],selection='t0 pressure only, before any action; fixed across G/F/A best/final'))
            results={};report['scenarios'][regime]={};report['comparisons'][regime]={};report['best_vs_final'][regime]={}
            for label,model in models.items():
                training.original.check_unchanged(hashes)
                rows=diagnostic_evaluate(pool,model,jobs,device,regime,config['calibration'],g_info['router_normalizer_state'])
                require([r['seed'] for r in rows]==[j[1] for j in jobs],'Unpaired test episode order.')
                results[label]=rows;summary=policy_summary(rows);report['scenarios'][regime][label]=summary
                write_csv(output/(regime+'_'+label+'_episodes.csv'),rows)
                print(f'[specialization] {regime} {label}: {summary["mean_reward"]:.6f} +/- {summary["std_reward"]:.6f}',flush=True)
            for j,label in enumerate(('F_best','A_best','F_final','A_final')):
                stats,paired=compare(results['G'],results[label],'G',label,bootstrap_seed+100*index+j,replicates)
                report['comparisons'][regime][label+'_minus_G']=stats
                write_csv(output/(regime+'_'+label+'_minus_G_paired.csv'),paired)
            for j,prefix in enumerate(('F','A')):
                stats,paired=compare(results[prefix+'_final'],results[prefix+'_best'],prefix+'_final',prefix+'_best',bootstrap_seed+100*index+10+j,replicates)
                report['best_vs_final'][regime][prefix]=stats
                write_csv(output/(regime+'_'+prefix+'_best_minus_final_paired.csv'),paired)
    finally:pool.close()
    report.update(interpretation='Assess both own-regime and cross-regime performance. These results do not select checkpoints or tune settings.',
        training_routing_mismatch_scope='Initial vs instantaneous pressure and all-step-normalized proxy; no actual symbolic router/BO tested.')
    write_json(output/'specialization_report.json',report)
    training.original.check_unchanged(hashes)
    for label,model in models.items():training.original.freeze_check(model,provenance[label]['state_sha256'])
    write_json(output/'complete.json',dict(passed=True,all_input_files_unchanged=True,router_or_bo_run=False,check_pipeline=check_pipeline))
    return report


state_hash=training.state_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--check-pipeline',action='store_true');mode.add_argument('--run-evaluation',action='store_true')
    parser.add_argument('--train-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--episodes-per-regime',type=int,default=10000);parser.add_argument('--bootstrap-seed',type=int,default=20261031)
    parser.add_argument('--bootstrap-replicates',type=int,default=10000)
    parser.add_argument('--seed-status',choices=('unverified','historical','confirmatory'),default='unverified')
    parser.add_argument('--seed-history-note',default='');parser.add_argument('--protocol-note',default='')
    args=parser.parse_args();require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable.')
    run_evaluation(args.train_dir,args.output_dir,args.device,args.workers,check_pipeline=args.check_pipeline,
        episodes=4 if args.check_pipeline else args.episodes_per_regime,bootstrap_seed=args.bootstrap_seed,
        replicates=200 if args.check_pipeline else args.bootstrap_replicates,seed_status=args.seed_status,
        history_note=args.seed_history_note,protocol_note=args.protocol_note)


if __name__=='__main__':main()
