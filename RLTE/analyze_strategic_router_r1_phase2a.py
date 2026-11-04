"""Read-only Phase2A verification/diagnostics from persisted Strategic20 results.

No environment is constructed or stepped. No policy action is inferred, no GP
is fitted/replayed, and no Router/normalizer/expert is optimized or updated.
The user must run verification and analysis; importing this file does neither.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

# This reader must not create bytecode next to sealed Phase1/Phase2 modules.
sys.dont_write_bytecode=True
import numpy as np

ROOT=Path(__file__).resolve().parent
DEFAULT_PHASE2=ROOT/'regime_market_runs/strategic20_R1_total_BO96'
DEFAULT_OUTPUT=ROOT/'regime_market_runs/strategic20_R1_total_phase2a_diagnostics_v1'
EXPERTS=('F','G','A')
SIGNALS=('total_mof','short_term_price_drift','cumulative_price_change')
PRIMARY_POLICIES=('G','F','A','R1_default','R1_optimized')
QUANTILES=(0.,.01,.05,.1,.25,.5,.75,.9,.95,.99,1.)
CAVEAT='Confirmation-set descriptive paired estimates; selection/exploratory multiplicity remains. Not an independent final-test significance claim.'


class IntegrityFailure(ValueError):
    def __init__(self,stage,message,checks=None):
        super().__init__(stage+': '+message);self.stage=stage;self.checks=[] if checks is None else checks


def require(value,message):
    if not value:raise ValueError(message)


def hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):digest.update(part)
    return digest.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def snapshot(paths):
    result={}
    for entry in paths:
        entry=Path(entry).resolve()
        files=entry.rglob('*') if entry.is_dir() else [entry]
        for path in files:
            if path.is_file() and path.name!='.run.lock':result[str(path.resolve())]=hash_file(path)
    return result


def unchanged(before):
    changed=[name for name,digest in before.items() if not Path(name).is_file() or hash_file(name)!=digest]
    require(not changed,'Protected input files changed during offline verification/analysis: '+repr(changed))


def validate_rows_and_join(policies,seeds,reference='G'):
    """Exact key join; never pair by CSV row position or intersect/drop rows."""
    require(reference in policies,'Missing reference control.')
    require(len(seeds)==len(set(seeds)) and all(type(seed) is int for seed in seeds),'Invalid manifest seeds.')
    expected=set(seeds);maps={}
    for label,rows in policies.items():
        found={}
        for row in rows:
            seed=row.get('seed')
            require(type(seed) is int and seed not in found,f'{label}: duplicate/invalid seed {seed!r}')
            require(row.get('market')=='strategic',f'{label}/{seed}: wrong market')
            require(row.get('native_direction') in ('buy','sell'),f'{label}/{seed}: missing/invalid direction')
            require(math.isfinite(float(row.get('reward',float('nan')))),f'{label}/{seed}: nonfinite reward')
            require(row.get('remaining_inventory')==0 and type(row.get('steps')) is int
                and 1<=row['steps']<=10 and 0<=row.get('completion_time',-1)<=150,f'{label}/{seed}: incomplete/invalid episode')
            found[seed]=row
        require(set(found)==expected,f'{label}: seed coverage mismatch; missing={sorted(expected-set(found))}, extra={sorted(set(found)-expected)}')
        maps[label]=found
    for seed in seeds:
        direction=maps[reference][seed]['native_direction']
        for label,found in maps.items():
            require(found[seed]['native_direction']==direction,f'Direction mismatch for seed {seed}: {reference}={direction}, {label}={found[seed]["native_direction"]}')
    return {label:[found[seed] for seed in seeds] for label,found in maps.items()}


def derived_seed(base,label):
    return int.from_bytes(hashlib.sha256((str(base)+':'+label).encode()).digest()[:8],'big')


def paired_statistics(candidate,reference,replicates,bootstrap_seed,tie_atol=1e-12):
    require(replicates>=10000,'At least10000paired bootstrap replicates are required.')
    x=np.asarray(candidate,dtype=np.float64);y=np.asarray(reference,dtype=np.float64)
    require(x.ndim==y.ndim==1 and x.shape==y.shape,'Pair arrays must be1D with identical lengths.')
    require(np.isfinite(x).all() and np.isfinite(y).all(),'Nonfinite paired rewards.')
    require(tie_atol>=0 and math.isfinite(tie_atol),'Invalid tie tolerance.')
    n=len(x)
    if not n:return dict(status='unavailable_empty_subset',n=0,candidate_mean=None,reference_mean=None,mean_difference=None,median_difference=None,
        std_difference=None,standard_error=None,ci95=None,win_rate=None,loss_rate=None,tie_rate=None,
        fraction_worse_than_reference=None,difference_quantiles=None,worst_tail=None,bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=replicates,tie_atol=tie_atol,caveat=CAVEAT)
    delta=x-y;rng=np.random.default_rng(bootstrap_seed);boot=[]
    for first in range(0,replicates,128):
        count=min(128,replicates-first)
        boot.extend(delta[rng.integers(n,size=(count,n))].mean(1).tolist())
    q=np.quantile(delta,QUANTILES);low,high=np.quantile(boot,[.025,.975])
    tail=max(1,int(math.ceil(.05*n)));ordered=np.sort(delta)
    return dict(status='available' if n>=2 else 'single_episode_degenerate_uncertainty',n=n,
        candidate_mean=float(x.mean()),reference_mean=float(y.mean()),mean_difference=float(delta.mean()),
        median_difference=float(np.median(delta)),std_difference=float(delta.std(ddof=1)) if n>=2 else None,
        standard_error=float(delta.std(ddof=1)/math.sqrt(n)) if n>=2 else None,ci95=[float(low),float(high)],
        win_rate=float((delta>tie_atol).mean()),loss_rate=float((delta<-tie_atol).mean()),tie_rate=float((np.abs(delta)<=tie_atol).mean()),
        fraction_worse_than_reference=float((delta<-tie_atol).mean()),
        difference_quantiles={str(p):float(v) for p,v in zip(QUANTILES,q)},
        worst_tail=dict(definition='Mean of lowest ceil(5%*n) observed paired differences, at least1.',
            episodes=tail,mean_difference=float(ordered[:tail].mean()),minimum=float(ordered[0]),
            negative_difference_mean=float(delta[delta<0].mean()) if (delta<0).any() else None),
        bootstrap_seed=bootstrap_seed,bootstrap_replicates=replicates,tie_atol=tie_atol,caveat=CAVEAT)


def make_oracles(rewards,directions):
    directions=np.asarray(directions)
    require(directions.ndim==1 and np.isin(directions,['buy','sell']).all(),'Invalid native direction labels for oracle.')
    arrays={name:np.asarray(rewards[name],dtype=float) for name in ('G','F','A')}
    require(all(value.shape==directions.shape and np.isfinite(value).all() for value in arrays.values()),'Oracle rewards not aligned.')
    buy=directions=='buy'
    return dict(Oracle_GF=np.where(buy,arrays['F'],arrays['G']),Oracle_GA=np.where(buy,arrays['G'],arrays['A']),
        Oracle_FA=np.where(buy,arrays['F'],arrays['A']))


def sigmoid(value):return np.exp(-np.logaddexp(0.,-np.asarray(value,dtype=np.float64)))


def symbolic_details(z,parameters):
    z=np.asarray(z,dtype=float);p=np.asarray(parameters,dtype=float)
    require(z.ndim>=1 and z.shape[-1]==3 and p.shape==(9,) and np.isfinite(z).all() and np.isfinite(p).all() and (p[3:]>0).all(),
        'Invalid symbolic inputs.')
    alpha=np.exp(p[:3]-p[:3].max());alpha/=alpha.sum()
    mf=sigmoid((z-p[3:6])/p[6:]);ma=sigmoid((-z-p[3:6])/p[6:])
    ef=(mf*alpha).sum(-1);ea=(ma*alpha).sum(-1);eg=1-np.abs(ef-ea)
    evidence=np.stack((ef,eg,ea),axis=-1);weights=evidence/evidence.sum(-1,keepdims=True)
    return dict(alpha=alpha,favorable=mf,adverse=ma,evidence=evidence,weights=weights)


def signal_activation(parameters,normalizer):
    mean=np.asarray(normalizer['mean'],dtype=float);std=np.asarray(normalizer['std'],dtype=float)
    require(mean.shape==std.shape==(3,) and np.isfinite([mean,std]).all() and (std>0).all()
        and normalizer['signs']==[1.,1.,1.],'Unexpected frozen normalization contract.')
    p=np.asarray(parameters,dtype=float);details=symbolic_details(np.zeros((1,3)),p);alpha=details['alpha'];rows=[]
    for i,name in enumerate(SIGNALS):
        theta=p[i+3];tau=p[i+6]
        row=dict(signal=name,beta=float(p[i]),alpha=float(alpha[i]),theta=float(theta),tau=float(tau),
            frozen_mean=float(mean[i]),frozen_std=float(std[i]),
            favorable_raw_midpoint=float(mean[i]+std[i]*theta),adverse_raw_midpoint=float(mean[i]-std[i]*theta),
            raw_temperature=float(std[i]*tau),
            favorable_raw_p10=float(mean[i]+std[i]*(theta-tau*math.log(9))),
            favorable_raw_p90=float(mean[i]+std[i]*(theta+tau*math.log(9))),
            adverse_raw_p10=float(mean[i]-std[i]*(theta-tau*math.log(9))),
            adverse_raw_p90=float(mean[i]-std[i]*(theta+tau*math.log(9))),
            standardized_raw_zero=float(-mean[i]/std[i]),
            favorable_at_raw_zero=float(sigmoid((-mean[i]/std[i]-theta)/tau)),
            adverse_at_raw_zero=float(sigmoid((mean[i]/std[i]-theta)/tau)))
        rows.append(row)
    zmax=(1-mean[0])/std[0];zmin=(-1-mean[0])/std[0]
    fmax=float(sigmoid((zmax-p[3])/p[6]));amax=float(sigmoid((-zmin-p[3])/p[6]))
    bounds=dict(native_total_MOF_support=[-1.,1.],MOF_favorable_membership_max=fmax,MOF_adverse_membership_max=amax,
        F_weight_upper_bound=float(alpha[0]*fmax+alpha[1:].sum()),A_weight_upper_bound=float(alpha[0]*amax+alpha[1:].sum()),
        derivation='For sigmoid memberships in[0,1], eF<=alpha_M*max(mF_M)+sum(other alpha). Normalization denominator=1+2*min(eF,eA)>=1, hence wF<=eF; analogous forA.',
        scope='Analytic bounds given frozen calibration, applied parameters and native MOF support; not measured activation frequencies or reward effects.')
    return rows,bounds


def weighted_episode_utilization(rows):
    w=np.array([[row['wF_mean'],row['wG_mean'],row['wA_mean']] for row in rows],dtype=float)
    count=np.array([row['steps'] for row in rows],dtype=int)
    require(len(rows)>0 and np.isfinite(w).all() and (count>=1).all(),'No valid episode weight summaries.')
    require((w>=-1e-6).all() and (w<=1+1e-6).all() and np.allclose(w.sum(1),1,atol=1e-6,rtol=0),
        'Invalid episode routing-weight simplex.')
    return dict(episodes=len(rows),decisions=int(count.sum()),decision_weighted_mean=np.average(w,axis=0,weights=count).tolist(),
        episode_weighted_mean=w.mean(0).tolist(),episode_mean_weight_quantiles=np.quantile(w,[.05,.5,.95],axis=0).tolist(),
        episode_mean_argmax_fraction={name:float((w.argmax(1)==i).mean()) for i,name in enumerate(EXPERTS)},
        episode_mean_argmax_tie_rule='First expert in F,G,A order; this is NOT a decision-level dominance rate.')


def verify_routing_aggregates(diagnostic,rows,normalizer,collapse_threshold):
    require(diagnostic.get('expert_order')==['favorable','generalist','adverse']
        and diagnostic.get('feature_names')==list(SIGNALS),'Wrong routing diagnostics schema.')
    mean=np.asarray(normalizer['mean']);std=np.asarray(normalizer['std']);groups={'ALL':rows}
    groups.update({direction.upper():[v for v in rows if v['native_direction']==direction] for direction in ('buy','sell')})
    utilization={}
    for label,group in groups.items():
        if not group:
            require(label.lower() not in diagnostic['by_native_direction'],'Unexpected direction aggregate without episodes.')
            utilization[label]=dict(status='unavailable_empty_subset');continue
        block=diagnostic['all_decisions'] if label=='ALL' else diagnostic['by_native_direction'][label.lower()]
        stats=weighted_episode_utilization(group)
        require(block['decisions']==stats['decisions'],'Routing decision count differs from complete episode steps.')
        np.testing.assert_allclose(block['weights_mean'],stats['decision_weighted_mean'],atol=5e-6,rtol=0)
        for key in ('weights_mean','weights_std','raw_signal_mean','raw_signal_std','normalized_signal_mean','normalized_signal_std'):
            values=np.asarray(block[key],dtype=float);require(values.shape==(3,) and np.isfinite(values).all(),'Invalid aggregate field '+key)
            if key.endswith('std'):require((values>=0).all(),'Negative aggregate standard deviation.')
        q=np.asarray(block['weights_quantiles'],dtype=float)
        require(q.shape==(3,3) and np.isfinite(q).all() and (q>=-1e-6).all() and (q<=1+1e-6).all()
            and (np.diff(q,axis=0)>=-1e-8).all(),'Invalid saved decision weight quantiles.')
        require(0<=block['collapse_fraction']<=1 and abs(block['collapse_fraction']*block['decisions']-round(block['collapse_fraction']*block['decisions']))<1e-5,
            'Invalid collapse fraction/count.')
        np.testing.assert_allclose(block['normalized_signal_mean'],(np.asarray(block['raw_signal_mean'])-mean)/std,atol=5e-6,rtol=0)
        np.testing.assert_allclose(block['normalized_signal_std'],np.asarray(block['raw_signal_std'])/std,atol=5e-6,rtol=0)
        utilization[label]=dict(status='available',**stats,
            saved_decision_weight_quantiles=block['weights_quantiles'],saved_decision_weight_std=block['weights_std'],
            saved_decision_collapse_fraction=block['collapse_fraction'],collapse_threshold=collapse_threshold,
            quantile_scope='Saved full decision quantiles at.05,.50,.95; hash-verified, not reconstructed from episode means.',
            full_decision_argmax_fractions=None,full_decision_entropy=None,
            limitation='Episode means cannot recover per-decision entropy, per-expert argmax fractions or collapse attribution.')
    times=diagnostic['by_decision_time'];expected={float(15*i):sum(v['steps']>i for v in rows) for i in range(10)}
    require({float(t) for t in times}=={t for t,n in expected.items() if n},'Wrong native decision-time availability.')
    for t,block in times.items():require(block['decisions']==expected[float(t)],'Per-time count differs from episode steps.')
    total=diagnostic['all_decisions']['decisions']
    for partition in (list(times.values()),list(diagnostic['by_native_direction'].values())):
        require(sum(v['decisions'] for v in partition)==total,'Routing partition count mismatch.')
        for prefix in ('weights','raw_signal','normalized_signal'):
            aggregate=sum(v['decisions']*np.asarray(v[prefix+'_mean']) for v in partition)/total
            variance=sum(v['decisions']*(np.asarray(v[prefix+'_std'])**2+(np.asarray(v[prefix+'_mean'])-aggregate)**2) for v in partition)/total
            np.testing.assert_allclose(aggregate,diagnostic['all_decisions'][prefix+'_mean'],atol=5e-6,rtol=0)
            np.testing.assert_allclose(np.sqrt(variance),diagnostic['all_decisions'][prefix+'_std'],atol=5e-6,rtol=0)
        collapse=sum(v['decisions']*v['collapse_fraction'] for v in partition)/total
        require(abs(collapse-diagnostic['all_decisions']['collapse_fraction'])<1e-8,'Routing collapse partition mismatch.')
    return utilization


def verify_trace(trace,rows,parameters,normalizer,config,round_lots):
    expected_seeds=[row['seed'] for row in rows][:config['trace_episodes_per_evaluation']]
    require(trace.get('predeclared_seeds')==expected_seeds,'Trace subset was not the predeclared confirmation prefix.')
    by_seed={row['seed']:row for row in rows};seen=set();out=[];activation=[]
    mean=np.asarray(normalizer['mean']);std=np.asarray(normalizer['std'])
    for entry in trace['decisions']:
        seed=entry['seed'];time=float(entry['time']);key=(seed,time)
        require(seed in expected_seeds and key not in seen,'Unknown/duplicate trace seed/time.')
        seen.add(key);raw=np.asarray(entry['raw_signals'],dtype=float);z=np.asarray(entry['normalized_signals'],dtype=float)
        weights=np.asarray(entry['weights'],dtype=float);action=np.asarray(entry['fused_action'],dtype=np.float32)
        experts=np.asarray(entry['expert_actions'],dtype=np.float32);inventory=float(entry['inventory_before'])
        require(raw.shape==z.shape==weights.shape==(3,) and experts.shape==(3,7) and action.shape==(7,),'Malformed selected trace shape.')
        require(np.isfinite([raw,z,weights]).all() and np.isfinite(experts).all() and np.isfinite(action).all(),'Nonfinite trace.')
        require(-1-1e-6<=raw[0]<=1+1e-6 and inventory>0 and inventory==int(inventory),'Invalid native trace MOF/inventory.')
        if time==0:require(raw[2]==0,'Raw cumulative change at reset must be zero.')
        np.testing.assert_allclose(z,(raw-mean)/std,atol=5e-6,rtol=1e-5)
        symbolic=symbolic_details(z,parameters)
        np.testing.assert_allclose(weights,symbolic['weights'],atol=5e-6,rtol=1e-5)
        require((weights>=0).all() and abs(weights.sum()-1)<1e-6 and (action>=0).all() and abs(float(action.sum())-1)<1e-6,
            'Invalid saved routing/action simplex.')
        np.testing.assert_allclose(experts.sum(1),np.ones(3),atol=1e-6,rtol=0)
        require((experts>=0).all(),'Negative saved expert action.')
        np.testing.assert_allclose(action,(weights.astype(np.float32)[:,None]*experts).sum(0),atol=5e-6,rtol=1e-5)
        actual_lots=round_lots(action,inventory)
        require(actual_lots==entry['rounded_target_lots'],'Trace lot conversion does not match persisted native target replica.')
        expert_lots=[round_lots(expert,inventory) for expert in experts]
        entropy=float(-(weights*np.log(np.maximum(weights,1e-300))).sum())
        row=dict(seed=seed,time=time,native_direction=by_seed[seed]['native_direction'],inventory=inventory,
            entropy=entropy,normalized_entropy=entropy/math.log(3),dominant_expert=EXPERTS[int(weights.argmax())],
            dominant_tie=bool(np.isclose(weights,weights.max(),atol=1e-12,rtol=0).sum()>1),
            collapse=bool(weights.max()>=config['collapse_threshold']),
            wF=float(weights[0]),wG=float(weights[1]),wA=float(weights[2]),
            L1_action_difference_G=float(np.abs(action-experts[1]).sum()),
            fused_G_target_lots_equal=actual_lots==expert_lots[1],
            target_lot_L1_difference_G=sum(abs(a-b) for a,b in zip(actual_lots,expert_lots[1])),
            fused_target_lots=actual_lots,G_target_lots=expert_lots[1],F_target_lots=expert_lots[0],A_target_lots=expert_lots[2])
        out.append(row)
        for i,name in enumerate(SIGNALS):activation.append(dict(seed=seed,time=time,signal=name,raw=float(raw[i]),z=float(z[i]),
            mF=float(symbolic['favorable'][i]),mA=float(symbolic['adverse'][i]),
            alpha_mF=float(symbolic['alpha'][i]*symbolic['favorable'][i]),alpha_mA=float(symbolic['alpha'][i]*symbolic['adverse'][i])))
    for seed in expected_seeds:
        n=by_seed[seed]['steps'];require({t for s,t in seen if s==seed}=={float(15*i) for i in range(n)},'Trace missing/extra decisions.')
        entries=sorted([e for e in trace['decisions'] if e['seed']==seed],key=lambda e:e['time'])
        require(entries[-1]['inventory_after']==0 and math.isclose(sum(e['step_reward'] for e in entries),by_seed[seed]['reward'],abs_tol=1e-8,rel_tol=0),
            'Trace reward/completion differs from paired CSV.')
    return out,activation


def verify_owner(owner,phase1_dir=None):
    """Uses only strict readers/loaders, never optimizer/worker/GP entry points."""
    import strategic_router_r1_bo as bo
    owner=Path(owner).resolve();checks=[]
    def stage(name,function):
        try:value=function()
        except Exception as error:
            checks.append(dict(check=name,status='FAIL',error=str(error)))
            raise IntegrityFailure(name,str(error),checks) from error
        checks.append(dict(check=name,status='PASS'));return value
    run=stage('sealed_run_configuration',lambda:bo.read_sealed(owner/'run_config.json'));config=run['config']
    def check_protocol():
        require(run['config_sha256']==bo.r.fingerprint(config),'Run config fingerprint mismatch.')
        expected=dict(mode='research',n_trials=96,n_initial=16,episodes_per_trial=256,confirmation_episodes=512,top_k=5)
        require(all(config.get(k)==v for k,v in expected.items()),'Expected the completed96-trial Strategic research protocol, not a smoke/other run.')
        require(config.get('final_test_run') is False,'Final-test execution is outside Phase2A.')
    stage('approved_research_population',check_protocol)
    phase1=Path(config['phase1_dir']) if phase1_dir is None else Path(phase1_dir).resolve()
    paths=[owner,phase1]+[bo.r.ROOT/name for name in config['source_sha256']]
    paths.extend(bo.r.ROOT/pin['path'] for pin in bo.r.PINS.values())
    before=stage('input_byte_snapshot',lambda:snapshot(paths))
    policy,metadata=stage('existing_strict_selected_loader',lambda:bo.load_selected(owner,phase1,'cpu'))
    complete=stage('sealed_phase2_completion',lambda:bo.read_sealed(owner/'complete.json'))
    stage('completion_schema',lambda:require(complete.get('kind')=='strategic_r1_total_phase2_complete','Wrong completion schema.'))
    plan=stage('sealed_confirmation_plan',lambda:bo.read_sealed(owner/'confirmation_plan.json'))
    records=stage('all96_authoritative_validation_commits',lambda:bo.read_trials(owner,config))
    stage('optimizer_snapshot_prefixes_read_only',lambda:bo.validate_snapshots(owner,config,records))
    manifest=stage('confirmation_seed_manifest',lambda:bo.r.read_json(owner/'confirmation_seed_manifest.json'));seeds=manifest['seeds']
    stage('512_confirmation_episodes',lambda:require(len(seeds)==512,'Confirmation manifest must contain512episodes.'))
    controls=stage('all_four_control_commits',lambda:{label:bo.read_sealed(owner/'controls'/label/'result.json') for label in bo.CONTROLS})
    confirmation=stage('all_five_confirmation_commits',lambda:{trial:bo.read_sealed(owner/'confirmation'/f'rank_{rank:02d}'/'result.json')
        for rank,trial in enumerate(plan['trials'])})
    selected=confirmation[metadata['selected_bo_trial']]
    result_records=dict(controls,**{f'candidate_trial_{trial}':v for trial,v in confirmation.items()})
    raw_rows=stage('all_confirmation_csv_schemas_and_finite_complete_episodes',lambda:{name:bo.read_episode_csv(
        bo.inside(owner,record['episode_csv']),seeds) for name,record in result_records.items()})
    aligned=stage('exact_seed_join_and_cross_policy_direction_consistency',lambda:validate_rows_and_join(raw_rows,seeds))
    def no_final_data():
        block=config['seed_blocks']['final_test_reserved']
        require(all(not block['start']<=seed<block['start']+block['capacity'] for seed in seeds),'Confirmation overlaps final reservation.')
        require(complete['final_test_run'] is False and metadata['final_test_run'] is False,'Unexpected final-test provenance.')
    stage('final_reservation_not_used_as_analysis_population',no_final_data)
    normal=policy.model.normalizer
    normalizer=dict(mean=normal.mean.detach().cpu().numpy().astype(float).tolist(),std=normal.std.detach().cpu().numpy().astype(float).tolist(),
        signs=normal.signs.detach().cpu().numpy().astype(float).tolist(),count=int(normal.count))
    diagnostics={name:bo.r.read_json(bo.inside(owner,record['routing_diagnostics'])) for name,record in result_records.items()}
    utilization={}
    def validate_diagnostics():
        for name,diagnostic in diagnostics.items():
            utilization[name]=verify_routing_aggregates(diagnostic,aligned[name],normalizer,config['collapse_threshold'])
    stage('routing_aggregate_counts_moments_and_episode_means',validate_diagnostics)
    selected_label=f'candidate_trial_{metadata["selected_bo_trial"]}'
    trace=bo.r.read_json(bo.inside(owner,selected['routing_trace']))
    trace_rows,activation=stage('selected_trace_formula_units_lots_rewards',lambda:verify_trace(trace,aligned[selected_label],
        metadata['applied_parameters'],normalizer,config,bo.r.rounded_lots))
    report=stage('sealed_phase2_results',lambda:bo.read_sealed(owner/'PHASE2_RESULTS.json'))
    def check_report():
        require(report['selected_trial']==metadata['selected_bo_trial'] and report['confirmation_summary']==selected['summary']
            and report['validation_summary']==records[metadata['selected_bo_trial']]['summary'],'Persisted report summary mismatch.')
        require(report['confirmation_controls']=={k:v['summary'] for k,v in controls.items()},'Persisted control summary mismatch.')
        require(report['parameters']==dict(zip(bo.PARAMETER_NAMES,metadata['applied_parameters'])),'Persisted selected parameters mismatch.')
        require(report['selected_routing_diagnostics']==diagnostics[selected_label],'Report routing diagnostics differ from referenced evidence.')
        np.testing.assert_allclose(report['alpha'],symbolic_details(np.zeros((1,3)),metadata['applied_parameters'])['alpha'],atol=1e-7,rtol=0)
    stage('report_consistency_with_authoritative_records',check_report)
    stage('frozen_tensors_and_files_unchanged',lambda:policy.guard(files=True))
    stage('protected_input_bytes_unchanged',lambda:unchanged(before))
    main_rows={name:aligned[name] for name in bo.CONTROLS};main_rows['R1_optimized']=aligned[selected_label]
    return dict(owner=owner,phase1=phase1,config=config,metadata=metadata,checks=checks,input_hashes=before,
        seeds=seeds,rows=main_rows,all_confirmation_rows=aligned,controls=controls,confirmations=confirmation,records=records,
        selected=selected,normalizer=normalizer,diagnostics=diagnostics,selected_label=selected_label,utilization=utilization,
        trace_rows=trace_rows,trace_activation=activation,policy=policy)


def mean_summary(values):
    x=np.asarray(values,dtype=float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,std=float(x.std(ddof=1)) if len(x)>=2 else None,
        median=float(np.median(x)) if len(x) else None)


def analyze_verified(context,replicates,base_seed,tie_atol):
    seeds=context['seeds'];rows=context['rows'];directions=np.array([v['native_direction'] for v in rows['G']])
    rewards={name:np.array([v['reward'] for v in data]) for name,data in rows.items()}
    rewards.update(make_oracles(rewards,directions));comparisons={};policy_stats=[];tails=[]
    for name,values in rewards.items():
        for scope in ('ALL','BUY','SELL'):
            mask=np.ones(len(seeds),bool) if scope=='ALL' else directions==scope.lower()
            policy_stats.append(dict(policy=name,scope=scope,**mean_summary(values[mask])))
    pairs=[('F','G','BUY'),('A','G','SELL'),('F','G','SELL'),('A','G','BUY')]
    for candidate,reference in [('R1_optimized','G'),('R1_default','G'),('R1_optimized','R1_default')]:
        pairs.extend((candidate,reference,scope) for scope in ('ALL','BUY','SELL'))
    for candidate in ('Oracle_GF','Oracle_GA','Oracle_FA'):
        pairs.extend((candidate,reference,scope) for reference in PRIMARY_POLICIES for scope in ('ALL','BUY','SELL'))
    for candidate,reference,scope in pairs:
        label=f'{candidate}_minus_{reference}__{scope}'
        mask=np.ones(len(seeds),bool) if scope=='ALL' else directions==scope.lower()
        value=paired_statistics(rewards[candidate][mask],rewards[reference][mask],replicates,derived_seed(base_seed,label),tie_atol)
        comparisons[label]=dict(candidate=candidate,reference=reference,scope=scope,**value)
        ids=np.array(seeds)[mask];delta=rewards[candidate][mask]-rewards[reference][mask]
        for index in np.argsort(delta,kind='stable')[:min(10,len(delta))]:
            tails.append(dict(comparison=label,seed=int(ids[index]),native_direction=str(directions[seeds.index(int(ids[index]))]),
                candidate_reward=float(rewards[candidate][mask][index]),reference_reward=float(rewards[reference][mask][index]),difference=float(delta[index])))
    signal_rows,bounds=signal_activation(context['metadata']['applied_parameters'],context['normalizer'])
    trace_summary=[]
    for scope in ('ALL','BUY','SELL'):
        group=[v for v in context['trace_rows'] if scope=='ALL' or v['native_direction']==scope.lower()]
        if not group:
            trace_summary.append(dict(scope=scope,status='unavailable_empty_subset'));continue
        trace_summary.append(dict(scope=scope,status='available',episodes=len({v['seed'] for v in group}),decisions=len(group),
            entropy_mean=float(np.mean([v['entropy'] for v in group])),
            dominant_fraction={name:float(np.mean([v['dominant_expert']==name for v in group])) for name in EXPERTS},
            dominance_ties=sum(v['dominant_tie'] for v in group),
            collapse_fraction=float(np.mean([v['collapse'] for v in group])),
            collapse_by_expert={name:float(np.mean([v['collapse'] and v['dominant_expert']==name for v in group])) for name in EXPERTS},
            fused_G_target_lot_agreement_fraction=float(np.mean([v['fused_G_target_lots_equal'] for v in group])),
            L1_action_difference_G_mean=float(np.mean([v['L1_action_difference_G'] for v in group])),
            scope_note='Only predeclared traced episodes, not the full512-episode population or a causal reward ablation.'))
    panel=[]
    for i,seed in enumerate(seeds):
        panel.append(dict(seed=seed,native_direction=str(directions[i]),**{name:float(value[i]) for name,value in rewards.items()}))
    return dict(policy_statistics=policy_stats,comparisons=comparisons,worst_episodes=tails,episode_panel=panel,
        signal_activation=signal_rows,analytic_bounds=bounds,trace_summary=trace_summary,
        oracle_aliases={'Oracle_GFA':'Oracle_FA'},bootstrap_replicates=replicates,bootstrap_base_seed=base_seed,tie_atol=tie_atol)


def positive_ci(value):return value['ci95'] is not None and value['ci95'][0]>0
def nonpositive_ci(value):return value['ci95'] is not None and value['ci95'][1]<=0


def research_diagnosis(context,analysis):
    c=analysis['comparisons'];f=c['F_minus_G__BUY'];a=c['A_minus_G__SELL'];oracle=c['Oracle_FA_minus_G__ALL'];router=c['R1_optimized_minus_G__ALL']
    utilization=context['utilization'][context['selected_label']]
    buy_weights=utilization['BUY'].get('decision_weighted_mean');sell_weights=utilization['SELL'].get('decision_weighted_mean')
    g_heavier_than_target=bool(buy_weights and sell_weights and buy_weights[1]>buy_weights[0] and sell_weights[1]>sell_weights[2])
    oracle_router_gap=positive_ci(c['Oracle_FA_minus_R1_optimized__ALL'])
    target_positive=positive_ci(f) and positive_ci(a)
    if target_positive:weakness='CONTRADICTED'
    elif nonpositive_ci(f) and nonpositive_ci(a):weakness='SUPPORTED'
    elif positive_ci(f) or positive_ci(a):weakness='PARTIALLY SUPPORTED'
    else:weakness='INCONCLUSIVE'
    if positive_ci(oracle) and target_positive:
        outcome='Pattern consistent with Outcome3' if router['ci95'] and router['ci95'][0]<=0<=router['ci95'][1] else 'Pattern consistent with Outcome1'
        recommendation=dict(primary='Action-blending versus causal hard-selection ablation',
            design='On a new audited development/validation block, freeze these experts, normalizer, signals and nine parameters; compare native convex action fusion versus argmax of the same causal weights. Include G as a fixed reference. Do not supply native direction and do not tune on final-test/this confirmation data.',
            expected_value='Test aggregation/rounding as a mechanism without changing expert training or fitting a new Router. Policy-dependent paths remain; hard selection is not presumed better.')
    elif nonpositive_ci(oracle):
        outcome='Pattern consistent with Outcome4 on this confirmation sample'
        recommendation=dict(primary='Equal-compute specialist-quality training ablation, after review',
            design='Predeclare multiple training seeds and compare current natural-direction specialization methodology with an equal-budget continued Generalist control; independent validation and unchanged simulator/reward.',
            expected_value='Test whether current frozen specialists create a reproducible target-regime advantage before spending more Router BO compute. No training is implemented or authorized here.')
    else:
        outcome='Outcome2 / oracle opportunity remains uncertain'
        recommendation=dict(primary='Independent frozen-expert validation replication',
            design='On a fresh audited development block, compare the same frozen G/F/A by native direction and paired seeds, without retraining or Router tuning; predeclare practical reward margins before viewing results.',
            expected_value='Resolve uncertainty in specialist quality before choosing training changes or a routing architecture.')
    return dict(outcome=outcome,practical_relevance='No practical reward margin was supplied; a positive descriptive CI is not automatically an economically meaningful or generalizable gain.',
        evidence=[dict(hypothesis='Specialist weakness: absence of target-regime mean advantage',label=weakness,
            scope='Conditional on this frozen expert set and confirmation subsets; win/median/tail behavior and independent replication remain relevant.'),
            dict(hypothesis='Router underutilization',label='PARTIALLY SUPPORTED' if oracle_router_gap and g_heavier_than_target else 'INCONCLUSIVE',
                scope='G-heavy weight allocation can be established descriptively, but episode-level specialist advantages do not identify optimal statewise weights or causally explain the reward gap.'),
            dict(hypothesis='Insufficient information in causal signals',label='INCONCLUSIVE',
                scope='Saved aggregate means and two traced episodes cannot establish full signal discrimination/conditional expert advantages. Parameter activation bounds are a different, analytic claim.'),
            dict(hypothesis='Soft blending/lot rounding causes the reward shortfall',label='INCONCLUSIVE',
                scope='Saved same-state actions and target-lot differences are observable; counterfactual simulator rewards of hard actions are absent.')],
        recommendation=recommendation)


def fmt(value,digits=6):return 'N/A' if value is None else f'{value:.{digits}f}'
def md_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def report_markdown(context,analysis,diagnosis):
    c=analysis['comparisons'];selected=context['metadata']['selected_bo_trial'];u=context['utilization'][context['selected_label']]
    primary=['F_minus_G__BUY','A_minus_G__SELL','F_minus_G__SELL','A_minus_G__BUY']
    paired_table=md_table(['Comparison','N','Mean Δ','Median Δ','Std Δ','SE','95% descriptive CI','Win/loss/tie'],
        [[key,c[key]['n'],fmt(c[key]['mean_difference']),fmt(c[key]['median_difference']),fmt(c[key]['std_difference']),fmt(c[key]['standard_error']),
          'N/A' if c[key]['ci95'] is None else f'[{fmt(c[key]["ci95"][0])}; {fmt(c[key]["ci95"][1])}]',
          '/'.join(fmt(c[key].get(name),3) for name in ('win_rate','loss_rate','tie_rate'))] for key in primary])
    policy_table=md_table(['Policy','Subset','N','Mean reward','Std reward'],
        [[v['policy'],v['scope'],v['n'],fmt(v['mean']),fmt(v['std'])] for v in analysis['policy_statistics']])
    oracle_keys=[f'Oracle_FA_minus_{name}__ALL' for name in PRIMARY_POLICIES]
    oracle_table=md_table(['Oracle_FA minus','N','Mean Δ','95% descriptive CI','Win'],
        [[c[key]['reference'],c[key]['n'],fmt(c[key]['mean_difference']),str(c[key]['ci95']),fmt(c[key]['win_rate'],3)] for key in oracle_keys])
    utilization_table=md_table(['Native subset','Episodes/decisions','Decision-weighted F/G/A','Episode-weighted F/G/A','Saved max(w)≥threshold'],
        [[label,f'{v.get("episodes",0)}/{v.get("decisions",0)}',str(v.get('decision_weighted_mean')),str(v.get('episode_weighted_mean')),
          fmt(v.get('saved_decision_collapse_fraction'))] for label,v in u.items()])
    gates=md_table(['Signal','β','α','θ','τ','μ','σ','F raw midpoint','A raw midpoint','Raw temperature'],
        [[v['signal']]+[fmt(v[key]) for key in ('beta','alpha','theta','tau','frozen_mean','frozen_std','favorable_raw_midpoint','adverse_raw_midpoint','raw_temperature')]
         for v in analysis['signal_activation']])
    bo_keys=['R1_optimized_minus_R1_default__ALL','R1_optimized_minus_G__ALL','R1_default_minus_G__ALL',
             'R1_optimized_minus_G__BUY','R1_optimized_minus_G__SELL']
    outcome_table=md_table(['Comparison','Mean Δ','95% descriptive CI','Win/loss/tie'],
        [[key,fmt(c[key]['mean_difference']),str(c[key]['ci95']),'/'.join(fmt(c[key].get(k),3) for k in ('win_rate','loss_rate','tie_rate'))] for key in bo_keys])
    evidence=md_table(['Hypothesis','Label','Scope'],[[v['hypothesis'],v['label'],v['scope']] for v in diagnosis['evidence']])
    integrity_table=md_table(['Check','Status'],[[v['check'],v['status']] for v in context['checks']])
    tails_table=md_table(['Comparison','Fraction worse than G','q.01 / q.05 / q.50 / q.95','Worst observed Δ','Mean lowest5% Δ'],
        [[key,fmt(c[key]['fraction_worse_than_reference'],3),
          ' / '.join(fmt(c[key]['difference_quantiles'][q]) for q in ('0.01','0.05','0.5','0.95')) if c[key]['difference_quantiles'] else 'N/A',
          fmt(c[key]['worst_tail']['minimum']) if c[key]['worst_tail'] else 'N/A',
          fmt(c[key]['worst_tail']['mean_difference']) if c[key]['worst_tail'] else 'N/A'] for key in primary])
    answers=[]
    for key in primary[:2]:
        value=c[key]
        interpretation=('Không có dữ liệu subgroup hợp lệ.' if not value['n'] else
            'CI descriptive nằm trên0: có evidence về mean advantage trên sample này; chưa chứng minh stable superiority ngoài sample.' if positive_ci(value) else
            'CI descriptive không ủng hộ positive mean advantage trên sample này.' if nonpositive_ci(value) else
            'CI descriptive chứa0: evidence về mean advantage còn chưa chắc chắn; không suy ra equivalence.')
        answers.append(f'- **{key}**: {interpretation}')
    bound=analysis['analytic_bounds'];rec=diagnosis['recommendation']
    return f'''# PHASE2A — KIỂM CHỨNG SPECIALIST ADVANTAGE VÀ R1-TOTAL

## A. Artifact Integrity

Report này chỉ được sinh sau khi integrity checks hoàn tất trên artifacts lưu sẵn. Các trạng thái cụ thể trong integrity_verification.json; nếu mismatch seed/direction/hash/provenance, script fail closed và không chạy statistical analysis.

{integrity_table}

Owner: `{context['owner']}`. Selected BO trial **{selected}** (zero-based), theo completion/selected checkpoint đã strict-load. Đã kiểm tra96validation commits, top5confirmation candidates,4controls, source/config/seals, seed coverage512 và exact native-direction agreement cho từng seed. Join bằng seed key, không dùng row position. Rewards finite, complete episodes, remaining inventory0. Không drop invalid rows. Các policy có thể tạo market paths khác nhau sau actions; native direction chỉ là label offline tại reset.

Không gọi simulator, policy inference, BO proposal/GP replay, training hoặc calibration. CPU tensor loading chỉ dùng existing strict loader để verify checkpoints/buffers. Final-test reservation không làm analysis population; không có final-test episodes được chạy. Input hashes trước/sau được ghi riêng; output nằm ngoài sealed owner.

## B. Specialist Quality

{paired_table}

{chr(10).join(answers)}

{tails_table}

{policy_table}

Mean Δ dương không tự đồng nghĩa reliable superiority từng episode. Đọc kèm median, loss fraction, quantiles và worst-tail trong paired_comparisons.json/csv, worst_episodes.csv. Tail là mean của lowest ceil(5%N) observed paired differences, không là bảo đảm population worst case. Bootstrap resample **paired episode deltas**, {analysis['bootstrap_replicates']}resamples/comparison; std ddof1. Không coi correlated timesteps là independent samples. Empty subsets được ghi unavailable, không impute0.

Mọi CI là descriptive trên confirmation data đã được xem; không tuyên bố publication-grade significance, multiple-training-seed reliability hoặc generalization. Các subgroup/cross-regime comparisons mang tính exploratory và có multiplicity.

## C. Oracle Opportunity

Oracle_GF dùng F khiBUY, G khiSELL. Oracle_GA dùng G khiBUY, A khiSELL. Oracle_FA dùng F khiBUY, A khiSELL; **Oracle_GFA là alias của Oracle_FA**, không là một method tối ưu mới. Dùng whole-episode persisted rewards và direction nhất quán giữa controls, không chọn expert bằng reward tốt nhất của seed, không chạy thêm episode.

{oracle_table}

Đầy đủ comparisons của cả ba oracle với G/F/A/default/optimized và BUY/SELL subsets nằm trong JSON/CSV. Oracle này privileged, không deployable, không phải theoretical optimum hoặc universal upper bound. PolicyG có thể vượt oracle ở nhiều episodes; gains không bảo đảm causal Router nhận ra đúng expert. Oracle rewards không được dùng làm BO/calibration data.

## D. Router Utilization

{utilization_table}

Decision-weighted means được tính lại từ CSV episode means×steps, đối chiếu saved aggregate. Episode-weighted means/quantiles được tính từ từng episode meanweights có thật. Decision quantiles q.05/.50/.95 và collapse fraction chỉ có ở saved aggregate: hash/consistency verified, **không tái tạo raw distribution từ means**. Full-population decision argmax fractions và mean routing entropy không có dữ liệu để khôi phục; để unavailable. Trace-only entropy/argmax/collapse trong trace_scope_statistics.json chỉ áp dụng {len({v['seed'] for v in context['trace_rows']})}predeclared episodes, không suy rộng toàn512episodes.

{gates}

Giữ normalization moments đã freeze, không fit trên confirmation. Standardization đổi physical zero thành z≠0; C0raw=0 nhưng không ép zC0=0. Effective raw thresholds là μ±σθ, temperatureστ, không phải threshold mới được optimize. β/α là importance trong formula, không là measured signal accuracy. E_G=1−|E_F−E_A| là heuristic evidence, không learned epistemic uncertainty.

Native Total MOF có support[-1,1]. Với selected parameters/calibration, analytic upper bound wF≤**{bound['F_weight_upper_bound']:.6f}**, wA≤**{bound['A_weight_upper_bound']:.6f}**. Derivation: eF≤α_M max(mF_M)+Σotherα; denominator1+2min(eF,eA)≥1 nên wF≤eF. Đây là bound do feature support/formula/parameters, không là empirical activation rate hoặc causal proof về reward. Nếu bound thấp hơn collapse threshold đã khai báo, F không thể đạt collapse đó trong exact-arithmetic model; floating tolerances được ghi trong implementation.

Per-signal10/50/90 activation raw points, memberships tại raw zero và trace activation contributions nằm ở signal_activation.csv và selected_trace_activations.csv. Chỉ cumulative change được đảm bảo raw zero tại reset; Total MOF và native short drift có thể khác0. Calibration-vs-optimized occupancy moments nằm ở routing_diagnostics_copy.json. Không suy membership frequencies toànpopulation bằng cách đưa mean signal vào sigmoid.

Trace reconstruction kiểm tra saved weights/fused actions/native target-lot replica và step rewards. Continuous/L1 action differences và target-lot agreement với saved G action chỉ là **same-recorded-R1-state** diagnostics. Không là replay trajectory của G hoặc counterfactual reward. Equal target vectors không chứng minh các policy có cùng future orders/market paths. Không thể kết luận blending/rounding gây mất reward chỉ từ policy-level returns.

## E. BO Outcome

{outcome_table}

Đây là recalculation từ CSV, không hardcode các preliminary numbers của prompt. Gain từ default→optimized và optimized→G là hai câu hỏi khác nhau. CI chứa0 chỉ thể hiện uncertainty ở comparison đó, **không chứng minh equivalence** hoặc R1 là cùng policyG. BO progression và all5confirmation summaries trong bo_validation_progression.csv/confirmation_candidates.csv; không refit GP hoặc chọn lại checkpoint.

## F. Research Diagnosis

{evidence}

Pattern: **{diagnosis['outcome']}**. {diagnosis['practical_relevance']}

Các nhãn được giới hạn theo scope: descriptive target-regime mean advantage khác stable episodewise superiority; G-heavy utilization khác reward-causal underutilization. Threshold bounds chứng minh constraint của selected parameterization, không chứng minh feature set thiếu thông tin hoặc hard routing sẽ tốt hơn.

Confirmation set đã chọn best-of5 nên selected Router estimate có optimistic selection bias. Pairing không loại bỏ selection bias. Specialist subgroup CIs exploratory; nhiều so sánh không được xem như independent confirmatory discoveries. Normalizer được fit từ frozenG occupancy, khác R1 occupancy. Total MOF và giá có own-order/endogenous effects. Chỉ có một frozen expert set/training seed; không generalize sang market/training seeds khác. Final-test seeds phải giữ nguyên, không dùng để chọn next experiment.

## G. Next Experiment Recommendation

**Một primary recommendation: {rec['primary']}.**

Design đề xuất: {rec['design']}

Giá trị diagnostic kỳ vọng: {rec['expected_value']}

Đây chỉ là recommendation sau phân tích offline. Không implement hoặc chạy experiment tiếp theo trong Phase2A; không bắt đầu Phase3, không đổi Router/specialists.
'''


def write_json_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv_new(path,rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows({key:json.dumps(value,ensure_ascii=False,allow_nan=False) if isinstance(value,(dict,list)) else value for key,value in row.items()} for row in rows)


def write_analysis(output,context,analysis,diagnosis):
    output=Path(output).resolve()
    require(output.parent==(ROOT/'regime_market_runs').resolve(),'Diagnostic output must be a new direct child of regime_market_runs.')
    require(not output.exists(),'Refusing to overwrite existing analysis output.')
    for protected in (context['owner'],context['phase1']):
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output),'Output intersects a protected experiment.')
    unchanged(context['input_hashes']);context['policy'].guard(files=True)
    output.mkdir(exist_ok=False)
    verification=dict(audit_schema='offline_phase2a_integrity',status='PASS',checks=context['checks'],
        confirmation_episodes=len(context['seeds']),selected_trial=context['metadata']['selected_bo_trial'],
        no_policy_inference=True,no_simulation=True,no_GP_replay=True,no_final_test_execution=True)
    write_json_new(output/'integrity_verification.json',verification)
    write_json_new(output/'analysis_manifest.json',dict(audit_schema='offline_derived_phase2a',
        phase2_owner=str(context['owner']),phase1_owner=str(context['phase1']),source_sha256=hash_file(__file__),
        analysis_schema='strategic_phase2a_diagnostic_v1',numpy_version=np.__version__,
        phase2_recorded_git_commit=context['config']['git_commit'],live_git_commit_queried=False,
        phase2_frozen_identity=context['config']['frozen_identity'],
        reused_input_role='Previously inspected BO confirmation selection data; no new market episodes.',
        new_market_episodes=0,bootstrap_replicates=analysis['bootstrap_replicates'],bootstrap_base_seed=analysis['bootstrap_base_seed'],
        tie_atol=analysis['tie_atol'],oracle_aliases=analysis['oracle_aliases'],global_seed_history='unverified',
        final_test_data_used=False,input_sha256=context['input_hashes']))
    write_json_new(output/'paired_comparisons.json',dict(audit_schema='offline_phase2a_comparisons',comparisons=analysis['comparisons']))
    write_json_new(output/'policy_statistics.json',dict(audit_schema='offline_phase2a_policy_statistics',values=analysis['policy_statistics']))
    write_json_new(output/'router_utilization.json',dict(audit_schema='offline_phase2a_utilization',
        selected=context['utilization'][context['selected_label']],all_candidates=context['utilization'],
        global_decision_entropy_and_argmax='Unavailable from aggregates; trace subset only.'))
    write_json_new(output/'trace_scope_statistics.json',dict(audit_schema='offline_phase2a_trace_statistics',values=analysis['trace_summary']))
    write_json_new(output/'analytic_routing_bounds.json',analysis['analytic_bounds'])
    write_json_new(output/'research_diagnosis.json',dict(audit_schema='offline_phase2a_diagnosis',**diagnosis))
    write_json_new(output/'routing_diagnostics_copy.json',dict(audit_schema='offline_phase2a_saved_diagnostics',
        data=context['diagnostics'][context['selected_label']],status='Hash-verified persisted aggregates; not recreated raw decision data.'))
    write_csv_new(output/'paired_comparisons.csv',analysis['comparisons'].values())
    write_csv_new(output/'policy_statistics.csv',analysis['policy_statistics'])
    write_csv_new(output/'episode_panel.csv',analysis['episode_panel'])
    write_csv_new(output/'worst_episodes.csv',analysis['worst_episodes'])
    write_csv_new(output/'signal_activation.csv',analysis['signal_activation'])
    write_csv_new(output/'selected_trace_reconstruction.csv',context['trace_rows'])
    write_csv_new(output/'selected_trace_activations.csv',context['trace_activation'])
    progression=[];best=None
    for record in context['records']:
        if best is None or record['summary']['mean_reward']>best['summary']['mean_reward']:best=record
        progression.append(dict(trial=record['trial'],best_trial_so_far=best['trial'],best_validation_mean=best['summary']['mean_reward'],
            selected_by_confirmation=record['trial']==context['metadata']['selected_bo_trial'],
            applied_parameters=record['applied_parameters'],**record['summary']))
    write_csv_new(output/'bo_validation_progression.csv',progression)
    write_csv_new(output/'confirmation_candidates.csv',[dict(trial=trial,selected=trial==context['metadata']['selected_bo_trial'],**v['summary'])
        for trial,v in context['confirmations'].items()])
    with (output/'PHASE2A_DIAGNOSTIC_REPORT.md').open('x',encoding='utf-8') as stream:stream.write(report_markdown(context,analysis,diagnosis))
    unchanged(context['input_hashes']);context['policy'].guard(files=True)
    write_json_new(output/'complete.json',dict(audit_schema='offline_phase2a_complete',passed=True,original_inputs_unchanged=True,
        no_new_market_episodes=True,no_final_test_data=True,
        artifact_sha256={p.name:hash_file(p) for p in sorted(output.iterdir()) if p.is_file()}))


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only',action='store_true');mode.add_argument('--analyze',action='store_true')
    parser.add_argument('--phase2-dir',type=Path,default=DEFAULT_PHASE2)
    parser.add_argument('--phase1-dir',type=Path,default=None)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--bootstrap-replicates',type=int,default=10000)
    parser.add_argument('--bootstrap-seed',type=int,default=20261103)
    parser.add_argument('--tie-atol',type=float,default=1e-12)
    args=parser.parse_args(argv)
    require(args.bootstrap_replicates>=10000 and args.bootstrap_seed>=0,'Need10000+resamples and nonnegative bootstrap seed.')
    require(math.isfinite(args.tie_atol) and args.tie_atol>=0,'Invalid tie tolerance.')
    return args


def main(argv=None):
    args=parse_args(argv)
    try:
        if args.analyze:require(not args.output_dir.exists(),'Analysis output exists; choose a new diagnostic directory.')
        context=verify_owner(args.phase2_dir,args.phase1_dir)
        if args.verify_only:
            print(json.dumps(dict(status='PASS',checks=context['checks'],selected_trial=context['metadata']['selected_bo_trial'],
                confirmation_episodes=len(context['seeds']),files_written=0,statistical_analysis_run=False),indent=2));return
        analysis=analyze_verified(context,args.bootstrap_replicates,args.bootstrap_seed,args.tie_atol)
        diagnosis=research_diagnosis(context,analysis);write_analysis(args.output_dir,context,analysis,diagnosis)
        print(json.dumps(dict(status='analysis_complete',output=str(args.output_dir.resolve()),
            report=str((args.output_dir/'PHASE2A_DIAGNOSTIC_REPORT.md').resolve()),new_market_episodes=0),indent=2))
    except Exception as error:
        print(json.dumps(dict(status='FAIL',error_type=type(error).__name__,message=str(error),
            checks=getattr(error,'checks',[]),no_new_market_episodes=True),indent=2),file=sys.stderr)
        raise SystemExit(2) from error


if __name__=='__main__':main()
