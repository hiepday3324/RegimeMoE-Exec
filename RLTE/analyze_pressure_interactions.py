"""Read-only post-processing of a completed paired interaction diagnostic.

No simulator import, environment creation, model loading or additional inference.
Outputs must be new. Input artifacts and original source files are never edited.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def rows(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return dict(n=0,mean=None,std=None)
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else None)


def paired(left,right):
    assert set(left)==set(right) and left,'Pairing mismatch'
    a=np.array([left[s]-right[s] for s in sorted(left)])
    rng=np.random.default_rng(42601102)
    boot=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
    return dict(**stats(a),ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((a>1e-12).sum()),ties=int((abs(a)<=1e-12).sum()),bootstrap_replicates=10000)


def conditional_difference(states,left,right,channel,sign):
    selected=[a for a in states if np.sign(a[channel])==sign] if sign is not None else states
    if not selected:return dict(n_states=0,n_episodes=0)
    continuous=[];integer=[];by_episode=defaultdict(list)
    for a in selected:
        q=a['counterqueries']
        c=np.array(q[left]['action'])-np.array(q[right]['action'])
        v=np.array(q[left]['targets'])-np.array(q[right]['targets'])
        continuous.append(c);integer.append(v);by_episode[a['seed']].append(float(abs(v).sum()))
    c=np.array(continuous);v=np.array(integer)
    return dict(n_states=len(selected),n_episodes=len(by_episode),
        mean_signed_action_difference=c.mean(0).tolist(),mean_signed_integer_target_difference=v.mean(0).tolist(),
        integer_disagreement_rate=float((abs(v).sum(1)>0).mean()),integer_market_disagreement_rate=float((v[:,0]!=0).mean()),
        mean_integer_L1=float(abs(v).sum(1).mean()),
        conditional_episode_mean_integer_L1=stats([np.mean(values) for values in by_episode.values()]))


def persistence(values):
    a=np.asarray(values,dtype=float)
    if len(a)<2 or a[0]==0:return None
    return float(np.mean(np.sign(a[1:])==np.sign(a[0])))


def analyze(args):
    root=args.root.resolve();data=args.data_dir.resolve();ref=args.reference_dir.resolve();out=args.output_dir.resolve()
    assert not out.exists(),'Use a new analysis output directory'
    complete=read(data/'complete.json');ref_complete=read(ref/'complete.json')
    assert complete['passed'] and complete['episodes']==250 and not complete['reference250_rerun']
    assert ref_complete['passed'] and ref_complete['episodes']==250
    for directory,manifest in ((data,complete),(ref,ref_complete)):
        for name,value in manifest['artifact_sha256'].items():assert sha(directory/name)==value,(directory,name)
    config=read(data/'diagnostic_config.json')
    for name,value in config['source_sha256'].items():
        local=root/name.split('/mnt/d/RegimeMoE-Exec/RLTE/',1)[1] if '/mnt/d/RegimeMoE-Exec/RLTE/' in name else Path(name)
        assert sha(local)==value,name
    actions=rows(data/'action_decisions.csv');decisions=rows(data/'decision_signals.csv')
    outcomes=rows(data/'episode_outcomes.csv');fills=rows(data/'execution_fills.csv')
    signal_fields=('legacy_pressure','raw_mof','external_mof_requested','raw_obi','raw_drift','generator_q_snapshot')
    for a in actions:
        for key in ('time','inventory_before')+signal_fields:a[key]=float(a[key])
        a['seed']=int(a['seed'])
        for key in ('action','native_targets','counterqueries','observation'):a[key]=json.loads(a[key])
    act_groups={name:[a for a in actions if a['scenario']==name] for name in sorted({a['scenario'] for a in actions})}
    ref_decisions={(a['market'],int(a['seed']),float(a['time'])):a for a in rows(ref/'decision_signals.csv')
                   if a['row_kind']=='decision' and not a['forced_direction']}
    same_state={};pathwise={};matched={}
    for left,right in [('F_best','G'),('A_best','G'),('F_best','A_best')]:
        pair=left+' minus '+right;same_state[pair]={}
        for host in ('G','F_best','A_best'):
            states=act_groups['flow_natural_'+host]
            same_state[pair][host]={channel:{label:conditional_difference(states,left,right,channel,sign)
                for label,sign in [('all',None),('buy',1),('sell',-1),('neutral',0)]}
                for channel in ('external_mof_requested','legacy_pressure')}
        la={(a['seed'],a['time']):a for a in act_groups['flow_natural_'+left]}
        ra={(a['seed'],a['time']):a for a in act_groups['flow_natural_'+right]}
        shared=sorted(la.keys()&ra.keys());initial=[key for key in shared if key[1]==0]
        assert len(initial)==50
        assert all(la[k]['observation']==ra[k]['observation'] for k in initial),'Initial states not identical'
        def compare(keys):
            v=np.array([np.array(la[k]['native_targets'])-np.array(ra[k]['native_targets']) for k in keys])
            return dict(n=len(keys),integer_disagreement_rate=float((abs(v).sum(1)>0).mean()),
                mean_integer_L1=float(abs(v).sum(1).mean()),mean_signed_integer_difference=v.mean(0).tolist())
        pathwise[pair]=dict(at_initial_same_state=compare(initial),at_common_times_different_paths=compare(shared))
    for name,states in act_groups.items():
        by_seed=defaultdict(list)
        for a in states:by_seed[a['seed']].append(a)
        matched[name]={}
        for channel in ('legacy_pressure','external_mof_requested'):
            active=[];reference=[]
            for seed,ss in by_seed.items():
                ss=sorted(ss,key=lambda a:a['time'])
                av=persistence([a[channel] for a in ss])
                rv=persistence([float(ref_decisions[(ss[0]['market'],seed,a['time'])][channel]) for a in ss])
                assert (av is None)==(rv is None)
                if av is not None:active.append(av);reference.append(rv)
            matched[name][channel]=dict(active=stats(active),reference_same_observed_prefix=stats(reference),
                paired_difference=stats(np.array(active)-np.array(reference)))
    reward_pairs={}
    for left,right in [('F_best','G'),('A_best','G'),('F_best','A_best')]:
        pair=left+' minus '+right
        reward_pairs[pair]=paired({int(r['seed']):float(r['reward']) for r in outcomes if r['market']=='flow' and r['policy']==left},
            {int(r['seed']):float(r['reward']) for r in outcomes if r['market']=='flow' and r['policy']==right})
        reward_pairs[pair]['by_initial_pressure']={}
        for channel in ('legacy_pressure','external_mof_requested'):
            reward_pairs[pair]['by_initial_pressure'][channel]={}
            for label,sign in [('buy',1),('sell',-1),('neutral',0)]:
                def subset(policy):
                    return {int(r['seed']):float(r['reward']) for r in outcomes if r['market']=='flow' and r['policy']==policy
                        and np.sign(float(ref_decisions[('flow',int(r['seed']),0.)][channel]))==sign}
                a,b=subset(left),subset(right)
                if a:reward_pairs[pair]['by_initial_pressure'][channel][label]=paired(a,b)
    flow_summary={}
    for name,states in act_groups.items():
        selected=[r for r in outcomes if r['scenario']==name]
        sv=[r for r in decisions if r['scenario']==name and r['row_kind']=='decision']
        cf=[f for f in fills if f['scenario']==name]
        assert len(selected)==50
        assert all(float(r['terminal_inventory'])==0 and float(r['passive_lots'])+float(r['aggressive_lots'])==20 for r in selected)
        assert sum(float(f['lots']) for f in cf)==1000
        flow_summary[name]=dict(
            external_vs_total_sign_disagreement=float(np.mean([np.sign(float(r['raw_mof']))!=np.sign(float(r['external_mof_requested'])) for r in sv])),
            mean_abs_total_external_difference=float(np.mean([abs(float(r['raw_mof'])-float(r['external_mof_requested'])) for r in sv])),
            external_sell_fraction=float(np.mean([float(r['external_mof_requested'])<0 for r in sv])),
            total_sell_fraction=float(np.mean([float(r['raw_mof'])<0 for r in sv])),
            passive_lots=sum(float(r['passive_lots']) for r in selected),
            aggressive_lots=sum(float(r['aggressive_lots']) for r in selected),
            forced_liquidation_lots=sum(float(r['forced_liquidation_lots']) for r in selected),
            early_completed=sum(float(r['termination_time'])<150 for r in selected),
            predecision_RL_market_lots=sum(int(a['native_targets'][0]) for a in states),
            snapshot_Q_forward_mid_correlation_mean=read(data/'scenario_summary.json')['scenarios'][name]['channels']['generator_q_snapshot']['episode_forward_midprice_correlation']['mean'])
    audit=read(data/'seed_provenance.json')
    baseline=read(args.baseline)
    after=[dict(path=r['path'],sha256=sha(root/r['path'])) for r in baseline['files']]
    changed=[r['path'] for r,old in zip(after,baseline['files']) if r['sha256']!=old['sha256']]
    assert not changed,changed
    notes=[
        'All statistics are exploratory diagnostic reuse; no checkpoint or threshold selection.',
        'conditional_episode_mean_integer_L1 filters the pressure bin within each episode before taking episode means; empty-bin episodes are missing, never zero.',
        'Erratum: the original interaction_analysis.json nested by_external_pressure/*/mean_integer_L1_per_episode repeats the unconditioned host-episode statistic. Do not interpret that field as conditional. Its n, pooled mean_action_L1, integer_disagreement_rate and mean_integer_L1 are correctly conditioned. This separate analysis supplies the conditional episode statistic without changing the original artifact.',
        'Integer L1 counts absolute differences across all seven buckets, not newly submitted or filled lots; one-lot relocation contributes two.',
        'A shared seed does not imply shared realized market paths. Same-state queries are predictions, not simulated alternative rewards.',
        'Reference-prefix matching controls observed time exposure only; it does not remove endogenous policy stopping or turn current-pressure bins into randomized causal strata.',
        'External-only flow excludes RL order attribution; it is not exogenous flow because book state and subsequent native generation depend on the policy.',
        'Passive fill rate means filled passive lots / 20 initial lots, not probability of fill conditional on resting-order exposure.',
        'The raw audit local_status may describe detected reference collisions; remaining overlaps are zero and accepted_paired_reference_evidence enumerates the verified intentional reuse.',
    ]
    result=dict(schema=1,kind='read_only_interaction_analysis',same_state_signed_differences=same_state,
        actual_pathwise_integer_differences=pathwise,matched_prefix_persistence=matched,paired_rewards=reward_pairs,
        execution_and_flow=flow_summary,notes=notes,
        provenance=dict(raw_complete_sha256=sha(data/'complete.json'),reference_complete_sha256=sha(ref/'complete.json'),
            analysis_source_sha256=sha(__file__),unchanged_original_files=len(after),source_hashes_verified=len(config['source_sha256']),
            accepted_reference_intervals=len(audit['accepted_paired_reference_evidence']),unapproved_overlaps=sum(len(c['overlaps']) for c in audit['candidates'].values()),
            coverage_gaps=len(audit['coverage_gaps']),global_history='unverified',additional_simulations=0))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'analysis.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    with (out/'immutable_after.json').open('x') as stream:json.dump(dict(passed=True,files=after,changed=[]),stream,indent=2)
    print(json.dumps(dict(provenance=result['provenance'],execution_and_flow=flow_summary,paired_rewards={k:{q:v for q,v in a.items() if q!='by_initial_pressure'} for k,a in reward_pairs.items()}),indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    analyze(parser.parse_args())
