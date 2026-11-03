"""Read-only episode-cluster observability and drift-window diagnostics.

No simulator calls, model inference, classifier fitting or data selection.
"""
import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
DATA=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('audit',ROOT/'diagnostics/audit_strategic_regimes.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def load_csv(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def cluster_discrimination(x,y,paired,reps=1000):
    """Resample entire episode rows; all within-row decisions stay together."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    assert x.ndim==y.ndim==2 and x.shape[1]==y.shape[1]
    rng=np.random.default_rng(20261105);roc=[];balanced=[]
    for _ in range(reps):
        ix=rng.integers(len(x),size=len(x));iy=ix if paired else rng.integers(len(y),size=len(y))
        xx=x[ix].ravel();yy=y[iy].ravel()
        roc.append(a.auc(xx,yy));balanced.append(((xx>0).mean()+.5*(xx==0).mean()+(yy<0).mean()+.5*(yy==0).mean())/2)
    xx=x.ravel();yy=y.ravel()
    return dict(buy_episodes=len(x),sell_episodes=len(y),observations_per_episode=x.shape[1],roc_auc=a.auc(xx,yy),
        auc_ci_low=float(np.quantile(roc,.025)),auc_ci_high=float(np.quantile(roc,.975)),
        balanced_accuracy=float(((xx>0).mean()+.5*(xx==0).mean()+(yy<0).mean()+.5*(yy==0).mean())/2),
        balanced_ci_low=float(np.quantile(balanced,.025)),balanced_ci_high=float(np.quantile(balanced,.975)),
        strict_sign_agreement=float(((xx>0).mean()+(yy<0).mean())/2),
        tie_fraction=float(((xx==0).mean()+(yy==0).mean())/2),bootstrap_unit='episode / paired seed cluster',bootstrap_replicates=reps)


def analyze():
    complete=a.d.read_json(DATA/'complete.json')
    for name,value in complete['artifact_sha256'].items():assert a.d.t.hash_file(DATA/name)==value,name
    decisions=load_csv(DATA/'decision_metrics.csv');episodes=load_csv(DATA/'episode_metrics.csv');events=load_csv(DATA/'market_events.csv')
    group=defaultdict(list)
    for row in decisions:
        converted=dict(row)
        for key in a.SIGNALS+('time','mid','decision_drift'):
            converted[key]=float(row[key]) if row[key] else None
        converted['seed']=int(row['seed']);group[(row['experiment'],row['direction'],int(row['seed']))].append(converted)
    for key in group:group[key].sort(key=lambda row:row['time']);assert len(group[key])==10
    step=[];at_time=[];persistence=[];drift=[];ownership=[]
    for experiment in ('natural','controlled'):
        ordered={side:sorted([key for key in group if key[:2]==(experiment,side)],key=lambda k:k[2]) for side in ('buy','sell')}
        for signal in a.SIGNALS:
            values={side:np.array([[r[signal] for r in group[k]] for k in ordered[side]]) for side in ('buy','sell')}
            x,y=values['buy'],values['sell']
            step.append(dict(experiment=experiment,signal=signal,**cluster_discrimination(x,y,experiment=='controlled')))
            for index,time in enumerate(range(0,150,15)):
                at_time.append(dict(experiment=experiment,signal=signal,time=time,
                    **a.discrimination(x[:,index],y[:,index],experiment=='controlled',500)))
            for side in ('buy','sell'):
                matrix=values[side];driver=1 if side=='buy' else -1
                reversed_any=[];acfs=[]
                for row in matrix:
                    signs=np.sign(row);nonzero=signs[signs!=0]
                    reversed_any.append(bool(np.any(nonzero[1:]!=nonzero[:-1])))
                    acfs.append(a.d.correlation(row[:-1],row[1:]))
                finite=[v for v in acfs if v is not None]
                persistence.append(dict(experiment=experiment,direction=side,signal=signal,episodes=len(matrix),
                    mean_fraction_same_driver=float((np.sign(matrix)==driver).mean()),
                    mean_neutral_fraction=float((matrix==0).mean()),probability_any_nonzero_reversal=float(np.mean(reversed_any)),
                    defined_within_episode_lag1_acf=len(finite),mean_within_episode_lag1_acf=float(np.mean(finite)) if finite else None))
        for side in ('buy','sell'):
            selected=[row for row in episodes if row['experiment']==experiment and row['direction']==side]
            differences=[];last=[]
            for e in selected:
                dd=group[(experiment,side,int(e['seed']))]
                differences.append(float(np.mean([row['native_drift']-row['decision_drift'] for row in dd[1:]])))
                last.append(float(e['cumulative_mid_change'])-dd[-1]['cumulative_mid_change'])
            drift.append(dict(experiment=experiment,direction=side,n=len(selected),
                native_minus_snapshot_drift_common_window_mean=float(np.mean(differences)),
                last_interval_135_to_pre150_mean=float(np.mean(last)),
                physical_15_unit_drift_full_horizon_mean=float(np.mean([float(e['cumulative_mid_change'])/10 for e in selected])),
                native_drift_mean=float(np.mean([float(e['native_drift_mean']) for e in selected]))))
            for sidebook in ('bid','ask'):
                residual=[]
                for e in selected:
                    volume=float(e[sidebook+'_depth5_mean'])-float(e['noise_agent_'+sidebook+'_depth5_mean'])-float(e['strategic_agent_'+sidebook+'_depth5_mean'])
                    assert volume>=-1e-8
                    residual.append(volume)
                ownership.append(dict(experiment=experiment,direction=side,book_side=sidebook,
                    initial_agent_depth5_residual_mean=float(np.mean(residual)),
                    noise_agent_depth5_mean=float(np.mean([float(e['noise_agent_'+sidebook+'_depth5_mean']) for e in selected])),
                    strategic_agent_depth5_mean=float(np.mean([float(e['strategic_agent_'+sidebook+'_depth5_mean']) for e in selected]))))
    strategic=[r for r in events if r['agent_id']=='strategic_agent']
    assert all(r['direction']==r['native_strategic_direction'] and float(r['volume'])==1 for r in strategic)
    assert all(float(r['time'])%3==0 for r in strategic)
    # Native policy orders only terminal SELL20; no extra trajectories here.
    rl=[r for r in events if r['agent_id']=='rl_agent']
    assert len(rl)==len(episodes) and all(float(r['time'])==150 and float(r['volume'])==20 and r['direction']=='sell' for r in rl)
    a.write_csv(DATA/'per_decision_discrimination.csv',step)
    a.write_csv(DATA/'direction_discrimination_by_time.csv',at_time)
    a.write_csv(DATA/'temporal_persistence.csv',persistence)
    a.write_csv(DATA/'drift_window_diagnostic.csv',drift)
    a.write_csv(DATA/'book_ownership_diagnostic.csv',ownership)
    a.write_new(DATA/'additional_analysis_provenance.json',dict(audit_schema='read_only_supplementary_analysis',
        source_sha256=a.d.t.hash_file(__file__),raw_complete_sha256=a.d.t.hash_file(DATA/'complete.json'),
        strategic_market_orders_checked=len(strategic),reference_terminal_orders_checked=len(rl),additional_simulations=0,
        notes=['Primary ROC uses episode means and can use future aggregation; per-decision ROC here uses contemporaneous signals with episode-cluster CIs.',
            'Higher score always predicts BUY; negative/inverse signals are not reoriented.',
            'Within-episode lag-1 ACF has only nine pairs and is not an unbiased population persistence estimator.',
            'InitialAgent residual follows exact book-depth conservation: only Initial/Noise/Strategic have resting orders; inactive RL has none.',
            'Native drift uses bisect_left into event logs; it is not necessarily the price at the previous observation. Last interval uses a pre-liquidation endpoint.']))
    print(json.dumps(dict(step_discrimination=step,drift=drift,ownership=ownership,orders_checked=len(strategic)),indent=2))


if __name__=='__main__':analyze()
