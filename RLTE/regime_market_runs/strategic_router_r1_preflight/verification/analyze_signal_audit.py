"""Offline diagnostic statistics only; no production normalizer/router fitting."""
from __future__ import annotations
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('r1_audit',OUT/'verification/run_signal_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
FEATURES=['external_mof','short_drift','cumulative_change']
SCORES=FEATURES+['total_mof','external_mof_filled','obi']
PHASES={'early':(0,45),'middle':(60,90),'late':(105,135)}


def value_or_none(value):
    return float(value) if np.isfinite(value) else None


def auc(y,x):
    return float(roc_auc_score(y,x)) if len(np.unique(y))==2 else np.nan


def cluster_interval(frame,statistic,reps=500,seed=20261103):
    groups=[g for _,g in frame.groupby('seed',sort=True)]
    if len(groups)<2:return None,None
    rng=np.random.default_rng(seed);values=[]
    for _ in range(reps):
        sample=pd.concat([groups[i] for i in rng.integers(len(groups),size=len(groups))],ignore_index=True)
        score=statistic(sample)
        if np.isfinite(score):values.append(score)
    return tuple(float(x) for x in np.quantile(values,[.025,.975])) if values else (None,None)


def mean_difference(frame,key):
    # Equal episode weight inside each native direction cohort.
    means=frame.groupby(['seed','direction'])[key].mean().reset_index()
    buy=means.loc[means.direction=='buy',key].to_numpy()
    sell=means.loc[means.direction=='sell',key].to_numpy()
    if not len(buy) or not len(sell):return np.nan,None,None
    rng=np.random.default_rng(20261103)
    diffs=buy[rng.integers(len(buy),size=(1000,len(buy)))].mean(1)-sell[rng.integers(len(sell),size=(1000,len(sell)))].mean(1)
    return float(buy.mean()-sell.mean()),float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))


def summary(frame,policy,scope,key,bootstrap):
    y=(frame.direction=='buy').astype(int).to_numpy();x=frame[key].to_numpy(float)
    means=frame.groupby(['seed','direction'])[key].mean().reset_index()
    buy=means.loc[means.direction=='buy',key];sell=means.loc[means.direction=='sell',key]
    agreement=np.where(x==0,.5,((x>0)==(y==1)).astype(float))
    balanced=.5*(agreement[y==1].mean()+agreement[y==0].mean()) if len(np.unique(y))==2 else np.nan
    ci=cluster_interval(frame,lambda g:auc((g.direction=='buy').astype(int),g[key]),300) if bootstrap else (None,None)
    difference,low,high=mean_difference(frame,key)
    return dict(policy=policy,scope=scope,signal=key,episodes=frame.seed.nunique(),decisions=len(frame),
        buy_episodes=int((means.direction=='buy').sum()),sell_episodes=int((means.direction=='sell').sum()),
        decision_mean=float(x.mean()),decision_std=float(x.std(ddof=1)) if len(x)>1 else 0.,
        variance=float(x.var()),zero_fraction=float((x==0).mean()),
        buy_episode_mean=value_or_none(buy.mean()),sell_episode_mean=value_or_none(sell.mean()),
        buy_episode_std=value_or_none(buy.std()),sell_episode_std=value_or_none(sell.std()),
        episode_mean_difference=value_or_none(difference),mean_difference_ci_low=low,mean_difference_ci_high=high,
        auc=value_or_none(auc(y,x)),auc_ci_low=ci[0],auc_ci_high=ci[1],
        sign_balanced_accuracy=value_or_none(balanced),strict_direction_agreement=float(((x*y*2-x)>0).mean()),
        opposite_nonzero_fraction=float(((x*y*2-x)<0).mean()))


def correlations(frame,policy,scope):
    rows=[]
    for f,g in itertools.combinations(FEATURES,2):
        valid=len(frame)>2 and frame[f].std()>0 and frame[g].std()>0
        rows.append(dict(policy=policy,scope=scope,signal_1=f,signal_2=g,episodes=frame.seed.nunique(),decisions=len(frame),
            pearson=float(pearsonr(frame[f],frame[g]).statistic) if valid else None,
            spearman=float(spearmanr(frame[f],frame[g]).statistic) if valid else None))
    return rows


def discriminant_analysis(df):
    sets={'MOF':FEATURES[:1],'Short':FEATURES[1:2],'Cumulative':FEATURES[2:],
        'MOF+Short':FEATURES[:2],'MOF+Cumulative':[FEATURES[0],FEATURES[2]],
        'Short+Cumulative':FEATURES[1:],'All':FEATURES}
    rows=[];provenance=[];predictions=[];incremental=[]
    for policy,part in df.groupby('policy',sort=False):
        dev=part[part.split=='development'];assessment=part[part.split=='diagnostic_assessment'].copy()
        common=assessment[['policy','seed','time','direction']].copy()
        for name,features in sets.items():
            if dev.direction.nunique()<2 or assessment.direction.nunique()<2:
                rows.append(dict(policy=policy,input_set=name,scope='unavailable',reason='One direction missing from predefined split.'))
                continue
            # Fixed development-only diagnostic model; never used for routing or
            # R1 normalization. No hyperparameter search and no test threshold fit.
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,random_state=0))
            model.fit(dev[features],(dev.direction=='buy').astype(int))
            assessment['score']=model.predict_proba(assessment[features])[:,1]
            common[name]=assessment['score'].to_numpy()
            provenance.append(dict(policy=policy,input_set=name,features=features,
                development_seeds=sorted(dev.seed.unique().tolist()),assessment_seeds=sorted(assessment.seed.unique().tolist()),
                diagnostic_scaler_mean=model[0].mean_.tolist(),diagnostic_scaler_scale=model[0].scale_.tolist(),
                diagnostic_coefficients=model[1].coef_.tolist(),intercept=model[1].intercept_.tolist(),
                production_router=False,production_normalizer=False))
            scopes={'all_available_decisions':assessment}
            scopes.update({f't={int(t)}':p for t,p in assessment.groupby('time')})
            for scope,sample in scopes.items():
                ci=cluster_interval(sample,lambda x:auc((x.direction=='buy').astype(int),x.score),300) if scope=='all_available_decisions' else (None,None)
                rows.append(dict(policy=policy,input_set=name,scope=scope,
                    development_episodes=dev.seed.nunique(),assessment_episodes=sample.seed.nunique(),assessment_decisions=len(sample),
                    auc=value_or_none(auc((sample.direction=='buy').astype(int),sample.score)),auc_ci_low=ci[0],auc_ci_high=ci[1],
                    accuracy_at_fixed_probability_half=float(((sample.score>=.5)==(sample.direction=='buy')).mean()),
                    reason='Diagnostic assessment only; small sample; not reward or Router performance.'))
        if 'All' in common:
            predictions.extend(common.to_dict('records'))
            for name in sets:
                if name=='All' or name not in common:continue
                statistic=lambda g:auc((g.direction=='buy').astype(int),g['All'])-auc((g.direction=='buy').astype(int),g[name])
                lo,hi=cluster_interval(common,statistic,500)
                incremental.append(dict(policy=policy,comparison='All minus '+name,assessment_episodes=common.seed.nunique(),
                    auc_difference=value_or_none(statistic(common)),ci_low=lo,ci_high=hi,
                    method='Same assessment seed clusters; development-fitted models fixed; no production routing.'))
    a.csv_new(OUT/'conditional_discrimination.csv',rows)
    a.csv_new(OUT/'incremental_discrimination.csv',incremental)
    a.csv_new(OUT/'verification/diagnostic_predictions.csv',predictions)
    a.write(OUT/'verification/diagnostic_classifier_provenance.json',dict(
        method='LogisticRegression C=1 fixed; development-only StandardScaler; seed clusters split before collection.',
        no_production_normalizer_fit=True,models=provenance))


def plots(df,summary,correlations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=OUT/'plots';directory.mkdir(exist_ok=False)
    colors={'buy':'#1774ac','sell':'#d65439'}
    fig,axes=plt.subplots(3,5,figsize=(18,9),sharex='col',constrained_layout=True)
    for j,policy in enumerate(a.POLICIES):
        part=df[df.policy==policy]
        for i,key in enumerate(FEATURES):
            ax=axes[i,j]
            for direction in ('buy','sell'):
                group=part[part.direction==direction].groupby('time')[key]
                mean=group.mean();se=group.std()/np.sqrt(group.count())
                ax.plot(mean.index,mean.values,label=direction,color=colors[direction])
                ax.fill_between(mean.index,(mean-1.96*se).values,(mean+1.96*se).values,color=colors[direction],alpha=.16)
            ax.axhline(0,color='gray',lw=.6);ax.grid(alpha=.2)
            if i==0:ax.set_title(policy)
            if j==0:ax.set_ylabel(key+' (raw units)')
            if i==2:ax.set_xlabel('Native decision time')
            if i==0 and j==4:ax.legend()
    fig.suptitle('Natural Strategic20, 32 shared seeds/policy; mean and pointwise 1.96 SE\nLater observations are conditional on policy still executing; no terminal padding')
    fig.savefig(directory/'signals_by_policy_and_time.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    aggregate=pd.DataFrame(summary)
    for key in FEATURES:
        rows=aggregate[(aggregate.signal==key)&aggregate.scope.str.startswith('t=')]
        for ax,policy in zip(axes,['G','F_best','A_best']):
            g=rows[rows.policy==policy].copy();g['t']=g.scope.str[2:].astype(int)
            ax.plot(g.t,g.auc,marker='o',label=key);ax.set_title(policy);ax.set_ylim(0,1.03)
            ax.axhline(.5,color='gray',ls='--',lw=.7);ax.set_xlabel('Native decision time');ax.grid(alpha=.2)
    axes[0].set_ylabel('Raw-score BUY ROC-AUC');axes[2].legend(fontsize=8)
    fig.suptitle('Per-time direction discrimination (small diagnostic sample)')
    fig.savefig(directory/'auc_by_time.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    means=df.groupby(['policy','seed','direction'])[FEATURES].mean().reset_index()
    for ax,key in zip(axes,FEATURES):
        positions=[];labels=[];data=[]
        for j,policy in enumerate(a.POLICIES):
            for k,direction in enumerate(('buy','sell')):
                data.append(means[(means.policy==policy)&(means.direction==direction)][key]);positions.append(3*j+k)
                labels.append(policy+'\n'+direction)
        ax.boxplot(data,positions=positions,widths=.7);ax.set_xticks(positions,labels,rotation=60,fontsize=7)
        ax.set_title(key);ax.axhline(0,color='gray',lw=.6);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Episode-mean signal distributions; policy-dependent observation horizon')
    fig.savefig(directory/'episode_signal_distributions.png',dpi=160);plt.close(fig)


def execute():
    t0=time.monotonic();df=pd.read_csv(OUT/'decision_metrics.csv');ep=pd.read_csv(OUT/'episode_metrics.csv')
    rows=[];corr=[];persistence=[];availability=[]
    for policy,part in df.groupby('policy',sort=False):
        scopes={'all_available_decisions':part,'buy':part[part.direction=='buy'],'sell':part[part.direction=='sell']}
        scopes.update({f't={int(t)}':p for t,p in part.groupby('time')})
        scopes.update({name:part[part.time.between(low,high)] for name,(low,high) in PHASES.items()})
        scopes['before_own_market']=part[part.own_market_volume_cumulative==0]
        scopes['after_own_market']=part[part.own_market_volume_cumulative>0]
        for name,sample in scopes.items():
            if sample.empty:continue
            corr.extend(correlations(sample,policy,name))
            for key in SCORES:
                rows.append(summary(sample,policy,name,key,name=='all_available_decisions'))
        for t in range(0,150,15):
            sample=part[part.time==t]
            availability.append(dict(policy=policy,time=t,episodes_available=sample.seed.nunique(),
                buy_available=sample[sample.direction=='buy'].seed.nunique(),sell_available=sample[sample.direction=='sell'].seed.nunique(),
                episode_budget=32))
        for seed,g in part.groupby('seed'):
            direction=g.direction.iloc[0];sgn=1 if direction=='buy' else -1
            for key in SCORES:
                signs=np.sign(g.sort_values('time')[key].to_numpy())
                nonzero=signs[signs!=0]
                persistence.append(dict(policy=policy,seed=int(seed),direction=direction,signal=key,decisions=len(g),
                    strict_match_fraction=float((signs==sgn).mean()),neutral_fraction=float((signs==0).mean()),
                    opposite_fraction=float((signs==-sgn).mean()),any_opposite=bool((signs==-sgn).any()),
                    nonzero_sign_transitions=int((nonzero[1:]!=nonzero[:-1]).sum())))
    a.csv_new(OUT/'signal_comparison.csv',rows);a.csv_new(OUT/'signal_correlation.csv',corr)
    a.csv_new(OUT/'pressure_persistence.csv',persistence);a.csv_new(OUT/'decision_availability.csv',availability)
    discriminant_analysis(df)
    interaction=[]
    reference=df[df.policy=='inactive']
    for policy,part in df.groupby('policy',sort=False):
        paired=part.merge(reference,on=['seed','time'],suffixes=('','_inactive'))
        interaction.append(dict(policy=policy,common_decisions=len(paired),
            external_mof_minus_inactive_mean=float((paired.external_mof-paired.external_mof_inactive).mean()),
            short_drift_minus_inactive_mean=float((paired.short_drift-paired.short_drift_inactive).mean()),
            cumulative_change_minus_inactive_mean=float((paired.cumulative_change-paired.cumulative_change_inactive).mean()),
            total_minus_external_mean=float((part.total_mof-part.external_mof).mean()),
            total_external_differ_fraction=float((np.abs(part.total_mof-part.external_mof)>1e-6).mean()),
            requested_filled_mof_differ_fraction=float((np.abs(part.external_mof-part.external_mof_filled)>1e-6).mean()),
            max_requested_minus_filled=float(part.total_requested_minus_filled.max()),
            mean_inventory=float(part.inventory.mean()),
            maximum_reconstruction_error=float(part.external_reconstruction_error.abs().max())))
    a.csv_new(OUT/'policy_interaction_comparison.csv',interaction)
    plots(df,rows,corr)
    a.write(OUT/'analysis_metadata.json',dict(passed=True,seconds=time.monotonic()-t0,
        uncertainty='Episode-stratified bootstrap 1000 for conditional means; episode-cluster bootstrap 300 for pooled AUC.',
        early_completion='No imputation, no extra rollout after completion; report available denominator and survivor bias.',
        conditional_classifier='Predeclared even/odd seed split; diagnostic StandardScaler/logistic fits only on development.',
        normalizer_fitted_for_R1=False,router_parameters_optimized=False,policy_selected_by_diagnostic_reward=False))


if __name__=='__main__':execute()
