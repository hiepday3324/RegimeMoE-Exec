"""Standalone native Strategic BUY/SELL diagnostic. Never trains a policy.

Primary natural-direction cohorts; separate paired forced-direction scenarios.
Uses copied native observations and the previously parity-tested Inspector.
"""
from __future__ import annotations

from regimemoe.common.paths import ROOT, source_path
import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata
from diagnostics import pressure_inspection as d

SETTINGS=d.SETTINGS
SIGNALS=('mof_external','obi','native_drift','cumulative_mid_change','mof_noise','generator_q')
BASE_METRICS=('mof_external_mean','mof_external_median','mof_external_positive_fraction','mof_external_negative_fraction',
    'mof_total_mean','mof_noise_mean','obi_mean','obi_median','obi_positive_fraction','obi_direction_agreement',
    'native_drift_mean','decision_drift_mean','drift_direction_agreement','cumulative_mid_change',
    'spread_mean','bid_depth5_mean','ask_depth5_mean','bid_depth30_mean','ask_depth30_mean',
    'best_bid_volume_mean','best_ask_volume_mean','generator_q_mean','native_raw_q_absolute_difference',
    'reward','rl_sell_vwap','passive_fill_share','external_buy_volume','external_sell_volume',
    'noise_buy_volume','noise_sell_volume','strategic_buy_volume','strategic_sell_volume','cumulative_external_mof')
PHASES={'early':(0,45),'middle':(60,90),'late':(105,135)}
METRICS=BASE_METRICS+tuple(f'{signal}_{phase}' for signal in ('mof_external','obi','native_drift') for phase in PHASES)


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(d.safe(value),stream,indent=2,allow_nan=False)


def write_csv(path,values):
    writer=d.TableWriter(path)
    try:writer.add(values)
    finally:writer.close()


def blocks(smoke=False):
    return dict(natural=dict(start=2300000000 if smoke else 350000000,capacity=1000 if smoke else 10000),
                controlled=dict(start=2310000000 if smoke else 360000000,capacity=1000 if smoke else 10000))


def check_blocks(plan):
    a,b=plan.values()
    d.require(all(0<=v['start']<v['start']+v['capacity']<=2**32 for v in plan.values()),'Invalid seed capacity.')
    d.require(a['start']+a['capacity']<=b['start'] or b['start']+b['capacity']<=a['start'],'Candidate blocks overlap.')


def preflight(plan,exclude=()):
    check_blocks(plan)
    report=d.history.audit_seed_history([ROOT],plan,exclude=exclude)
    d.history.require_clean_audit(report)
    return report


def book(env):
    lob=env.lob;bid=float(lob.get_best_price('bid'));ask=float(lob.get_best_price('ask'))
    bv=np.array(lob.level2('bid')[1],copy=True);av=np.array(lob.level2('ask')[1],copy=True)
    result=dict(mid=(bid+ask)/2,best_bid=bid,best_ask=ask,spread=ask-bid,
        bid_depth5=float(bv[:5].sum()),ask_depth5=float(av[:5].sum()),bid_depth30=float(bv.sum()),ask_depth30=float(av.sum()),
        best_bid_volume=float(lob.price_volume_map['bid'].get(bid,0)),best_ask_volume=float(lob.price_volume_map['ask'].get(ask,0)))
    total=result['bid_depth5']+result['ask_depth5']
    result['physical_obi5']=(result['bid_depth5']-result['ask_depth5'])/total if total else 0.
    # Agent ownership of the same five indexed levels, not five occupied prices.
    for name in ('noise_agent','strategic_agent','rl_agent'):
        for side in ('bid','ask'):
            prices={ask-k for k in range(1,6)} if side=='bid' else {bid+k for k in range(1,6)}
            result[name+'_'+side+'_depth5']=float(sum(order.volume for order in list(lob.order_map.values())
                if order.agent_id==name and order.side==side and order.price in prices))
    result['generator_q']=d.generator_pressure(env.agents['noise_agent'],lob)['q_lambda']
    # Diagnostic reconstruction from physical copies; NOT a change to native rates.
    copied=SimpleNamespace(data=SimpleNamespace(best_bid_prices=[bid],best_ask_prices=[ask],bid_volumes=[bv],ask_volumes=[av]))
    result['generator_q_raw_book']=d.generator_pressure(env.agents['noise_agent'],copied)['q_lambda']
    return result


class Inspector(d.Inspector):
    def __init__(self,env):
        super().__init__(env);self.endpoint=None
    def install_lob(self):
        super().install_lob();native=self.env.lob.process_order
        def process(order,*args,**kwargs):
            if order.agent_id=='rl_agent' and order.type=='market' and order.time==150:
                self.endpoint=dict(time=150.,**book(self.env),**d.flow_window(self.markets,150.))
            return native(order,*args,**kwargs)
        self.env.lob.process_order=process


def rng_states(env):
    return {name:d.digest(copy.deepcopy(getattr(agent,'np_random',getattr(agent,'rng',None)).bit_generator.state))
        for name,agent in env.agents.items() if isinstance(getattr(agent,'np_random',getattr(agent,'rng',None)),np.random.Generator)}


def prepare_episode(base,seed,forced=None,instrumented=True):
    env=base.environment(SETTINGS,'strategic',seed,forced)
    base.verify_environment(env,SETTINGS,'strategic',forced)
    initial_rng=rng_states(env);ins=Inspector(env) if instrumented else None
    code=env.agents['rl_agent'].get_observation.__func__.__code__;calls=[0]
    def profile(frame,event,arg):
        if event=='call' and frame.f_code is code:calls[0]+=1
        if ins is not None and event=='return' and frame.f_code is ins.noise_code:
            ins.native_generation={k:float(frame.f_locals[k]) for k in ('imbalance','market_buy_intensity','market_sell_intensity') if k in frame.f_locals}
    prior=sys.getprofile();sys.setprofile(profile)
    try:obs,info=env.reset()
    finally:sys.setprofile(prior)
    return SimpleNamespace(env=env,ins=ins,seed=seed,forced=forced,obs=np.array(obs,copy=True),info=copy.deepcopy(info),
        profile=profile,calls=calls,initial_rng=initial_rng,reset_rng=rng_states(env),direction=str(env.agents['strategic_agent'].direction))


def finish_episode(prepared,base,experiment):
    p=prepared;env=p.env;ins=p.ins;obs=p.obs;info=p.info
    observations=[obs.copy()];infos=[copy.deepcopy(info)];actions=[];rewards=[];decisions=[]
    mid0=book(env)['mid'] if ins is not None else None
    prior=sys.getprofile();sys.setprofile(p.profile)
    try:
        for _ in range(10):
            if ins is not None:
                raw=base.extract_router_signals(env,info['time'],np.array(obs,copy=True))
                window=d.flow_window(ins.markets,info['time'])
                d.require(np.float32(window['total_mof_requested'])==np.float32(raw[1]),'Native MOF attribution mismatch.')
                row=dict(experiment=experiment,seed=p.seed,direction=p.direction,forced_direction=p.forced,
                    time=float(info['time']),phase='native_decision',native_observation=True,
                    obi=float(raw[0]),native_drift=float(raw[2]),native_mof=float(raw[1]),inventory=float(info['volume']),
                    **book(env),**window,noise_rng_sha256=rng_states(env)['noise_agent'])
                row.update(mof_external=window['external_mof_requested'],mof_total=window['total_mof_requested'],
                    mof_noise=ratio(window['noise_agent_buy_requested'],window['noise_agent_sell_requested']),
                    cumulative_mid_change=row['mid']-mid0,
                    decision_drift=None if not decisions else row['mid']-decisions[-1]['mid'])
                decisions.append(row)
            action=d.INACTIVE.copy();actions.append(action.copy())
            obs,reward,terminated,truncated,info=env.step(action)
            observations.append(np.array(obs,copy=True));infos.append(copy.deepcopy(info));rewards.append(float(reward))
            if terminated or truncated:break
        d.require(info['time']==150 and info['volume']==0 and p.calls[0]==11,'Unexpected time, inventory or observation calls.')
        d.require(np.isclose(sum(rewards),info['reward']),'Reward reconciliation failed.')
        rl=[order for order in env.lob.data.orders if order.agent_id=='rl_agent']
        d.require(len(rl)==1 and rl[0].type=='market' and rl[0].side=='bid' and rl[0].time==150 and rl[0].volume==20,
                  'Reference policy is not inactive before native liquidation.')
        signature=d.native_signature(env,observations,infos,actions,p.calls[0])
        result=dict(experiment=experiment,seed=p.seed,direction=p.direction,forced_direction=p.forced,
            reward=float(info['reward']),termination_time=float(info['time']),terminal_inventory=float(info['volume']),
            passive_fill_share=float(info['passive_fill_rate']),initial_rng=p.initial_rng,reset_rng=p.reset_rng,
            final_rng=rng_states(env),signature=signature,decisions=decisions)
        if ins is not None:
            d.require(ins.endpoint is not None,'Missing pre-liquidation snapshot.')
            endpoint=ins.endpoint
            for row in decisions:row['noise_generator_calls']=None
            result.update(endpoint=endpoint,events=ins.markets,noise_generator_calls=len(ins.generator_events),
                native_q_mean=float(np.mean([e['q_lambda'] for e in ins.generator_events if e['q_lambda'] is not None])))
            result['episode']=episode_metrics(result,mid0)
        return result
    finally:sys.setprofile(prior);env.close()


def ratio(buy,sell):return (buy-sell)/(buy+sell) if buy+sell else 0.


def episode_metrics(result,mid0):
    rows=result['decisions'];end=result['endpoint'];direction=1 if result['direction']=='buy' else -1
    row={k:result[k] for k in ('experiment','seed','direction','forced_direction','reward','termination_time','terminal_inventory','passive_fill_share','noise_generator_calls','native_q_mean')}
    for key in ('mof_external','mof_total','mof_noise','obi','native_drift','spread','bid_depth5','ask_depth5','bid_depth30','ask_depth30','best_bid_volume','best_ask_volume','generator_q'):
        v=np.array([r[key] for r in rows],dtype=float)
        row[key+'_mean']=float(v.mean());row[key+'_median']=float(np.median(v))
        row[key+'_positive_fraction']=float((v>0).mean());row[key+'_negative_fraction']=float((v<0).mean())
        row[key+'_direction_agreement']=float((np.sign(v)==direction).mean())
    row['drift_direction_agreement']=row['native_drift_direction_agreement']
    row['decision_drift_mean']=float(np.mean([r['decision_drift'] for r in rows if r['decision_drift'] is not None]))
    row['cumulative_mid_change']=end['mid']-mid0
    row['mid_start']=mid0;row['mid_pre_liquidation']=end['mid'];row['reference_bid_start']=rows[0]['best_bid']
    row['native_raw_q_absolute_difference']=float(np.mean([abs(r['generator_q']-r['generator_q_raw_book']) for r in rows]))
    for signal in ('mof_external','obi','native_drift'):
        for phase,(a,b) in PHASES.items():row[signal+'_'+phase]=float(np.mean([r[signal] for r in rows if a<=r['time']<=b]))
    for name in ('noise_agent','strategic_agent'):
        for side in ('bid','ask'):
            row[name+'_'+side+'_depth5_mean']=float(np.mean([r[name+'_'+side+'_depth5'] for r in rows]))
    events=[e for e in result['events'] if 0<=e['time']<150 and e['agent_id']!='rl_agent']
    for label,agents in [('external',('noise_agent','strategic_agent')),('noise',('noise_agent',)),('strategic',('strategic_agent',))]:
        for side in ('buy','sell'):
            selected=[e for e in events if e['agent_id'] in agents and e['direction']==side]
            row[label+'_'+side+'_volume']=float(sum(e['volume'] for e in selected))
            filled=sum(e['filled_volume'] for e in selected)
            row[label+'_'+side+'_vwap']=sum(e['cash'] for e in selected)/filled if filled else None
    row['cumulative_external_mof']=ratio(row['external_buy_volume'],row['external_sell_volume'])
    liquidation=[e for e in result['events'] if e['agent_id']=='rl_agent']
    row['rl_sell_vwap']=sum(e['cash'] for e in liquidation)/sum(e['filled_volume'] for e in liquidation)
    d.require(np.isclose((row['rl_sell_vwap']-row['reference_bid_start']),row['reward']),'Native SELL reward units mismatch.')
    return row


def parity_suite(base):
    cases=[]
    for i,forced in enumerate((None,'buy','sell')):
        seed=2320000000+i
        baseline=finish_episode(prepare_episode(base,seed,forced,False),base,'verification')
        observed=finish_episode(prepare_episode(base,seed,forced,True),base,'verification')
        difference=d.first_difference(baseline['signature'],observed['signature'])
        d.require(difference is None,'STOP: instrumentation divergence '+str(difference))
        cases.append(dict(seed=seed,forced_direction=forced,passed=True,baseline=baseline['signature'],instrumented=observed['signature']))
    return dict(passed=True,cases=cases,verification_trajectories=6)


def bootstrap(buy,sell,paired=False,reps=5000,seed=20261103):
    x=np.asarray(buy,dtype=float);y=np.asarray(sell,dtype=float)
    d.require(len(x)>=2 and len(y)>=2 and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid episode samples.')
    if paired:d.require(len(x)==len(y),'Paired sample size mismatch.')
    rng=np.random.default_rng(seed);bx=[];by=[]
    for start in range(0,reps,250):
        count=min(250,reps-start);ix=rng.integers(len(x),size=(count,len(x)))
        iy=ix if paired else rng.integers(len(y),size=(count,len(y)))
        bx.extend(x[ix].mean(1));by.extend(y[iy].mean(1))
    bx=np.asarray(bx);by=np.asarray(by)
    pooled=np.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2))
    diff=x.mean()-y.mean()
    return dict(n_buy=len(x),n_sell=len(y),buy_mean=float(x.mean()),sell_mean=float(y.mean()),
        buy_std=float(x.std(ddof=1)),sell_std=float(y.std(ddof=1)),buy_median=float(np.median(x)),sell_median=float(np.median(y)),
        buy_mean_ci_low=float(np.quantile(bx,.025)),buy_mean_ci_high=float(np.quantile(bx,.975)),
        sell_mean_ci_low=float(np.quantile(by,.025)),sell_mean_ci_high=float(np.quantile(by,.975)),
        mean_difference=float(diff),ci_low=float(np.quantile(bx-by,.025)),ci_high=float(np.quantile(bx-by,.975)),
        hedges_g=float((1-3/(4*(len(x)+len(y))-9))*diff/pooled) if pooled else None,
        paired_dz=float(diff/(x-y).std(ddof=1)) if paired and (x-y).std(ddof=1)>0 else None,
        analysis='paired seed cluster bootstrap' if paired else 'unpaired stratified episode bootstrap',bootstrap_replicates=reps)


def auc(buy,sell):
    x=np.asarray(buy);y=np.asarray(sell);ranks=rankdata(np.r_[x,y])
    return float((ranks[:len(x)].sum()-len(x)*(len(x)+1)/2)/(len(x)*len(y)))


def discrimination(buy,sell,paired=False,reps=1000):
    x=np.asarray(buy,dtype=float);y=np.asarray(sell,dtype=float);rng=np.random.default_rng(20261104)
    values=[]
    for _ in range(reps):
        ix=rng.integers(len(x),size=len(x));iy=ix if paired else rng.integers(len(y),size=len(y))
        values.append(auc(x[ix],y[iy]))
    return dict(roc_auc=auc(x,y),auc_ci_low=float(np.quantile(values,.025)),auc_ci_high=float(np.quantile(values,.975)),
        sign_balanced_accuracy=float(((x>0).mean()+.5*(x==0).mean()+(y<0).mean()+.5*(y==0).mean())/2),
        strict_sign_agreement=float(((x>0).mean()+(y<0).mean())/2),
        orientation='higher raw score predicts BUY; not inverted or fitted',zero_rule='half credit for balanced accuracy; no credit for strict agreement',bootstrap_replicates=reps)


def comparisons(episodes,decisions,reps):
    stats=[];classifiers=[];times=[]
    for experiment in ('natural','controlled'):
        group={side:sorted([e for e in episodes if e['experiment']==experiment and e['direction']==side],key=lambda e:e['seed']) for side in ('buy','sell')}
        if experiment=='controlled':d.require([e['seed'] for e in group['buy']]==[e['seed'] for e in group['sell']],'Unpaired intervention seeds.')
        for metric in METRICS:
            stats.append(dict(experiment=experiment,metric=metric,**bootstrap([e[metric] for e in group['buy']],[e[metric] for e in group['sell']],experiment=='controlled',reps)))
        for signal in SIGNALS:
            metric='cumulative_mid_change' if signal=='cumulative_mid_change' else signal+'_mean'
            classifiers.append(dict(experiment=experiment,signal=signal,unit='episode mean or final cumulative change',
                **discrimination([e[metric] for e in group['buy']],[e[metric] for e in group['sell']],experiment=='controlled')))
        for t in range(0,150,15):
            for signal in ('mof_external','obi','native_drift','cumulative_mid_change'):
                data={side:sorted([e for e in decisions if e['experiment']==experiment and e['direction']==side and e['time']==t],key=lambda e:e['seed']) for side in ('buy','sell')}
                times.append(dict(experiment=experiment,time=t,signal=signal,**bootstrap([e[signal] for e in data['buy']],[e[signal] for e in data['sell']],experiment=='controlled',reps)))
    return stats,classifiers,times


def plot_results(output,episodes,times):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=output/'plots';folder.mkdir(exist_ok=False)
    colors={'buy':'#167c55','sell':'#b14545'}
    metrics=[('mof_external_mean','External MOF'),('obi_mean','Native OBI'),('cumulative_mid_change','Mid change 0 -> pre-150'),('reward','SELL reward')]
    fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for i,experiment in enumerate(('natural','controlled')):
        for j,(metric,label) in enumerate(metrics):
            ax=axes[i,j]
            for side in ('buy','sell'):
                data=[e[metric] for e in episodes if e['experiment']==experiment and e['direction']==side]
                ax.hist(data,bins=18,density=True,alpha=.5,color=colors[side],label=side.upper())
            ax.set_title(experiment+' | '+label);ax.set_ylabel('Episode density');ax.legend()
    fig.savefig(folder/'episode_distributions.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for i,experiment in enumerate(('natural','controlled')):
        for j,signal in enumerate(('mof_external','obi','native_drift','cumulative_mid_change')):
            values=sorted([r for r in times if r['experiment']==experiment and r['signal']==signal],key=lambda r:r['time'])
            ax=axes[i,j]
            for side in ('buy','sell'):
                x=[r['time'] for r in values];ax.plot(x,[r[side+'_mean'] for r in values],label=side.upper(),color=colors[side])
                ax.fill_between(x,[r[side+'_mean_ci_low'] for r in values],[r[side+'_mean_ci_high'] for r in values],color=colors[side],alpha=.18)
            ax.axhline(0,color='gray',lw=.6);ax.set_title(experiment+' | '+signal);ax.set_xlabel('Native decision time');ax.legend()
    fig.savefig(folder/'decision_time_signals.png',dpi=160);plt.close(fig)


def summarize_rng(pairs):
    return dict(pairs=len(pairs),initial_noise_states_equal=sum(a['initial_rng']['noise_agent']==b['initial_rng']['noise_agent'] for a,b in pairs),
        initial_strategic_states_equal=sum(a['initial_rng']['strategic_agent']==b['initial_rng']['strategic_agent'] for a,b in pairs),
        reset_noise_states_equal=sum(a['reset_rng']['noise_agent']==b['reset_rng']['noise_agent'] for a,b in pairs),
        reset_strategic_states_equal=sum(a['reset_rng']['strategic_agent']==b['reset_rng']['strategic_agent'] for a,b in pairs),
        final_noise_states_equal=sum(a['final_rng']['noise_agent']==b['final_rng']['noise_agent'] for a,b in pairs),
        interpretation='Initial PRNG states aligned. Subsequent background events/RNG consumption respond to the intervention; no claim of identical background order replay or isolated direct effect.')


def source_info(base):
    runtime=base.runtime_metadata();paths=['simulation/agents.py','simulation/market_gym.py','config/config.py','rl_files/MOE.py',
        'train_regime_moe_market_v6.py','strategic_training_common.py','train_strategic_generalist.py','train_strategic_specialists.py',
        'diagnostics/pressure_inspection.py','diagnostics/audit_strategic_regimes.py']
    references=[]
    wanted={'StrategicAgent','NoiseAgent','RLAgent','make_market','extract_router_signals','direction_rollout','selected_jobs'}
    for path in paths:
        target=source_path(path)
        tree=ast.parse(target.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in wanted:
                if isinstance(node,ast.ClassDef):
                    for member in node.body:
                        if isinstance(member,ast.FunctionDef) and member.name in ('reset','generate_order','get_observation'):
                            references.append(dict(path=path,function=node.name+'.'+member.name,line=member.lineno))
                else:references.append(dict(path=path,function=node.name,line=node.lineno))
    # Constructor inspection only: no reset, observation or simulated episode.
    env=base.environment(SETTINGS,'strategic',2320000090,None)
    effective={}
    for name,agent in env.agents.items():
        effective[name]={'native_class':type(agent).__name__}
        for key,value in vars(agent).items():
            if value is None or isinstance(value,(str,int,float,bool,np.ndarray,np.generic)):
                effective[name][key]=d.safe(value)
    env.close()
    hashes=dict(runtime['source_sha256'])
    hashes.update({path:d.t.hash_file(source_path(path)) for path in paths})
    return dict(commit=runtime['git_commit'],tracked_worktree_dirty=runtime['tracked_worktree_dirty'],versions=runtime['versions'],
        source_sha256=hashes,effective_agent_configuration=effective,references=references)


def report(output,stats,classifiers,times,rng,config):
    index={(r['experiment'],r['metric']):r for r in stats}
    primary=[index[('natural',name)] for name in ('mof_external_mean','cumulative_mid_change','reward')]
    # No optimized cutoff. Manual conclusion follows the task's qualitative criteria.
    lines=['# KIỂM ĐỊNH STRATEGIC BUY/SELL — CHẨN ĐOÁN', '', '## 1. Executive conclusion', '',
        'Kết luận được trình bày bằng các effect sizes và CI dưới đây; không tự chọn ngưỡng pressure hoặc checkpoint. Không có policy/Router được huấn luyện.', '',
        '## 2. Verified simulator mechanics', '',
        'StrategicAgent reset tự nhiên dùng rng.choice([buy, sell]); hướng cố định đến hết episode. Mỗi 3 đơn vị thời gian, BUY gửi market BUY 1 lot và limit BID 2 lots tại best_ask-1; SELL gửi market SELL 1 lot và limit ASK 2 lots tại best_bid+1. Warm-up bắt đầu -15. Priority Strategic=2, Noise=1, execution=0; observation được xử lý theo config native.', '',
        'NoiseAgent trong Strategic có feedback imbalance, damping 0.65, factor 2, scale intensity 0.85. Cả hai phía có background flow; Q và các đơn hàng là endogenous, không phải background orders được cố định sau khi đổi direction.', '',
        'OBI native dùng 5 phần tử volume-log theo indexing của RLTE, không phải 5 mức giá occupied bất kỳ. get_observation tính OBI rồi chia volume views tại chỗ; diagnostic giữ nguyên side effect này. MOF dùng requested market volumes của mọi agent trong [t-15,t]. Native short drift là delta mid qua log-window, observation chia 10; ở đây đổi lại đơn vị giá. Drift giữa decision liên tiếp và cumulative từ reset được lưu riêng.', '',
        '## 3. Experiment protocol', '',
        f"Commit local: `{config['source']['commit']}`; dirty={config['source']['tracked_worktree_dirty']}. Hash từng file/config được lưu riêng. SELL20, T150, delta15, drop_feature=None. Policy chung [0,0,0,0,0,0,1], không có RL orders trước forced liquidation native tại 150.", '',
        'A: seed mới, forced_direction=None; nhận label thật tại reset, lấy quota BUY/SELL trước action và dùng complete trajectory. Hai nhóm phân tích unpaired theo episode. B: seed block riêng, hai forced branches cùng seed; bootstrap theo paired seed cluster. B chỉ là intervention diagnostic và không thay đổi protocol training tự nhiên.', '',
        'Giá/cumulative endpoint lấy snapshot trước liquidation; terminal SELL execution VWAP và reward lấy từ native event/info. Mean pressure chỉ dùng 10 decisions 0..135. Không gọi thêm get_observation hoặc transition. Passive fill reference bằng 0 do policy inactive; market-BUY volume là activity proxy, không phải counterfactual passive-fill probability.', '',
        '## 4. BUY vs SELL results', '', '| Experiment / metric | BUY mean ± std | SELL mean ± std | BUY−SELL [95% CI] | Hedges g |', '|---|---:|---:|---:|---:|']
    selected=('mof_external_mean','mof_noise_mean','obi_mean','native_drift_mean','cumulative_mid_change','spread_mean','bid_depth5_mean','ask_depth5_mean','reward','rl_sell_vwap')
    for experiment in ('natural','controlled'):
        for metric in selected:
            r=index[(experiment,metric)];g='NA' if r['hedges_g'] is None else f"{r['hedges_g']:.2f}"
            lines.append(f"| {experiment} / {metric} | {r['buy_mean']:.4f} ± {r['buy_std']:.4f} | {r['sell_mean']:.4f} ± {r['sell_std']:.4f} | {r['mean_difference']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {g} |")
    lines += ['', '![Episode distributions](plots/episode_distributions.png)', '', '| Experiment / signal | Raw-score ROC-AUC [95% CI] | Sign balanced accuracy |', '|---|---:|---:|']
    for r in classifiers:lines.append(f"| {r['experiment']} / {r['signal']} | {r['roc_auc']:.3f} [{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}] | {r['sign_balanced_accuracy']:.1%} |")
    lines += ['', 'AUC dùng raw score cao hơn dự đoán BUY. AUC dưới 0.5 thể hiện hướng nghịch, không bị tự đảo dấu để tăng accuracy. Threshold sign là 0 có ý nghĩa vật lý, không được fit. Ties được half-credit trong balanced accuracy. CI bootstrap episode-level; không coi các timesteps là mẫu độc lập. Nhiều CI là pointwise, không hiệu chỉnh multiplicity.', '',
        '## 5. Temporal analysis', '', '![Decision time signals](plots/decision_time_signals.png)', '', '| Natural phase / signal | BUY−SELL [95% CI] |', '|---|---:|']
    for phase in PHASES:
        for signal in ('mof_external','obi','native_drift'):
            r=index[('natural',signal+'_'+phase)];lines.append(f"| {phase} / {signal} | {r['mean_difference']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] |")
    lines += ['', 'Early=0..45, middle=60..90, late=105..135. t=0 đã có 15 đơn vị warm-up nên các khác biệt ban đầu là một phần distribution training. Cumulative price tại reset bằng 0 theo định nghĩa, không có nghĩa driver chưa tác động đến initial book.', '',
        '## 6. Execution relevance', '',
        'Reward là native terminal SELL20 execution dưới cùng policy, tham chiếu best bid riêng tại reset. Chênh lệch reward và pre-liquidation cumulative price mô tả hai điều kiện kinh tế khác nhau; không chứng minh policy tối ưu khác nhau hoặc F/A sẽ vượt G. SELL Strategic tạo cạnh tranh limit ASK; BUY Strategic cung cấp BID và tiêu thụ ASK, nhưng queue position, endogenous price movement và background noise cùng ảnh hưởng fills.', '',
        '## 7. Limitations', '',
        f"RNG intervention: {rng['initial_noise_states_equal']}/{rng['pairs']} pairs có noise state ban đầu giống nhau; sau reset {rng['reset_noise_states_equal']}/{rng['pairs']}, cuối episode {rng['final_noise_states_equal']}/{rng['pairs']}. Forced BUY và SELL đều bỏ qua direction draw; natural thực hiện draw. Noise event rates và số lần rút thay đổi theo book. Không tuyên bố replay background orders giống hệt hay direct causal effect giữ noise path cố định.", '',
        'Natural direction và background generators dùng hai RNG instances khởi tạo cùng integer seed; conditioning theo direction có thể chọn một subset background seeds. Vì vậy natural conditional distribution không được đồng nhất với forced direction trên unconditioned seeds. Đã giữ nguyên native cơ chế này.', '',
        'OBI là stock trong frame giá động, MOF là flow. Dấu có thể trái nhau do liquidity provision, depletion, cancellation và moving price levels; không có identity toán học buộc Strategic BUY -> OBI>0. Agent-level depths và generator logged-vs-physical diagnostics hỗ trợ phân tích, nhưng chưa cô lập từng cơ chế bằng ablation simulator.', '',
        'Không đo passive SELL fill probability trực tiếp vì reference không đặt limit orders. Không fit Router, classifier, threshold hoặc hyperparameters. Đây là diagnostic data mới được audit local; lịch sử toàn cục vẫn unverified và các coverage gaps được giữ lại.', '',
        '## 8. Recommendation and Q1–Q8', '',
        'Q1–Q8 cần được đọc cùng CI, đồ thị thời gian và giới hạn ở trên; không suy ra PASS chỉ vì tồn tại direction label. Phần kết luận cuối được bổ sung sau khi kiểm tra số liệu và integrity.', '', '### Source evidence', '']
    for ref in config['source']['references']:lines.append(f"- `{ref['path']}:{ref['line']}` — `{ref['function']}`.")
    with (output/'EVIDENCE_REPORT.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines)+'\n')


def finalize_report(output,verdict,executive,answers,recommendation):
    """Manual scientific interpretation after measured evidence; no rerun or fit."""
    output=Path(output);d.require(verdict in ('PASS','PARTIAL','FAIL'),'Invalid conclusion.')
    d.require(set(answers)==set('Q'+str(i) for i in range(1,9)),'Answer all eight research questions.')
    complete=d.read_json(output/'complete.json');d.require(complete['passed'],'Incomplete experiment.')
    for name,value in complete['artifact_sha256'].items():
        d.require(d.t.hash_file(output/name)==value,'Evidence changed before scientific review: '+name)
    text=(output/'EVIDENCE_REPORT.md').read_text(encoding='utf-8')
    text=text.replace('Kết luận được trình bày bằng các effect sizes và CI dưới đây; không tự chọn ngưỡng pressure hoặc checkpoint. Không có policy/Router được huấn luyện.',
                      '**'+verdict+'** — '+executive)
    text=text.replace('Q1–Q8 cần được đọc cùng CI, đồ thị thời gian và giới hạn ở trên; không suy ra PASS chỉ vì tồn tại direction label. Phần kết luận cuối được bổ sung sau khi kiểm tra số liệu và integrity.',
        '\n\n'.join('**'+key+'.** '+answers[key] for key in sorted(answers))+'\n\n'+recommendation)
    text+='\n\n**Có đủ cơ sở thực nghiệm để giữ nguyên cách chia Strategic BUY → F và Strategic SELL → A cho training không?**\n\n'+recommendation+'\n'
    with (output/'STRATEGIC_REGIME_AUDIT.md').open('x',encoding='utf-8') as stream:stream.write(text)
    write_new(output/'report_provenance.json',dict(audit_schema='scientific_review',verdict=verdict,executive=executive,
        answers=answers,recommendation=recommendation,evidence_complete_sha256=d.t.hash_file(output/'complete.json'),
        report_sha256=d.t.hash_file(output/'STRATEGIC_REGIME_AUDIT.md'),additional_simulations=0,thresholds_fitted=False))


def execute(args):
    output=args.output_dir.resolve()
    d.require(not (output/'experiment_config.json').exists(),'Never overwrite a prior experiment.')
    d.require(not output.exists() or {p.name for p in output.iterdir()}<={'verification'},'Output directory is not empty.')
    base=d.t.v6.load_backend(ROOT);plan=blocks(args.smoke_test)
    print('[preflight] audit complete reserved capacities; no global freshness assertion',flush=True)
    excluded=[]
    if args.smoke_test:
        owner=next((p for p in output.parents if p.name=='verification'),None)
        d.require(owner is not None and owner.is_relative_to(ROOT/'regime_market_runs/strategic_regime_audit')
            and (owner/'immutable_before.json').is_file(),'Functional replays require this study verification owner.')
        d.require(d.read_json(owner/'immutable_before.json')['audit_schema']=='strategic_regime_preservation','Unknown functional owner.')
        excluded=[owner]
    audit=preflight(plan,exclude=excluded)
    audit['functional_replay_owner_exclusions']=[str(p) for p in excluded]
    print('[parity] native natural / forced BUY / forced SELL',flush=True)
    parity=parity_suite(base)
    source=source_info(base)
    config=dict(schema=1,kind='strategic_direction_environment_diagnostic',source=source,seed_blocks=plan,
        settings=vars(SETTINGS),execution='SELL',policy=d.INACTIVE.tolist(),
        pilot_per_direction=args.pilot_per_direction,max_per_direction=args.max_per_direction,
        controlled_pilot_pairs=args.pilot_per_direction,controlled_max_pairs=args.max_per_direction,
        expansion_rule='After pilot only: native parity/reconciliation stable and runtime projection <= declared budget; never effect size or significance',
        runtime_budget_seconds=args.runtime_budget_seconds,mean_bootstrap_replicates=args.bootstrap_replicates,
        auc_bootstrap_replicates=1000,global_history='unverified',no_model_loading=True,no_training=True,no_router=True,
        natural_protocol='forced_direction=None, reset label only, whole trajectories, no reward-based selection',
        controlled_protocol='paired fresh seeds; explicit forced buy/sell, not training data',
        conclusion_rule='Task qualitative PASS/PARTIAL/FAIL, based on persistent observed flow/price separation and economic units, no fitted numerical cutoff')
    config['conclusion_procedure']='Final PASS/PARTIAL/FAIL requires scientific review after collection; finalize_report never changes observations or fits a threshold.'
    config['config_sha256']=d.t.v6.configuration_fingerprint(config)
    output.mkdir(parents=True,exist_ok=True)
    write_new(output/'experiment_config.json',config);write_new(output/'seed_provenance.json',audit);write_new(output/'instrumentation_parity.json',parity)
    writers={name:d.TableWriter(output/name) for name in ('episode_metrics.csv','decision_metrics.csv','market_events.csv')}
    episodes=[];decisions=[];manifest=[];pairs=[];counts={'buy':0,'sell':0};cursor=0;pair_cursor=0;started=time.monotonic()
    def commit(result):
        episodes.append(result['episode']);decisions.extend(result['decisions'])
        writers['episode_metrics.csv'].add([result['episode']]);writers['decision_metrics.csv'].add(result['decisions'])
        meta={k:result[k] for k in ('experiment','seed','direction','forced_direction')}
        event_meta=dict(experiment=result['experiment'],seed=result['seed'],native_strategic_direction=result['direction'],
                        forced_direction=result['forced_direction'])
        writers['market_events.csv'].add([dict(**event_meta,**event) for event in result['events']])
        manifest.append(dict(**meta,completed=True,termination_time=result['termination_time'],
            initial_rng=result['initial_rng'],reset_rng=result['reset_rng'],final_rng=result['final_rng'],signature=result['signature']))
        if len(episodes)%25==0:print(f'[diagnostic] completed={len(episodes)} natural={counts} intervention_pairs={pair_cursor}',flush=True)
    expanded=False
    try:
        for target in sorted({args.pilot_per_direction,args.max_per_direction}):
            if target>args.pilot_per_direction:
                elapsed=time.monotonic()-started
                projected=elapsed*(4*target)/max(1,len(episodes))*1.15
                if projected>args.runtime_budget_seconds:
                    print(f'[budget] retain balanced pilot; projected={projected:.1f}s > budget',flush=True);break
                expanded=True;print(f'[expansion] runtime-only gate PASS; target={target} per direction and {target} pairs',flush=True)
            while min(counts.values())<target:
                d.require(cursor<plan['natural']['capacity'],'Natural candidate capacity exhausted.')
                seed=plan['natural']['start']+cursor;cursor+=1
                prepared=prepare_episode(base,seed,None,True)
                if counts[prepared.direction]>=target:
                    manifest.append(dict(experiment='natural',seed=seed,direction=prepared.direction,completed=False,reason='direction quota already full; rejected before action'))
                    prepared.env.close();continue
                result=finish_episode(prepared,base,'natural');counts[result['direction']]+=1;commit(result)
            while pair_cursor<target:
                seed=plan['controlled']['start']+pair_cursor
                buy=finish_episode(prepare_episode(base,seed,'buy',True),base,'controlled')
                sell=finish_episode(prepare_episode(base,seed,'sell',True),base,'controlled')
                commit(buy);commit(sell)
                pairs.append((dict(initial_rng=buy['initial_rng'],reset_rng=buy['reset_rng'],final_rng=buy['final_rng']),
                              dict(initial_rng=sell['initial_rng'],reset_rng=sell['reset_rng'],final_rng=sell['final_rng'])))
                pair_cursor+=1
            write_new(output/f'pilot_{target}_summary.json',dict(audit_schema='strategic_diagnostic_progress',
                per_natural_direction=dict(counts),controlled_pairs=pair_cursor,completed_trajectories=len(episodes),elapsed_seconds=time.monotonic()-started))
        for writer in writers.values():writer.close()
        write_new(output/'seed_manifest.json',dict(status='new local diagnostic; global history unverified',natural_candidate_cursor=cursor,
            controlled_seed_cursor=pair_cursor,records=manifest))
        stats,classifiers,times=comparisons(episodes,decisions,args.bootstrap_replicates)
        write_csv(output/'statistical_comparison.csv',stats);write_csv(output/'signal_discrimination.csv',classifiers);write_csv(output/'temporal_comparison.csv',times)
        rng=summarize_rng(pairs);write_new(output/'rng_alignment.json',rng)
        plot_results(output,episodes,times);report(output,stats,classifiers,times,rng,config)
        changed=[f['path'] for f in audit['inventory'] if d.t.hash_file(f['path'])!=f['sha256']]
        d.require(not changed,'Pre-existing source/artifact changed: '+str(changed[:5]))
        for name,value in source['source_sha256'].items():d.require(d.t.hash_file(source_path(name))==value,'Source changed during study.')
        write_new(output/'complete.json',dict(passed=True,trajectories=len(episodes),natural_per_direction=counts,
            controlled_pairs=pair_cursor,expanded=expanded,elapsed_seconds=time.monotonic()-started,
            immutable_inventory_files=len(audit['inventory']),config_sha256=config['config_sha256'],training=False,BO=False,
            artifact_sha256={str(p.relative_to(output)):d.t.hash_file(p) for p in output.rglob('*') if p.is_file() and not p.is_relative_to(output/'verification')}))
        print('[complete]',output,flush=True)
    except BaseException as error:
        path=output/'incomplete.json'
        if not path.exists():write_new(path,dict(error=repr(error),completed_trajectories=len(episodes)))
        raise
    finally:
        for writer in writers.values():writer.close()


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'regime_market_runs/strategic_regime_audit')
    parser.add_argument('--pilot-per-direction',type=int,default=100)
    parser.add_argument('--max-per-direction',type=int,default=500)
    parser.add_argument('--runtime-budget-seconds',type=int,default=1200)
    parser.add_argument('--bootstrap-replicates',type=int,default=5000)
    parser.add_argument('--smoke-test',action='store_true')
    args=parser.parse_args()
    if args.smoke_test:args.pilot_per_direction=args.max_per_direction=2;args.bootstrap_replicates=100
    else:d.require(100<=args.pilot_per_direction<=args.max_per_direction<=1000,'Invalid registered diagnostic sample sizes.')
    return args


if __name__=='__main__':execute(parse_args())
