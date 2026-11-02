"""Small native RLTE pressure study; no training/BO or simulator source edits.

Reference: [0,0,0,0,0,0,1] until native terminal liquidation. Instance hooks
delegate exactly once, copying inputs only. Every run first requires native
baseline/instrumentation parity in all five scenarios. Interaction is opt-in.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evaluate_regime_moe_specialists_v2 as history

t = history.training
ROOT = t.ROOT
require = t.require
read_json, write_json = t.read_json, history.write_json
THRESHOLDS = (0., .1, .25, .5, 1.)
SCENARIOS = (('noise_natural','noise',None), ('flow_natural','flow',None),
             ('strategic_natural','strategic',None), ('strategic_forced_buy','strategic','buy'),
             ('strategic_forced_sell','strategic','sell'))
CHANNELS = ('legacy_pressure','raw_mof','external_mof_requested','external_mof_executed','generator_q_snapshot','raw_obi','raw_drift')
AGENTS = ('noise_agent','strategic_agent','rl_agent')
INACTIVE = np.array([0.,0.,0.,0.,0.,0.,1.], dtype=np.float64)
SETTINGS = SimpleNamespace(num_lots=20, terminal_time=150, time_delta=15, drop_feature=None)


def safe(value):
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, torch.Tensor):
        return safe(value.detach().cpu().numpy())
    if isinstance(value, dict):
        return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def digest(value):
    def canonical(x):
        if isinstance(x,np.ndarray):
            array=np.ascontiguousarray(x)
            return dict(dtype=str(array.dtype),shape=list(array.shape),bytes=hashlib.sha256(array.tobytes()).hexdigest())
        if isinstance(x,torch.Tensor):return canonical(x.detach().cpu().numpy())
        if isinstance(x,dict):return {str(k):canonical(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [canonical(v) for v in x]
        if isinstance(x,np.generic):return canonical(x.item())
        if isinstance(x,float) and not math.isfinite(x):return dict(nonfinite=repr(x))
        return x
    return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def load_inputs():
    base,g,info=t.load_generalist(t.GENERALIST,'cpu')
    hashes=dict(info['checked_artifacts'])
    for module in (t,history,history.legacy):hashes[str(Path(module.__file__).resolve())]=t.hash_file(module.__file__)
    hashes[str(Path(__file__).resolve())]=t.hash_file(__file__)
    return SimpleNamespace(base=base,g=g,info=info,hashes=hashes,
        calibration=copy.deepcopy(info['regime_calibration']),normalizer={k:v.cpu().numpy().copy() for k,v in info['router_normalizer_state'].items()})


def seed_blocks(starts):
    result={market:dict(start=int(start),capacity=10000) for market,start in zip(('noise','flow','strategic'),starts)}
    spans=[(v['start'],v['start']+v['capacity']-1) for v in result.values()]
    require(all(0<=a<=b<2**32 for a,b in spans),'Invalid uint32 diagnostic blocks.')
    require(all(b<c or d<a for i,(a,b) in enumerate(spans) for c,d in spans[i+1:]),'Diagnostic blocks overlap.')
    for a,b in spans:
        for old in (280000000,290000000,300000000,310000000):
            require(b<old or a>old+999999,'Previously inspected/reserved research block cannot be reused.')
    return result


def generator_pressure(agent,lob):
    """Reconstruct the native pre-generation formula from COPIED log arrays.

    In Noise the weighted imbalance is diagnostic only: native feedback is OFF.
    This is not a new call to generate_order, nor a rate rescheduling operation.
    """
    best_bid=float(lob.data.best_bid_prices[-1]);best_ask=float(lob.data.best_ask_prices[-1])
    if not math.isfinite(best_bid+best_ask):
        return dict(available=False,reason='native empty-book fallback',generator_reacts=bool(agent.imbalance_reaction),imbalance=None,q_lambda=None)
    bid=np.array(lob.data.bid_volumes[-1],copy=True);ask=np.array(lob.data.ask_volumes[-1],copy=True)
    weights=np.array(agent.damping_weights,copy=True);length=len(bid)
    require(length==len(ask),'Generator volume lengths differ.')
    def weighted(volumes):
        if np.sum(volumes)==0:return 0.
        if agent.start_imbalance_at_best:
            spread=int(best_ask-best_bid)
            return float(np.sum(weights[:length-spread+1]*volumes[spread-1:]))
        return float(np.sum(weights*volumes))
    wb,wa=weighted(bid),weighted(ask)
    imbalance=0. if wb+wa==0 else (wb-wa)/(wb+wa)
    require(math.isfinite(imbalance) and -1<=imbalance<=1,'Invalid reconstructed native imbalance.')
    pos=agent.imbalance_factor*max(0.,imbalance) if agent.imbalance_reaction else 0.
    neg=agent.imbalance_factor*max(0.,-imbalance) if agent.imbalance_reaction else 0.
    buy=float(agent.market_intensity*(1+pos));sell=float(agent.market_intensity*(1+neg))
    return dict(available=True,reason=None,generator_reacts=bool(agent.imbalance_reaction),imbalance=imbalance,
        q_lambda=(buy-sell)/(buy+sell),lambda_buy=buy,lambda_sell=sell,weighted_bid=wb,weighted_ask=wa,
        bid_cancel_total=float(np.sum(np.array(agent.cancel_intensities,copy=True)*bid)*(1+neg)),
        ask_cancel_total=float(np.sum(np.array(agent.cancel_intensities,copy=True)*ask)*(1+pos)),
        bid_limit_total=float(np.sum(agent.limit_intensities)*(1+pos)),
        ask_limit_total=float(np.sum(agent.limit_intensities)*(1+neg)),
        spread=best_ask-best_bid,damping_factor=float(agent.damping_factor),imbalance_factor=float(agent.imbalance_factor))


def physical_book(lob):
    bid=float(lob.get_best_price('bid'));ask=float(lob.get_best_price('ask'))
    bv=np.array(lob.level2('bid')[1],copy=True,dtype=float);av=np.array(lob.level2('ask')[1],copy=True,dtype=float)
    total=bv[:5].sum()+av[:5].sum()
    return dict(mid=(bid+ask)/2,spread=ask-bid,bid_depth30=float(bv.sum()),ask_depth30=float(av.sum()),
                physical_obi5=float((bv[:5].sum()-av[:5].sum())/total) if total else 0.)


def order_record(order):
    return {name:safe(getattr(order,name,None)) for name in ('agent_id','type','side','time','volume','price','order_id')}


class Inspector:
    """Per-instance delegation hooks only. No class, scheduler or source mutation."""
    def __init__(self,env):
        self.env=env;self.markets=[];self.generator_events=[];self.pre_liquidation=None;self.installed=False
        self.native_generation=None
        native_transition=env.transition
        def transition(*args,**kwargs):
            if not self.installed:
                self.install_lob();self.installed=True
            return native_transition(*args,**kwargs)
        env.transition=transition
        agent=env.agents['noise_agent'];native_generate=agent.generate_order
        self.noise_code=native_generate.__func__.__code__
        def generate(lob,time):
            record=dict(time=float(time),**generator_pressure(agent,lob))
            self.native_generation=None
            result=native_generate(lob,time)
            actual=self.native_generation
            require(actual is not None,'Native generator return was not observed.')
            record.update(native_imbalance_used=actual.get('imbalance'),native_lambda_buy=actual.get('market_buy_intensity'),
                          native_lambda_sell=actual.get('market_sell_intensity'))
            if record['available']:
                require(record['lambda_buy']==actual['market_buy_intensity'] and record['lambda_sell']==actual['market_sell_intensity'],
                        'Reconstructed rates differ from native sampled rates.')
                if agent.imbalance_reaction:require(record['imbalance']==actual['imbalance'],'Native generator imbalance mismatch.')
            record.update(waiting_time=float(agent.waiting_time),sampled_orders=[order_record(order) for order in result])
            self.generator_events.append(record)
            return result
        agent.generate_order=generate

    def install_lob(self):
        env=self.env;native_process=env.lob.process_order
        def process(order,*args,**kwargs):
            record=order_record(order)
            if record['agent_id']=='rl_agent' and record['type']=='market' and record['time']>=150:
                self.pre_liquidation=dict(time=record['time'],**physical_book(env.lob))
            result=native_process(order,*args,**kwargs)
            if record['type']=='market':
                record.update(direction='buy' if record['side']=='ask' else 'sell',
                    filled_volume=float(result.filled_volume),cash=float(result.execution_price))
                self.markets.append(record)
            return result
        env.lob.process_order=process


def flow_window(events,time):
    result={}
    for agent in AGENTS:
        subset=[event for event in events if event['agent_id']==agent and time-15<=event['time']<=time]
        for direction in ('buy','sell'):
            selected=[event for event in subset if event['direction']==direction]
            result[agent+'_'+direction+'_count']=len(selected)
            result[agent+'_'+direction+'_requested']=sum(event['volume'] for event in selected)
            result[agent+'_'+direction+'_executed']=sum(event['filled_volume'] for event in selected)
    for scope,agents in (('external',AGENTS[:2]),('total',AGENTS)):
        for kind in ('requested','executed'):
            buy=sum(result[a+'_buy_'+kind] for a in agents);sell=sum(result[a+'_sell_'+kind] for a in agents)
            result[scope+'_buy_'+kind]=buy;result[scope+'_sell_'+kind]=sell
            result[scope+'_mof_'+kind]=(buy-sell)/(buy+sell) if buy+sell else 0.
    return result


def decision_row(env,obs,info,inputs,inspector,scenario,market,seed,forced,policy,terminal=False):
    time=float(info['time'])
    # Reuses the returned observation. Never calls get_observation itself.
    raw=inputs.base.extract_router_signals(env,time,np.array(obs,copy=True)).astype(float)
    start_z=(raw-np.asarray(inputs.calibration['mean']))/np.asarray(inputs.calibration['std'])
    normal=inputs.normalizer
    all_z=(raw*normal['signs']-normal['mean'])/normal['std']
    generator=generator_pressure(env.agents['noise_agent'],env.lob)
    window=flow_window(inspector.markets,time)
    require(np.float32(window['total_mof_requested'])==np.float32(raw[1]),'Agent attribution does not reconcile with native MOF.')
    direction=getattr(env.agents.get('strategic_agent'),'direction',None)
    last=inspector.generator_events[-1] if inspector.generator_events else {}
    return dict(scenario=scenario,market=market,seed=int(seed),policy=policy,forced_direction=forced,
        actual_strategic_direction=direction,row_kind='terminal' if terminal else 'decision',time=time,inventory=float(info['volume']),
        raw_obi=float(raw[0]),raw_mof=float(raw[1]),raw_drift=float(raw[2]),legacy_pressure=float(start_z.mean()),
        start_z_obi=float(start_z[0]),start_z_mof=float(start_z[1]),start_z_drift=float(start_z[2]),
        allstep_z_obi=float(all_z[0]),allstep_z_mof=float(all_z[1]),allstep_z_drift=float(all_z[2]),
        raw_signs_agree=bool(np.all(raw>=0) or np.all(raw<=0)),raw_signs_strictly_agree=bool(np.all(raw>0) or np.all(raw<0)),
        standardized_signs_agree=bool(np.all(start_z>=0) or np.all(start_z<=0)),
        generator_imbalance_snapshot=generator['imbalance'],generator_q_snapshot=generator['q_lambda'],
        generator_reacts=generator['generator_reacts'],generator_available=generator['available'],
        generator_last_noise_time=last.get('time'),generator_last_noise_imbalance=last.get('imbalance'),
        generator_last_noise_q=last.get('q_lambda'),**physical_book(env.lob),**window)


def policy_action(policy,obs,inventory,models=None):
    if policy=='inactive':return INACTIVE.copy()
    if policy=='twap':
        action=np.zeros(7,dtype=float);action[0]=min(2.,inventory)/inventory;action[-1]=1-action[0]
        return action
    require(models is not None and policy in ('G','F_best','A_best'),'Unknown or cross-market expert policy.')
    name={'G':'generalist','F_best':'favorable','A_best':'adverse'}[policy]
    with torch.no_grad():return models.experts[name].sample(torch.as_tensor(obs,dtype=torch.float32).unsqueeze(0),True)[0][0].cpu().numpy().copy()


def native_signature(env,observations,infos,actions,calls):
    lob=env.lob
    logs={key:digest(value) for key,value in vars(lob.data).items() if key!='orders'}
    orders=[order_record(order) for order in lob.data.orders]
    market_orders=[order for order in orders if order['type']=='market']
    rng={name:digest(copy.deepcopy(getattr(agent,'np_random',getattr(agent,'rng',None)).bit_generator.state))
         for name,agent in env.agents.items() if isinstance(getattr(agent,'np_random',getattr(agent,'rng',None)),np.random.Generator)}
    state=dict(price_volume_map={side:list(lob.price_volume_map[side].items()) for side in ('bid','ask')},
        order_map={key:order_record(value) for key,value in lob.order_map.items()},
        price_map={side:{price:list(ids) for price,ids in lob.price_map[side].items()} for side in ('bid','ask')},
        queue=list(env.pq.queue),execution={key:safe(value) for key,value in vars(env.agents['rl_agent']).items()
            if key in ('volume','active_volume','cummulative_reward','limit_sells','market_sells','reference_bid_price')})
    return dict(observations=[digest(obs) for obs in observations],infos=digest(infos),actions=digest(actions),
        event_logs=logs,event_orders=digest(orders),market_orders=digest(market_orders),final_lob=digest(state),rng=rng,
        observation_calls=calls,observation_count=len(observations),terminal_time=float(infos[-1]['time']),
        terminal_inventory=float(infos[-1]['volume']),reward=float(infos[-1]['reward']),
        market_counts={a:{side:sum(order['agent_id']==a and order['side']==side for order in market_orders) for side in ('bid','ask')} for a in AGENTS},
        market_volumes={a:{side:sum(order['volume'] for order in market_orders if order['agent_id']==a and order['side']==side) for side in ('bid','ask')} for a in AGENTS})


def rollout(inputs,scenario,market,seed,forced=None,*,instrumented=True,policy='inactive',models=None):
    require(policy not in ('G','F_best','A_best') or market=='flow','Flow-trained experts cannot be used as native Noise/Strategic specialists.')
    env=inputs.base.environment(SETTINGS,market,seed,forced)
    inputs.base.verify_environment(env,SETTINGS,market,forced)
    inspector=Inspector(env) if instrumented else None
    observations=[];infos=[];actions=[];decisions=[];rewards=[];calls=0
    code=env.agents['rl_agent'].get_observation.__func__.__code__
    prior_profile=sys.getprofile()
    def profile(frame,event,arg):
        nonlocal calls
        if event=='call' and frame.f_code is code:calls+=1
        if inspector is not None and event=='return' and frame.f_code is inspector.noise_code:
            inspector.native_generation={key:float(frame.f_locals[key]) for key in ('imbalance','market_buy_intensity','market_sell_intensity') if key in frame.f_locals}
    sys.setprofile(profile)
    try:
        obs,info=env.reset();observations.append(np.array(obs,copy=True));infos.append(copy.deepcopy(info))
        for _ in range(11):
            if instrumented:decisions.append(decision_row(env,obs,info,inputs,inspector,scenario,market,seed,forced,policy))
            action=policy_action(policy,np.array(obs,copy=True),float(info['volume']),models)
            require(action.shape==(7,) and (action>=0).all() and np.isclose(action.sum(),1.),'Invalid native simplex action.')
            actions.append(action.copy())
            obs,reward,terminated,truncated,info=env.step(action)
            observations.append(np.array(obs,copy=True));infos.append(copy.deepcopy(info));rewards.append(float(reward))
            if terminated or truncated:break
        else:raise AssertionError('Native rollout did not terminate within 11 steps.')
        require(float(info['volume'])==0 and math.isclose(sum(rewards),float(info['reward']),abs_tol=1e-6),'Native terminal reward/inventory mismatch.')
        require(calls==len(observations),'Additional observation calls detected.')
        if policy=='inactive':
            rl=[order for order in env.lob.data.orders if order.agent_id=='rl_agent']
            require(all(order.time==150 and order.type=='market' and order.side=='bid' for order in rl)
                    and len(rl)==1 and rl[0].volume==20 and info['time']==150,'Inactive policy submitted unexpected orders or terminated early.')
        signature=native_signature(env,observations,infos,actions,calls)
        result=dict(signature=signature,scenario=scenario,market=market,seed=int(seed),forced_direction=forced,policy=policy,
            direction=getattr(env.agents.get('strategic_agent'),'direction',None),reward=float(info['reward']),
            termination_time=float(info['time']),terminal_inventory=float(info['volume']),decisions=decisions,
            events=[] if inspector is None else inspector.markets,generator_events=[] if inspector is None else inspector.generator_events,
            terminal_pre_liquidation=None if inspector is None else inspector.pre_liquidation)
        if inspector is not None:
            terminal=decision_row(env,obs,info,inputs,inspector,scenario,market,seed,forced,policy,True)
            result['terminal_snapshot']=terminal
            end_mid=inspector.pre_liquidation['mid'] if inspector.pre_liquidation is not None else physical_book(env.lob)['mid']
            for index,row in enumerate(decisions):
                nxt=decisions[index+1] if index+1<len(decisions) else dict(time=info['time'],mid=end_mid)
                row['next_time']=float(nxt['time']);row['next_mid_change']=float(nxt['mid']-row['mid'])
                row['forward_seconds']=float(nxt['time']-row['time'])
            terminal.update(next_time=None,next_mid_change=None,forward_seconds=None)
        return result
    finally:
        sys.setprofile(prior_profile);env.close()


def first_difference(left,right,path='signature'):
    if isinstance(left,dict) and isinstance(right,dict):
        if set(left)!=set(right):return path+'/keys'
        for key in left:
            found=first_difference(left[key],right[key],path+'/'+str(key))
            if found:return found
    elif isinstance(left,list) and isinstance(right,list):
        if len(left)!=len(right):return path+'/length'
        for i,(a,b) in enumerate(zip(left,right)):
            found=first_difference(a,b,path+'/'+str(i))
            if found:return found
    elif left!=right:return path
    return None


def parity_suite(inputs):
    records=[]
    for scenario,market,forced in SCENARIOS:
        seed={'noise':1930000000,'flow':1940000000,'strategic':1950000000}[market]
        print(f'[parity] {scenario} seed={seed}',flush=True)
        baseline=rollout(inputs,scenario,market,seed,forced,instrumented=False)
        observed=rollout(inputs,scenario,market,seed,forced,instrumented=True)
        difference=first_difference(baseline['signature'],observed['signature'])
        record=dict(scenario=scenario,seed=seed,passed=difference is None,first_divergence=difference,
                    baseline=baseline['signature'],instrumented=observed['signature'])
        records.append(record)
        require(difference is None,'Instrumentation parity failed: '+scenario+' at '+str(difference))
    return dict(passed=True,cases=records,source_sha256=inputs.hashes,
                verification_trajectories=10,interpretation='Functional replay seeds; not fresh diagnostic observations.')


def distribution(values):
    a=np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))],dtype=float)
    if not len(a):return dict(n=0,mean=None,median=None,std=None,quantiles=None)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),std=float(a.std(ddof=1)) if len(a)>1 else None,
                quantiles=dict(zip(('p05','p25','p50','p75','p95'),np.quantile(a,[.05,.25,.5,.75,.95]).tolist())))


def correlation(x,y):
    paired=[(float(a),float(b)) for a,b in zip(x,y) if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))]
    if len(paired)<3:return None
    a,b=np.asarray(paired).T
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(np.corrcoef(a,b)[0,1])


def transitions_and_runs(values,times,end):
    signs=np.sign(np.asarray(values,dtype=float)).astype(int);times=np.asarray(times,dtype=float)
    dt=np.diff(np.append(times,end));require((dt>=0).all(),'Negative observation exposure.')
    runs=[];start=0
    for stop in range(1,len(signs)+1):
        if stop==len(signs) or signs[stop]!=signs[start]:
            runs.append(dict(sign=int(signs[start]),decisions=stop-start,duration_seconds=float(dt[start:stop].sum()),
                start=float(times[start]),left_censored=start==0,right_censored=stop==len(signs)))
            start=stop
    nonzero=signs[signs!=0]
    return dict(sign_changes_including_neutral=int(np.sum(signs[1:]!=signs[:-1])),
        direct_sign_reversals=int(np.sum(signs[1:]*signs[:-1]<0)),
        nonzero_sign_reversals=int(np.sum(nonzero[1:]!=nonzero[:-1])),runs=runs)


def episode_metrics(result,channel):
    rows=result['decisions'];pairs=[(r,r.get(channel)) for r in rows]
    valid=[(r,float(v)) for r,v in pairs if v is not None and math.isfinite(float(v))]
    identity={k:result[k] for k in ('scenario','market','seed','policy','forced_direction','direction','reward','termination_time')}
    if not valid:return dict(**identity,channel=channel,valid_samples=0,missing_samples=len(rows))
    selected,values=zip(*valid);x=np.asarray(values);times=np.array([r['time'] for r in selected]);end=result['termination_time']
    full=len(valid)==len(rows)
    # No interpolation across unavailable samples. Native horizons stay intact.
    dt=np.array([r['forward_seconds'] for r in selected]);duration=float(dt.sum())
    signs=np.sign(x);initial=x[0];future=x[1:]
    run_stats=transitions_and_runs(x,times,end) if full else dict(sign_changes_including_neutral=None,direct_sign_reversals=None,nonzero_sign_reversals=None,runs=[])
    stats=distribution(x);stats.pop('n')
    return dict(**identity,channel=channel,valid_samples=len(x),missing_samples=len(rows)-len(x),
        full_decision_grid=full,complete_horizon=bool(end==150),initial=float(initial),mean_after_t0=float(future.mean()) if full and len(future) else None,
        **stats,positive_fraction=float((x>0).mean()),negative_fraction=float((x<0).mean()),neutral_fraction=float((x==0).mean()),
        positive_time_fraction=float(dt[x>0].sum()/duration) if duration and full else None,
        negative_time_fraction=float(dt[x<0].sum()/duration) if duration and full else None,
        cumulative_pressure=float(np.dot(x,dt)) if full else None,
        cumulative_after_first_interval=float(np.dot(x[1:],dt[1:])) if full and len(x)>1 else None,
        future_matching_fraction=float((np.sign(future)==np.sign(initial)).mean()) if full and len(future) and initial!=0 else None,
        any_opposite_initial=bool((future*initial<0).any()) if full and len(future) and initial!=0 else None,
        any_nonzero_reversal=bool(run_stats['nonzero_sign_reversals']>0) if full else None,
        autocorrelation={str(lag):correlation(x[:-lag],x[lag:]) if full and len(x)>lag else None for lag in range(1,6)},
        forward_midprice_correlation=correlation(x,[r['next_mid_change'] if r['forward_seconds']==15 else None for r in selected]),
        **run_stats)


def summarize(results,metrics):
    scenarios={}
    for scenario in sorted({r['scenario'] for r in results}):
        episodes=[r for r in results if r['scenario']==scenario];decisions=[d for r in episodes for d in r['decisions']]
        item=dict(episodes=len(episodes),decisions=len(decisions),termination_times=distribution([r['termination_time'] for r in episodes]),
            reference_reward=distribution([r['reward'] for r in episodes]),strategic_direction_counts={name:sum(r['direction']==name for r in episodes) for name in ('buy','sell')},
            raw_sign_agreement=float(np.mean([d['raw_signs_agree'] for d in decisions])),
            raw_strict_sign_agreement=float(np.mean([d['raw_signs_strictly_agree'] for d in decisions])),
            standardized_sign_agreement=float(np.mean([d['standardized_signs_agree'] for d in decisions])),
            threshold_counts={str(h):dict(positive=sum(r['decisions'][0]['legacy_pressure']>h for r in episodes),
                negative=sum(r['decisions'][0]['legacy_pressure']<-h for r in episodes)) for h in THRESHOLDS},channels={})
        for channel in CHANNELS:
            data=[m for m in metrics if m['scenario']==scenario and m['channel']==channel and m['valid_samples']]
            all_values=[d[channel] for d in decisions]
            item['channels'][channel]=dict(pooled_decisions=distribution(all_values),
                initial=distribution([m['initial'] for m in data]),
                episode_mean=distribution([m['mean'] for m in data]),episode_cumulative=distribution([m['cumulative_pressure'] for m in data]),
                episode_positive_fraction=distribution([m['positive_fraction'] for m in data]),episode_negative_fraction=distribution([m['negative_fraction'] for m in data]),
                episode_positive_time_fraction=distribution([m['positive_time_fraction'] for m in data]),
                episode_negative_time_fraction=distribution([m['negative_time_fraction'] for m in data]),
                episode_future_match=distribution([m['future_matching_fraction'] for m in data]),
                probability_any_opposite_initial=float(np.mean([m['any_opposite_initial'] for m in data if m['any_opposite_initial'] is not None])) if any(m['any_opposite_initial'] is not None for m in data) else None,
                probability_any_nonzero_reversal=float(np.mean([m['any_nonzero_reversal'] for m in data if m['any_nonzero_reversal'] is not None])) if any(m['any_nonzero_reversal'] is not None for m in data) else None,
                transition_count=distribution([m['sign_changes_including_neutral'] for m in data]),
                positive_run_seconds=distribution([run['duration_seconds'] for m in data for run in m['runs'] if run['sign']>0]),
                negative_run_seconds=distribution([run['duration_seconds'] for m in data for run in m['runs'] if run['sign']<0]),
                autocorrelation={str(lag):distribution([m['autocorrelation'][str(lag)] for m in data]) for lag in range(1,6)},
                initial_vs_later_mean_correlation=correlation([m['initial'] for m in data],[m['mean_after_t0'] for m in data]),
                initial_vs_cumulative_correlation=correlation([m['initial'] for m in data],[m['cumulative_pressure'] for m in data]),
                initial_vs_future_cumulative_correlation=correlation([m['initial'] for m in data],[m['cumulative_after_first_interval'] for m in data]),
                episode_forward_midprice_correlation=distribution([m['forward_midprice_correlation'] for m in data]))
        if episodes[0]['market']=='strategic':
            consistent=[np.sign(d['external_mof_requested'])==(1 if d['actual_strategic_direction']=='buy' else -1) for d in decisions]
            item['driver_external_mof_sign_agreement']=float(np.mean(consistent))
        events=[event for result in episodes for event in result['generator_events'] if 0<=event['time']<result['termination_time'] and event['available']]
        item['native_noise_event_rates']=dict(events=len(events),imbalance_used=distribution([event['native_imbalance_used'] for event in events]),
            q_lambda=distribution([event['q_lambda'] for event in events]),
            note='Native return-frame rates observed without re-calling generator; absent imbalance in Noise means feedback is disabled.')
        item['observation_vs_physical_obi_absolute_difference']=distribution([abs(d['raw_obi']-d['physical_obi5']) for d in decisions])
        item['generator_I_vs_observation_obi_correlation']=correlation([d['generator_imbalance_snapshot'] for d in decisions],[d['raw_obi'] for d in decisions])
        item['total_vs_external_mof_absolute_difference']=distribution([abs(d['raw_mof']-d['external_mof_requested']) for d in decisions])
        scenarios[scenario]=item
    return dict(scenarios=scenarios,analysis_notes=[
        'All normalizations use frozen Flow G training statistics, including Noise/Strategic: diagnostic index only, not a validated universal regime definition.',
        'Primary channels exclude post-liquidation terminal observations. Terminal snapshots and market events are retained separately.',
        'Cumulative/run durations use observed predecision samples held over native intervals; sub-15-time-unit reversals are not resolved.',
        'Runs touching time zero or the final observation are censored; these are observed run durations, not survival estimates of complete regime lifetimes.',
        'Requested MO volumes reconcile native MOF. Executed volumes are separate fill-message evidence.',
        'Decision generator Q is a copied log-input snapshot; generator_events.csv records the actual native sampling inputs at noise events.',
        'ACF is within-episode, decision lags 1..5 (=15..75 time units); undefined constant/short samples are null, never zero.',
        'Natural/forced Strategic scenarios reuse seed clusters and are dependent interventions.',
        'Correlations are descriptive, not proof of causal execution advantage; reference policy is not a performance baseline.',
        'No pressure threshold is selected by this study.'])


class TableWriter:
    def __init__(self,path):self.stream=Path(path).open('x',newline='',encoding='utf-8');self.writer=None
    def add(self,rows):
        for row in rows:
            row=safe(row)
            if self.writer is None:self.writer=csv.DictWriter(self.stream,fieldnames=list(row));self.writer.writeheader()
            self.writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
        self.stream.flush()
    def close(self):self.stream.close()


def report_markdown(summary,parity):
    lines=['# Pressure regime diagnostic pilot','',
        '## Confirmed simulator facts',
        'Native SELL/20-lot/T=150/delta=15 unchanged; inactive reference until terminal liquidation.',
        'Noise configured background buy/sell rates are balanced; Flow/Strategic enable native OBI feedback.',
        'Strategic direction is fixed per episode; forced direction is an explicit intervention.',
        f'Instrumentation parity: {len(parity["cases"])} scenarios PASS (observations, logs, inventory, rewards, final book, RNG).','',
        '## Measured results','',
        '| Scenario | N | P0 mean | Mean P | Any opposite to initial | Future sign match | Raw 3-signal agreement | External MOF positive fraction |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return 'NA' if x is None else f'{x:.4f}'
    for name,s in summary['scenarios'].items():
        p=s['channels']['legacy_pressure'];ext=s['channels']['external_mof_requested']
        lines.append(f'| {name} | {s["episodes"]} | {fmt(p["initial"]["mean"])} | {fmt(p["episode_mean"]["mean"])} | {fmt(p["probability_any_opposite_initial"])} | {fmt(p["episode_future_match"]["mean"])} | {fmt(s["raw_sign_agreement"])} | {fmt(ext["episode_positive_fraction"]["mean"])} |')
    lines+=['','## Persistence and observability by scenario','',
        '| Scenario | External MOF future sign match | External MOF any reversal | P lag-1 ACF (episode mean) | P0 vs later-mean P correlation | Driver vs external MOF sign |',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in summary['scenarios'].items():
        p=s['channels']['legacy_pressure'];ext=s['channels']['external_mof_requested']
        lines.append(f'| {name} | {fmt(ext["episode_future_match"]["mean"])} | {fmt(ext["probability_any_nonzero_reversal"])} | {fmt(p["autocorrelation"]["1"]["mean"])} | {fmt(p["initial_vs_later_mean_correlation"])} | {fmt(s.get("driver_external_mof_sign_agreement"))} |')
    lines+=['','### Noise',
        '- Native configured aggressive-flow Q is zero. Any observed buy/sell flow imbalance is realized stochastic activity, not a forced latent direction.',
        '- Judge reset-conditioning from its measured future sign match and ACF; this pilot alone does not establish execution relevance.',
        '','### Flow',
        '- Native event rates and generator imbalance were captured from actual generator return frames and checked against the copied reconstruction.',
        '- Compare raw external flow with legacy P and generator Q; a positive centered score is not automatically net buy activity.',
        '- No stronger threshold is selected automatically; require causal predictive evidence and matched extra-optimization controls before another specialist run.',
        '','### Strategic',
        '- Driver direction remains fixed, but agreement with external flow is measured separately in the table above.',
        '- Natural and forced branches are paired controlled scenarios; forcing is not claimed to reproduce the original joint direction/noise distribution.',
        '- Direction conditioning is a candidate for the next study, conditional on signal observability and a fair unconditioned benchmark.',
        '','### Execution relevance',
        '- Inactive reference has no preterminal orders and cannot estimate passive-order fill probability or optimal action allocation.',
        '- Forward-price correlations are descriptive. The policy-interaction extension remains unexecuted until separately requested.']
    lines+=['','## Limitations']+['- '+note for note in summary['analysis_notes']]+[
        '- Pilot N=50 per scenario; tails and predictive effects need replication. No global seed-freshness certification.',
        '- Frozen Flow normalization is a reference scale across markets, not each market\'s trained calibration.',
        '','## Hypotheses and recommendations',
        '- Inspect both raw external flow and the legacy index; their signs are not interchangeable.',
        '- Full-episode specialists need sustained or predictive conditions, not only a reset-score split.',
        '- Strategic driver conditioning is a candidate, but driver-observable agreement must be measured.',
        '- Noise/Flow should retain native parameters; no artificial directional bias is introduced.',
        '- No expert training/BO or optional interaction extension was started automatically.',
        '- These diagnostics do not establish the optimal action or a reward improvement for a specialist.']
    return '\n'.join(lines)+'\n'


def preflight(inputs,blocks,reference=None):
    audit=history.audit_seed_history([ROOT],blocks,g_info=inputs.info)
    accepted=[]
    if reference is not None:
        reference=Path(reference).resolve();complete=read_json(reference/'complete.json')
        require(complete['passed'] and complete['kind']=='reference_diagnostic','Expected completed reference diagnostic.')
        for name,sha in complete['artifact_sha256'].items():require(t.hash_file(reference/name)==sha,'Reference artifact changed: '+name)
        cfg=read_json(reference/'diagnostic_config.json')
        require(cfg['seed_blocks']==blocks and cfg['source_sha256']==inputs.hashes,'Reference pairing source/seed mismatch.')
        allowed={str((reference/name).resolve()) for name in complete['artifact_sha256']}
        for candidate in audit['candidates'].values():
            remaining=[]
            for hit in candidate['overlaps']:
                if hit['source'] in allowed:accepted.append(dict(hit,reason='Verified intentionally paired reference diagnostics; not independent data'))
                else:remaining.append(hit)
            candidate['overlaps']=remaining
    audit['accepted_paired_reference_evidence']=accepted
    history.require_clean_audit(audit)
    return audit


def execute(args):
    output=args.output_dir.resolve();require(not output.exists(),'Use a NEW diagnostic output directory.')
    torch.set_num_threads(1);inputs=load_inputs()
    blocks=seed_blocks((args.noise_seed_start,args.flow_seed_start,args.strategic_seed_start))
    interaction=args.run_interaction
    require(not interaction or args.reference_dir is not None,'Interaction requires --reference-dir.')
    require(not output.is_relative_to(t.GENERALIST.parent.parent),'Cannot write inside Generalist experiment.')
    print('[preflight] audit full diagnostic candidate capacities; global history stays unverified',flush=True)
    audit=preflight(inputs,blocks,args.reference_dir if interaction else None)
    print('[verification] native baseline/instrumentation parity in all five scenarios',flush=True)
    parity=parity_suite(inputs)
    t.original.check_unchanged(inputs.hashes)
    count=2 if args.smoke_test else 50
    config=dict(schema=1,kind='interaction_diagnostic' if interaction else 'reference_diagnostic',
        market_settings=vars(SETTINGS),execution_direction='sell',policy='explicit' if interaction else 'inactive_until_native_terminal_liquidation',
        seed_blocks=blocks,episodes_per_scenario=count,source_sha256=inputs.hashes,
        versions=inputs.base.runtime_metadata()['versions'],calibration=inputs.calibration,
        allstep_G_normalizer=safe(inputs.normalizer),global_history='unverified',thresholds=list(THRESHOLDS),
        strategic_pairing='same seed cluster across natural/buy/sell; dependent scenarios',
        primary_grid='native predecision points; post-liquidation terminal rows excluded from pressure persistence',
        reference_directory=str(args.reference_dir.resolve()) if interaction else None,
        optional_interaction_automatically_run=False)
    config['config_sha256']=t.v6.configuration_fingerprint(config)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'diagnostic_config.json',config);write_json(output/'seed_provenance.json',audit)
    write_json(output/'instrumentation_parity.json',parity)
    jobs=[]
    if interaction:
        ref=read_json(args.reference_dir/'diagnostic_config.json');require(ref['episodes_per_scenario']==50,'Interaction requires full 250 reference pilot.')
        for name,market,forced in SCENARIOS[:3]:
            policies=('G','F_best','A_best') if market=='flow' else ('twap',)
            for policy in policies:
                jobs += [(name+'_'+policy,market,blocks[market]['start']+i,forced,policy) for i in range(50)]
    else:
        for name,market,forced in SCENARIOS:
            jobs += [(name,market,blocks[market]['start']+i,forced,'inactive') for i in range(count)]
    write_json(output/'seed_manifest.json',dict(jobs=[dict(scenario=a,market=b,seed=c,forced_direction=d,policy=e) for a,b,c,d,e in jobs],
        status='paired_diagnostic_extension' if interaction else 'diagnostic_not_confirmatory'))
    models=None
    if interaction:
        import optimize_regime_moe_router as router
        frozen=router.load_frozen(router.DEFAULT_TRAIN,'cpu');models=frozen.model
    writers={name:TableWriter(output/name) for name in ('decision_signals.csv','episode_metrics.csv','market_events.csv','generator_events.csv','episode_outcomes.csv')}
    results=[];metrics=[]
    try:
        for index,(scenario,market,seed,forced,policy) in enumerate(jobs):
            result=rollout(inputs,scenario,market,seed,forced,policy=policy,models=models)
            results.append(result)
            writers['decision_signals.csv'].add(result['decisions']+[result['terminal_snapshot']])
            episode=[episode_metrics(result,channel) for channel in CHANNELS];metrics.extend(episode)
            writers['episode_metrics.csv'].add(episode)
            meta=dict(scenario=scenario,market=market,seed=seed,policy=policy,forced_direction=forced,actual_direction=result['direction'])
            writers['market_events.csv'].add([dict(**meta,**row) for row in result['events']])
            writers['generator_events.csv'].add([dict(**meta,**row) for row in result['generator_events']])
            writers['episode_outcomes.csv'].add([dict(**meta,reward=result['reward'],termination_time=result['termination_time'],
                terminal_inventory=result['terminal_inventory'],terminal_pre_liquidation=result['terminal_pre_liquidation'],signature=result['signature'])])
            if (index+1)%10==0 or index+1==len(jobs):print(f'[diagnostic] {index+1}/{len(jobs)} {scenario}',flush=True)
    except BaseException as error:
        write_json(output/'incomplete.json',dict(error_type=type(error).__name__,error=str(error),completed_episodes=len(results)))
        raise
    finally:
        for writer in writers.values():writer.close()
    summary=summarize(results,metrics);write_json(output/'scenario_summary.json',summary)
    with (output/'pressure_diagnostic_report.md').open('x',encoding='utf-8') as stream:stream.write(report_markdown(summary,parity))
    t.original.check_unchanged(inputs.hashes)
    # Protect the complete preflight inventory, not merely model/source inputs.
    changed=[item['path'] for item in audit['inventory'] if t.hash_file(item['path'])!=item['sha256']]
    require(not changed,'Pre-existing artifact changed during diagnostics: '+str(changed[:5]))
    if interaction:
        router.guard(models,frozen.identity,frozen.hashes)
    artifacts=[path for path in output.iterdir() if path.is_file()]
    write_json(output/'complete.json',dict(passed=True,kind=config['kind'],episodes=len(jobs),parity_verification_trajectories=10,
        original_inventory_files_unchanged=len(audit['inventory']),config_sha256=config['config_sha256'],
        artifact_sha256={path.name:t.hash_file(path) for path in artifacts},expert_training_run=False,bo_run=False,
        interaction_run=interaction,global_seed_history='unverified'))
    print('[complete]',output,flush=True)
    return summary


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run-reference-pilot',action='store_true');mode.add_argument('--run-interaction',action='store_true')
    mode.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--reference-dir',type=Path)
    parser.add_argument('--noise-seed-start',type=int);parser.add_argument('--flow-seed-start',type=int);parser.add_argument('--strategic-seed-start',type=int)
    args=parser.parse_args()
    starts=(1900000000,1910000000,1920000000) if args.smoke_test else (320000000,330000000,340000000)
    for key,value in zip(('noise_seed_start','flow_seed_start','strategic_seed_start'),starts):
        if getattr(args,key) is None:setattr(args,key,value)
    if args.smoke_test:
        require(all(abs(a-b)>=10000 for a in (args.noise_seed_start,args.flow_seed_start,args.strategic_seed_start) for b in (320000000,330000000,340000000)),
                'Smoke test cannot consume reference pilot candidate blocks.')
    return args


if __name__=='__main__':execute(parse_args())
