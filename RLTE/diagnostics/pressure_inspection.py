"""Native pressure inspection helpers from the retired Pressure diagnostic.

The native observer and comparison functions retain their historical behavior.
The old experiment CLI and seed allocation are excluded.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.stationary import evaluate_regime_moe_specialists_v2 as history

t = history.training
require = t.require
read_json = t.read_json
AGENTS = ('noise_agent', 'strategic_agent', 'rl_agent')
INACTIVE = np.array([0., 0., 0., 0., 0., 0., 1.], dtype=np.float64)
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


class TableWriter:
    def __init__(self,path):self.stream=Path(path).open('x',newline='',encoding='utf-8');self.writer=None
    def add(self,rows):
        for row in rows:
            row=safe(row)
            if self.writer is None:self.writer=csv.DictWriter(self.stream,fieldnames=list(row));self.writer.writeheader()
            self.writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
        self.stream.flush()
    def close(self):self.stream.close()
