"""Native clock/turn adapter and read-only pre-action, order and quote taps."""
from bisect import bisect_left
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from audit_io import CONDITIONS, HORIZON, ORACLE, PARITY_CONDITIONS, POLICIES, REVERSAL, bind, require
from pilot_native import RESET_HASH_FIELDS, reset_snapshot, namespace, original, native5, dynamic, trace
from pilot_config import stationary as stationary15
from binary_native import ledger_fills
import oracle_native
from oracle_policy import NativeLabels, Oracle

ALL={**CONDITIONS,**PARITY_CONDITIONS}
FLOW_PAIRS=(("market_buy","market_sell"),("limit_buy","limit_sell"),
            ("cancellation_limit_sell","cancellation_limit_buy"))
FILL_DTYPE=np.dtype([("episode","<u4"),("decision","u1"),("time","<f8"),("mode","u1"),
    ("qty","u1"),("price","<f8"),("bid","<f8"),("ask","<f8"),("after_cut","?"),("after_actual_turn","?"),("liquidation","?")])
QUOTE_DTYPE=np.dtype([("bid","<f8"),("ask","<f8"),("bid_depth_5","<f8"),("ask_depth_5","<f8"),
    ("changed_depth_slots","u1"),("max_native_depth_log_change","<f8")])
ORDER_DTYPE=np.dtype([("episode","<u4"),("decision","u1"),("time","<f8"),("kind","u1"),("lots","u1"),("after_cut","?")])
TURN_DTYPE=np.dtype([("episode","<u4"),("remaining_before","u1"),("bid","<f8"),("ask","<f8"),("real_reversal","?")])
STATE_FIELDS=(*RESET_HASH_FIELDS,"account_sha256")


def window(data,time,width):
    """Exact native inclusive pre-action window, with no extra observation call."""
    stamps=data.time_stamps
    require(stamps and stamps[-1]<=time and stamps[0]<=time-width,
            "Clock lookback exceeds the already processed causal history.")
    i=bisect_left(stamps,time-width)
    fields=[]
    for long,short in FLOW_PAIRS:
        u=np.sum(getattr(data,long)[i:])
        v=np.sum(getattr(data,short)[i:])
        fields.append((u-v)/(u+v) if u+v else 0.)
    bid,ask=data.best_bid_prices,data.best_ask_prices
    fields.append(((bid[-1]+ask[-1])/2-(bid[i]+ask[i])/2)/10)
    return np.asarray(fields,dtype="f4")


def project(data,time,obs,width):
    result=np.array(obs,copy=True)
    result[-4:]=window(data,time,width)
    return result


def detached_observation(execution,lob,time,width):
    """Use the actual RLAgent extractor on a detached account and depth log."""
    account=copy(execution)
    account.time_delta=width
    book=copy(lob)
    log=copy(lob.data)
    log.bid_volumes=[*log.bid_volumes[:-1],log.bid_volumes[-1].copy()]
    log.ask_volumes=[*log.ask_volumes[:-1],log.ask_volumes[-1].copy()]
    book.data=log
    return type(execution).get_observation(account,time,book)


def quotes(lob):
    bid=float(lob.get_best_price("bid"))
    ask=float(lob.get_best_price("ask"))
    # Source L2 returns copies. The separate physical quote tape never reads normalized depth history.
    bd=float(np.sum(lob.level2("bid")[1][:5]))
    ad=float(np.sum(lob.level2("ask")[1][:5]))
    return (bid,ask,bd,ad)


@lru_cache(maxsize=10000)
def plan(seed,sc):
    config=dynamic.RegimeConfig(mode="fixed",switch_times_seconds=(REVERSAL,)) if ALL[sc][1] else dynamic.RegimeConfig()
    return dynamic.materialize_schedule(seed,config)


@dataclass(frozen=True)
class Job:
    lots:int
    scenario:str
    seed:int
    source:str

    @property
    def plan(self):
        return plan(self.seed,self.scenario)

    @property
    def key(self):
        return f"{self.lots}/{self.scenario}/{self.seed}/{self.source}"


def jobs(lot,sc,seeds):
    return [Job(lot,sc,seed,policy) for seed in seeds for policy in POLICIES]


def environment(job):
    interval, dynamic_market, _=ALL[job.scenario]
    if interval==15:
        if dynamic_market or job.scenario=="P15":
            return dynamic.make_dynamic_strategic_market(job.lots,job.plan)
        return stationary15(job.lots,job.seed)
    if dynamic_market or job.scenario=="P5":
        return native5.make_environment(job.lots,job.plan)
    settings=SimpleNamespace(num_lots=job.lots,terminal_time=HORIZON,time_delta=5,drop_feature=None)
    env=native5.native.backend().environment(settings,"strategic",job.seed)
    # Retain the source Stationary warmup; change only the native observation/action clock.
    for key in ("initial_agent","noise_agent","strategic_agent"):
        require(env.agents[key].start_time==-5,"Unexpected Stationary5 native default.")
        env.agents[key].start_time=-15
    return env


@lru_cache(maxsize=2)
def clock(interval):
    p=SimpleNamespace(**namespace(native5.p,INTERVAL=interval,DECISIONS=HORIZON//interval))
    ns=namespace(native5,p=p)
    ns["five_second_window"]=bind(native5.five_second_window,ns)
    return p,bind(native5.Episode.observation_record,ns)


class AuditEpisode(original.RewardEpisode):
    def __init__(self,job,inspect):
        self.job=job
        self.interval,_,self.width=ALL[job.scenario]
        self.frame_method=clock(self.interval)[1]
        self.env=environment(job)
        self.strategic=self.env.agents[dynamic.STRATEGIC_ID]
        self.execution=self.env.agents[self.env.execution_agent_id]
        self.index=0
        self.inspect=inspect
        self.initial=None
        self.cut=None
        self.fill_buffer=[]
        self.order_buffer=[]
        self.observation_tap=None
        self.checked_observations=0
        self.attach_observation()
        gen=self.strategic.generate_order

        def on_strategic(lob,time):
            if time==REVERSAL:
                require(self.cut is None and self.execution.volume>0,"Duplicate or post-completion native 75s event.")
                self.cut=(int(self.execution.volume),float(lob.get_best_price("bid")),float(lob.get_best_price("ask")))
            return gen(lob,time)

        self.strategic.generate_order=on_strategic

    def attach_observation(self):
        get=self.execution.get_observation

        def observed(time,lob):
            pre_bid=lob.data.bid_volumes[-1][:5].copy()
            pre_ask=lob.data.ask_volumes[-1][:5].copy()
            # Run the alternate extractor on detached copies only in preflight.
            if self.inspect:
                shadow15=detached_observation(self.execution,lob,time,15)
                require(np.array_equal(pre_bid,lob.data.bid_volumes[-1][:5]) and
                        np.array_equal(pre_ask,lob.data.ask_volumes[-1][:5]),
                        "Shadow normalization changed a live book-depth log.")
            raw=get(time,lob)
            v5=window(lob.data,time,5)
            v15=window(lob.data,time,15)
            require(raw[-4:].tobytes()==(v5 if self.interval==5 else v15).tobytes(),
                    f"Native feature window cannot be reconstructed exactly at {self.job.key}/{time}.")
            # Copy only decoded actor input. Native observation and account stay on the original clock.
            actor=raw if self.width==self.interval else project(lob.data,time,raw,self.width)
            if self.inspect:
                before_hash=trace.native_snapshot(self.env)
                reconstructed=raw.copy()
                reconstructed[-4:]=v15
                require(reconstructed.tobytes()==shadow15.tobytes() and trace.native_snapshot(self.env)==before_hash
                        and actor[:-4].tobytes()==raw[:-4].tobytes(),
                        f"Alternate observation changed a non-window feature or live state: {self.job.key}/{time}.")
                self.checked_observations+=1
            d=np.r_[lob.data.bid_volumes[-1][:5]-pre_bid,lob.data.ask_volumes[-1][:5]-pre_ask]
            self.observation_tap=(float(time), actor, np.stack((v5,v15)), (*quotes(lob),int(np.count_nonzero(d)),float(np.max(np.abs(d)))))
            return raw

        self.execution.get_observation=observed

    def attach_order_quotes(self):
        lob=self.env.lob
        process=lob.process_order
        agent=self.execution.agent_id
        processing_depth=0

        def logged(order,msg=None):
            nonlocal processing_depth
            if processing_depth:
                # A cancellation request can call the native method for each
                # affected resting order. The outer receipt counts them once.
                return process(order,msg)
            time=float(order.time)
            kind=order.type
            own=order.agent_id==agent
            if kind=="market":
                bid=float(lob.get_best_price("bid"))
                ask=float(lob.get_best_price("ask"))
            processing_depth+=1
            try:
                result=process(order,msg)
            finally:
                processing_depth-=1
            after=self.cut is not None
            if kind=="market":
                for t,mode,q,price,terminal in ledger_fills(agent,[result],HORIZON):
                    self.fill_buffer.append((t,mode,q,price,bid,ask,after,bool(getattr(self.strategic,"transitions",())),terminal))
            if own:
                if kind=="market":
                    self.order_buffer.append((time,0,int(order.volume),after))
                elif kind=="limit":
                    self.order_buffer.append((time,1,int(order.volume),after))
                elif kind in ("cancellation","cancellation_by_price_volume"):
                    removed=result.volume if kind=="cancellation" else result.filled_volume
                    self.order_buffer.append((time,2,int(removed),after))
                else:
                    raise RuntimeError(f"Unaudited execution order type {kind}.")
            return result

        lob.process_order=logged

    def reset(self):
        frame=super().reset()
        self.attach_order_quotes()
        snap=reset_snapshot(self.env)
        require(not snap["execution_order_log"] and self.cut is None,"Reset submitted an execution order or reached the 75s cut.")
        frame["physical_reset"]=tuple(snap[k] for k in STATE_FIELDS)
        return frame

    def observation_record(self,observation,info):
        result=self.frame_method(self,observation,info)
        t,actor,windows,q=self.observation_tap
        require(t==result["native_time"],"Observation tap does not match returned native time.")
        result.update(inventory=int(info["volume"]),native_observation=result["observation"],
            observation=np.array(actor,copy=True),observation_hash=native5.c60.array_hash(actor),
            lookbacks=windows,market_quote=q)
        return result

    def step(self,action):
        result=super().step(action)
        frame=result[0]
        frame["interval_priced_fills"]=tuple(self.fill_buffer)
        frame["interval_execution_orders"]=tuple(self.order_buffer)
        self.fill_buffer.clear()
        self.order_buffer.clear()
        if result[-1]:
            frame["native_reference_bid"]=float(self.execution.reference_bid_price)
            frame["pre_cut"]=self.cut
            frame["terminal_quote"]=self.observation_tap[3][:4]
            frame["checked_observations"]=self.checked_observations
        return result


def worker(connection,inspect):
    target=bind(original.worker,namespace(original,RewardEpisode=AuditEpisode))
    target(connection,inspect)


class Pool(original.Pool):
    def __init__(self,n,inspect=False):
        binding=bind(original.Pool.__init__,namespace(original,worker=worker))
        binding(self,n,inspect)


def rollout(pool, experts, cohort, *, inspect=False, cache=True):
    sc=cohort[0].scenario
    require(all(j.scenario==sc and j.source in POLICIES for j in cohort),"An invalid policy or condition entered the experiment.")
    labels=NativeLabels(pool,[i for i,j in enumerate(cohort) if j.source==ORACLE])
    order=iter(enumerate(cohort))

    def route(lot,key,models,fitted):
        i,j=next(order)
        require((lot,key)==(j.lots,j.source),"Oracle labels lost their slot identity.")
        if key==ORACLE:
            oracle=Oracle(1)
            return lambda observation: oracle.decide(labels.consume(i,observation))
        return original.policy_route(lot,key,models,fitted)

    evaluate=bind(original.rollout,namespace(original,trained=clock(ALL[sc][0])[0],policy_route=route))
    results=evaluate(labels,experts,None,cohort,inspect=inspect,cache=cache)
    require(not labels.pending and next(order,None) is None,"An Oracle truth packet was reused or not consumed.")
    return results


def pack(lot,outputs,seeds):
    def order_check(result,wanted):
        require([(p["job"].seed,p["job"].source) for p in result]==[(s,k) for s in wanted for k in POLICIES],
                "Episode/policy packing order differs.")

    encode=bind(original.packed,namespace(original,POLICIES=POLICIES,match_population=order_check))
    data=encode(lot,outputs,seeds)
    e,d=data["episodes"],data["decisions"]
    data["native_observations"]=np.empty_like(data["observations"])
    data["lookbacks"]=np.empty((len(d),2,4),dtype="<f4")
    data["quotes"]=np.empty(len(d),dtype=QUOTE_DTYPE)
    data["final_quote"]=np.empty((len(e),4),dtype="<f8")
    data["reference_bid"]=np.empty(len(e),dtype="<f8")
    data["reset_state"]=np.empty((len(e),len(STATE_FIELDS)),dtype="S64")
    fills,orders,turns,event=[],[],[],[]
    for i,out in enumerate(outputs):
        term=out["terminal"]
        data["reference_bid"][i]=term["native_reference_bid"]
        data["final_quote"][i]=term["terminal_quote"]
        data["reset_state"][i]=out["reset"]["physical_reset"]
        if term["pre_cut"] is not None:
            turns.append((i,*term["pre_cut"],bool(term["transitions"])))
        for rev in term["transitions"]:
            event.append((i,out["job"].seed,e["policy"][i],rev["requested_switch_time"],rev["effective_strategic_event_time"],
                          rev["direction_before"]=="buy",rev["direction_after"]=="buy"))
        for j,step in enumerate(out["steps"]):
            f=step["frame"]
            z=out["steps"][j+1]["frame"] if j+1<len(out["steps"]) else term
            k=int(e["first_decision"][i])+j
            data["native_observations"][k]=f["native_observation"]
            data["lookbacks"][k]=f["lookbacks"]
            data["quotes"][k]=f["market_quote"]
            fills.extend((i,j,*q) for q in z["interval_priced_fills"])
            orders.extend((i,j,*q) for q in z["interval_execution_orders"])
    data.update(fills=np.asarray(fills,dtype=FILL_DTYPE),orders=np.asarray(orders,dtype=ORDER_DTYPE),
                cut=np.asarray(turns,dtype=TURN_DTYPE),events=np.asarray(event,dtype=oracle_native.EVENT))
    return data

