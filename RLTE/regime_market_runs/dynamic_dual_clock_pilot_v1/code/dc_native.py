"""Native execution and virtual, observation-only intermediate router timestamps."""
from dataclasses import dataclass
from functools import lru_cache
import math
import multiprocessing as mp

import numpy as np

from dc_io import B15, B5, CLOCK, DUAL, G15, G5, HORIZON, O15, ORACLES, POLICIES, PRACTICAL, SCENARIOS, WORKERS, bind, require
from audit_native import STATE_FIELDS, clock, detached_observation, dynamic, native5, original, reset_snapshot, trace
from binary_native import ledger_fills
from dc_features import BinaryRoute, ProbeClock, compact_from_native, compact_observation, restore_features, static_features, warmup_columns
from pilot_native import namespace
from reward10k_protocol import hash_value

EID=original.EXPERT_ID
TIMED=(*PRACTICAL,G15,O15)


@lru_cache(maxsize=8192)
def schedule(seed,sc):
    p=dynamic.materialize_schedule(seed,dynamic.RegimeConfig(mode="fixed",switch_times_seconds=SCENARIOS[sc]))
    require(p.requested_times==p.effective_times==SCENARIOS[sc],"Reversal left the native Strategic grid.")
    return p


@dataclass(frozen=True)
class Job:
    lots:int
    scenario:str
    seed:int
    source:str
    probe:bool=False

    @property
    def plan(self):
        return schedule(self.seed,self.scenario)

    @property
    def key(self):
        return f"{self.lots}/{self.scenario}/{self.seed}/{self.source}"+("/probe" if self.probe else "")


def jobs(lot,sc,seeds,policies=POLICIES,*,probe=False):
    return [Job(lot,sc,int(seed),key,probe) for seed in seeds for key in policies]


def environment(job):
    cfg=job.plan
    return (native5.make_environment(job.lots,cfg) if CLOCK[job.source]==5
            else dynamic.make_dynamic_strategic_market(job.lots,cfg))


class Episode(original.RewardEpisode):
    def __init__(self,job,inspect,models):
        require(job.source in POLICIES and (not job.probe or job.source in (G15,O15)),"Unexpected policy or probe mode.")
        self.job,self.inspect=job,inspect
        self.interval=CLOCK[job.source]
        self.clock5_only=(job.source==DUAL or job.probe)
        self.frame_method=clock(self.interval)[1]
        self.env=environment(job)
        self.strategic=self.env.agents[dynamic.STRATEGIC_ID]
        self.execution=self.env.agents[self.env.execution_agent_id]
        self.index=0
        self.initial=None
        self.last_expert=None
        self.last_activation=None
        self.current=None
        self.router=None if not (job.source in PRACTICAL or job.probe) else BinaryRoute(
                job.lots,DUAL if job.probe else job.source,models)
        self.probe_clock=ProbeClock() if self.clock5_only else None
        self.router_ticks=[]
        self.fill_tape=[]
        self.order_tape=[]
        self.execution_calls=[]
        self.checked_pure=0
        self.checked_shadow=0
        self.reset_features=None
        self.attach_account()

    def label(self):
        return self.direction()=="buy"

    def recent_turn(self):
        stack=getattr(self.strategic,"transitions",())
        return stack[-1].effective_strategic_event_time if stack else -1

    def pure(self,t,lob):
        # The native first observation has not assigned its reference yet.
        # Its cumulative midpoint change at t=0 is exactly zero.
        reference=self.execution.reference_mid_price if t else None
        values=compact_observation(lob.data,reference,t,self.job.lots,
                                   self.execution.volume,self.execution.observation_book_levels)
        if self.inspect:
            expected=compact_from_native(detached_observation(self.execution,lob,t,5))
            require(values.tobytes()==expected.tobytes(),f"Read-only causal features differ from native 5s at {self.job.key}/{t}.")
            self.checked_shadow+=1
        return values

    def boundary_choice(self,nomination):
        if self.job.source in ORACLES:
            return "F" if self.label() else "A"
        if self.job.source in (G15,G5):
            return "G"
        require(nomination in ("F","A"),"Missing causal binary choice at the current boundary.")
        return nomination

    def classify(self,t,raw,short,at_boundary):
        r=self.router
        if r is not None:
            if t==0:
                self.reset_features=restore_features(warmup_columns(self.env.lob.data),raw)
                if self.interval==15:
                    require(np.asarray(self.reset_features,dtype="f4").tobytes()==static_features(raw).tobytes(),
                            f"Original full 15s Static-Old representation differs at {self.job.key}.")
            prediction=r.update(t,short if self.clock5_only else raw,reset_features=self.reset_features if t==0 else None)
            _,p,nominee,values=prediction
            fields=short if self.clock5_only else compact_from_native(raw)
            selected=self.boundary_choice(nominee) if at_boundary else self.last_expert
            chosen_at=t if at_boundary else self.last_activation
            require(chosen_at is not None and 0<=chosen_at<=t and self.recent_turn()<t,
                    "Probe observed a future regime or preceded its native execution state.")
            self.router_ticks.append((int(t),bool(at_boundary),self.label(),int(self.recent_turn()),EID[nominee],
                    EID[selected],int(chosen_at),int(self.execution.volume),float(self.env.lob.data.time_stamps[-1]),
                    float(p),fields.copy(),values.copy()))
        else:
            p=None
            nominee=None
        if at_boundary:
            executed=self.boundary_choice(nominee)
            self.current=dict(time=int(t),selected_expert=executed,classifier_expert=None if self.job.probe else nominee,
                              probability_buy=None if self.job.probe else p)

    def virtual_tick(self,t):
        require(self.probe_clock is not None and self.execution.volume>0 and self.last_activation<t
                and t%15 in (5,10),"Intermediate router tick occurred outside active execution.")
        baseline=trace.native_snapshot(self.env) if self.inspect else None
        short=self.pure(t,self.env.lob)
        self.classify(t,None,short,False)
        if self.inspect:
            require(trace.native_snapshot(self.env)==baseline,"Router inference mutated live market/RNG state.")
            self.checked_pure+=1

    def attach_account(self):
        get=self.execution.get_observation
        generate=self.execution.generate_order
        update=self.execution.update_position_from_message_list

        def observed(t,lob):
            valid=0<=t<HORIZON and self.execution.volume>0
            if valid:
                require(t%self.interval==0,"Extra native expert observation before termination.")
            short=None
            if valid and self.clock5_only:
                baseline=trace.native_snapshot(self.env) if self.inspect else None
                short=self.pure(t,lob)
                require(not self.inspect or trace.native_snapshot(self.env)==baseline,
                        "Router boundary projection changed live native depth or account.")
            raw=get(t,lob)  # the unchanged native call, including its established effects on logged depth
            if valid:
                self.classify(t,raw,short,True)
            return raw

        def generate_with_tape(lob,time,action):
            require(0<=time<=HORIZON and time%self.interval==0 and int(time)==time,
                    "A router-only timestamp triggered native execution.")
            self.execution_calls.append((int(time),time==HORIZON,original.native5.c60.array_hash(action)))
            orders=generate(lob,time,action)
            for order in orders or ():
                self.order_tape.append((float(time),str(order.type),str(getattr(order,"side","")),
                    int(getattr(order,"volume",0)),float(getattr(order,"price",np.nan)),
                    int(order.order_id) if getattr(order,"order_id",None) is not None else -1))
            return orders

        def update_with_tape(messages):
            old=self.execution.volume
            out=update(messages)
            if self.execution.volume!=old:
                legs=ledger_fills(self.execution.agent_id,messages,HORIZON)
                require(sum(x[2] for x in legs)==old-self.execution.volume,"Priced native fills do not reconcile.")
                self.fill_tape.extend(legs)
            return out

        self.execution.get_observation=observed
        self.execution.generate_order=generate_with_tape
        self.execution.update_position_from_message_list=update_with_tape

    def attach_agenda(self):
        # The queue remains the original native PriorityQueue. The only reader is
        # the native single-threaded worker. No virtual event is enqueued or popped.
        agenda=self.env.pq
        native_get=agenda.get
        def get(*args,**kwargs):
            require(bool(agenda.queue),"Native scheduler is unexpectedly empty.")
            self.probe_clock.before_event(agenda.queue[0][0],self.virtual_tick)
            return native_get(*args,**kwargs)
        agenda.get=get

    def observation_record(self,observation,info):
        row=self.frame_method(self,observation,info)
        require(self.current["time"]==row["native_time"],"Executor lacks the correct latest boundary decision.")
        return dict(row,inventory=int(info["volume"]),policy_choice=self.current)

    def drain(self,frame):
        frame["router_ticks"]=tuple(self.router_ticks)
        self.router_ticks.clear()
        frame["priced_fills"]=tuple(self.fill_tape)
        self.fill_tape.clear()
        frame["orders"]=tuple(self.order_tape)
        self.order_tape.clear()
        frame["execution_calls"]=tuple(self.execution_calls)
        self.execution_calls.clear()
        return frame

    def reset(self):
        row=super().reset()
        snap=reset_snapshot(self.env)
        require(not snap["execution_order_log"] and not self.fill_tape and not self.order_tape and not self.execution_calls,
                "An execution order was sent during market warmup.")
        row["physical_reset"]=tuple(snap[k] for k in STATE_FIELDS)
        row["reset_features"]=self.reset_features
        if self.clock5_only:
            self.attach_agenda()
        return self.drain(row)

    def step(self,action):
        self.last_activation=self.current["time"]
        self.last_expert=self.current["selected_expert"]
        result=super().step(action)
        frame=self.drain(result[0])
        if result[-1]:
            frame["native_reference_bid"]=float(self.execution.reference_bid_price)
            frame["checked_pure"]=self.checked_pure
            frame["checked_shadow"]=self.checked_shadow
        return result


def worker(pipe,inspect,models):
    ctor=lambda job,flag: Episode(job,flag,models)
    target=bind(original.worker,namespace(original,RewardEpisode=ctor))
    target(pipe,inspect)


class Pool(original.Pool):
    def __init__(self,n,models,*,inspect=False):
        require(n in (1,WORKERS),"Only the registered simulator worker counts are permitted.")
        self.connections,self.processes=[],[]
        self.allowed_market="strategic"
        context=mp.get_context("spawn")
        try:
            for _ in range(n):
                parent,child=context.Pipe()
                proc=context.Process(target=worker,args=(child,inspect,models),daemon=True)
                try:
                    proc.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.connections.append(parent)
                self.processes.append(proc)
        except BaseException:
            self.close()
            raise


def rollout(pool,experts,cohort,*,inspect=False,cache=True):
    require(cohort and len({j.key for j in cohort})==len(cohort),"Duplicate or missing native jobs.")
    started=pool.exchange("start",[(i,"strategic",j) for i,j in enumerate(cohort)])
    require([s for s,_ in started]==list(range(len(cohort))),"Missing independent native resets.")
    live=dict(started)
    results=[dict(job=j,reset=live[i],steps=[],terminal=None) for i,j in enumerate(cohort)]
    for index in range(30):
        if not live:
            break
        pending={}
        computed={}
        dispatch=[]
        for slot,frame in live.items():
            job=cohort[slot]
            obs=frame["observation"]
            decision=frame["policy_choice"]
            expert=decision["selected_expert"]
            require(frame["decision_index"]==index and decision["time"]==frame["native_time"]==index*CLOCK[job.source]
                    and expert in ("G","F","A"),"Wrong-clock expert execution or invalid expert.")
            key=(job.lots,expert,obs.tobytes())
            rng=experts.rng_identity(job.lots) if inspect else None
            if cache and key in computed:
                action=computed[key]
            else:
                action=experts.expert_action(job.lots,expert,obs)
                computed[key]=action
            require(action.dtype==np.float32 and action.shape==(7,) and np.isfinite(action).all() and (action>=0).all()
                    and abs(float(action.sum())-1)<1e-6,"Invalid original native action.")
            if inspect:
                require(experts.rng_identity(job.lots)==rng and original.native5.c60.array_hash(obs)==frame["observation_hash"],
                       "Frozen expert changed the input or consumed RNG.")
            pending[slot]=dict(frame=frame,decision=decision,action=action)
            dispatch.append((slot,action))
        replies=pool.exchange("step",dispatch)
        require([x[0] for x in replies]==sorted(live),"Wrong native response coverage.")
        for slot,frame,reward,total,when,done in replies:
            row=pending[slot]
            v=frame["terminal_inventory"] if done else frame["inventory"]
            require(0<=v<=row["frame"]["inventory"] and when>=row["frame"]["native_time"],"Invalid native interval or inventory.")
            results[slot]["steps"].append(dict(row,step_reward=reward,cumulative_reward=total,next_time=when,remaining=v))
            if done:
                require(abs(math.fsum(x["step_reward"] for x in results[slot]["steps"])-frame["reward"])<1e-8,
                        "Native rewards do not sum to the episode reward.")
                results[slot]["terminal"]=frame
                del live[slot]
            else:
                live[slot]=frame
    require(not live and all(x["terminal"] is not None for x in results),"Incomplete native run.")
    return results


def fingerprint(result,*,native_only=False):
    skip={"router_ticks","checked_pure","checked_shadow","reset_features"} if native_only else set()
    clean=lambda x:{k:v for k,v in x.items() if k not in skip}
    evidence=dict(reset=clean(result["reset"]),terminal=clean(result["terminal"]),
                steps=[dict(s,frame=clean(s["frame"])) for s in result["steps"]])
    return hash_value(trace.canonical_snapshot(evidence))

