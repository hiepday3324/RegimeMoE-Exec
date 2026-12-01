
"""Use frozen execution factories and record the native execution account only."""
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
import sys

from benchmark_integrity import POV, ROOT, RUNS, SL, require
from benchmark_protocol import CLOCK, HORIZON, RATES, SCENARIOS

sys.path[0:0] = [str(POV/"src"),str(SL/"src"),str(ROOT)]
from compatibility_adapter import CONFIG_NAMES, Market, NATIVE_STRATEGIES, make_market
from pov_agent import POVAgent
from pov_environment import make_pov_market
from pov_frozen import load_frozen_rate
import numpy as np


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    inventory: int
    scenario: str
    policy: str
    seed: int


def integer(value):
    n = int(value)
    require(value==n, f"Native execution quantity or tick is not integral: {value}")
    return n


def frozen_rates():
    rates = {q:load_frozen_rate(q) for q in RATES}
    require(rates=={q:p for q,(p,_,_) in RATES.items()},"Frozen POV participation parameters changed.")
    return rates


def build(job,rates):
    if job.policy=="Heuristic POV":
        # Authenticate each frozen file once per worker. The original frozen
        # factory delegates to this same native constructor and immutable rate.
        env = make_pov_market(job.inventory,job.scenario,job.seed,rates[job.inventory])
        actor = env.agents[env.execution_agent_id]
        _,n,d = RATES[job.inventory]
        require(type(actor) is POVAgent and actor.rho==Fraction(n,d),"Unexpected execution-account class or POV rate.")
    else:
        env = make_market(job.policy,job.inventory,job.scenario,job.seed)
        require(type(env.agents[env.execution_agent_id]) is NATIVE_STRATEGIES[job.policy][1],
                "The native heuristic type changed.")
    return env


def preflight_market(job,rates,pressure):
    env = build(job,rates)
    actor = env.agents[env.execution_agent_id]
    agents = env.agents
    initial,noise,strategic,obs = (agents[k] for k in ("initial_agent","noise_agent","strategic_agent","observation_agent"))
    expected = pressure["native_agent_priorities"]
    require(initial.priority==expected["initial_agent"] and noise.priority==expected["noise_agent"]
            and strategic.priority==expected["strategic_agent"] and obs.priority==expected["observation_agent"]
            and actor.priority==expected["rl_agent"] and len(agents)==5 and not env.transform_action
            and (actor.start_time,actor.terminal_time,actor.initial_volume)==(0,150,job.inventory)
            and (obs.start_time,obs.time_delta,obs.terminal_time)==(0,15,135)
            and env.depth_effect is not None and env.depth_effect.levels==5
            and (initial.start_time,noise.start_time,strategic.start_time)==(-15,-15,-15)
            and (initial.initial_bid,initial.initial_ask)==(pressure["initial_bid"],pressure["initial_ask"])
            and initial.initial_shape.tolist()==pressure["initial_depth_lots_on_each_side"]
            and noise.level==pressure["noise_depth_levels"] and noise.imbalance_reaction==pressure["noise_imbalance_reaction"]
            and noise.market_intensity==pressure["noise_market_intensity"]
            and noise.limit_intensities.tolist()==pressure["noise_limit_intensities_by_level"]
            and noise.cancel_intensities.tolist()==pressure["noise_cancel_intensities_by_level"]
            and (strategic.time_delta,strategic.market_order_volume,strategic.limit_order_volume,strategic.forced_direction)==(3,1,2,None)
            and getattr(getattr(strategic,"plan",None),"effective_times",())==SCENARIOS[job.scenario],
            "Constructed market differs from the sealed environment.")
    require(noise.np_random is not strategic.rng,"The background agents share an RNG object.")
    env.close()


def configuration_identity():
    original = Market.__init__.__globals__
    def simple(value):
        if isinstance(value,np.ndarray):
            return value.tolist()
        if isinstance(value,np.random.Generator):
            return value.bit_generator.state
        return value
    return {key:(id(original[key]),{k:simple(v) for k,v in original[key].items()}) for key in CONFIG_NAMES}


class ExecutionRecord:
    def __init__(self,job):
        self.job = job
        self.calls, self.fills, self.boundaries = [],[],[]
        self.batches = 0
        self.quantity = 0
        self.cash = 0
        self.passive = 0
        self.terminal = 0

    def evidence(self):
        return dict(calls=self.calls,fills=self.fills,boundaries=self.boundaries,native_batches=self.batches)

    def attach(self,actor):
        original_generate = actor.generate_order
        original_update = actor.update_position_from_message_list
        owner = actor.agent_id

        def orders(lob,time):
            bid,ask = float(lob.get_best_price("bid")),float(lob.get_best_price("ask"))
            before,active = integer(actor.volume),integer(actor.active_volume)
            submitted = original_generate(lob=lob,time=time)
            requests = []
            for order in submitted or ():
                require(order.agent_id==owner and order.time==time,"Native execution request identity changed.")
                kind = order.type
                quantity = integer(order.volume) if kind in ("limit","market") else None
                price = integer(order.price) if kind=="limit" else None
                side = getattr(order,"side",None)
                order_id = int(order.order_id) if kind=="cancellation" else None
                require((kind=="limit" and side=="ask" and quantity>0) or
                        (kind=="market" and side=="bid" and quantity>0) or
                        (kind=="cancellation" and time==HORIZON),
                        "Unexpected native heuristic order.")
                requests.append([kind,side,price,quantity,order_id])
            self.calls.append([int(time),bid,ask,before,active,requests])
            return submitted

        def settlements(messages):
            batch = self.batches
            self.batches += 1
            before = actor.volume
            q = cash = passive = liquidation = 0
            for index,msg in enumerate(messages):
                if msg.type!="market":
                    continue
                aggressive = msg.order.agent_id==owner
                if aggressive:
                    require(owner not in msg.passive_fills and msg.order.side=="bid","Native execution self-trade or wrong side.")
                    legs = (leg for group in msg.passive_fills.values() for leg in group)
                elif owner in msg.passive_fills:
                    require(msg.order.side=="ask","A native passive execution matched the wrong side.")
                    legs = iter(msg.passive_fills[owner])
                else:
                    continue
                executed = proceeds = 0
                time = float(msg.order.time)
                terminal = aggressive and time==HORIZON
                for j,leg in enumerate(legs):
                    lot,price = integer(leg.filled_volume),integer(leg.order.price)
                    require(lot>0 and 0<=time<=HORIZON,"Invalid native execution fill leg.")
                    self.fills.append([batch,index,j,time,price,lot,not aggressive,terminal,
                                       int(leg.order.order_id),msg.order.agent_id,leg.order.agent_id])
                    executed += lot
                    proceeds += lot*price
                if aggressive:
                    require(executed==msg.filled_volume<=msg.order.volume and proceeds==msg.execution_price,
                            "Native aggressive fill proceeds or realized quantity differ from priced legs.")
                q += executed
                cash += proceeds
                passive += executed if not aggressive else 0
                liquidation += executed if terminal else 0

            reward,done = original_update(messages)
            require(before-actor.volume==q and 0<=actor.active_volume<=actor.volume<=self.job.inventory,
                    "Native account inventory or outstanding orders do not reconcile.")
            if q:
                ref = integer(actor.reference_bid_price)
                require(abs((cash-q*ref)/self.job.inventory-reward)<1e-12,
                        "An execution-message batch disagrees with native reward.")
            self.quantity += q
            self.cash += cash
            self.passive += passive
            self.terminal += liquidation
            return reward,done

        actor.generate_order = orders
        actor.update_position_from_message_list = settlements

    def boundary(self,env,actor,info):
        live = env.lob.order_map_by_agent[actor.agent_id]
        outstanding = sum(env.lob.order_map[ident].volume for ident in live)
        require(outstanding==actor.active_volume and self.job.inventory-actor.volume==self.quantity,
                "Native booked orders or filled totals differ at a boundary.")
        self.boundaries.append([float(info["time"]),integer(actor.volume),integer(outstanding),
                               float(info["reward"]),bool(info["terminated"])])

    def check_orders(self,env,actor,finish):
        job = self.job
        ordinary = [c for c in self.calls if c[0]<HORIZON]
        expected = [0] if job.policy=="SL" else list(range(0,min(int(finish),135)+1,CLOCK))
        require([c[0] for c in ordinary]==expected and ([c[0] for c in self.calls if c[0]==HORIZON]==
                ([HORIZON] if finish==HORIZON else [])), "Unexpected native execution-call clock.")
        staged_pov = None
        if job.policy in ("SL","TWAP"):
            for time,bid,ask,_,_,orders in ordinary:
                size = job.inventory if job.policy=="SL" else job.inventory//10
                require(orders==[["limit","ask",int(ask if time==0 else bid+1),size,None]],"Native SL/TWAP placement changed.")
        else:
            staged_pov = []
            by_time = {}
            for fill in self.fills:
                by_time[fill[3]] = by_time.get(fill[3],0)+fill[5]
            cumulative = 0
            external = 0
            require(len(actor.decisions)==len(self.calls),"Missing applicable POV decision.")
            for d,call in zip(actor.decisions,self.calls,strict=True):
                elapsed,bid,ask,remaining,active,orders = call
                target = min(job.inventory,int(actor.rho*d.external_lots))
                qty = remaining if elapsed==HORIZON else min(remaining,max(0,target-cumulative))
                actual = by_time.get(elapsed,0)
                require(elapsed==d.time and external<=d.external_lots and d.filled_lots==cumulative
                        and target==d.target_lots and qty==d.requested_lots and 0<=actual<=qty and not active
                        and orders==([["market","bid",None,qty,None]] if qty else []),
                        "Native POV decision disagrees with its frozen participation rule.")
                staged_pov.append([elapsed,d.observed_batches,d.external_lots,d.filled_lots,d.target_lots,
                                   d.requested_lots,actual,d.terminal])
                cumulative += actual
                external = d.external_lots
            require(staged_pov[0][2:7]==[0,0,0,0,0] and cumulative==job.inventory and
                    self.passive==0 and actor.ledger.execution_lots==job.inventory and
                    (job.inventory-self.terminal)*actor.rho.denominator<=actor.ledger.external_lots*actor.rho.numerator,
                    "POV warmup, realized participation or native ledger settlement differs.")
        if finish==HORIZON:
            requests = self.calls[-1][-1]
            require(self.calls[-1][3]==self.terminal and
                    all(r[0]=="cancellation" for r in requests[:-1]) and
                    requests[-1]==["market","bid",None,self.terminal,None],
                    "Native residual liquidation differs.")
        return staged_pov

    def play(self,env):
        job = self.job
        actor = env.agents[env.execution_agent_id]
        self.attach(actor)
        _,info = env.reset()
        direction = str(env.agents["strategic_agent"].direction).upper()
        ref = integer(env.lob.get_best_price("bid"))
        require(info["time"]==0 and not info["terminated"] and info["volume"]==job.inventory
                and direction in ("BUY","SELL") and not self.calls,
                "The native reset did not stop at the pre-action warmed boundary.")
        self.boundary(env,actor,info)
        rewards = []
        for _ in range(HORIZON//CLOCK):
            _,reward,done,truncated,info = env.step()
            require(not truncated,"Native simulation truncated.")
            self.boundary(env,actor,info)
            rewards.append(float(reward))
            if done:
                break
        finish = float(info["time"])
        require(done and actor.volume==actor.active_volume==0 and self.quantity==job.inventory
                and actor.reference_bid_price==ref and (finish==HORIZON)==(self.terminal>0)
                and (actor.market_sells,actor.limit_sells)==(job.inventory-self.passive,self.passive),
                "The native episode did not fully settle the expected parent.")
        before = self.boundaries[:-1]
        require([row[0] for row in before]==list(range(0,CLOCK*len(before),CLOCK)),
                "Native observation-marker clock changed.")
        ticks = self.cash-job.inventory*ref
        actual_reward = float(info["reward"])
        require(abs(ticks/job.inventory-actual_reward)<1e-12 and
                abs(math.fsum(rewards)-actual_reward)<1e-12,"Priced native episode reward disagrees with settlement.")

        turns = [asdict(t) for t in getattr(env.agents["strategic_agent"],"transitions",())]
        scheduled = SCENARIOS[job.scenario]
        observed = tuple(t["effective_strategic_event_time"] for t in turns)
        require(observed==scheduled[:len(observed)] and all(t<=finish for t in observed) and
                all(t>=finish for t in scheduled[len(observed):]),"Unexpected realized native reversal schedule.")
        previous = direction
        for turn in turns:
            require(turn["direction_before"].upper()==previous and turn["direction_after"].upper()!=previous
                    and turn["requested_switch_time"]==turn["effective_strategic_event_time"],"Unexpected regime reversal state.")
            previous = turn["direction_after"].upper()
        pov = self.check_orders(env,actor,finish)
        submissions = [(call[0],order) for call in self.calls for order in call[-1]]
        regular = job.inventory-self.terminal
        result = dict(inventory=job.inventory,scenario=job.scenario,policy=job.policy,seed=job.seed,initial_regime=direction,
            native_reward=actual_reward,reward_ticks=ticks,completion_s=finish,natural_completion=finish<HORIZON,
            regular_lots=regular,passive_lots=self.passive,aggressive_lots=job.inventory-self.passive,
            regular_aggressive_lots=regular-self.passive,terminal_liquidation_lots=self.terminal,
            submitted_limit_lots=sum(o[3] for t,o in submissions if o[0]=="limit"),
            submitted_regular_market_lots=sum(o[3] for t,o in submissions if o[0]=="market" and t<HORIZON),
            submitted_terminal_market_lots=sum(o[3] for t,o in submissions if o[0]=="market" and t==HORIZON),
            executed_lots=self.quantity,reference_bid=ref,execution_proceeds_ticks=self.cash,
            scheduled_turns=len(scheduled),realized_turns=len(turns),native_execution_calls=len(self.calls),
            remaining_inventory=integer(actor.volume),pov_total_percent=None,pov_external_numerator=None,
            pov_external_denominator=None,external_realized_lots=None,realized_regular_share_total=None,
            realized_regular_to_external=None)
        trace = dict(self.evidence(),scheduled_turns=list(scheduled),realized_reversals=turns,pov_decisions=pov)
        if pov is not None:
            ext = actor.ledger.external_lots
            rate,n,d = RATES[job.inventory]
            result.update(pov_total_percent=rate,pov_external_numerator=n,pov_external_denominator=d,
                          external_realized_lots=ext,realized_regular_share_total=regular/(ext+regular) if ext+regular else None,
                          realized_regular_to_external=regular/ext if ext else None)
        return result,trace
