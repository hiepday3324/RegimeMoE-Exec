"""Isolated horizon binding for native RLTE and the unchanged six policies."""
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from pilot_io import BINARY, HYBRID, INTERVAL, ORACLE, POLICIES, SCENARIOS, bind, require
from fixed_native import FixedEpisode, FixedRoute, ResetSidecars, frozen5, original
from binary_native import packed as price_pack
import oracle_native
from oracle_policy import NativeLabels, Oracle

native5 = original.native5
dynamic = native5.dynamic
trace = native5.native.trace
PRACTICAL = (HYBRID, BINARY)
STEP = np.dtype([("time", "<u2"), *original.STEP.descr[1:]])
RESET_HASH_FIELDS = ("native_event_logs_sha256", "native_order_sequence_sha256", "book_queue_sha256", "rng_sha256")


def reset_snapshot(env):
    """Verify and omit only the next observation marker for cross-clock state comparisons."""
    observation = env.agents["observation_agent"]
    queue = sorted(env.pq.queue)
    expected = (observation.time_delta, observation.priority, "observation_agent")
    require([item for item in queue if item[2]=="observation_agent"]==[expected],
            "Unexpected next ObservationAgent marker at reset.")
    trading_queue = [item for item in queue if item[2]!="observation_agent"]
    view = SimpleNamespace(lob=env.lob, agents=env.agents, execution_agent_id=env.execution_agent_id,
                           pq=SimpleNamespace(queue=trading_queue))
    return trace.native_snapshot(view)


def namespace(obj, **values):
    return dict(vars(obj), **values)


@lru_cache(maxsize=3)
def clock(horizon):
    """Rebind only validation/wall-clock constants in private function namespaces."""
    require(horizon in {h for h, _ in SCENARIOS.values()} and horizon % INTERVAL == 0,
            "Horizon is outside the preregistered native clocks.")
    if horizon == native5.p.HORIZON:
        return SimpleNamespace(protocol=native5.p, dynamic=dynamic, environment=native5.make_environment)
    schedule = namespace(dynamic, HORIZON=horizon)
    schedule["_validate_times"] = bind(dynamic._validate_times, schedule)
    schedule["_requested_times"] = bind(dynamic._requested_times, schedule)

    class Config(dynamic.RegimeConfig):
        __post_init__ = bind(dynamic.RegimeConfig.__post_init__, schedule)

    schedule["RegimeConfig"] = Config

    class Plan(dynamic.SchedulePlan):
        __post_init__ = bind(dynamic.SchedulePlan.__post_init__, schedule)

    schedule["SchedulePlan"] = Plan

    class Strategic(dynamic.DynamicStrategicAgent):
        __init__ = bind(dynamic.DynamicStrategicAgent.__init__, schedule)

    schedule["DynamicStrategicAgent"] = Strategic
    schedule["materialize_schedule"] = bind(dynamic.materialize_schedule, schedule)
    proto = SimpleNamespace(**namespace(native5.p, HORIZON=horizon, DECISIONS=horizon // INTERVAL))
    proxy = SimpleNamespace(**schedule)
    environment = bind(native5.make_environment, namespace(native5, p=proto, dynamic=proxy))
    return SimpleNamespace(protocol=proto, dynamic=proxy, environment=environment)


@lru_cache(maxsize=32768)
def schedule_plan(seed, scenario):
    horizon, reversals = SCENARIOS[scenario]
    context = clock(horizon).dynamic
    conf = context.RegimeConfig(mode="fixed", switch_times_seconds=reversals)
    plan = context.materialize_schedule(seed, conf)
    require(plan.requested_times == plan.effective_times == reversals
            and all(t % native5.p.STRATEGIC_INTERVAL == 0 for t in reversals),
            "Requested scenario is not aligned to the native event grid.")
    return plan


@dataclass(frozen=True)
class Job:
    lots: int
    scenario: str
    seed: int
    source: str

    @property
    def plan(self):
        return schedule_plan(self.seed, self.scenario)

    @property
    def key(self):
        return f"{self.lots}/{self.scenario}/{self.seed}/{self.source}"


def jobs_for(lots, scenario, seeds, policies=POLICIES):
    return [Job(lots, scenario, seed, policy) for seed in seeds for policy in policies]


@lru_cache(maxsize=3)
def episode_bindings(horizon):
    context = clock(horizon)
    ns = namespace(native5, p=context.protocol, dynamic=context.dynamic, make_environment=context.environment)
    return SimpleNamespace(
        init=bind(native5.Episode.__init__, ns),
        observation=bind(native5.Episode.observation_record, ns),
        terminal=bind(native5.Episode.terminal, ns),
        reward_terminal=bind(original.RewardEpisode.terminal, namespace(original, trained=context.protocol)),
        route_observe=bind(frozen5.History.observe, namespace(frozen5, p=context.protocol)),
    )


class HorizonNative(native5.Episode):
    def __init__(self, job, inspect):
        self.bindings = episode_bindings(SCENARIOS[job.scenario][0])
        self.bindings.init(self, job, inspect)

    def observation_record(self, observation, info):
        return self.bindings.observation(self, observation, info)

    def terminal(self, observation, info):
        return self.bindings.terminal(self, observation, info)


class PilotEpisode(FixedEpisode, HorizonNative):
    """Reuse native order, reward and fill handling. Observe inventory before real turns."""

    def __init__(self, job, inspect):
        super().__init__(job, inspect)
        self.pre_turn = {}
        generate = self.strategic.generate_order
        schedule = frozenset(job.plan.effective_times)

        def at_event(lob, time):
            if time in schedule:
                require(time not in self.pre_turn and self.execution.volume > 0, "Invalid pre-reversal inventory tap.")
                self.pre_turn[int(time)] = int(self.execution.volume)
            return generate(lob, time)

        self.strategic.generate_order = at_event

    def reset(self):
        frame = super().reset()
        snapshot = reset_snapshot(self.env)
        require(not snapshot["execution_order_log"] and not self.pre_turn, "A reset inspected an executed control or turn.")
        frame["pilot_reset_state"] = {k: snapshot[k] for k in (*RESET_HASH_FIELDS, "account_sha256")}
        frame["pilot_restored_features"] = frame["restore_reset_features"]
        return frame

    def terminal(self, observation, info):
        result = self.bindings.reward_terminal(self, observation, info)
        actual = tuple(r["effective_strategic_event_time"] for r in result["transitions"])
        require(tuple(self.pre_turn) == actual, "Inventory tap does not match actual StrategicAgent events.")
        result["pre_reversal_inventory"] = tuple(self.pre_turn[t] for t in actual)
        return result


def worker(connection, inspect):
    target = bind(original.worker, namespace(original, RewardEpisode=PilotEpisode))
    target(connection, inspect)


class Pool(original.Pool):
    def __init__(self, workers, inspect=False):
        init = bind(original.Pool.__init__, namespace(original, worker=worker))
        init(self, workers, inspect)


class MixedReset(ResetSidecars):
    def __init__(self, pool, practical_slots):
        super().__init__(pool)
        self.practical_slots = frozenset(practical_slots)

    def exchange(self, command, entries):
        frames = super().exchange(command, entries)
        if command == "start":
            self.pending = {slot: value for slot, value in self.pending.items() if slot in self.practical_slots}
        return frames


def fixed_route(lots, policy, learned, model, consume, horizon):
    route = FixedRoute(lots, policy, learned, model, consume)
    if horizon != native5.p.HORIZON:
        observe = episode_bindings(horizon).route_observe
        history = route.original.history
        history.observe = observe.__get__(history)
    return route


def rollout(pool, models, fitted, statics, jobs, *, inspect=False, cache=True):
    horizon_set = {SCENARIOS[job.scenario][0] for job in jobs}
    require(len(horizon_set) == 1 and all(job.source in POLICIES for job in jobs), "Mixed horizons or unexpected policy.")
    horizon = horizon_set.pop()
    reset = MixedReset(pool, [i for i, job in enumerate(jobs) if job.source in PRACTICAL])
    labels = NativeLabels(reset, [i for i, job in enumerate(jobs) if job.source == ORACLE])
    order = iter(enumerate(jobs))

    def route(lots, policy, providers, learned):
        slot, job = next(order)
        require((lots, policy) == (job.lots, job.source), "Unexpected route order.")
        if policy == ORACLE:
            chooser = Oracle(1)
            return lambda observation: chooser.decide(labels.consume(slot, observation))
        if policy in PRACTICAL:
            return fixed_route(lots, policy, learned, statics[lots, "Static-Old"],
                               lambda observation: reset.take(slot, observation), horizon)
        return original.policy_route(lots, policy, providers, learned)

    run = bind(original.rollout, namespace(original, policy_route=route, trained=clock(horizon).protocol))
    result = run(labels, models, fitted, jobs, inspect=inspect, cache=cache)
    require(not reset.pending and not labels.pending and next(order, None) is None, "Native inputs left unconsumed.")
    return result


def pack(lots, results, seeds):
    base = SimpleNamespace(**namespace(original, packed=bind(original.packed, namespace(original, STEP=STEP))))
    check = bind(oracle_native.check_row, namespace(oracle_native, SCHEDULES={s: t for s, (_, t) in SCENARIOS.items()}))
    oracle_pack = bind(oracle_native.packed, namespace(oracle_native, original=base, check_row=check))
    price = bind(price_pack, dict(price_pack.__globals__, NEW=POLICIES, pack_original=oracle_pack))
    data = price(lots, results, seeds)
    data.pop("routing")
    data["reset_features"] = np.asarray([a["reset"]["pilot_restored_features"] for a in results], dtype="<f4")
    hashes = (*RESET_HASH_FIELDS, "account_sha256")
    data["reset_state"] = np.array([[a["reset"]["pilot_reset_state"][k] for k in hashes] for a in results], dtype="S64")
    data["pre_reversal_inventory"] = np.asarray([n for a in results for n in a["terminal"]["pre_reversal_inventory"]], dtype="u1")
    return data

