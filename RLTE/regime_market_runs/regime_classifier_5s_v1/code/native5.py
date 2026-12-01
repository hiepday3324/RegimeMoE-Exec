"""Isolated five-second clock adapter for unchanged native Dynamic Strategic."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import multiprocessing as mp
from types import FunctionType, SimpleNamespace
import signal
import sys
import traceback

import numpy as np

from integrity import fingerprint, require
import protocol as p

sys.path.insert(0, str(p.ROOT))
from experiments.dynamic import evaluate_dynamic_strategic as native
from regimemoe.environments.dynamic import dynamic_strategic as dynamic
from regimemoe.routing.static import strategic60_selector_common as c60


def make_environment(lots, plan):
    """Use the pilot's five-second decision clock and original market warm-up."""
    require(lots in p.LOTS and isinstance(plan, dynamic.SchedulePlan) and plan.config.initial_direction is None,
            "Require a precommitted schedule and natural Strategic direction.")
    before = native.native_config_identity()
    settings = SimpleNamespace(num_lots=lots, terminal_time=p.HORIZON, time_delta=p.INTERVAL, drop_feature=None)
    env = native.backend().environment(settings, "strategic", plan.seed)
    try:
        # This is the pilot's instance-local warm-up adjustment. The 5s native
        # RL/observation clock is left as constructed by the native backend.
        background = ("initial_agent", "noise_agent", dynamic.STRATEGIC_ID)
        require(all(env.agents[name].start_time == -p.INTERVAL for name in background), "Unexpected native warm-up.")
        for name in background:
            env.agents[name].start_time = -p.WARMUP
        strategic = env.agents[dynamic.STRATEGIC_ID]
        execution = env.agents["rl_agent"]
        observation = env.agents["observation_agent"]
        require(type(strategic) is dynamic.StrategicAgent and strategic.direction is None
                and strategic.forced_direction is None and strategic.time_delta == p.STRATEGIC_INTERVAL
                and (strategic.market_order_volume, strategic.limit_order_volume, strategic.terminal_time) == (1, 2, p.HORIZON)
                and env.execution_agent_id == "rl_agent" and not env.transform_action
                and execution.initial_volume == lots and execution.drop_feature is None
                and (execution.start_time, execution.time_delta, execution.terminal_time) == (0, p.INTERVAL, p.HORIZON)
                and (observation.start_time, observation.time_delta, observation.terminal_time) == (0, p.INTERVAL, p.HORIZON-p.INTERVAL)
                and env.observation_space.shape == (p.LOTS[lots],) and env.observation_space.dtype == np.float32
                and env.action_space.shape == (7,) and {k: a.priority for k, a in env.agents.items()} == native.PRIORITIES,
                "Native five-second environment differs from the validated pilot contract.")
        if plan.effective_times:
            env.agents[dynamic.STRATEGIC_ID] = dynamic.DynamicStrategicAgent(strategic, plan)
        require(env.agents[dynamic.STRATEGIC_ID].rng is strategic.rng and native.native_config_identity() == before,
                "Native factory changed global configuration or replaced the seeded Strategic RNG.")
        return env
    except BaseException:
        env.close()
        raise


def five_second_window(log, timestamp):
    """Independent check of both classifier inputs that depend on the native lookback."""
    require(log.time_stamps[-1] <= timestamp, "Future orders in the pre-action book log.")
    first = bisect_left(log.time_stamps, timestamp - p.INTERVAL)
    buys, sells = np.sum(log.market_buy[first:]), np.sum(log.market_sell[first:])
    flow = (buys - sells) / (buys + sells) if buys + sells else 0.
    current = (log.best_bid_prices[-1] + log.best_ask_prices[-1]) / 2
    earlier = (log.best_bid_prices[first] + log.best_ask_prices[first]) / 2
    return np.asarray((flow, (current - earlier) / 10), dtype=np.float32)


def visible_direction(initial, transitions, timestamp):
    direction = initial
    previous = -1
    for turn in transitions:
        effective = turn["effective_strategic_event_time"]
        require(previous < effective and turn["direction_before"] == direction
                and turn["direction_after"] in dynamic.DIRECTIONS and turn["direction_after"] != direction,
                "Malformed executed reversal ledger.")
        if effective >= timestamp:
            break
        previous = effective
        direction = turn["direction_after"]
    return direction


@dataclass(frozen=True)
class Job:
    lots: int
    scenario: str
    plan: dynamic.SchedulePlan
    source: str

    @property
    def key(self):
        return f"{self.lots}/{self.plan.seed}/{self.source}"


class Episode:
    def __init__(self, job, inspect=False):
        self.job = job
        self.env = make_environment(job.lots, job.plan)
        self.strategic = self.env.agents[dynamic.STRATEGIC_ID]
        self.initial = None
        self.index = 0
        self.inspect = inspect

    def direction(self):
        return native.trace.canonical_native_direction(self.strategic.direction)

    def transitions(self):
        return [asdict(record) for record in getattr(self.strategic, "transitions", ())]

    def observation_record(self, observation, info):
        timestamp = self.index * p.INTERVAL
        require(timestamp < p.HORIZON and timestamp == info["time"] and info["volume"] > 0
                and self.env.pq.queue[0] == (timestamp, native.PRIORITIES["rl_agent"], "rl_agent")
                and observation.dtype == np.float32 and observation.shape == (p.LOTS[self.job.lots],)
                and np.isfinite(observation).all() and observation[0] == np.float32(timestamp / p.HORIZON)
                and observation[1] == np.float32(info["volume"] / self.job.lots),
                f"{self.job.key}: invalid five-second pre-action observation or equal-time queue order at {timestamp}")
        require(np.array_equal(observation[[-4, -1]], five_second_window(self.env.lob.data, timestamp)),
                f"{self.job.key}: native MOF or mid-drift input differs from the 5-second log window at {timestamp}")
        executed = self.transitions()
        times = tuple(turn["effective_strategic_event_time"] for turn in executed)
        expected = tuple(effective for effective in self.job.plan.effective_times if effective < timestamp)
        label = self.direction()  # the actual order-generating agent state at the observation pause
        require(times == expected and label == visible_direction(self.initial, executed, timestamp),
                f"{self.job.key}: observed label disagrees with executed reversals at {timestamp}")
        frame = dict(observation=observation.copy(), observation_hash=c60.array_hash(observation),
                     decision_index=self.index, native_time=timestamp, actual_observation_time=int(info["time"]),
                     current_true_regime_label=label, initial_regime_label=self.initial,
                     most_recent_executed_reversal_time=times[-1] if times else None,
                     time_since_reversal=timestamp-times[-1] if times else None,
                     reversal_exposure_status=("stationary" if not self.job.plan.effective_times else
                                               "post_reversal" if times else "pre_first_reversal"))
        if self.inspect:
            frame["native_state"] = fingerprint(native.trace.native_snapshot(self.env))
        return frame

    def reset(self):
        observation, info = self.env.reset()
        self.initial = self.direction()
        require(info["time"] == 0 and info["volume"] == self.job.lots and info["reward"] == 0
                and observation[3] == 0 and not self.transitions(), "Invalid native reset or cumulative drift.")
        return self.observation_record(observation, info)

    def terminal(self, observation, info):
        end = float(info["time"])
        strategic_orders = defaultdict(list)
        for order in self.env.lob.data.orders:
            if order.agent_id == dynamic.STRATEGIC_ID:
                require(float(order.time).is_integer(), f"{self.job.key}: strategic order left the integer event grid.")
                strategic_orders[int(order.time)].append((order.type, order.side))
            elif order.agent_id == "rl_agent" and order.type in ("market", "limit"):
                require(order.side == ("bid" if order.type == "market" else "ask"), "Native execution generated a non-SELL order.")
        times = list(strategic_orders)
        require(times and times == list(range(-p.WARMUP, times[-1]+1, p.STRATEGIC_INTERVAL))
                and times[-1] <= end <= times[-1]+p.STRATEGIC_INTERVAL, f"{self.job.key}: invalid strategic cadence.")
        executed = self.transitions()
        switch_map = {turn["effective_strategic_event_time"]: turn for turn in executed}
        plan = self.job.plan
        require(tuple(switch_map) == plan.effective_times[:len(executed)] and all(t in times for t in switch_map)
                and all(t in switch_map for t in plan.effective_times if t < end), "Missing or unexpected native reversal.")
        regime = self.initial
        for timestamp, orders in strategic_orders.items():
            if timestamp in switch_map:
                turn = switch_map[timestamp]
                require(turn["direction_before"] == regime and turn["direction_after"] != regime,
                        "Invalid executed reversal direction.")
                regime = turn["direction_after"]
            expected = [("market", "ask"), ("limit", "bid")] if regime == "buy" else [("market", "bid"), ("limit", "ask")]
            require(orders == expected, f"{self.job.key}: strategic orders contradict the regime at {timestamp}")
        require(regime == self.direction() and info["volume"] == 0 and math.isfinite(info["reward"]),
                "Incorrect terminal regime, inventory or reward.")
        result = dict(terminal_time=end, terminal_inventory=int(info["volume"]), direction=self.direction(),
                      transitions=executed, strategic_events=len(times), observation_hash=c60.array_hash(observation))
        if self.inspect:
            result["native_state"] = fingerprint(native.trace.native_snapshot(self.env))
        return result

    def step(self, action):
        observation, reward, done, truncated, info = self.env.step(action)
        require(not truncated and bool(info["terminated"]) == bool(done) and math.isfinite(reward),
                "Unexpected native truncation or invalid reward.")
        self.index += 1
        return self.terminal(observation, info) if done else self.observation_record(observation, info), bool(done)


def worker(connection, inspect):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    active, context = {}, None
    try:
        while True:
            command, entries = connection.recv()
            if command == "close":
                break
            rows = []
            if command == "start":
                require(not active, "Worker still owns incomplete trajectories.")
                for slot, market, job in entries:
                    context = job.key, "reset"
                    require(market == "strategic" and slot not in active, "Invalid native slot.")
                    active[slot] = Episode(job, inspect)
                    rows.append((slot, active[slot].reset()))
            elif command == "step":
                for slot, action in entries:
                    episode = active[slot]
                    context = episode.job.key, episode.index
                    frame, done = episode.step(action)
                    if done:
                        episode.env.close()
                        del active[slot]
                    rows.append((slot, frame, done))
            else:
                raise ValueError(f"Unknown worker command: {command}")
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=f"Five-second job {context}\n{traceback.format_exc()}"))
        except (EOFError, OSError):
            pass
    finally:
        for episode in active.values():
            episode.env.close()
        connection.close()


class Pool(native.NativePool):
    def __init__(self, workers, inspect=False):
        require(workers in (1, p.WORKERS), "Use one or eight workers.")
        self.connections, self.processes = [], []
        self.allowed_market = "strategic"
        context = mp.get_context("spawn")
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=worker, args=(child, inspect), daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise


def legacy_history(base):
    """Run the published 3-observation feature extraction on the pilot clock."""
    original = base.observe
    require(original.__globals__["N_DECISIONS"] == 10 and "N_DECISIONS" in original.__code__.co_names,
            "Unexpected frozen temporal history code.")
    observe = FunctionType(original.__code__, dict(original.__globals__, N_DECISIONS=p.DECISIONS),
                           original.__name__, original.__defaults__, original.__closure__)
    return type("LegacyHistoryOnFiveSecondClock", (base,), {"observe": observe})


class FrozenStack(native.FrozenPolicies):
    def __init__(self, receipts):
        super().__init__("cuda", receipts)
        self.old_static = {20: self.old20, 60: self.old60}
        self.old_temporal = {20: self.temporal20, 60: self.temporal60}
        self.history = {20: legacy_history(self.t20.CausalHistory), 60: legacy_history(self.t60.CausalHistory)}

    def old_hybrid(self, lots):
        route = self.route(lots, "Hybrid-Temporal")
        route.history = self.history[lots]()
        return route

    def expert_action(self, lots, expert, observation):
        provider = self.g20 if lots == 20 else self.g60
        return provider.action(expert, observation)


def inference(job, models, fitted):
    if job.source in p.SOURCES:
        def pure(observation):
            expert = job.source
            return dict(selected_expert=expert), models.expert_action(job.lots, expert, observation)
        return pure
    if job.source in ("hold", "sell_now"):
        action = np.zeros(7, dtype=np.float32)
        action[-1 if job.source == "hold" else 0] = 1
        return lambda observation: ({}, action.copy())
    if job.source == "Hybrid-15s":
        route = models.old_hybrid(job.lots)
    else:
        from classifiers import Hybrid5
        require(job.source == "Hybrid-5s" and fitted is not None, "Unexpected rollout policy.")
        route = Hybrid5(job.lots, *fitted[job.lots])

    def route_action(observation):
        decision = route.decide(observation)
        return decision, models.expert_action(job.lots, decision["selected_expert"], observation)
    return route_action


def simulate(pool, models, jobs, *, fitted=None, inspect=False):
    require(len({job.key for job in jobs}) == len(jobs) and jobs, "Duplicate or missing episode jobs.")
    starts = pool.exchange("start", [(slot, "strategic", job) for slot, job in enumerate(jobs)])
    require([slot for slot, _ in starts] == list(range(len(jobs))), "Missing native starts.")
    active = dict(starts)
    routes = [inference(job, models, fitted) for job in jobs]
    outcomes = [dict(job=job, rows=[], terminal=None) for job in jobs]
    for timestep in range(p.DECISIONS):
        if not active:
            break
        dispatch = []
        for slot, frame in active.items():
            observation = frame["observation"]
            require(frame["decision_index"] == timestep, "Invalid decision sequence.")
            if inspect:
                rng = models.rng_identity(jobs[slot].lots)
            decision, action = routes[slot](observation)
            require(action.dtype == np.float32 and action.shape == (7,) and np.isfinite(action).all()
                    and (action >= 0).all() and abs(float(action.sum()) - 1.) < 1e-6, "Invalid native execution action.")
            if inspect:
                require(c60.array_hash(observation) == frame["observation_hash"] and models.rng_identity(jobs[slot].lots) == rng,
                        "Inference changed observation bytes or consumed RNG.")
                frame = dict(frame, action=action.tolist(), route=decision)
            outcomes[slot]["rows"].append(frame)
            dispatch.append((slot, action))
        replies = pool.exchange("step", dispatch)
        require([slot for slot, _, _ in replies] == sorted(active), "Missing or duplicate native steps.")
        for slot, result, done in replies:
            if done:
                outcomes[slot]["terminal"] = result
                del active[slot]
            else:
                active[slot] = result
    require(not active and all(model["terminal"] is not None for model in outcomes), "Incomplete native trajectory.")
    return outcomes
