"""Bounded Phase 1 validation of the opt-in Strategic20/60 dynamic environment."""
from __future__ import annotations

from regimemoe.common.paths import source_path, verify_recorded_files

from regimemoe.common.paths import ROOT as PROJECT_ROOT

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial
from hashlib import file_digest, sha256
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import traceback
from types import SimpleNamespace

import numpy as np

from regimemoe.environments.dynamic import dynamic_strategic as d
from experiments.stationary import evaluate_strategic_router_phase4b as trace
from regimemoe.routing.static import strategic_router_phase4b as c
from regimemoe.training.legacy import train_regime_moe_market_v6 as v6


ROOT = PROJECT_ROOT
REPO = ROOT.parent
RUNS = ROOT / "regime_market_runs"
SCHEMA = "dynamic_strategic_phase1_validation_v1"
SEED_SCHEMA = "dynamic_strategic_phase1_seeds_v1"
TRACE_SCHEMA_RETRY = "attempt_trace_schema_v2"
SMOKE_CAPACITY = 16
NEW_FILES = tuple(source_path(name).relative_to(ROOT).as_posix() for name in (
    'dynamic_strategic.py', 'evaluate_dynamic_strategic.py', 'regimemoe/common/paths.py',
    'tests/test_dynamic_strategic.py', 'tests/test_dynamic_strategic_native.py'))
NATIVE_FILES = ("simulation/agents.py", "simulation/market_gym.py", "config/config.py",
                "limit_order_book/limit_order_book.py", "rl_files/MOE.py", "rl_files/actor_critic.py")
RECEIPT_PINS = {
    "strategic20_five_policy_10k_v1": "d50f414f628d34d42870194f193ccc90cfe928c7392b505444aba26ef7f75543",
    "strategic20_temporal_router_isolated_v1": "c000ce2ae098a4363fc9776d5eb81dd302438746eefeffcb490631799c53c626",
    "strategic60_hybrid_vs_static_10k_v1": "b0a2318b8f1d79bdee9524a9c3b39f4f2931ed8a3409d3e9c93f64d81ab429a3",
    "strategic60_gfa_10k_v1": "0cab10e3b9e3b28f180b3fb6f405500e2550eeb7b9f25d0dd8a8a7c72603edf3",
}
POLICIES = ("G", "F", "A", "Static-Old", "Hybrid-Temporal")
PRIORITIES = {"initial_agent": -2, "observation_agent": -1, "rl_agent": 0, "noise_agent": 1, d.STRATEGIC_ID: 2}
FIXED_CASES = {"one": (75,), "two": (45, 90), "three": (30, 66, 102),
               "late": (120,), "off_grid": (76,), "no_switch": ()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(reference, candidate, context):
    difference = c.first_difference(reference, candidate)
    if difference is not None:
        raise ValueError(f"{context}. First difference: {difference}")


def array_record(value):
    return dict(dtype=value.dtype.str, shape=list(value.shape), bytes_hex=value.tobytes().hex())


def array_from_record(record):
    return np.frombuffer(bytes.fromhex(record["bytes_hex"]), dtype=record["dtype"]).reshape(record["shape"]).copy()


def resting(lob):
    return {str(i): trace.order_copy(lob.order_map[i])
            for i in sorted(lob.order_map_by_agent[d.STRATEGIC_ID])}


def verify_carryover(before, after, fills):
    """Every pre-switch order must remain as submitted, less actual passive fills."""
    consumed = {}
    for fill in fills:
        key = str(fill["order"]["order_id"])
        require(key in before and fill["filled_volume"] > 0, "Unknown resting order in native self-match.")
        consumed[key] = consumed.get(key, 0) + fill["filled_volume"]
    for key, order in before.items():
        residual = order["volume"] - consumed.get(key, 0)
        require(residual >= 0, "Native fill exceeds the prior resting order.")
        if residual == 0:
            require(key not in after, "Fully matched resting order remains in the book.")
        else:
            exact(dict(order, volume=residual), after.get(key), f"Resting order {key} changed outside native matching")


class EventRecorder:
    """Per-instance validation probes. Call the native generator and LOB exactly once."""
    def __init__(self, env):
        self.events = []
        self.lob = None
        for agent in env.agents.values():
            agent.generate_order = partial(self.generate, agent, agent.generate_order)

    def generate(self, agent, original, *, lob, time, **kwargs):
        if self.lob is None:
            self.lob = lob
            lob.process_order_list = partial(self.process, lob.process_order_list, lob)
        require(self.lob is lob, "A traced environment must only be reset once.")
        row = dict(time=float(time), agent=agent.agent_id, priority=agent.priority)
        self.events.append(row)
        if agent.agent_id != d.STRATEGIC_ID:
            return original(lob=lob, time=time, **kwargs)

        rng_before = agent.rng.bit_generator.state
        direction_before = trace.canonical_native_direction(agent.direction)
        quotes = {side: trace.canonical_snapshot(lob.get_best_price(side)) for side in ("bid", "ask")}
        orders = original(lob=lob, time=time, **kwargs)
        direction = trace.canonical_native_direction(agent.direction)
        exact(rng_before, agent.rng.bit_generator.state, f"Unexpected strategic RNG consumption at {time}")
        require(orders is not None and len(orders) == 2, f"Unexpected strategic batch at {time}.")
        market, limit = map(trace.order_copy, orders)
        expected = ("ask", "bid", quotes["ask"] - 1) if direction == "buy" else ("bid", "ask", quotes["bid"] + 1)
        require((market["type"], market["side"], market["volume"],
                 limit["type"], limit["side"], limit["volume"], limit["price"])
                == ("market", expected[0], 1, "limit", expected[1], 2, expected[2])
                and all(order["agent_id"] == agent.agent_id and order["time"] == time for order in (market, limit)),
                f"Wrong native strategic order sides, volumes or price at {time}.")
        row.update(direction_before=direction_before, direction=direction, strategic_orders=[market, limit])
        return orders

    def process(self, original, lob, orders):
        event = self.events[-1]
        switched = "direction" in event and event["direction_before"] != event["direction"]
        before = resting(lob) if switched else None
        order_cursor = len(lob.data.orders)
        messages = original(orders)
        applied = [trace.order_copy(order) for order in lob.data.orders[order_cursor:]]
        event.update(applied_order_count=len(applied), applied_orders_sha256=c.fingerprint(applied))
        if switched:
            require(len(messages) == 2 and [msg.type for msg in messages] == ["market", "limit"],
                    f"Strategic transition at {event['time']} did not process the native two-order batch.")
            market, limit = messages
            fills = [dict(order=trace.order_copy(fill.order), filled_volume=trace.canonical_snapshot(fill.filled_volume),
                          partial_fill=bool(fill.partial_fill))
                     for fill in market.passive_fills.get(d.STRATEGIC_ID, ())]
            after = resting(lob)
            verify_carryover(before, after, fills)
            event.update(resting_before=before, resting_after=after, native_self_matches=fills,
                         market_filled_volume=float(market.filled_volume),
                         new_limit_order=trace.order_copy(lob.order_map[limit.order_id]))
        return messages

    def drain(self):
        events, self.events = self.events, []
        return events


@lru_cache(maxsize=1)
def backend():
    return v6.load_backend(ROOT)


def settings(lots):
    return SimpleNamespace(num_lots=lots, terminal_time=d.HORIZON, time_delta=d.DECISION_INTERVAL, drop_feature=None)


def native_config_identity():
    from rl_files.MOE import CONFIG_NAMES
    from simulation import market_gym

    result = {}
    for name in CONFIG_NAMES:
        config = getattr(market_gym, name)
        contents = {k: v.bit_generator.state if isinstance(v, np.random.Generator) else v for k, v in config.items()}
        result[name] = (id(config), c.fingerprint(trace.canonical_snapshot(contents)))
    return result


@dataclass(frozen=True)
class Frame:
    observation: np.ndarray
    info: dict
    snapshot: dict
    events: list
    transitions: list


class EpisodeWorker:
    def __init__(self, lots, plan, factory, record_events):
        baseline = native_config_identity()
        if factory == "original":
            require(not plan.effective_times, "The stationary reference cannot execute a dynamic plan.")
            env = backend().environment(settings(lots), "strategic", plan.seed, plan.config.initial_direction)
        else:
            require(factory == "factory", "Unknown environment factory.")
            env = d.make_dynamic_strategic_market(lots, plan)
        self.env, self.lots = env, lots
        self.agent = env.agents[d.STRATEGIC_ID]
        expected_type = d.DynamicStrategicAgent if plan.effective_times else d.StrategicAgent
        require(type(self.agent) is expected_type and native_config_identity() == baseline,
                "Unexpected StrategicAgent replacement or global native configuration mutation.")
        backend().verify_environment(env, settings(lots), "strategic", plan.config.initial_direction)
        require({key: a.priority for key, a in env.agents.items()} == PRIORITIES and not env.transform_action,
                "Native event priority or action contract changed.")
        self.recorder = EventRecorder(env) if record_events else None
        self.cursor = 0

    def frame(self, observation, info):
        require(observation.shape == (d.LOTS[self.lots],) and observation.dtype == np.dtype("float32")
                and np.isfinite(observation).all(), "Native observation dimensions/dtype or values changed.")
        snapshot = trace.native_snapshot(self.env, self.cursor)
        self.cursor = snapshot["native_order_count"]
        return Frame(np.array(observation, copy=True), dict(trace.canonical_snapshot(info),
                     native_direction=trace.canonical_native_direction(self.agent.direction)),
                     snapshot, self.recorder.drain() if self.recorder else [],
                     [asdict(item) for item in getattr(self.agent, "transitions", ())])

    def reset(self):
        obs, info = self.env.reset()
        require(info["time"] == 0 and info["volume"] == self.lots and info["reward"] == 0,
                "Unexpected native reset state.")
        return self.frame(obs, info)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        require(not truncated and math.isfinite(reward) and bool(info["terminated"]) == bool(done),
                "Unexpected native truncation, termination or reward.")
        return self.frame(obs, info), float(reward), bool(done)

    def close(self):
        self.env.close()


def native_worker(connection):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    slots = {}
    context = None
    try:
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            rows = []
            if command == "start":
                for _, episode in slots.values():
                    episode.close()
                slots.clear()
                for slot, market, job in payload:
                    context = (job.key, job.plan.seed, "reset")
                    require(market == "strategic", "Unexpected native market.")
                    worker = EpisodeWorker(job.lots, job.plan, job.factory, job.record_events)
                    slots[slot] = (job, worker)
                    rows.append((slot, worker.reset()))
            elif command == "step":
                for slot, action in payload:
                    job, worker = slots[slot]
                    context = (job.key, job.plan.seed, "step")
                    frame, reward, done = worker.step(action)
                    rows.append((slot, frame, reward, done))
                    if done:
                        worker.close()
                        del slots[slot]
            else:
                raise ValueError("Unknown dynamic worker command.")
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=f"Native job {context}\n{traceback.format_exc()}"))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        for _, episode in slots.values():
            episode.close()
        connection.close()


class NativePool(v6.CpuMarketPool):
    def __init__(self, workers):
        require(workers in (1, 8), "Phase 1 permits one or eight native workers.")
        self.connections, self.processes = [], []
        self.allowed_market = "strategic"
        context = mp.get_context("spawn")
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=native_worker, args=(child,), daemon=True)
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

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FrozenPolicies:
    """Reuse each inventory's existing strict loaders and episode router."""
    def __init__(self, device, receipts):
        import torch
        from experiments.stationary import evaluate_hybrid_temporal60 as hybrid60
        from experiments.stationary.evaluate_strategic60_hybrid_vs_static_10k import frozen_inputs
        from experiments.classification import run_temporal_router20 as run20
        from regimemoe.routing.static import strategic60_selector_common as c60
        from regimemoe.routing.temporal import temporal_router20 as t20
        from regimemoe.routing.temporal import temporal_router60 as t60

        require(device == "cuda" and torch.cuda.is_available(),
                "Frozen Strategic20 parity requires its original deterministic CUDA path.")
        self.t20, self.t60, self.hybrid60, self.c60 = t20, t60, hybrid60, c60
        self.g20 = t20.FrozenExperts20(device)
        self.old20, self.ledger20, static20 = run20.load_static_reference()
        cfg20 = c.read_sealed(run20.TRAIN / "config.json")
        blocks20 = c.read_sealed(run20.TRAIN / "seed_manifest.json")["seed_blocks"]
        self.temporal20, temporal20 = run20.load_temporal(cfg20, blocks20)
        owner20 = RUNS / "strategic20_five_policy_10k_v1"
        published20 = c.read_sealed(owner20 / "input_identity.json")
        cfg_reference20 = c.read_sealed(owner20 / "config.json")
        verify_recorded_files(cfg_reference20['source_sha256'], stable_sha)
        published_static = published20['static']
        # Checkout file counts change after relocation. The sealed model,
        # artifact hashes and historical source records still must agree.
        comparable_static = dict(published_static, verified_checkout_files=static20['verified_checkout_files'])
        require(published20["temporal"] == temporal20 and comparable_static == static20
                and published20["experts"] == self.g20.identity and t20.CONFIRMATIONS == 2
                and cfg_reference20["confirmations"] == 2
                and cfg_reference20["thresholds"] == dict(t_A=0.20, t_F=0.60),
                "Strategic20 frozen policies differ from the published 10K inputs.")
        self.cfg60, self.temporal60 = hybrid60.load_phase1()
        self.g60, self.old60 = hybrid60.load_provider(device, self.cfg60)
        identity60 = frozen_inputs(self.cfg60)
        published60 = c.read_sealed(RUNS / "strategic60_hybrid_vs_static_10k_v1/config.json")
        require(published60["frozen_inputs"] == identity60 and hybrid60.CONFIRMATIONS == 2,
                "Strategic60 frozen policies differ from the published 10K inputs.")
        self.identity = dict(strategic20=dict(static=static20, temporal=temporal20, experts=self.g20.identity),
                             strategic60=identity60, reference_receipts=receipts, device=device,
                             gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                             numpy=np.__version__, confirmations=2, thresholds=dict(t_A=0.20, t_F=0.60))
        # Bind in-memory values as well as immutable artifact files.
        self.classifiers = (self.old20, self.temporal20, self.old60, self.temporal60)
        self.initial_classifiers = c.fingerprint([asdict(model) for model in self.classifiers])

    def guard(self):
        from experiments.classification.run_temporal_router60 import input_guard

        self.ledger20.unchanged()
        self.hybrid60.verify_phase1_pins()
        input_guard(self.cfg60, self.g60, frozen=True)
        model_sha = c.fingerprint([asdict(model) for model in self.classifiers])
        require(model_sha == self.initial_classifiers, "Frozen classifier/normalizer memory state changed.")
        return dict(strategic20=self.g20.guard(), strategic60=self.g60.guard(), classifier_state_sha256=model_sha)

    def route(self, lots, policy):
        if lots == 20:
            return self.t20.EpisodeRoute(f"{policy}20", self.old20, self.temporal20)
        if policy == "Hybrid-Temporal":
            return self.hybrid60.HybridEpisodeRouter(self.old60, self.temporal60)
        if policy == "Static-Old":
            return self.t60.EpisodeRouter(policy, frozen_old=self.old60)
        return self.t60.EpisodeRouter(f"{policy}60")

    def rng_identity(self, lots):
        if lots == 20:
            return self.g20.rng_identity()
        return self.c60.decision_rng_identity(self.g60)

    def action(self, lots, route, observation, selected):
        if lots == 20:
            return route.action(observation, self.g20.action)
        return self.g60.action(selected, observation)


def policy_step(policies, lots, route, frame):
    # The frame has diagnostic sidecars; the two policy calls get only causal observations.
    observation = frame.observation
    obs_before = array_record(observation)
    rng_before = policies.rng_identity(lots)
    decision = route.decide(observation)
    action = policies.action(lots, route, observation, decision["selected_expert"])
    require(policies.rng_identity(lots) == rng_before and array_record(observation) == obs_before,
            "Frozen route or expert inference consumed RNG or mutated the observation.")
    return decision, action



@dataclass(frozen=True)
class Job:
    key: str
    lots: int
    plan: d.SchedulePlan
    policy: str = "hold"
    factory: str = "factory"
    record_events: bool = True


def frame_record(frame):
    return dict(observation=array_record(frame.observation), info=frame.info, snapshot=frame.snapshot,
                events=frame.events, transitions=frame.transitions)


def rollout_batch(pool, policies, jobs):
    """Each job receives a fresh native environment and its own causal router state."""
    results, active, routes = {}, {}, {}
    require(len({job.key for job in jobs}) == len(jobs), "Duplicate native job key.")
    starts = pool.exchange("start", [(slot, "strategic", job) for slot, job in enumerate(jobs)])
    require([slot for slot, _ in starts] == list(range(len(jobs))), "Missing or duplicate native reset.")
    for slot, frame in starts:
        job = jobs[slot]
        require(not frame.transitions, "A transition occurred during native warm-up.")
        results[job.key] = dict(initial=frame_record(frame), steps=[])
        active[slot] = frame
        if job.policy in POLICIES:
            routes[slot] = policies.route(job.lots, job.policy)

    for index in range(d.HORIZON // d.DECISION_INTERVAL):
        if not active:
            break
        pending, actions = {}, []
        for slot, frame in active.items():
            job = jobs[slot]
            require(frame.info["time"] == index * d.DECISION_INTERVAL and frame.info["volume"] > 0,
                    f"Seed {job.plan.seed}, {job.key}: invalid pre-action time or inventory.")
            if slot in routes:
                decision, action = policy_step(policies, job.lots, routes[slot], frame)
            else:
                require(job.policy in ("hold", "sell_now"), "Unknown Phase 1 smoke policy.")
                decision, action = None, np.zeros(7, dtype=np.float32)
                action[-1 if job.policy == "hold" else 0] = 1
            require(action.shape == (7,) and action.dtype == np.dtype("float32") and np.isfinite(action).all()
                    and (action >= 0).all() and abs(float(action.sum()) - 1.) < 1e-6,
                    f"Seed {job.plan.seed}, {job.key}: invalid native allocation.")
            pending[slot] = dict(decision=decision, action=array_record(action), time_before=frame.info["time"],
                                 inventory_before=frame.info["volume"])
            actions.append((slot, action))
        replies = pool.exchange("step", actions)
        require([row[0] for row in replies] == sorted(pending), "Missing or duplicate native step.")
        for slot, frame, reward, done in replies:
            job = jobs[slot]
            result = results[job.key]
            result["steps"].append(dict(pending[slot], reward=reward, done=done, after=frame_record(frame)))
            if done:
                terminal = frame.info
                require(terminal["volume"] == 0 and math.isfinite(terminal["reward"])
                        and 0 <= terminal["passive_fill_rate"] <= 1
                        and abs(sum(step["reward"] for step in result["steps"]) - terminal["reward"]) < 1e-8,
                        f"Seed {job.plan.seed}, {job.key}: native terminal inventory/reward mismatch.")
                result["terminal"] = terminal
                del active[slot]
            else:
                active[slot] = frame
    require(not active, "One or more smoke trajectories exceeded the native decision horizon.")
    return results


def run_batches(pool, policies, jobs, label):
    result = {}
    for offset in range(0, len(jobs), 8):
        result.update(rollout_batch(pool, policies, jobs[offset:offset + 8]))
    require(len(result) == len(jobs), "Phase 1 job identity collision.")
    print(f"[phase1] {label}: {len(result)} complete native episodes", flush=True)
    return result


def timeline(result):
    """Group actual queue pops by their native reset/step call."""
    all_events = [dict(event, step=-1) for event in result["initial"]["events"]]
    for i, step in enumerate(result["steps"]):
        all_events.extend(dict(event, step=i) for event in step["after"]["events"])
    keys = [(row["time"], row["priority"], row["agent"]) for row in all_events]
    require(keys and keys == sorted(keys), "Actual native events did not follow queue priority order.")
    return all_events


def transition_evidence(job, result):
    events = timeline(result)
    strategic = [row for row in events if row["agent"] == d.STRATEGIC_ID]
    switches = [row for row in strategic if row["direction_before"] != row["direction"]]
    actual = result["steps"][-1]["after"]["transitions"]
    start = result["initial"]["info"]["native_direction"]
    terminal = result["terminal"]
    times = [row["time"] for row in strategic]
    require(times and times == list(range(-d.DECISION_INTERVAL, int(times[-1]) + 1, d.STRATEGIC_INTERVAL))
            and times[-1] + d.STRATEGIC_INTERVAL >= terminal["time"],
            f"Seed {job.plan.seed}, {job.key}: native StrategicAgent cadence changed.")
    expected_direction = start
    switch_records = []
    decisions = [step["time_before"] for step in result["steps"]]
    executed = []
    for requested, effective in zip(job.plan.requested_times, job.plan.effective_times):
        next_direction = "sell" if expected_direction == "buy" else "buy"
        event = next((row for row in switches if row["time"] == effective), None)
        if event is None:
            require(effective >= terminal["time"],
                    f"Seed {job.plan.seed}, {job.key}: missed precommitted event {effective}.")
            reason = "terminated_at_effective_time_before_strategic" if effective == terminal["time"] else "terminated_before_effective_time"
            switch_records.append(dict(requested_switch_time=requested, effective_strategic_event_time=effective,
                                       actual_transition_executed=False, direction_before=expected_direction,
                                       direction_after=next_direction, first_post_transition_decision_time=None,
                                       direction_basis="planned", censoring=reason))
        else:
            require((event["direction_before"], event["direction"]) == (expected_direction, next_direction)
                    and event["applied_order_count"] == 2 and "resting_before" in event,
                    f"Seed {job.plan.seed}, {job.key}: the scheduled native reversal did not reach the book.")
            at_time = [dict(agent=row["agent"], priority=row["priority"], step=row["step"])
                       for row in events if row["time"] == effective]
            if effective in decisions:
                agents = [row["agent"] for row in at_time]
                require(agents[:2] == ["observation_agent", "rl_agent"] and agents[-1] == d.STRATEGIC_ID
                        and event["step"] == decisions.index(effective),
                        f"Seed {job.plan.seed}, {job.key}: invalid same-time observation/event order at {effective}.")
            first_post = next((t for t in decisions if t > effective), None)
            next_event = next((row["time"] for row in switches if row["time"] > effective), None)
            expected = dict(requested_switch_time=requested, effective_strategic_event_time=effective,
                            direction_before=expected_direction, direction_after=next_direction)
            executed.append(expected)
            switch_records.append(dict(expected, actual_transition_executed=True,
                direction_basis="processed",
                first_post_transition_decision_time=first_post,
                superseded_before_next_decision=first_post is not None and next_event is not None and next_event < first_post,
                censoring="no_later_pre_action_decision" if first_post is None else None,
                queue_events_at_effective_time=at_time, actual_strategic_event=event))
        expected_direction = next_direction

    exact(executed, actual, f"Seed {job.plan.seed}, {job.key}: transition ledger differs from processed native orders")
    require(len(executed) == len(switches), f"Seed {job.plan.seed}, {job.key}: unscheduled reversal.")
    direction_at = start
    for row in strategic:
        require(row["direction_before"] == direction_at, f"Unexpected Strategic direction before event {row['time']}.")
        direction_at = row["direction"]
    require(terminal["native_direction"] == direction_at, "Unexpected terminal Strategic direction.")
    # Every policy observation is taken by ObservationAgent before matching-time RL/Noise/Strategic events.
    for step in result["steps"]:
        t = step["time_before"]
        observation = [row for row in events if row["time"] == t and row["agent"] == "observation_agent"]
        require(len(observation) == 1 and observation[0]["step"] == decisions.index(t) - 1,
                f"Seed {job.plan.seed}, {job.key}: pre-action observation was not returned at {t}.")
    if terminal["time"] == d.HORIZON:
        order_log = result["steps"][-1]["after"]["snapshot"]["execution_order_log"]
        require(any(row["type"] == "market" and row["side"] == "bid"
                    and row["time"] == d.HORIZON and row["volume"] > 0 for row in order_log),
                f"Seed {job.plan.seed}, {job.key}: missing native terminal SELL liquidation.")
    return switch_records


def without_events(result):
    def bare(frame):
        # The uninstrumented worker keeps the events key with an empty list.
        # Preserve that envelope and compare every non-probe field exactly.
        return dict(frame, events=[])

    return dict(initial=bare(result["initial"]), terminal=result["terminal"],
                steps=[dict(step, after=bare(step["after"])) for step in result["steps"]])


def initial_routes_exact(static, hybrid, context):
    fields = ("probability_buy", "routing_probability_buy", "classifier_expert", "selected_expert", "features")
    for key in fields:
        exact(static["steps"][0]["decision"][key], hybrid["steps"][0]["decision"][key], f"{context} at t=0 ({key})")
    exact(static["steps"][0]["action"], hybrid["steps"][0]["action"], f"{context} at t=0 (action bytes)")
    route = hybrid["steps"][0]["decision"]
    require(route["pending_count"] == 0 and route["pending_expert"] is None,
            f"{context}: t=0 counted as a hysteresis confirmation.")


def metadata_isolation(policies, job, result):
    routes = [policies.route(job.lots, job.policy), policies.route(job.lots, job.policy)]
    before = result["initial"]
    for index, step in enumerate(result["steps"]):
        obs = array_from_record(before["observation"])
        frame = Frame(obs, before["info"], before["snapshot"], before["events"], before["transitions"])
        mutated = Frame(obs, dict(frame.info, native_direction="sell" if frame.info["native_direction"] == "buy" else "buy",
                                  reward=123.456, diagnostic_future_schedule=[3, 6]),
                        {"diagnostic": "changed"}, [], [{"diagnostic": "changed"}])
        original, changed = (policy_step(policies, job.lots, router, sidecar)
                             for router, sidecar in zip(routes, (frame, mutated)))
        exact(step["decision"], original[0], f"{job.key} decision {index} metadata-control replay")
        exact(step["action"], array_record(original[1]), f"{job.key} action {index} metadata-control replay")
        exact(original[0], changed[0], f"{job.key} decision {index} ground-truth sidecar mutation")
        exact(array_record(original[1]), array_record(changed[1]), f"{job.key} action {index} ground-truth sidecar mutation")
        before = step["after"]
    return len(result["steps"])


def direction_seeds(pool, seeds):
    jobs = [Job(f"reset_{seed}", 20, d.materialize_schedule(seed), factory="original", record_events=False)
            for seed in seeds]
    rows = pool.exchange("start", [(i, "strategic", job) for i, job in enumerate(jobs)])
    require([slot for slot, _ in rows] == list(range(len(jobs))), "Incomplete smoke direction discovery.")
    exposures = {str(jobs[i].plan.seed): row.info["native_direction"] for i, row in rows}
    representatives = {}
    for seed, label in exposures.items():
        representatives.setdefault(label, int(seed))
    require(set(representatives) == set(d.DIRECTIONS), "Registered smoke seeds lack natural BUY/SELL coverage.")
    return exposures, representatives


def stationary_gate(pool, policies, representatives):
    variants = dict(original=d.RegimeConfig(), stationary=d.RegimeConfig(),
                    fixed_empty=d.RegimeConfig(mode="fixed"),
                    random_zero=d.RegimeConfig(mode="seeded_random"))
    cases = ("hold", "sell_now", "Static-Old", "Hybrid-Temporal")
    jobs = [Job(f"{lots}/{direction}/{policy}/{variant}", lots, d.materialize_schedule(seed, config),
                policy, "original" if variant == "original" else "factory")
            for lots in d.LOTS for direction, seed in representatives.items() for policy in cases
            for variant, config in variants.items()]
    runs = run_batches(pool, policies, jobs, "no-switch parity")
    untraced = [Job(job.key, job.lots, job.plan, job.policy, "original", False) for job in jobs
                if job.factory == "original" and job.policy in ("hold", "sell_now")]
    bare = run_batches(pool, policies, untraced, "instrumentation neutrality")
    rows = []
    for job in jobs:
        root = job.key.rsplit("/", 1)[0]
        baseline = runs[root + "/original"]
        result = runs[job.key]
        context = f"Seed {job.plan.seed}, {job.key}"
        exact(baseline, result, context)
        require(result["initial"]["info"]["native_direction"] == job.key.split("/")[1],
                f"{context}: native direction mismatch.")
        require(not transition_evidence(job, result), f"{context}: stationary switch.")
        if job.key in bare:
            exact(without_events(result), bare[job.key], context + " traced/untraced parity")
        terminal = result["terminal"]
        if job.policy in ("hold", "sell_now"):
            require(terminal["time"] == (d.HORIZON if job.policy == "hold" else 0),
                    f"{context}: did not exercise the intended native termination case.")
        rows.append(dict(case=job.key, seed=job.plan.seed, lots=job.lots, policy=job.policy,
                         decisions=len(result["steps"]), terminal=terminal, trace_sha256=c.fingerprint(result)))
    for lots in d.LOTS:
        for direction in representatives:
            for variant in variants:
                initial_routes_exact(runs[f"{lots}/{direction}/Static-Old/{variant}"],
                                     runs[f"{lots}/{direction}/Hybrid-Temporal/{variant}"], f"{lots}/{direction}/{variant}")
    baseline_jobs = [job for job in jobs if job.factory == "original" and job.policy in ("hold", "Hybrid-Temporal")]
    return dict(status="PASS", equality="exact", cases=rows, native_episodes=len(jobs) + len(bare),
                uninstrumented_control_episodes=len(bare)), baseline_jobs, {
                    job.key: runs[job.key] for job in baseline_jobs}


def dynamic_jobs(representatives):
    cases = {name: d.RegimeConfig(mode="fixed", switch_times_seconds=times) for name, times in FIXED_CASES.items()}
    cases.update({f"random_{k}": d.RegimeConfig(mode="seeded_random", num_switches=k) for k in (1, 2, 3)})
    jobs = []
    for lots in d.LOTS:
        for direction, seed in representatives.items():
            plans = {name: d.materialize_schedule(seed, config) for name, config in cases.items()}
            jobs.extend(Job(f"{lots}/{direction}/{name}/hold", lots, plan) for name, plan in plans.items())
            jobs.append(Job(f"{lots}/{direction}/one/sell_now", lots, plans["one"], "sell_now"))
            jobs.extend(Job(f"{lots}/{direction}/three/{policy}", lots, plans["three"], policy) for policy in POLICIES)
    return jobs


def validate_smoke(jobs, runs, policies, stationary):
    summaries, ordering, plans = [], {}, {}
    carried_by_lots = {lots: 0 for lots in d.LOTS}
    metadata_decisions = 0
    for job in jobs:
        result = runs[job.key]
        lots, label, scenario, policy = job.key.split("/")
        context = f"Seed {job.plan.seed}, {job.key}"
        stationary_key = f"{lots}/{label}/hold/original"
        exact(stationary[stationary_key]["initial"], result["initial"], context + " warm-up")
        records = transition_evidence(job, result)
        actual = sum(row["actual_transition_executed"] for row in records)
        for row in records:
            if row["actual_transition_executed"]:
                event = row["actual_strategic_event"]
                carried_by_lots[job.lots] += len(set(event["resting_before"]) & set(event["resting_after"]))
        if policy == "hold":
            require(actual == len(job.plan.effective_times), f"{context}: expected all scheduled reversals to execute.")
            require(result["terminal"]["time"] == d.HORIZON, f"{context}: missing terminal liquidation.")
            if job.plan.effective_times:
                prefix = sum(step["after"]["info"]["time"] <= job.plan.effective_times[0] for step in result["steps"])
                exact(stationary[stationary_key]["steps"][:prefix], result["steps"][:prefix],
                      context + " pre-switch native trajectory (including the same-time observation)")
        if policy == "sell_now":
            require(actual == 0 and result["terminal"]["time"] == 0, f"{context}: failed early completion/censoring.")
        if scenario in ("one", "off_grid") and policy == "hold":
            require(records[0]["first_post_transition_decision_time"] == 90,
                    f"{context}: unexpected first causal post-switch observation.")
        if policy == "Hybrid-Temporal":
            static = runs[f"{lots}/{label}/{scenario}/Static-Old"]
            initial_routes_exact(static, result, context)
        if policy in ("Static-Old", "Hybrid-Temporal"):
            metadata_decisions += metadata_isolation(policies, job, result)
        plan = job.plan.record()
        manifest_key = f"{job.plan.seed}/{scenario}"
        plans.setdefault(manifest_key, plan)
        exact(plans[manifest_key], plan, context + " precommitted schedule across lots/policies")
        ordering[job.key] = records
        summaries.append(dict(job=job.key, seed=job.plan.seed, lots=job.lots, scenario=scenario, policy=policy,
            schedule_sha256=plan["sha256"], initial_direction=label, terminal=result["terminal"],
            actual_transitions=actual, requested_transitions=len(records),
            initial_observation=result["initial"]["observation"], trace_sha256=c.fingerprint(result),
            steps=[dict(time_before=row["time_before"], inventory_before=row["inventory_before"],
                        direction_before=(result["initial"] if i == 0 else result["steps"][i - 1]["after"])["info"]["native_direction"],
                        decision=row["decision"], action=row["action"], reward=row["reward"], done=row["done"],
                        info_after=row["after"]["info"])
                   for i, row in enumerate(result["steps"])]))
    require(metadata_decisions >= 4, "Frozen Hybrid sidecar-mutation coverage is incomplete.")
    require(all(carried_by_lots.values()), "Smoke did not observe prior Strategic orders surviving a switch in both inventories.")
    return summaries, ordering, plans, metadata_decisions



def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stable_sha(path):
    before = path.stat()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino),
            f"File changed during hashing: {path}")
    return digest


def workspace_paths(owner):
    files, directories, links = [], [], {}

    def raise_walk_error(error):
        raise error

    for root, dirs, names in os.walk(REPO, onerror=raise_walk_error):
        folder = Path(root)
        for name in list(dirs):
            path = folder / name
            relative = path.relative_to(REPO).as_posix()
            if path == owner:
                dirs.remove(name)
            elif path.is_symlink():
                links[relative] = os.readlink(path)
                dirs.remove(name)
            else:
                directories.append(relative)
        for name in names:
            path = folder / name
            relative = path.relative_to(REPO).as_posix()
            if path.is_symlink():
                links[relative] = os.readlink(path)
            else:
                files.append(relative)
    return sorted(files), sorted(directories), links


def workspace_snapshot(owner):
    started = utc_now()
    files, directories, links = workspace_paths(owner)
    with ThreadPoolExecutor(max_workers=8) as executor:
        digests = dict(zip(files, executor.map(stable_sha, (REPO / name for name in files))))
    return dict(schema="workspace_sha256_v1", algorithm="SHA-256", root=str(REPO), started=started,
                finished=utc_now(), files=digests, directories=directories, links=links)


def guard_workspace(before, new_sources, owner):
    files, directories, links = workspace_paths(owner)
    expected = dict(before["files"])
    for name, digest in new_sources.items():
        key = (ROOT / name).relative_to(REPO).as_posix()
        require(expected.setdefault(key, digest) == digest, f"Source differs from initial inventory: {key}")
    for label, actual, prior in (("file", set(files), set(expected)),
                                 ("directory", set(directories), set(before["directories"])),
                                 ("link", set(links), set(before["links"]))):
        difference = sorted(actual ^ prior)
        require(not difference, f"Protected workspace {label} paths changed: {difference[:8]}")
    exact(before["links"], links, "Protected symlink targets changed")

    def verify(name):
        require(stable_sha(REPO / name) == expected[name], f"Protected file SHA-256 changed: {REPO / name}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(verify, files):
            pass
    return dict(status="PASS", scope=str(REPO), includes_git_metadata=True, files_before=len(before["files"]),
                directories_before=len(before["directories"]), modified=[], removed=[], unexpected_files=[],
                allowed_sources=new_sources, verified_at=utc_now())


@contextmanager
def allocation_locks():
    import fcntl

    with ExitStack() as stack:
        for name in (".phase3_r2_allocation.lock", ".phase4b_seed_allocation.lock", ".strategic60_selector_allocation.lock"):
            lock = stack.enter_context((RUNS / name).open("rb"))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verified_seeds(owner, baseline):
    provenance = c.read_json(owner / "seed_provenance.json")
    manifest = c.read_json(owner / "seed_manifest.json")
    block = manifest["seed_blocks"]["phase1_smoke"]
    start = block["start"]
    candidate = provenance["candidates"]["phase1_smoke"]
    require(type(start) is int and 0 <= start <= 2**32 - SMOKE_CAPACITY
            and set(manifest["seed_blocks"]) == {"phase1_smoke"}
            and block == dict(start=start, capacity=SMOKE_CAPACITY, count=SMOKE_CAPACITY,
                              seeds=list(range(start, start + SMOKE_CAPACITY))),
            "Incorrect Phase 1 seed block or an unexpected executable seed role.")
    require(manifest["schema"] == SEED_SCHEMA and manifest["owner"] == owner.name
            and provenance["audit_schema"] == "specialist_seed_preflight_v2"
            and provenance["roots"] == [str(REPO)] and set(provenance["candidates"]) == {"phase1_smoke"}
            and manifest["global_history"] == provenance["global_history"] == "unverified"
            and candidate == dict(seed_start=start, seed_end=start + SMOKE_CAPACITY - 1, capacity=SMOKE_CAPACITY,
                                  overlaps=[], local_status="no_local_collision_found")
            and manifest["local_status"] == candidate["local_status"], "Seed audit scope, collision or provenance mismatch.")
    expected_excluded = {str(owner), *(str(ROOT / name) for name in NEW_FILES)}
    require(set(provenance["excluded"]) == expected_excluded, "Unexpected seed audit exclusions.")
    audited = {}
    for item in provenance["inventory"]:
        name = Path(item["path"]).relative_to(REPO).as_posix()
        require(name not in audited and baseline["files"].get(name) == item["sha256"], f"Seed-audited file changed: {name}")
        audited[name] = item["sha256"]
    expected_audited = {name for name in baseline["files"] if not
                        set(Path(name).parts).intersection((".git", "__pycache__", ".venv", "node_modules"))
                        and str(REPO / name) not in expected_excluded}
    require(set(audited) == expected_audited, "Missing or unexpected files in the seed audit scope.")
    return manifest, provenance


def prepare_owner(owner, start):
    from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history

    require(not owner.exists() and not owner.is_symlink(), f"Destination already exists: {owner}")
    require(type(start) is int and 0 <= start <= 2**32 - SMOKE_CAPACITY, "Invalid smoke seed start.")
    with allocation_locks():
        baseline = workspace_snapshot(owner)
        blocks = {"phase1_smoke": dict(start=start, capacity=SMOKE_CAPACITY)}
        excluded = [owner, *(ROOT / name for name in NEW_FILES)]
        audit = audit_seed_history([REPO], blocks, exclude=excluded)
        require(not audit["candidates"]["phase1_smoke"]["overlaps"],
                f"Phase 1 smoke block overlaps local seed evidence: {audit['candidates']['phase1_smoke']['overlaps']}")
        for item in audit["inventory"]:
            name = Path(item["path"]).relative_to(REPO).as_posix()
            require(baseline["files"].get(name) == item["sha256"], f"Seed-audited file changed: {name}")
        owner.mkdir()
        c.write_json(owner / "workspace_inventory_before.json", baseline)
        c.write_json(owner / "seed_provenance.json", audit)
        c.write_json(owner / "seed_manifest.json", dict(schema=SEED_SCHEMA, owner=owner.name,
            global_history="unverified", local_status="no_local_collision_found",
            seed_blocks={"phase1_smoke": dict(**blocks["phase1_smoke"], count=SMOKE_CAPACITY,
                                            seeds=list(range(start, start + SMOKE_CAPACITY)))}))
    print(f"[preflight] Reserved only {SMOKE_CAPACITY} local smoke seeds at {start}; global_history=unverified.", flush=True)


def source_identity():
    # Record the checkout for provenance. Only the actual input/code
    # bytes are required to stay stable through a validation run.
    head = v6.load_backend(ROOT).runtime_metadata()['git_commit']
    native = {name: dict(file_sha256=stable_sha(ROOT / name)) for name in NATIVE_FILES}
    return dict(head=head, native_sources=native,
                initial_book_sha256=stable_sha(ROOT / "initial_shape/noise_flow_65.npz"),
                new_sources={name: stable_sha(ROOT / name) for name in NEW_FILES})


def verify_references():
    verified = {}
    for name, expected in RECEIPT_PINS.items():
        directory = RUNS / name
        path = directory / "complete.json"
        require(stable_sha(path) == expected, f"Historical completion receipt changed: {path}")
        receipt = c.read_sealed(path)
        for relative, digest in receipt["artifact_sha256"].items():
            artifact = c.inside(directory, relative)
            require(stable_sha(artifact) == digest, f"Historical benchmark artifact changed: {artifact}")
        verified[name] = dict(receipt_sha256=expected, artifacts=len(receipt["artifact_sha256"]))
    return verified


def render_report(config, parity, smoke, replay, integrity, model, provenance):
    blocks = config["seed_manifest"]["seed_blocks"]["phase1_smoke"]
    lines = [
        "# Kiểm định Phase 1 của Dynamic Strategic",
        "",
        "**GO về tương thích kỹ thuật.** Kết quả chỉ áp dụng cho các kiểm tra và smoke Phase 1.",
        "",
        f"- Commit được ghi nhận là `{config['git_head']}`.",
        f"- Dải seed smoke là {blocks['start']}–{blocks['start'] + blocks['capacity'] - 1}. "
        f"Audit đọc {len(provenance['inventory']):,} file, không phát hiện chồng lấn, "
        f"ghi nhận {len(provenance['coverage_gaps']):,} khoảng trống và giữ global_history=unverified.",
        f"- {parity['native_episodes']} episode stationary trên cả Strategic20 và Strategic60, gồm "
        f"{parity['uninstrumented_control_episodes']} đối chứng về tác động của quan sát chẩn đoán.",
        f"- {len(smoke)} episode smoke riêng, với {sum(row['actual_transitions'] for row in smoke)} transition "
        f"đã vào LOB trên {sum(row['requested_transitions'] for row in smoke)} transition theo lịch.",
        f"- {replay['native_episodes']} episode replay với 1 và 8 worker, đảo thứ tự batch/slot.",
        "- Expert được chọn là G280/F140/A260 cho Strategic20 và G320/F180/A300 cho Strategic60. "
        f"Đối chiếu expert, classifier và normalizer trước/sau đạt `{model['status']}`.",
        f"- SHA-256 của {integrity['files_before']:,} file có trước khi triển khai, gồm metadata Git, khớp bản kê.",
        "",
        "## Ngữ nghĩa đã kiểm tra",
        "",
        "- Switch 75 giây thực thi ở Strategic event 75. Observation cùng thời điểm đi trước RL action và Strategic event. "
        "Pre-action observation tiếp theo của episode còn sống là 90 giây.",
        "- Switch 76 giây thực thi ở event 78. Giữ các lệnh cũ trong sổ lệnh và đối chiếu volume còn lại với passive fills native.",
        "- Mỗi policy chạy trajectory riêng, với natural initial BUY/SELL, reward SELL và thanh lý cuối kỳ native.",
        "- Hybrid vẫn giữ lịch sử causal qua switch, chọn theo Static tại t=0 và yêu cầu hai đề xuất liên tiếp để đổi expert.",
        "- Lịch theo seed dùng PCG64 độc lập. Ground truth chỉ có trong log chẩn đoán.",
        "- Smoke chạy trajectory hoàn chỉnh trên hai seed đại diện BUY và SELL. "
        "Việc chọn seed chỉ dựa trên direction tại reset từ dải smoke đã audit.",
        "",
        "Smoke kiểm tra khả năng tương thích. Hiệu quả routing trên dynamic regimes cần một benchmark riêng.",
    ]
    if config["retry"]:
        lines.extend(["", "Attempt này chạy lại trên seed smoke đã đăng ký sau khi đồng nhất khóa `events` của "
                      "đối chứng không gắn probe. Receipt lỗi và source identity của attempt đầu được giữ nguyên."])
    return "\n".join(lines) + "\n"


def authorized_trace_retry(owner, source, manifest):
    failure = c.read_sealed(owner / "failure.json")
    marker = "traced/untraced parity. First difference: "
    expected = dict(path="$.initial", reference_keys=["info", "observation", "snapshot", "transitions"],
                    selector_keys=["events", "info", "observation", "snapshot", "transitions"])
    require(failure["status"] == "NO-GO" and failure["stage"] == "stationary_parity"
            and failure["error"].endswith(marker + str(expected)),
            "This retry applies only to the identified empty-events envelope mismatch.")
    old_config = c.read_sealed(owner / "config.json")
    old_source = c.read_sealed(owner / "source_identity.json")
    schedule_source = source_path('dynamic_strategic.py').relative_to(ROOT).as_posix()
    require(old_config["schema"] == SCHEMA and old_config["seed_manifest"] == manifest
            and old_config["workspace_inventory_before_sha256"] == stable_sha(owner / "workspace_inventory_before.json")
            and old_config["seed_provenance_sha256"] == stable_sha(owner / "seed_provenance.json")
            and old_source['native_sources'] == source['native_sources']
            and old_source['new_sources'].get(schedule_source) == source['new_sources'][schedule_source],
            "The failed attempt or its native inputs differ from the registered smoke run.")
    return dict(schema="dynamic_strategic_trace_schema_retry_v2", previous_failure=failure["error"],
                same_owner_seed_replay=True, seed_reuse_is_independent_sample=False,
                previous_files_sha256={p.name: stable_sha(p) for p in sorted(owner.iterdir()) if p.is_file()},
                previous_source_sha256=old_source["new_sources"], retry_source_sha256=source["new_sources"])


def run(owner, device, retry=False):
    prepared = {"workspace_inventory_before.json", "seed_provenance.json", "seed_manifest.json"}
    optional = {"unit_tests.log"}
    prior = {"config.json", "source_identity.json", "frozen_model_identity.json", "reset_exposures.json", "failure.json"}
    files = {path.name for path in owner.iterdir()}
    required = prepared | (prior if retry else set())
    require(required <= files <= required | optional,
            f"Prepared owner contains existing run artifacts or unknown files: {owner}")
    require(sys.dont_write_bytecode, "Run with PYTHONDONTWRITEBYTECODE=1 and python -B.")
    require(Path(os.environ.get("TMPDIR", "")).resolve() == owner, "Set TMPDIR to the Phase 1 owner.")
    baseline = c.read_json(owner / "workspace_inventory_before.json")
    require(baseline["schema"] == "workspace_sha256_v1" and baseline["algorithm"] in ("SHA-256", "sha256"),
            "Missing pre-implementation SHA-256 inventory.")
    manifest, provenance = verified_seeds(owner, baseline)
    source = source_identity()
    retry_record = authorized_trace_retry(owner, source, manifest) if retry else None
    print("[phase1] Verifying the pre-implementation inventory and sealed references", flush=True)
    guard_workspace(baseline, source["new_sources"], owner)
    references = verify_references()
    config = dict(schema=SCHEMA, git_head=source['head'], inventories=d.LOTS, horizon=d.HORIZON,
        decision_interval=d.DECISION_INTERVAL, strategic_interval=d.STRATEGIC_INTERVAL,
        execution_direction="sell", forced_direction=None, drop_feature=None, deterministic=True,
        device=device, workers=[1, 8], schedule_schema=d.SCHEDULE_SCHEMA, schedule_rng=d.SCHEDULE_RNG,
        fixed_cases=FIXED_CASES, random_switch_counts=[1, 2, 3], frozen_policies=POLICIES, seed_manifest=manifest,
        seed_provenance_sha256=stable_sha(owner / "seed_provenance.json"),
        workspace_inventory_before_sha256=stable_sha(owner / "workspace_inventory_before.json"),
        python=sys.version.split()[0], python_executable=sys.executable, retry=TRACE_SCHEMA_RETRY if retry else None,
        final_evaluation_seed_roles=[], scope="compatibility tests and bounded Phase 1 smoke only")
    output = owner / TRACE_SCHEMA_RETRY if retry else owner
    if retry:
        output.mkdir()
        c.write_json(output / "retry_provenance.json", retry_record, sealed=True)
    c.write_json(output / "config.json", config, sealed=True)
    c.write_json(output / "source_identity.json", source, sealed=True)
    stage = "frozen_inputs"
    try:
        policies = FrozenPolicies(device, references)
        frozen_before = policies.guard()
        if retry:
            exact(c.read_sealed(owner / "frozen_model_identity.json"), c.plain(policies.identity),
                  "Frozen policy inputs changed before retry")
        c.write_json(output / "frozen_model_identity.json", policies.identity, sealed=True)
        seeds = manifest["seed_blocks"]["phase1_smoke"]["seeds"]
        with NativePool(1) as pool:
            stage = "stationary_parity"
            exposures, representatives = direction_seeds(pool, seeds)
            reset_record = dict(exposures=exposures, representatives=representatives)
            if retry:
                exact(c.read_json(owner / "reset_exposures.json"), reset_record, "Native reset replay differs from first attempt")
            c.write_json(output / "reset_exposures.json", reset_record)
            parity, replay_jobs, stationary = stationary_gate(pool, policies, representatives)
            c.write_json(output / "stationary_parity.json", parity, sealed=True)
            print("[phase1] Exact no-switch parity passed for both inventories", flush=True)

            stage = "dynamic_smoke"
            jobs = dynamic_jobs(representatives)
            plans = {f"{job.plan.seed}/{job.key.split('/')[2]}": job.plan.record() for job in jobs}
            c.write_json(output / "schedule_manifest.json", plans, sealed=True)
            runs = run_batches(pool, policies, jobs, "dynamic smoke")
            smoke, ordering, verified_plans, metadata_decisions = validate_smoke(jobs, runs, policies, stationary)
            exact(plans, verified_plans, "Post-rollout schedule records differ from precommitted plans")
            c.write_json(output / "event_order_verification.json", dict(status="PASS", transitions=ordering), sealed=True)
            c.write_json(output / "dynamic_smoke_results.json", dict(status="PASS", episodes=smoke,
                metadata_mutation_verified_decisions=metadata_decisions), sealed=True)

        stage = "replay"
        with NativePool(8) as pool:
            rerun = run_batches(pool, policies, list(reversed(replay_jobs + jobs)), "8-worker reversed-order replay")
        for job in replay_jobs + jobs:
            exact((stationary if job.key in stationary else runs)[job.key], rerun[job.key],
                  f"Seed {job.plan.seed}, {job.key} replay (1 vs 8 workers, reversed slots/batches)")
        replay = dict(status="PASS", tolerance=0, workers=[1, 8], reversed_jobs=True, native_episodes=len(rerun),
                      trace_sha256={key: c.fingerprint(value) for key, value in rerun.items()})
        c.write_json(output / "replay_verification.json", replay, sealed=True)
        del rerun, runs, stationary

        stage = "frozen_and_workspace_integrity"
        frozen_after = policies.guard()
        exact(frozen_before, frozen_after, "Frozen weights, buffers, normalizers or classifier changed")
        final_source = source_identity()
        exact({k: v for k, v in source.items() if k != 'head'},
              {k: v for k, v in final_source.items() if k != 'head'}, 'Validation source changed')
        exact(references, verify_references(), "Historical benchmark changed during validation")
        model = dict(status="PASS", unchanged=True, before=frozen_before, after=frozen_after,
                     identity_sha256=stable_sha(output / "frozen_model_identity.json"))
        c.write_json(output / "frozen_model_verification.json", model, sealed=True)
        if retry:
            for name, digest in retry_record["previous_files_sha256"].items():
                require(stable_sha(owner / name) == digest, f"Previous Phase 1 receipt changed: {name}")
        integrity = guard_workspace(baseline, source["new_sources"], owner)
        c.write_json(output / "integrity_verification.json", integrity, sealed=True)
        c.write_new(output / "REPORT.md", render_report(config, parity, smoke, replay, integrity, model, provenance).encode())
        hashes = {path.name: stable_sha(path) for path in sorted(output.iterdir()) if path.is_file()}
        complete = dict(schema=SCHEMA, status="PASS", phase2_technical_go=True, phase2_run=False,
            stationary_episodes=parity["native_episodes"], dynamic_smoke_episodes=len(smoke),
            replay_episodes=replay["native_episodes"], reset_only_seeds=len(exposures),
            native_episodes=parity["native_episodes"] + len(smoke) + replay["native_episodes"],
            config_sha256=c.fingerprint(config), artifact_sha256=hashes, completed_at_utc=utc_now())
        c.write_json(output / "complete.json", complete, sealed=True)
        print(f"[phase1] Sealed {complete['native_episodes']} complete validation episodes in {output}", flush=True)
    except BaseException as exc:
        c.write_json(output / "failure.json", dict(status="NO-GO", stage=stage, error=str(exc),
                     traceback=traceback.format_exc(), recorded_at_utc=utc_now()), sealed=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-owner", action="store_true", help="Read-only seed audit and new owner registration.")
    mode.add_argument("--validate", action="store_true", help="Run only the bounded Phase 1 native validations.")
    parser.add_argument("--owner", type=Path, required=True)
    parser.add_argument("--smoke-seed-start", type=int)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--retry-trace-schema-v2", action="store_true",
                        help="Preserve the empty-events failure receipt and rerun its registered smoke seeds in a new attempt.")
    args = parser.parse_args()
    require(sys.dont_write_bytecode, "Run with PYTHONDONTWRITEBYTECODE=1 and python -B.")
    owner = args.owner.absolute()
    require(owner.resolve() == owner and owner.parent == RUNS
            and owner.name.startswith("dynamic_strategic_phase1_validation_"),
            "Choose a unique dynamic_strategic_phase1_validation_* owner directly under regime_market_runs.")
    if args.prepare_owner:
        require(args.smoke_seed_start is not None and not args.retry_trace_schema_v2,
                "Preparation requires --smoke-seed-start and no retry option.")
        source_identity()
        prepare_owner(owner, args.smoke_seed_start)
    else:
        require(args.smoke_seed_start is None, "Use only the registered smoke seed manifest.")
        with allocation_locks():
            run(owner, args.device, args.retry_trace_schema_v2)


if __name__ == "__main__":
    main()
