"""Native five-second Dynamic Strategic pilot using the sealed fifteen-second models."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from types import FunctionType, SimpleNamespace
from xml.etree import ElementTree

OWNER = Path(__file__).resolve().parent
ROOT = OWNER.parents[1]
REPO = ROOT.parent
REFERENCE = OWNER.parent / "dynamic_strategic_phase2a_pilot_v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(REFERENCE))

import numpy as np
import evaluate_dynamic_strategic as phase1
from preflight_pilot import MATCHED_PER_CELL, PILOT_CELLS, verify_parent
import analyze_dynamic_strategic_5s as analysis

c, d, trace = phase1.c, phase1.d, phase1.trace
require, exact, stable_sha = phase1.require, phase1.exact, phase1.stable_sha
POLICIES = phase1.POLICIES
SCHEMA = "dynamic_strategic_phase2a_5s_pilot_v1"
PARENT_SHA = "73d4151ebe53476c16ea55c522329879e2f674e79b7424c2b9ae93e421a47668"
SEED_SHA = "4039075ff464eea1ac20dfc0e5fe2ae4e73bb35a9aa36c2f3ef2eb8635533fe5"
FILES = ("run_dynamic_strategic_5s.py", "analyze_dynamic_strategic_5s.py", "test_dynamic_strategic_5s.py")
DECISION_SECONDS = 5
MAX_DECISIONS = d.HORIZON // DECISION_SECONDS
WARMUP_SECONDS = d.DECISION_INTERVAL
WORKERS, BATCH_SEEDS = 8, 16
TOTAL = len(PILOT_CELLS) * MATCHED_PER_CELL * len(POLICIES)
REFLOG = ".git/logs/refs/remotes/origin/HEAD"
BACKGROUND = ("initial_agent", "noise_agent", d.STRATEGIC_ID)


def write(name, payload):
    c.write_json(OWNER / name, payload, sealed=True)


def verify_runtime_env(env, lots, plan):
    rl = env.agents["rl_agent"]
    obs = env.agents["observation_agent"]
    initial = env.agents["initial_agent"]
    strategic = env.agents[d.STRATEGIC_ID]
    require(env.execution_agent_id == "rl_agent" and not env.transform_action
            and rl.initial_volume == lots and rl.drop_feature is None
            and env.observation_space.shape == (d.LOTS[lots],)
            and env.observation_space.dtype == np.dtype("float32")
            and env.action_space.shape == (7,)
            and (rl.start_time, rl.time_delta, rl.terminal_time) == (0, DECISION_SECONDS, d.HORIZON)
            and (obs.start_time, obs.time_delta, obs.terminal_time) == (0, DECISION_SECONDS, 145)
            and (initial.initial_bid, initial.initial_ask) == (1000, 1001)
            and {key: agent.priority for key, agent in env.agents.items()} == phase1.PRIORITIES
            and all(env.agents[name].start_time == -WARMUP_SECONDS for name in BACKGROUND),
            "Experimental Strategic execution, warm-up, observation or event contract differs.")
    require(strategic.direction is None and plan.config.initial_direction is None
            and strategic.forced_direction is None
            and (strategic.time_delta, strategic.market_order_volume, strategic.limit_order_volume,
                 strategic.terminal_time) == (3, 1, 2, 150)
            and isinstance(strategic.rng, np.random.Generator)
            and strategic.rng is not env.agents["noise_agent"].np_random,
            "Experimental Strategic cadence, order sizes, horizon, direction or RNG differs.")


def make_market_5s(lots, plan):
    """Native five-second RL/observation clocks and the reference market warm-up."""
    require(type(plan) is d.SchedulePlan and plan.config.initial_direction is None and lots in d.LOTS,
            "Expected a materialized natural Strategic20/60 plan.")
    baseline = phase1.native_config_identity()
    settings = SimpleNamespace(num_lots=lots, terminal_time=d.HORIZON,
                               time_delta=DECISION_SECONDS, drop_feature=None)
    env = phase1.backend().environment(settings, "strategic", plan.seed)
    try:
        require(all(env.agents[name].start_time == -DECISION_SECONDS for name in BACKGROUND)
                and type(env.agents[d.STRATEGIC_ID]) is d.StrategicAgent,
                "Unexpected native factory warm-up or StrategicAgent type.")
        # Decouple market warm-up from the RL clock. Keeping the reference start
        # retains the native three-second grid, pre-action market state and flips.
        for name in BACKGROUND:
            env.agents[name].start_time = -WARMUP_SECONDS
        verify_runtime_env(env, lots, plan)
        original = env.agents[d.STRATEGIC_ID]
        if plan.effective_times:
            env.agents[d.STRATEGIC_ID] = d.DynamicStrategicAgent(original, plan)
        require(env.agents[d.STRATEGIC_ID].rng is original.rng
                and phase1.native_config_identity() == baseline,
                "Experimental construction replaced native RNG or changed global configuration.")
        return env
    except BaseException:
        env.close()
        raise


def native_window(log, timestamp, seconds):
    """Independently verify native lookbacks on returned observations without observing again."""
    first = bisect_left(log.time_stamps, timestamp - seconds)
    end = bisect_right(log.time_stamps, timestamp)
    require(first < end == len(log.time_stamps), "Observation window contains future or no native log rows.")

    def imbalance(buys, sells):
        buy, sell = np.sum(buys[first:end]), np.sum(sells[first:end])
        return (buy - sell) / (buy + sell) if buy + sell else 0.

    old_mid = (log.best_bid_prices[first] + log.best_ask_prices[first]) / 2
    mid = (log.best_bid_prices[-1] + log.best_ask_prices[-1]) / 2
    return np.array([imbalance(log.market_buy, log.market_sell),
                     imbalance(log.limit_buy, log.limit_sell),
                     imbalance(log.cancellation_limit_buy, log.cancellation_limit_sell),
                     (mid - old_mid) / 10], dtype=np.float32)


def book_identity(lob):
    return c.fingerprint(trace.canonical_snapshot(dict(
        orders={str(key): trace.order_copy(order) for key, order in lob.order_map.items()},
        by_agent={str(key): sorted(value) for key, value in lob.order_map_by_agent.items()},
        prices={side: {str(key): list(ids) for key, ids in lob.price_map[side].items()}
                for side in ("bid", "ask")},
        volumes={side: list(lob.price_volume_map[side].items()) for side in ("bid", "ask")},
        updates=lob.update_n)))


class Episode5(phase1.EpisodeWorker):
    def __init__(self, job, detailed):
        self.env, self.lots = make_market_5s(job.lots, job.plan), job.lots
        self.agent = self.env.agents[d.STRATEGIC_ID]
        self.recorder = phase1.EventRecorder(self.env) if job.record_events else None
        self.cursor = 0
        self.detailed = detailed

    def frame(self, observation, info):
        require(observation.shape == (d.LOTS[self.lots],) and observation.dtype == np.dtype("float32")
                and np.isfinite(observation).all()
                and observation[0] == np.float32(info["time"] / d.HORIZON)
                and observation[1] == np.float32(info["volume"] / self.lots),
                "Native observation values, dimensions, time or inventory differ.")
        log = self.env.lob.data
        window = native_window(log, info["time"], DECISION_SECONDS)
        exact(phase1.array_record(window), phase1.array_record(observation[-4:]),
              "Returned observation differs from the native five-second lookback")
        if self.detailed or info["time"] == 0 and self.cursor == 0:
            frame = super().frame(observation, info)
            if info["time"] == 0 and info["volume"] == self.lots:
                frame.snapshot["reference_15s_window_at_reset"] = phase1.array_record(
                    native_window(log, 0, WARMUP_SECONDS))
                frame.snapshot["physical_book_at_reset_sha256"] = book_identity(self.env.lob)
            return frame
        # Keep native event/order deltas and RNG for every pilot decision. The
        # exhaustive LOB and queue snapshots are used in the exact smoke replay.
        orders = log.orders
        execution_orders = [trace.order_copy(row) for row in orders[self.cursor:]
                            if row.agent_id == self.env.execution_agent_id]
        self.cursor = len(orders)
        rng = {name: agent.bit_generator.state for name, agent in {
            "noise": self.env.agents["noise_agent"].np_random, "strategic": self.agent.rng}.items()}
        snapshot = dict(execution_order_log=execution_orders, native_order_count=len(orders),
                        rng_sha256=c.fingerprint(rng), queue_sha256=c.fingerprint(trace.canonical_snapshot(
                            list(self.env.pq.queue))))
        return phase1.Frame(np.array(observation, copy=True),
                            dict(trace.canonical_snapshot(info),
                                 native_direction=trace.canonical_native_direction(self.agent.direction)),
                            snapshot, self.recorder.drain() if self.recorder else [],
                            [asdict(item) for item in getattr(self.agent, "transitions", ())])


def worker(connection, detailed):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    active = {}
    context = None
    try:
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            rows = []
            if command == "start":
                require(not active, "A five-second worker still owns an incomplete trajectory.")
                for slot, market, job in payload:
                    context = (job.key, job.plan.seed, "reset")
                    require(market == "strategic" and slot not in active, "Invalid five-second native slot.")
                    active[slot] = job, Episode5(job, detailed)
                    rows.append((slot, active[slot][1].reset()))
            elif command == "step":
                for slot, action in payload:
                    job, episode = active[slot]
                    context = (job.key, job.plan.seed, "step")
                    frame, reward, done = episode.step(action)
                    rows.append((slot, frame, reward, done))
                    if done:
                        episode.close()
                        del active[slot]
            else:
                raise ValueError(f"Unknown worker command: {command}")
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=f"Five-second job {context}\n{traceback.format_exc()}"))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        for _, episode in active.values():
            episode.close()
        connection.close()


class Pool5(phase1.NativePool):
    def __init__(self, workers, *, detailed=False):
        require(workers in (1, WORKERS), "Only one or eight native workers are supported.")
        self.connections, self.processes = [], []
        self.allowed_market = "strategic"
        self.completed = 0
        context = mp.get_context("spawn")
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=worker, args=(child, detailed), daemon=True)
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

    def exchange(self, command, entries):
        rows = super().exchange(command, entries)
        if command == "step":
            self.completed += sum(done for _, _, _, done in rows)
        return rows


def five_second_history(base):
    """Bind just the episode-clock guard in a private method namespace."""
    original = base.observe
    names = original.__globals__
    require(names["N_DECISIONS"] == d.HORIZON // d.DECISION_INTERVAL
            and "N_DECISIONS" in original.__code__.co_names, "Unexpected sealed temporal history clock.")
    method = FunctionType(original.__code__, dict(names, N_DECISIONS=MAX_DECISIONS),
                          original.__name__, original.__defaults__, original.__closure__)
    return type("FiveSecondCausalHistory", (base,), {"observe": method})


class FrozenPolicies5(phase1.FrozenPolicies):
    def __init__(self, receipts):
        super().__init__("cuda", receipts)
        self.history = {20: five_second_history(self.t20.CausalHistory),
                        60: five_second_history(self.t60.CausalHistory)}

    def route(self, lots, policy):
        route = super().route(lots, policy)
        if policy == "Hybrid-Temporal":
            require(not route.history.recent and route.history.timestep == 0,
                    "New frozen Hybrid route did not reset its history.")
            route.history = self.history[lots]()
        return route


def rollout_batch(pool, models, jobs):
    """Roll each job in its own native worker slot and route from returned observations only."""
    require(len({job.key for job in jobs}) == len(jobs) and jobs, "Missing or duplicate episode jobs.")
    starts = pool.exchange("start", [(slot, "strategic", job) for slot, job in enumerate(jobs)])
    require([slot for slot, _ in starts] == list(range(len(jobs))), "Missing or duplicate native reset.")
    active, routes, results = dict(starts), {}, {}
    for slot, frame in starts:
        job = jobs[slot]
        require(not frame.transitions and frame.info["native_direction"] in d.DIRECTIONS,
                f"Invalid natural native reset for {job.key}.")
        results[job.key] = dict(initial=phase1.frame_record(frame), steps=[])
        if job.policy in POLICIES:
            routes[slot] = models.route(job.lots, job.policy)
    for index in range(MAX_DECISIONS):
        if not active:
            break
        timestamp = index * DECISION_SECONDS
        pending, actions = {}, []
        for slot, frame in active.items():
            job = jobs[slot]
            require(frame.info["time"] == timestamp and frame.info["volume"] > 0,
                    f"Invalid pre-action time or inventory for {job.key}, t={timestamp}.")
            if slot in routes:
                decision, action = phase1.policy_step(models, job.lots, routes[slot], frame)
            else:
                require(job.policy in ("hold", "sell_now"), "Unexpected smoke policy.")
                decision, action = None, np.zeros(7, dtype=np.float32)
                action[-1 if job.policy == "hold" else 0] = 1
            require(action.shape == (7,) and action.dtype == np.dtype("float32") and np.isfinite(action).all()
                    and (action >= 0).all() and abs(float(action.sum()) - 1.) < 1e-6,
                    f"Invalid native allocation for {job.key}.")
            pending[slot] = dict(decision=decision, action=phase1.array_record(action),
                                 time_before=timestamp, inventory_before=frame.info["volume"])
            actions.append((slot, action))
        replies = pool.exchange("step", actions)
        require([row[0] for row in replies] == sorted(pending), "Missing or duplicate native step.")
        for slot, frame, reward, done in replies:
            job = jobs[slot]
            step = pending[slot]
            info = frame.info
            require(timestamp <= info["time"] <= timestamp + DECISION_SECONDS
                    and 0 <= info["volume"] <= step["inventory_before"]
                    and math.isfinite(info["reward"]), f"Invalid native step for {job.key}, t={timestamp}.")
            result = results[job.key]
            result["steps"].append(dict(step, reward=reward, done=done, after=phase1.frame_record(frame)))
            require(abs(math.fsum(row["reward"] for row in result["steps"]) - info["reward"]) < 1e-8,
                    f"Native cumulative reward differs for {job.key}, t={timestamp}.")
            if done:
                require(info["volume"] == 0 and 0 <= info["passive_fill_rate"] <= 1,
                        f"Native terminal inventory or fill share differs for {job.key}.")
                result["terminal"] = info
                del active[slot]
            else:
                require(info["time"] == timestamp + DECISION_SECONDS and info["volume"] > 0,
                        f"Missing next native observation for {job.key}, t={timestamp}.")
                active[slot] = frame
    require(not active, "An episode exceeded the thirty-decision horizon.")
    return results


def compare_warmup(job, result):
    """Reset-only reference, no 15-second policy action or completed evaluation."""
    reference = phase1.EpisodeWorker(job.lots, job.plan, "factory", True)
    try:
        old = phase1.frame_record(reference.reset())
        new = result["initial"]
        for name in ("info", "events", "transitions"):
            exact(old[name], new[name], f"{job.key}: warm-up {name}")
        for name in old["snapshot"]:
            if name != "book_queue_sha256":  # the RL/Observation queue intentionally differs
                exact(old["snapshot"][name], new["snapshot"][name], f"{job.key}: warm-up {name}")
        exact(book_identity(reference.env.lob), new["snapshot"]["physical_book_at_reset_sha256"],
              f"{job.key}: warm-up physical book")
        old_obs, new_obs = (phase1.array_from_record(frame["observation"]) for frame in (old, new))
        exact(phase1.array_record(old_obs[:-4]), phase1.array_record(new_obs[:-4]),
              f"{job.key}: observation outside the native lookback slots")
        exact(phase1.array_record(old_obs[-4:]), new["snapshot"]["reference_15s_window_at_reset"],
              f"{job.key}: independent fifteen-second window reconstruction")
        return dict(seed=job.plan.seed, lots=job.lots, direction=old["info"]["native_direction"],
                    order_event_rng_and_nonwindow_observation_exact=True,
                    reference_15s_observation_sha256=c.fingerprint(old["observation"]),
                    five_second_observation_sha256=c.fingerprint(new["observation"]),
                    native_15s_window=old_obs[-4:].tolist(), native_5s_window=new_obs[-4:].tolist())
    finally:
        reference.close()


def verify_reference():
    receipt_path = REFERENCE / "complete.json"
    require(stable_sha(receipt_path) == PARENT_SHA, "Historical 15-second completion receipt differs.")
    receipt = c.read_sealed(receipt_path)
    require(receipt["status"] == "PASS" and receipt["native_episodes"] == TOTAL
            and receipt["matched_seeds_per_cell"] == MATCHED_PER_CELL
            and not receipt["final_evaluation_seed_roles"] and not receipt["phase2b_run"],
            "Historical reference is incomplete or has unexpected seed roles.")
    for name, digest in receipt["artifact_sha256"].items():
        require(stable_sha(c.inside(REFERENCE, name)) == digest, f"Historical pilot artifact changed: {name}")
    prior = c.read_sealed(REFERENCE / "config.json")
    require(prior["decision_interval"] == 15 and prior["strategic_interval"] == 3 and prior["horizon"] == 150
            and prior["policy_order"] == list(POLICIES) and prior["confirmations"] == 2
            and prior["thresholds"] == dict(t_A=.20, t_F=.60)
            and stable_sha(REFERENCE / "seed_manifest.json") == prior["seed_manifest_sha256"] == SEED_SHA
            and stable_sha(REFERENCE / "schedule_manifest.json") == prior["schedule_manifest_sha256"],
            "Historical model settings, policy order or seed/schedule lineage differ.")
    require(receipt["config_sha256"] == c.fingerprint(prior), "Historical pilot configuration seal differs.")
    inputs = verify_parent()
    exact(c.read_sealed(REFERENCE / "input_identity.json"), inputs, "Phase 1 dependency identity differs")
    return dict(reference_complete_sha256=PARENT_SHA, reference_artifact_sha256=receipt["artifact_sha256"],
                seed_manifest_sha256=SEED_SHA, schedule_manifest_sha256=prior["schedule_manifest_sha256"],
                phase1=inputs)


def plans_from_reference():
    seed_manifest = c.read_sealed(REFERENCE / "seed_manifest.json")
    recorded = c.read_sealed(REFERENCE / "schedule_manifest.json")
    cells = {f"{lots}/{scenario}" for lots, scenario in PILOT_CELLS}
    require(set(seed_manifest["seed_blocks"]) == set(recorded["cells"]) == cells
            and seed_manifest["global_history"] == "unverified"
            and seed_manifest["local_status"] == "no_local_collision_found"
            and not seed_manifest["final_evaluation_seed_roles"] and recorded["natural_initial_direction"] is True,
            "Historical seed roles, scope or schedule differ.")
    plans, seen = {}, set()
    for lots, scenario in PILOT_CELLS:
        cell = f"{lots}/{scenario}"
        block = seed_manifest["seed_blocks"][cell]
        seeds = block["seeds"]
        require(block["count"] == block["capacity"] == len(seeds) == MATCHED_PER_CELL
                and seeds == list(range(block["start"], block["start"] + MATCHED_PER_CELL))
                and seen.isdisjoint(seeds), f"Unexpected historical seed membership for {cell}.")
        seen.update(seeds)
        config = d.RegimeConfig(mode="fixed", switch_times_seconds=phase1.FIXED_CASES[scenario])
        plans[cell] = {seed: d.materialize_schedule(seed, config) for seed in seeds}
        exact(recorded["cells"][cell], c.plain([plan.record() for plan in plans[cell].values()]),
              f"Historical materialized schedule differs for {cell}")
    return seed_manifest, recorded, plans


def workspace_integrity(*, git=False):
    name = "git_metadata" if git else "scientific"
    path = OWNER / f"{name}_inventory_before.json"
    baseline = c.read_json(path)
    require(Path(baseline["root"]) == REPO and baseline["algorithm"] == "SHA-256",
            "Workspace baseline differs.")
    files, directories, links = phase1.workspace_paths(OWNER)

    def scope(relative):
        return (relative == ".git" or relative.startswith(".git/")) == git

    files = {entry for entry in files if scope(entry)}
    directories = {entry for entry in directories if scope(entry)}
    links = {key: value for key, value in links.items() if scope(key)}
    for what, now, before in (("file", files, set(baseline["files"])),
                              ("directory", directories, set(baseline["directories"]))):
        differences = sorted(now ^ before)
        require(not differences, f"Protected {name} {what} paths changed: {differences[:16]}.")
    exact(baseline["links"], links, f"Protected {name} symlinks")
    with ThreadPoolExecutor(max_workers=8) as executor:
        ordered = sorted(files)
        current = dict(zip(ordered, executor.map(stable_sha, (REPO / key for key in ordered))))
    changes = {key: dict(before=baseline["files"][key], after=current[key]) for key in sorted(files)
               if current[key] != baseline["files"][key]}
    report = dict(status="PASS", algorithm="SHA-256", files_compared=len(files),
                  directories_compared=len(directories), links_compared=len(links), changes=changes,
                  baseline_sha256=stable_sha(path))
    if not git:
        require(not changes, f"Protected scientific/repository file SHA-256 changed: {list(changes)[:16]}.")
        return report

    def read_git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(REPO), *args], text=True)

    refs = read_git("for-each-ref", "--format=%(refname) %(objectname) %(symref)").splitlines()
    commits = sorted(read_git("rev-list", "--all").splitlines())
    exact(baseline["refs"], refs, "Git refs changed")
    exact(baseline["reachable_commits"], commits, "Reachable Git commits changed")
    head = read_git("rev-parse", "HEAD").strip()
    branch = read_git("symbolic-ref", "HEAD").strip()
    origin = read_git("symbolic-ref", "refs/remotes/origin/HEAD").strip()
    exact((baseline["head"], baseline["branch"], baseline["origin_head"]), (head, branch, origin),
          "Local HEAD, Paper branch or origin symbolic HEAD changed")
    fsck = read_git("fsck", "--full", "--no-reflogs", "--no-progress").splitlines()
    exact(sorted(baseline["fsck"]), sorted(fsck), "Git object audit changed")
    require(set(changes) <= {REFLOG}, f"Unexpected Git metadata changes: {list(changes)}.")
    if REFLOG in changes:
        raw = (REPO / REFLOG).read_bytes()
        previous_size = baseline["reflog_size"]
        require(sha256(raw[:previous_size]).hexdigest() == changes[REFLOG]["before"]
                and sha256(raw).hexdigest() == changes[REFLOG]["after"] and len(raw) > previous_size,
                "origin/HEAD reflog change is not append-only.")
        lines = raw[previous_size:].decode("utf-8").splitlines()
        for line in lines:
            tokens, separator, reason = line.partition("\t")
            old, new, *_ = tokens.split()
            require(separator and reason == "remote set-head" and old == new == baseline["origin_commit"],
                    "Unexpected origin/HEAD reflog entry.")
        report["verified_external_noop_reflog_entries"] = len(lines)
    report.update(head=head, branch=branch, origin_head=origin, reachable_commits=len(commits), fsck_passed=True)
    return report


def load_models(inputs):
    phase1_input = inputs["phase1"]
    models = FrozenPolicies5(phase1_input["reference_receipts"])
    exact(phase1_input["frozen_policy_identity"], c.plain(models.identity), "Frozen input identity differs")
    exact(phase1_input["frozen_state_sha256"], models.guard(), "Frozen Phase 1 tensor identities differ")
    return models


def smoke_jobs(reference, plans):
    jobs, selected = [], {}
    for lots, scenario in PILOT_CELLS:
        cell = f"{lots}/{scenario}"
        direction = "sell" if scenario == "two" else "buy"
        seed = next(seed for seed in plans[cell] if reference[cell][seed]["G"]["initial_direction"] == direction)
        plan = plans[cell][seed]
        selected[cell] = seed
        policies = (*POLICIES, "hold", "sell_now") if scenario == "one" else (*POLICIES, "hold")
        jobs.extend(phase1.Job(f"smoke/{cell}/{seed}/{policy}", lots, plan, policy) for policy in policies)
    return jobs, selected


def smoke(models, jobs, selected, reference_steps):
    with Pool5(WORKERS, detailed=True) as pool:
        runs = rollout_batch(pool, models, jobs)
        require(pool.completed == len(jobs), "Incomplete eight-worker smoke pass.")
        probe_jobs = [replace(job, record_events=False) for job in jobs
                      if job.policy == "Hybrid-Temporal" and job.key.split("/")[2] == "one"]
        unprobed = rollout_batch(pool, models, probe_jobs)
        require(pool.completed == len(jobs) + len(probe_jobs), "Incomplete native probe-neutrality pass.")
    with Pool5(1, detailed=True) as pool:
        # Reverse assignment to exercise batch/slot order as well as worker count.
        replay = rollout_batch(pool, models, list(reversed(jobs)))
        require(pool.completed == len(jobs), "Incomplete one-worker smoke replay.")
    for job in probe_jobs:
        exact(phase1.without_events(runs[job.key]), unprobed[job.key], f"{job.key}: native probe neutrality")
    metadata_decisions, checks, warmups = 0, [], []
    for job in jobs:
        result = runs[job.key]
        exact(result, replay[job.key], f"{job.key}: 1-worker/eight-worker reversed-slot replay")
        evidence = phase1.transition_evidence(job, result)
        executed = [row for row in evidence if row["actual_transition_executed"]]
        for row in executed:
            effective = row["effective_strategic_event_time"]
            first = row["first_post_transition_decision_time"]
            require(first is None or first == (effective // DECISION_SECONDS + 1) * DECISION_SECONDS,
                    f"{job.key}: first post-reversal observation is off the causal grid.")
        if job.policy in ("Static-Old", "Hybrid-Temporal"):
            metadata_decisions += phase1.metadata_isolation(models, job, result)
        if job.policy == "hold":
            require(result["terminal"]["time"] == d.HORIZON and len(result["steps"]) == MAX_DECISIONS
                    and len(executed) == len(evidence), f"{job.key}: failed terminal or reversal smoke coverage.")
            warmup = compare_warmup(job, result)
            cell = "/".join(job.key.split("/")[1:3])
            old_step = reference_steps[cell][job.plan.seed][0]
            exact(old_step["observation_sha256"], warmup["reference_15s_observation_sha256"],
                  f"{job.key}: reference reset differs from published pilot")
            warmups.append(warmup)
        if job.policy == "sell_now":
            require(result["terminal"]["time"] == 0 and len(result["steps"]) == 1 and not executed,
                    f"{job.key}: immediate native completion/censoring failed.")
        checks.append(dict(job=job.key, direction=result["initial"]["info"]["native_direction"],
                           decisions=len(result["steps"]), reward=result["terminal"]["reward"],
                           completion=result["terminal"]["time"], trace_sha256=c.fingerprint(result),
                           reversals=evidence))
    for lots, scenario in PILOT_CELLS:
        cell = f"{lots}/{scenario}"
        prefix = f"smoke/{cell}/{selected[cell]}/"
        initial = runs[prefix + "G"]["initial"]
        for policy in POLICIES:
            exact(initial, runs[prefix + policy]["initial"], f"{cell}: smoke matched reset")
        phase1.initial_routes_exact(runs[prefix + "Static-Old"], runs[prefix + "Hybrid-Temporal"], cell)
    return dict(status="PASS", native_5s_episodes=2 * len(jobs) + len(probe_jobs), unique_jobs=len(jobs),
                same_runtime_exact=True, replay_workers=[8, 1], reversed_batch_slots=True,
                native_probe_neutrality_episodes=len(probe_jobs),
                metadata_mutation_verified_decisions=metadata_decisions, native_hold_horizon_decisions=MAX_DECISIONS,
                chosen_seed_by_cell=selected, smoke_seed_policy="Predeclared direction coverage from sealed pilot only.",
                native_15s_reset_only_probes=len(warmups), warmup=warmups, checks=checks)


def same_action_prefix(static, hybrid, key):
    identical = 0
    for left, right in zip(static["steps"], hybrid["steps"]):
        if left["action"] != right["action"]:
            return identical, False
        exact((left["time_before"], left["reward"], left["done"], left["after"]),
              (right["time_before"], right["reward"], right["done"], right["after"]),
              f"{key}: native same-action prefix at {left['time_before']}")
        identical += 1
    require(identical == len(static["steps"]) == len(hybrid["steps"]),
            f"{key}: trajectory ended differently after identical actions.")
    return identical, True


def run_cell(pool, models, lots, scenario, plans, old_groups):
    cell = f"{lots}/{scenario}"
    seeds = list(plans)
    episodes, steps, events = [], [], []
    identical, prefix_steps = 0, 0
    for offset in range(0, len(seeds), BATCH_SEEDS):
        batch = seeds[offset:offset + BATCH_SEEDS]
        jobs = [phase1.Job(f"{cell}/{seed}/{policy}", lots, plans[seed], policy)
                for seed in batch for policy in POLICIES]
        native = rollout_batch(pool, models, jobs)
        batch_ep, batch_steps, batch_events = [], [], []
        for index, seed in enumerate(batch):
            cohort = jobs[index * len(POLICIES):(index + 1) * len(POLICIES)]
            initial = native[cohort[0].key]["initial"]
            require(initial["info"]["native_direction"] == old_groups[seed]["G"]["initial_direction"],
                    f"{cell}/{seed}: initial direction differs from the sealed 15-second pilot.")
            static, hybrid = (native[job.key] for job in cohort[-2:])
            phase1.initial_routes_exact(static, hybrid, f"{cell}/{seed}")
            prefix, entire = same_action_prefix(static, hybrid, f"{cell}/{seed}")
            identical += entire
            prefix_steps += prefix
            for job in cohort:
                result = native[job.key]
                exact(initial, result["initial"], f"Matched native reset for {job.key}")
                transitions = phase1.transition_evidence(job, result)
                episode, records, routing = analysis.records(job, result, scenario, transitions, DECISION_SECONDS)
                if job.policy == "Hybrid-Temporal" and not episode["expert_switches"]:
                    require(entire, f"{job.key}: no-switch Hybrid differs from Static.")
                batch_ep.append(episode)
                batch_steps.extend(records)
                batch_events.extend(routing)
        write(f"batches/{lots}_{scenario}_{offset:03d}.json", dict(
            cell=cell, matched_seeds=batch, episodes=batch_ep, steps=batch_steps, routing_events=batch_events))
        episodes.extend(batch_ep)
        steps.extend(batch_steps)
        events.extend(batch_events)
        print(f"[5s pilot] {cell} {offset + len(batch)}/{len(seeds)} matched seeds, "
              f"{pool.completed}/{TOTAL} native episodes", flush=True)
    return episodes, steps, events, dict(exact_matched_resets=len(seeds), exact_static_hybrid_t0=len(seeds),
                                        exact_native_prefix_steps=prefix_steps, identical_action_trajectories=identical)


def configuration(inputs):
    test_file = OWNER / "unit_tests.xml"
    suites = ElementTree.parse(test_file).getroot().findall("testsuite")
    totals = {key: sum(int(suite.get(key, "0")) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    require(totals["tests"] > 0 and not any(totals[key] for key in ("failures", "errors", "skipped")),
            "Focused unit test receipt is incomplete or failed.")
    return c.plain(dict(schema=SCHEMA, research_scope="exploratory reused-pilot population",
                market="strategic", inventory=[20, 60], observation_dimensions=d.LOTS, actions=7,
                horizon_s=d.HORIZON, execution_direction="sell", natural_initial_direction=True,
                decision_interval_s=DECISION_SECONDS, max_decisions=MAX_DECISIONS,
                training_and_reference_decision_interval_s=d.DECISION_INTERVAL,
                strategic_interval_s=d.STRATEGIC_INTERVAL, warmup_s=WARMUP_SECONDS,
                warmup_rule="Retain native 15-second reference Initial/Noise/Strategic start times before reset.",
                scenarios={key: phase1.FIXED_CASES[key] for _, key in PILOT_CELLS},
                native_lookback_s=DECISION_SECONDS, rolling_observations=3, full_rolling_point_span_s=10,
                reference_rolling_point_span_s=30, confirmations=2, thresholds=dict(t_A=.20, t_F=.60),
                cuda=True, workers=WORKERS, deterministic=True, policies=POLICIES,
                expected_native_episodes=TOTAL, matched_seeds_per_cell=MATCHED_PER_CELL,
                bootstrap_replicates=analysis.REPLICATES, bootstrap_seed=analysis.BOOTSTRAP_SEED,
                final_evaluation_seed_roles=[], reference_complete_sha256=inputs["reference_complete_sha256"],
                focused_unit_tests=totals, unit_test_sha256=stable_sha(test_file),
                python=sys.executable, new_source_sha256={name: stable_sha(OWNER / name) for name in FILES},
                scientific_baseline_sha256=stable_sha(OWNER / "scientific_inventory_before.json"),
                git_baseline_sha256=stable_sha(OWNER / "git_metadata_inventory_before.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot"))
    args = parser.parse_args()
    require(OWNER == phase1.RUNS / SCHEMA and sys.dont_write_bytecode
            and Path(os.environ["TMPDIR"]).resolve() == OWNER, "Use the isolated owner, -B and owner-local TMPDIR.")
    require(not (OWNER / "complete.json").exists() and not (OWNER / f"{args.stage}_failure.json").exists(),
            "Existing completion or failure receipt. Refusing to overwrite.")
    guard_path = OWNER / ("config.json" if args.stage == "smoke" else "pilot_started.json")
    require(not guard_path.exists() and not guard_path.is_symlink(), "This stage already has an immutable attempt.")
    pool = None
    started = time.monotonic()
    stage = "reference_preflight"
    try:
        inputs = verify_reference()
        config = configuration(inputs)
        manifest, schedules, plans = plans_from_reference()
        prior_groups, prior_steps, prior_adaptation = analysis.reference_records(REFERENCE, plans)
        if args.stage == "smoke":
            write("input_identity.json", inputs)
            write("seed_manifest.json", dict(schema=SCHEMA, source=str(REFERENCE / "seed_manifest.json"),
                source_sha256=SEED_SHA, seed_blocks=manifest["seed_blocks"], global_history=manifest["global_history"],
                local_audit_inherited=manifest["local_status"], new_reservations=False,
                previously_inspected=True, final_evaluation_seed_roles=[]))
            write("schedule_manifest.json", dict(schedules, source_sha256=inputs["schedule_manifest_sha256"]))
            write("config.json", config)
        else:
            exact(config, c.read_sealed(OWNER / "config.json"), "Five-second configuration differs from smoke")
            exact(inputs, c.read_sealed(OWNER / "input_identity.json"), "Smoke input identity changed")
            require(c.read_sealed(OWNER / "smoke_verification.json")["status"] == "PASS"
                    and c.read_sealed(OWNER / "smoke_integrity.json")["status"] == "PASS", "Native smoke gates did not pass.")
            exact(plans_to_seeds(plans), {key: row["seeds"] for key, row in
                  c.read_sealed(OWNER / "seed_manifest.json")["seed_blocks"].items()}, "Reuse seed manifest changed")
            exact(schedules, {key: value for key, value in c.read_sealed(OWNER / "schedule_manifest.json").items()
                              if key != "source_sha256"}, "Materialized schedule manifest changed")
            write("pilot_started.json", dict(config_sha256=stable_sha(OWNER / "config.json"),
                smoke_sha256=stable_sha(OWNER / "smoke_verification.json"), started_at_utc=phase1.utc_now()))
        stage = "frozen_cuda_load"
        models = load_models(inputs)
        before = models.guard()
        if args.stage == "smoke":
            stage = "native_smoke_and_replay"
            jobs, selected = smoke_jobs(prior_groups, plans)
            result = smoke(models, jobs, selected, prior_steps)
            exact(before, models.guard(), "Frozen model changed in native smoke")
            write("smoke_verification.json", result)
            print(f"[5s smoke] {result['native_5s_episodes']} complete episodes, exact worker-count replay passed", flush=True)
            stage = "smoke_integrity"
            write("smoke_integrity.json", dict(status="PASS", scientific=workspace_integrity(),
                                               git=workspace_integrity(git=True)))
            print("[5s smoke] Protected SHA-256 and Git audit passed", flush=True)
            return

        stage = "matched_native_pilot"
        summary, diagnostics, comparisons, classifiers, invariants = {}, {}, {}, {}, {}
        pool = Pool5(WORKERS)
        with pool:
            for lots, scenario in PILOT_CELLS:
                cell = f"{lots}/{scenario}"
                episodes, steps, events, invariants[cell] = run_cell(pool, models, lots, scenario,
                                                                       plans[cell], prior_groups[cell])
                summary[cell], comparisons[cell], diagnostics[cell], classifiers[cell] = analysis.analyze_cell(
                    cell, episodes, steps, events, prior_groups[cell], prior_steps[cell], prior_adaptation[cell])
        require(pool.completed == TOTAL, "Incomplete or additional native episodes in the pilot.")
        stage = "frozen_and_artifact_checks"
        after = models.guard()
        exact(before, after, "Frozen inputs changed during 5-second evaluation")
        exact(inputs, verify_reference(), "Historical references changed during evaluation")
        exact(config, configuration(inputs), "Experimental source or baseline changed during evaluation")
        write("frozen_model_verification.json", dict(status="PASS", before=before, after=after,
                                                       training_metadata_unchanged=True))
        analysis.export_csvs(OWNER, plans, TOTAL)
        write("summary_metrics.json", dict(native_episodes=TOTAL, cells=summary, invariants=invariants,
                                            elapsed_seconds=time.monotonic() - started))
        write("paired_comparisons.json", dict(bootstrap_replicates=analysis.REPLICATES,
            bootstrap_seed=analysis.BOOTSTRAP_SEED, bootstrap_unit="matched episode seed",
            tie_tolerance=analysis.TIE, exploratory=True, cells=comparisons))
        write("adaptation_diagnostics.json", dict(definitions=analysis.legacy.ADAPTATION_SPEC, cells=diagnostics))
        write("classifier_diagnostics.json", classifiers)
        stage = "historical_integrity"
        science, git = workspace_integrity(), workspace_integrity(git=True)
        write("integrity_verification.json", dict(status="PASS", scientific=science, git=git,
                                                    preserved_historical_pilot_sha256=PARENT_SHA))
        stage = "seal_results"
        report = analysis.render_report(config, summary, comparisons, diagnostics, classifiers, science, git,
                                       c.read_sealed(OWNER / "smoke_verification.json"))
        c.write_new(OWNER / "REPORT.md", report.encode("utf-8"))
        output_hashes = {path.relative_to(OWNER).as_posix(): stable_sha(path)
                         for path in sorted(OWNER.rglob("*")) if path.is_file()
                         and path.suffix in (".json", ".csv", ".md", ".py", ".xml")
                         and not path.name.startswith(".")}
        write("complete.json", dict(status="PASS", schema=SCHEMA, native_episodes=TOTAL, cells=len(PILOT_CELLS),
            expected_native_episodes=TOTAL, exploratory=True, phase2b_run=False, final_evaluation_seed_roles=[],
            config_sha256=output_hashes["config.json"], artifact_sha256=output_hashes, completed_at_utc=phase1.utc_now()))
        print(f"[5s pilot] Sealed {TOTAL} complete native episodes and verified {science['files_compared']} protected files",
              flush=True)
    except BaseException as exc:
        write(f"{args.stage}_failure.json", dict(status="NO-GO", stage=stage, error=str(exc),
            traceback=traceback.format_exc(), pilot_native_completed=pool.completed if pool else 0))
        raise


def plans_to_seeds(plans):
    return {cell: list(mapping) for cell, mapping in plans.items()}


if __name__ == "__main__":
    main()
