
"""Native worker and frozen inference adapter for the seven-policy comparison."""
from __future__ import annotations

import math
import multiprocessing as mp
import signal
import traceback
from dataclasses import asdict

import numpy as np

from reward10k_protocol import (POLICIES, SCHEDULES, SOURCE, WORKERS, hash_value, read, require, sha,
                                use_frozen_modules)
use_frozen_modules()
import classifiers as frozen5
import native5
import protocol as trained

EXPERTS = ("G", "F", "A")
EXPERT_ID = {None: -1, **{name: index for index, name in enumerate(EXPERTS)}}
STEP = np.dtype([("time", "u1"), ("buy", "?"), ("recent_reversal", "i2"),
                 ("volume_before", "u1"), ("volume_after", "u1"),
                 ("reward", "<f8"), ("cumulative_reward", "<f8"), ("next_time", "<f8"),
                 ("expert", "i1"), ("nomination", "i1"), ("probability_buy", "<f8"),
                 ("pending", "i1"), ("pending_count", "u1"), ("action", "<f4", (7,))])
EPISODE = np.dtype([("seed", "<u4"), ("policy", "u1"), ("initial_buy", "?"), ("final_buy", "?"),
                    ("reward", "<f8"), ("completion_seconds", "<f8"), ("passive_fill_share", "<f8"),
                    ("terminal_inventory", "u1"), ("native_terminal_liquidation", "?"),
                    ("executed_reversals", "u1"), ("strategic_events", "u1"),
                    ("first_decision", "<u4"), ("decisions", "u1"), ("reset_sha256", "S64"),
                    ("schedule_sha256", "S64"), ("terminal_observation_sha256", "S64")])


def load_inputs(receipts):
    """Load only sealed coefficients, read-only normalizers and CUDA checkpoints."""
    lock_path = SOURCE / "manifests/models_locked.json"
    lock = read(lock_path)
    expected_identity = read(SOURCE / "evaluation/run_config.json")["frozen_refs"]
    require(lock["status"] == "FROZEN" and lock["trained_on_test"] is False
            and trained.DECISIONS == 30 and trained.CONFIRMATIONS == 2
            and trained.THRESHOLDS == {"A_probability_buy_lte": .20, "F_probability_buy_gte": .60, "otherwise": "G"},
            "Frozen classifier protocol is incompatible.")
    models = native5.FrozenStack(receipts)
    require(hash_value(models.identity) == hash_value(expected_identity),
            "Original classifier/expert identities or deterministic runtime differ from training lineage.")
    fitted, exported = {}, {}
    for lots in trained.LOTS:
        pair = []
        for kind in ("static", "temporal"):
            name = f"{kind}{lots}"
            owner = SOURCE / "models" / name
            for file, digest in lock["artifact_sha256"][name].items():
                require(sha(owner / file) == digest, f"Frozen file changed: {name}/{file}")
            selected = lock["selection"][str(lots)][kind]
            require(read(owner / "selection.json") == selected, f"Frozen development choice changed: {name}")
            config = read(owner / "classifier.json")
            model = frozen5.load_model(lots, kind)
            require(selected["exact_refit"] is True and config["fit_settings"] == frozen5.settings(selected["selected"]["C"])
                    and config["selection_partition"] == "DEVELOPMENT" and model.window == selected["selected"]["window"]
                    and all(config["identities"][split] == sha(SOURCE / "data" / f"strategic{lots}" /
                            f"{split.lower()}_receipt.json") for split in ("TRAIN", "DEVELOPMENT")),
                    f"Frozen configuration or fit lineage changed: {name}")
            pair.append(model)
            exported[name] = dict(artifacts=lock["artifact_sha256"][name], selected=selected["selected"],
                                  feature_names=config["feature_names"], classes=config["classes"])
        fitted[lots] = tuple(pair)
    state = guard_models(models, fitted)
    expected = read(SOURCE / "manifests/frozen_inputs_after.json")
    require(state["original"] == expected["state"], "Frozen original tensor or classifier state differs.")
    return models, fitted, dict(original=models.identity, new=exported, model_lock_sha256=sha(lock_path), in_memory=state)


def guard_models(models, fitted):
    return dict(original=models.guard(), new_sha256=hash_value({str(lots): [asdict(model) for model in pair]
                                                               for lots, pair in fitted.items()}))


def static_route(predict):
    selected = None

    def decide(observation):
        nonlocal selected
        if selected is None:
            probability, selected = predict(observation)
            return dict(selected_expert=selected, classifier_expert=selected, probability_buy=probability)
        return dict(selected_expert=selected)
    return decide


def policy_route(lots, policy, models, fitted):
    """Only the observation is accepted by the episode-local inference function."""
    if policy in EXPERTS:
        return lambda observation: dict(selected_expert=policy)
    if policy == "Static-Old":
        def predict(observation):
            original = models.old_static[lots].decide(observation)
            return original.probability_buy, original.expert
        return static_route(predict)
    if policy == "Static-5s":
        def predict(observation):
            probability = float(fitted[lots][0].probability(frozen5.reset_features(observation, lots)))
            return probability, frozen5.nomination(probability)
        return static_route(predict)
    if policy == "Hybrid-Old":
        return models.old_hybrid(lots).decide
    require(policy == "Hybrid-5s", f"Unexpected policy: {policy}")
    return frozen5.Hybrid5(lots, *fitted[lots]).decide


class RewardEpisode(native5.Episode):
    def observation_record(self, observation, info):
        frame = super().observation_record(observation, info)
        frame["inventory"] = int(info["volume"])
        return frame

    def terminal(self, observation, info):
        result = super().terminal(observation, info)
        result["reward"] = float(info["reward"])
        result["passive_fill_share"] = float(info["passive_fill_rate"])
        result["liquidation"] = any(order.agent_id == "rl_agent" and order.type == "market" and
                                    order.time == trained.HORIZON for order in self.env.lob.data.orders)
        require(0 <= result["terminal_time"] <= trained.HORIZON and 0 <= result["passive_fill_share"] <= 1
                and result["liquidation"] == (result["terminal_time"] == trained.HORIZON),
                f"{self.job.key}: invalid terminal liquidation/fill metrics.")
        return result

    def step(self, action):
        observation, reward, done, truncated, info = self.env.step(action)
        require(not truncated and bool(info["terminated"]) == bool(done) and math.isfinite(reward)
                and math.isfinite(info["reward"]), f"{self.job.key}: invalid native reward or termination.")
        self.index += 1
        frame = self.terminal(observation, info) if done else self.observation_record(observation, info)
        return frame, float(reward), float(info["reward"]), float(info["time"]), bool(done)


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
                    context = (job.key, "reset")
                    require(market == "strategic" and slot not in active, "Invalid native job.")
                    active[slot] = RewardEpisode(job, inspect)
                    rows.append((slot, active[slot].reset()))
            elif command == "step":
                for slot, action in entries:
                    episode = active[slot]
                    context = (episode.job.key, episode.index)
                    frame, reward, total, timestamp, done = episode.step(action)
                    rows.append((slot, frame, reward, total, timestamp, done))
                    if done:
                        episode.env.close()
                        del active[slot]
            else:
                raise RuntimeError(f"Unexpected worker command: {command}")
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=f"Native benchmark worker {context}\n{traceback.format_exc()}"))
        except (EOFError, OSError):
            pass
    finally:
        for episode in active.values():
            episode.env.close()
        connection.close()


class Pool(native5.native.NativePool):
    def __init__(self, workers, inspect):
        require(workers in (1, WORKERS), "Use only the registered worker counts.")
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


def jobs_for(lots, scenario, seeds, policies=POLICIES):
    config = native5.dynamic.RegimeConfig(mode="fixed", switch_times_seconds=SCHEDULES[scenario])
    plans = [native5.dynamic.materialize_schedule(seed, config) for seed in seeds]
    return [native5.Job(lots, scenario, plan, policy) for plan in plans for policy in policies]


def rollout(pool, models, fitted, jobs, *, inspect=False, cache=True):
    require(jobs and len({job.key for job in jobs}) == len(jobs), "Missing or duplicate episode jobs.")
    starts = pool.exchange("start", [(slot, "strategic", job) for slot, job in enumerate(jobs)])
    require([slot for slot, _ in starts] == list(range(len(jobs))), "Missing independent native resets.")
    active = dict(starts)
    routes = [policy_route(job.lots, job.source, models, fitted) if job.source not in ("hold", "sell_now")
              else None for job in jobs]
    outputs = [dict(job=job, steps=[], terminal=None, reset=frame) for job, (_, frame) in zip(jobs, starts, strict=True)]
    for index in range(trained.DECISIONS):
        if not active:
            break
        pending, actions, evaluated_actions = {}, [], {}
        for slot, frame in active.items():
            job = jobs[slot]
            require(frame["decision_index"] == index, f"Invalid decision order: {job.key}")
            observation = frame["observation"]
            rng = models.rng_identity(job.lots) if inspect else None
            if routes[slot] is None:
                decision = {}
                action = np.zeros(7, dtype=np.float32)
                action[-1 if job.source == "hold" else 0] = 1.
            else:
                decision = routes[slot](observation)
                expert = decision["selected_expert"]
                require(expert in EXPERTS, f"Invalid frozen expert: {job.key}")
                if cache:
                    key = (job.lots, expert, observation.tobytes())
                    if key not in evaluated_actions:
                        evaluated_actions[key] = models.expert_action(job.lots, expert, observation)
                    action = evaluated_actions[key]
                else:
                    action = models.expert_action(job.lots, expert, observation)
            if inspect:
                require(models.rng_identity(job.lots) == rng
                        and native5.c60.array_hash(observation) == frame["observation_hash"],
                        f"Inference touched the input or used RNG: {job.key}")
            pending[slot] = dict(frame=frame, decision=decision, action=action)
            actions.append((slot, action))
        replies = pool.exchange("step", actions)
        require([item[0] for item in replies] == sorted(active), f"Native reply coverage mismatch at decision {index}.")
        for slot, frame, reward, total, timestamp, done in replies:
            row = pending[slot]
            remaining = frame["terminal_inventory"] if done else frame["inventory"]
            require(0 <= remaining <= row["frame"]["inventory"] and timestamp >= row["frame"]["native_time"],
                    f"{jobs[slot].key}: invalid inventory or time transition.")
            outputs[slot]["steps"].append(dict(row, step_reward=reward, cumulative_reward=total,
                next_time=timestamp, remaining=remaining, after_state=frame.get("native_state")))
            if done:
                require(abs(math.fsum(row["step_reward"] for row in outputs[slot]["steps"]) - frame["reward"]) < 1e-8,
                        f"{jobs[slot].key}: sum of actual step rewards disagrees with native terminal reward.")
                outputs[slot]["terminal"] = frame
                del active[slot]
            else:
                active[slot] = frame
    require(not active and all(output["terminal"] is not None for output in outputs), "Incomplete native trajectories.")
    return outputs


def match_population(outcomes, seeds):
    require([(output["job"].plan.seed, output["job"].source) for output in outcomes]
            == [(seed, policy) for seed in seeds for policy in POLICIES], "Unexpected job count/order/identity.")
    for start in range(0, len(outcomes), len(POLICIES)):
        group = outcomes[start:start + len(POLICIES)]
        reference = group[0]["reset"]
        for output in group:
            candidate = output["reset"]
            require(candidate["observation_hash"] == reference["observation_hash"]
                    and candidate["initial_regime_label"] == reference["initial_regime_label"]
                    and output["job"].plan == group[0]["job"].plan, "Matched policies saw different seeded initialization.")
        for static_index, hybrid_index in ((3, 4), (5, 6)):
            static, hybrid = (group[i]["steps"][0] for i in (static_index, hybrid_index))
            require(static["decision"]["probability_buy"] == hybrid["decision"]["probability_buy"]
                    and static["decision"]["selected_expert"] == hybrid["decision"]["selected_expert"]
                    and np.array_equal(static["action"], hybrid["action"]), "Static and Hybrid reset action/probability differ.")


def packed(lots, outcomes, seeds):
    match_population(outcomes, seeds)
    episodes = np.empty(len(outcomes), dtype=EPISODE)
    decisions_count = sum(len(item["steps"]) for item in outcomes)
    decisions = np.empty(decisions_count, dtype=STEP)
    observations = np.empty((decisions_count, trained.LOTS[lots]), dtype="<f4")
    cursor = 0
    for index, output in enumerate(outcomes):
        job, reset, terminal, steps = (output[key] for key in ("job", "reset", "terminal", "steps"))
        episodes[index] = (job.plan.seed, POLICIES.index(job.source), reset["initial_regime_label"] == "buy",
            terminal["direction"] == "buy", terminal["reward"], terminal["terminal_time"], terminal["passive_fill_share"],
            terminal["terminal_inventory"], terminal["liquidation"], len(terminal["transitions"]), terminal["strategic_events"],
            cursor, len(steps), reset["observation_hash"], job.plan.record()["sha256"], terminal["observation_hash"])
        for step in steps:
            frame, decision = step["frame"], step["decision"]
            probability = decision.get("probability_buy")
            decisions[cursor] = (frame["native_time"], frame["current_true_regime_label"] == "buy",
                frame["most_recent_executed_reversal_time"] or -1, frame["inventory"], step["remaining"],
                step["step_reward"], step["cumulative_reward"], step["next_time"],
                EXPERT_ID[decision["selected_expert"]], EXPERT_ID[decision.get("classifier_expert")],
                float("nan") if probability is None else probability,
                EXPERT_ID[decision.get("pending_expert")], decision.get("pending_count", 0), step["action"])
            observations[cursor] = frame["observation"]
            cursor += 1
    return dict(episodes=episodes, decisions=decisions, observations=observations)
