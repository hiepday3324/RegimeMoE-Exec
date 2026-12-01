"""Authoritative pre-action rows and episode-level provenance for each seed split."""
from __future__ import annotations

from collections import Counter

import numpy as np

from classifiers import History, reset_features
from integrity import digest, read_sealed, require, write_sealed
from native5 import Job, simulate
from preflight import schedules
import protocol as p


FIELDS = ("inventory", "split", "seed", "episode_id", "policy_source", "scenario", "decision_index", "native_time",
          "actual_observation_time", "observation_hash", "observation", "static_features", "temporal_features_3",
          "temporal_features_7", "current_true_regime_label", "initial_regime_label", "most_recent_executed_reversal_time",
          "time_since_reversal", "reversal_exposure_status")
BATCH_SEEDS = 8


def pack(lots, split, results):
    rows = {key: [] for key in FIELDS}
    episodes, reset = [], {}
    for result in results:
        job, frames, terminal = (result[key] for key in ("job", "rows", "terminal"))
        seed = job.plan.seed
        first = frames[0]
        identity = first["observation_hash"], first["initial_regime_label"]
        require(identity == reset.setdefault(seed, identity), "The source policies disagree at reset.")
        history = History(lots)
        for row in frames:
            obs = row["observation"]
            windows = history.observe(obs)
            identity_fields = dict(inventory=lots, split=split, seed=seed, episode_id=job.key,
                                   policy_source=job.source, scenario=job.scenario)
            signal_values = windows[3][[0, 1, 3]]
            reversal = row["most_recent_executed_reversal_time"]
            elapsed = row["time_since_reversal"]
            if row["decision_index"] == 0:
                require(np.array_equal(reset_features(obs, lots), signal_values), "Reset feature mismatch.")
            values = dict(row, **identity_fields, static_features=signal_values, temporal_features_3=windows[3],
                          temporal_features_7=windows[7], most_recent_executed_reversal_time=-1 if reversal is None else reversal,
                          time_since_reversal=-1 if elapsed is None else elapsed)
            for key in FIELDS:
                rows[key].append(values[key])
        episodes.append(dict(inventory=lots, split=split, seed=seed, episode_id=job.key, policy_source=job.source,
            scenario=job.scenario, initial_regime_label=identity[1], observation_hash_at_reset=identity[0],
            schedule=job.plan.record(), terminal_time=terminal["terminal_time"], terminal_inventory=terminal["terminal_inventory"],
            executed_reversals=terminal["transitions"], strategic_events=terminal["strategic_events"], decisions=len(frames)))
    return {key: np.asarray(value) for key, value in rows.items()}, episodes


def validate(arrays, episodes, lots, split):
    require(set(arrays) == set(FIELDS) and arrays["observation"].dtype == np.float32, "Unexpected dataset schema.")
    count = len(arrays["seed"])
    shapes = dict(observation=(count, p.LOTS[lots]), static_features=(count, 3),
                  temporal_features_3=(count, 7), temporal_features_7=(count, 7))
    require(all(arrays[key].shape == shapes.get(key, (count,)) for key in FIELDS)
            and all(np.isfinite(arrays[key]).all() for key in shapes)
            and set(arrays["inventory"]) == {lots} and set(arrays["split"]) == {split}
            and np.array_equal(arrays["decision_index"]*p.INTERVAL, arrays["native_time"])
            and np.array_equal(arrays["native_time"], arrays["actual_observation_time"])
            and set(arrays["current_true_regime_label"]) == {"buy", "sell"}
            and set(arrays["initial_regime_label"]) == {"buy", "sell"}, "Invalid five-second records or label coverage.")
    expected = {(seed, source) for seed in p.split_seeds(lots, split) for source in p.SOURCES}
    actual = {(episode["seed"], episode["policy_source"]) for episode in episodes}
    require(actual == expected and len(episodes) == len(expected) and set(arrays["seed"]) == set(p.split_seeds(lots, split)),
            "Missing, duplicated or extra episode identities.")
    expected_scenarios = {name: p.SIZES[split] // len(p.SCENARIOS) for name in p.SCENARIOS}
    require(Counter(e["scenario"] for e in episodes if e["policy_source"] == "G") == expected_scenarios,
            "Incorrect stationary/dynamic allocation.")
    first = 0
    for episode in episodes:
        decisions = episode["decisions"]
        selection = slice(first, first + decisions)
        require(0 < decisions <= p.DECISIONS and episode["terminal_inventory"] == 0
                and np.all(arrays["episode_id"][selection] == episode["episode_id"])
                and np.all(arrays["seed"][selection] == episode["seed"])
                and np.array_equal(arrays["decision_index"][selection], np.arange(decisions))
                and arrays["observation_hash"][first] == episode["observation_hash_at_reset"],
                "Episode rows drifted from their provenance.")
        first += decisions
    require(first == count, "Incomplete decision rows.")


def collect(pool, models, lots, split, manifest_sha256):
    folder = p.OWNER / "data" / f"strategic{lots}"
    folder.mkdir(exist_ok=True)
    target, episode_file, receipt = (folder / f"{split.lower()}{suffix}" for suffix in (".npz", "_episodes.json", "_receipt.json"))
    require(not any(path.exists() for path in (target, episode_file, receipt)), "Dataset already exists.")
    plans = list(schedules(lots, split))
    results = []
    for offset in range(0, len(plans), BATCH_SEEDS):
        batch = plans[offset:offset+BATCH_SEEDS]
        jobs = [Job(lots, case, plan, source) for case, plan in batch for source in p.SOURCES]
        results.extend(simulate(pool, models, jobs))
        done = min(offset+BATCH_SEEDS, len(plans))
        if done == len(plans) or done % 56 == 0:
            print(f"[native data] Strategic{lots} {split}: {done}/{len(plans)} seeds, {len(results)} completed episodes", flush=True)
    arrays, episodes = pack(lots, split, results)
    validate(arrays, episodes, lots, split)
    with target.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    write_sealed(episode_file, dict(episodes=episodes))
    write_sealed(receipt, dict(schema=p.SCHEMA, inventory=lots, split=split, seed_manifest_sha256=manifest_sha256,
        episodes=len(episodes), rows=len(arrays["seed"]), data_sha256=digest(target), episodes_sha256=digest(episode_file),
        null_reversal_time=-1, null_time_since_reversal=-1, dataset_policy_sources=list(p.SOURCES)))
    return arrays, episodes, digest(receipt)


def load(lots, split, manifest_sha256):
    folder = p.OWNER / "data" / f"strategic{lots}"
    target, episode_file, receipt = (folder / f"{split.lower()}{suffix}" for suffix in (".npz", "_episodes.json", "_receipt.json"))
    seal = read_sealed(receipt)
    require(seal["schema"] == p.SCHEMA and seal["inventory"] == lots and seal["split"] == split
            and seal["seed_manifest_sha256"] == manifest_sha256 and seal["data_sha256"] == digest(target)
            and seal["episodes_sha256"] == digest(episode_file), "Dataset source or recorded split changed.")
    with np.load(target, allow_pickle=False) as data:
        arrays = dict(data.items())
    episodes = read_sealed(episode_file)["episodes"]
    validate(arrays, episodes, lots, split)
    require(seal["episodes"] == len(episodes) and seal["rows"] == len(arrays["seed"]), "Bad dataset receipt coverage.")
    return arrays, episodes, digest(receipt)


def describe(arrays, episodes):
    def counts(values):
        return {str(key): int(value) for key, value in Counter(values).items()}

    elapsed = arrays["time_since_reversal"]
    bins = np.select([elapsed < 0, elapsed <= 5, elapsed <= 10, elapsed <= 20],
                     ["before_or_stationary", "1-5", "6-10", "11-20"], default="21+")
    result = dict(seeds=len(set(arrays["seed"])), episodes=len(episodes), decisions=len(elapsed),
        current_labels=counts(arrays["current_true_regime_label"]), initial_labels_by_seed=counts(
            row["initial_regime_label"] for row in episodes if row["policy_source"] == "G"),
        scenario_episodes=counts(row["scenario"] for row in episodes), source_episodes=counts(row["policy_source"] for row in episodes),
        scenario_decisions=counts(arrays["scenario"]), source_decisions=counts(arrays["policy_source"]),
        reversal_elapsed_seconds=counts(bins), exposure=counts(arrays["reversal_exposure_status"]),
        executed_count_episodes=counts(len(row["executed_reversals"]) for row in episodes),
        executed_events=sum(len(row["executed_reversals"]) for row in episodes),
        planned_events=sum(len(row["schedule"]["effective_times"]) for row in episodes))
    result["by_scenario"] = {}
    for case in p.SCENARIOS:
        selection = arrays["scenario"] == case
        case_episodes = [row for row in episodes if row["scenario"] == case]
        result["by_scenario"][case] = dict(seeds=len(set(arrays["seed"][selection])), episodes=len(case_episodes),
            current_labels=counts(arrays["current_true_regime_label"][selection]), time_since_reversal=counts(bins[selection]),
            initial_labels=counts(row["initial_regime_label"] for row in case_episodes if row["policy_source"] == "G"),
            executed_events=sum(len(row["executed_reversals"]) for row in case_episodes))
    return result
