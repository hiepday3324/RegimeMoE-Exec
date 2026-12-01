
"""Atomic immutable shards of complete seven-policy seed groups."""
from __future__ import annotations

import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from reward10k_protocol import BATCH, CELLS, OWNER, POLICIES, SCHEDULES, atomic_file, require
from reward10k_native import EPISODE, STEP, jobs_for, trained

NAMES = ("episodes", "decisions", "observations")


def batches(manifest):
    for lots, scenario in CELLS:
        seeds = manifest["seed_blocks"][f"{lots}/{scenario}/evaluation"]["seeds"]
        for index in range(0, len(seeds), BATCH):
            yield lots, scenario, index, seeds[index:index+BATCH], OWNER / "batches" / f"{lots}_{scenario}_{index:05d}.npz"


def batch_header(lots, scenario, index, seeds, configuration_sha256):
    return dict(lots=lots, scenario=scenario, index=index, seeds=seeds, configuration_sha256=configuration_sha256,
                episodes=len(seeds) * len(POLICIES))


def array_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def validate(header, data):
    lots, scenario, seeds = (header[key] for key in ("lots", "scenario", "seeds"))
    episodes, decisions, obs = (data[name] for name in NAMES)
    n = len(POLICIES)
    require(episodes.dtype == EPISODE and decisions.dtype == STEP and obs.dtype == np.dtype("<f4")
            and episodes.shape == (header["episodes"],) and decisions.ndim == 1
            and obs.shape == (len(decisions), trained.LOTS[lots]) and np.isfinite(obs).all(),
            "Shard arrays differ from the registered schema.")
    require(np.array_equal(episodes["seed"], np.repeat(seeds, n))
            and np.array_equal(episodes["policy"], np.tile(np.arange(n), len(seeds))), "Shard seed-policy coverage changed.")
    duration = episodes["completion_seconds"]
    lengths = episodes["decisions"].astype(np.int32)
    executed = episodes["executed_reversals"]
    require(np.isfinite(episodes["reward"]).all() and np.isfinite(duration).all()
            and ((0 <= duration) & (duration <= trained.HORIZON)).all() and not episodes["terminal_inventory"].any()
            and np.array_equal(duration == trained.HORIZON, episodes["native_terminal_liquidation"])
            and np.isfinite(episodes["passive_fill_share"]).all() and
            ((0 <= episodes["passive_fill_share"]) & (episodes["passive_fill_share"] <= 1)).all()
            and ((1 <= lengths) & (lengths <= trained.DECISIONS)).all()
            and np.array_equal(episodes["first_decision"], np.r_[0, np.cumsum(lengths)[:-1]])
            and lengths.sum() == len(decisions), "Incomplete, invalid or missing terminal episode records.")
    for key in ("initial_buy", "reset_sha256", "schedule_sha256"):
        matched = episodes[key].reshape(-1, n)
        require((matched == matched[:, :1]).all(), f"Unmatched initial state or schedule: {key}")
    expected_plans = [job.plan.record()["sha256"].encode("ascii") for job in jobs_for(lots, scenario, seeds, ("G",))]
    require(np.array_equal(episodes["schedule_sha256"][::n], np.asarray(expected_plans, dtype="S64")),
            "Native schedule identities differ from the registered seed-specific plans.")
    require(np.all(executed <= len(SCHEDULES[scenario]))
            and np.array_equal(episodes["initial_buy"] ^ ((executed % 2) == 1), episodes["final_buy"]),
            "Invalid executed reversal count or directions.")
    positions = np.arange(len(decisions)) - np.repeat(episodes["first_decision"], lengths)
    times = positions * trained.INTERVAL
    require(np.array_equal(decisions["time"], times) and np.array_equal(obs[:, 0], (times / trained.HORIZON).astype("f4"))
            and (decisions["volume_after"] <= decisions["volume_before"]).all()
            and np.array_equal(obs[:, 1], (decisions["volume_before"] / lots).astype("f4"))
            and np.isfinite(decisions["action"]).all() and (decisions["action"] >= 0).all()
            and (np.abs(decisions["action"].sum(axis=-1) - 1.) < 1e-6).all()
            and np.isfinite(decisions["reward"]).all() and np.isfinite(decisions["cumulative_reward"]).all(),
            "Malformed native observation, action, inventory, timing or reward.")
    after = episodes["first_decision"] + lengths - 1
    require(np.array_equal(decisions["next_time"][after], duration)
            and np.array_equal(decisions["cumulative_reward"][after], episodes["reward"])
            and not decisions["volume_after"][after].any()
            and (np.abs(np.add.reduceat(decisions["reward"], episodes["first_decision"]) - episodes["reward"]) < 1e-8).all(),
            "Native terminal and step evidence disagree.")
    scheduled = np.asarray(SCHEDULES[scenario])
    past = np.searchsorted(scheduled, times, side="left")
    require(np.array_equal(decisions["recent_reversal"], np.r_[-1, scheduled][past])
            and np.array_equal(decisions["buy"], np.repeat(episodes["initial_buy"], lengths) ^ ((past % 2) == 1)),
            "Regime labels must use executed pre-action time, excluding equal-time events.")
    policy = np.repeat(episodes["policy"], lengths)
    predicted = (policy >= 3) & ((positions == 0) | np.isin(policy, (4, 6)))
    probabilities = decisions["probability_buy"]
    require(np.isfinite(probabilities[predicted]).all() and ((0 <= probabilities[predicted]) & (probabilities[predicted] <= 1)).all()
            and np.isnan(probabilities[~predicted]).all() and np.all(decisions["expert"] >= 0)
            and (decisions["expert"][policy < 3] == policy[policy < 3]).all(),
            "Frozen policy probability/assignment records are invalid.")


def write_batch(path, header, data):
    import json
    validate(header, data)
    info = dict(header, array_sha256={name: array_hash(value) for name, value in data.items()})
    with atomic_file(path) as stream:
        with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("identity.json", json.dumps(info, separators=(",", ":"), allow_nan=False))
            for name in NAMES:
                with archive.open(name + ".npy", "w", force_zip64=True) as array_file:
                    np.lib.format.write_array(array_file, data[name], allow_pickle=False)


def load_batch(path, header):
    import json
    require(path.is_file() and not path.is_symlink(), f"Missing or nonordinary shard: {path.name}")
    with ZipFile(path) as archive:
        require(set(archive.namelist()) == {"identity.json", *(name + ".npy" for name in NAMES)}
                and len(archive.namelist()) == len(NAMES) + 1, f"Unexpected archive entries: {path.name}")
        info = json.loads(archive.read("identity.json"))
        digests = info.pop("array_sha256")
        require(info == header and set(digests) == set(NAMES), f"Shard protocol or seed manifest mismatch: {path.name}")
        data = {}
        for name in NAMES:
            with archive.open(name + ".npy") as stream:
                data[name] = np.lib.format.read_array(stream, allow_pickle=False)
            require(array_hash(data[name]) == digests[name], f"Shard checksum mismatch: {path.name}/{name}")
    validate(header, data)
    return data
