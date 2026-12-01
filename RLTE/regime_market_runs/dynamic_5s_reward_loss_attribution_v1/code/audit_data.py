
"""Read and validate the sealed CSV and native decision archives without simulator imports."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from audit_integrity import BENCHMARK, MANIFESTS, TRAINING, fingerprint, read, require, sha

POLICIES = ("G", "F", "A", "Static-Old", "Hybrid-Old", "Static-5s", "Hybrid-5s")
ID = {policy: i for i, policy in enumerate(POLICIES)}
NAME = ("G", "F", "A")
HYBRIDS = ("Hybrid-Old", "Hybrid-5s")
SCHEDULES = {"single": (75,), "double": (45, 90), "triple": (30, 66, 102)}
CELLS = tuple((lots, pattern) for lots in (20, 60) for pattern in SCHEDULES)
N = 10000
DT, HORIZON, STEPS = 5, 150, 30
EP_FIELDS = ("seed", "policy", "initial_buy", "final_buy", "reward", "completion_seconds", "passive_fill_share",
             "terminal_inventory", "native_terminal_liquidation", "executed_reversals", "strategic_events",
             "first_decision", "decisions", "reset_sha256", "schedule_sha256", "terminal_observation_sha256")
STEP_FIELDS = ("time", "buy", "recent_reversal", "volume_before", "volume_after", "reward", "cumulative_reward",
               "next_time", "expert", "nomination", "probability_buy", "pending", "pending_count", "action")
PATH_FIELDS = ("time", "buy", "recent_reversal", "volume_before", "volume_after", "reward", "cumulative_reward",
               "next_time", "action")
END_FIELDS = ("reward", "completion_seconds", "passive_fill_share", "terminal_inventory", "native_terminal_liquidation",
              "executed_reversals", "final_buy", "decisions", "terminal_observation_sha256")


def arr_sha(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def obs_sha(x):
    return fingerprint(dict(dtype=str(x.dtype), shape=list(x.shape), bytes_sha256=arr_sha(x)))


def assigned(probability):
    return np.where(probability <= .20, 2, np.where(probability >= .60, 1, 0))


def ticks(value, lots):
    units = value * lots
    integer = np.rint(units)
    require(np.isfinite(value).all() and np.max(np.abs(units - integer), initial=0.) < 1e-9, "Recorded payoffs left the native tick grid.")
    return integer.astype(np.int64)


@dataclass
class Cell:
    lots: int
    scenario: str
    seeds: np.ndarray
    e: np.ndarray
    s: np.ndarray
    evidence: dict

    @property
    def key(self):
        return f"{self.lots}/{self.scenario}"

    @property
    def schedule(self):
        return SCHEDULES[self.scenario]

    @property
    def initial_buy(self):
        return self.e["initial_buy"][:, 0]

    @property
    def valid(self):
        return np.arange(STEPS) < self.e["decisions"][..., None]


def read_shard(path, header, expected, lots):
    with ZipFile(path) as archive:
        require(set(archive.namelist()) == {"identity.json", "episodes.npy", "decisions.npy", "observations.npy"}
                and len(archive.namelist()) == 4, f"Unexpected shard structure: {path}")
        meta = json.loads(archive.read("identity.json"))
        hashes = meta.pop("array_sha256")
        require(meta == header and set(hashes) == {"episodes", "decisions", "observations"}, f"Unexpected batch identity: {path}")
        arrays = []
        for name in ("episodes", "decisions", "observations"):
            with archive.open(name + ".npy") as stream:
                data = np.lib.format.read_array(stream, allow_pickle=False)
            require(arr_sha(data) == hashes[name], f"Array checksum mismatch: {path}/{name}")
            arrays.append(data)
    e, steps, obs = arrays
    require(e.dtype.names == EP_FIELDS and steps.dtype.names == STEP_FIELDS and len(e) == expected["episodes"]
            and len(steps) == expected["decisions"] and obs.dtype == np.dtype("float32")
            and obs.shape == (len(steps), {20: 67, 60: 147}[lots]) and np.isfinite(obs).all(),
            f"Native array schema or length mismatch: {path}")
    return e, steps, obs


def csv_episode_check(reader, where, lots, scenario, data):
    csv_fields = ("inventory", "scenario", "policy", *[name for name in EP_FIELDS if name != "policy"], "decision_archive")
    require(tuple(reader.fieldnames) == csv_fields, "Unexpected sealed episode CSV schema.")
    for row in data:
        expected = (str(lots), scenario, POLICIES[row["policy"]],
                    *(str(row[key].item().decode() if row[key].dtype.kind == "S" else row[key].item())
                      for key in EP_FIELDS if key != "policy"), where)
        actual = next(reader, None)
        require(actual is not None and tuple(actual[name] for name in csv_fields) == expected,
                f"Episode CSV and native archive differ at {where}/{row['seed']}/{row['policy']}.")


def native_steps_check(e, step, obs, plan, expected_seeds, lots):
    n = len(POLICIES)
    require(np.array_equal(e["seed"], np.repeat(expected_seeds, n))
            and np.array_equal(e["policy"], np.tile(np.arange(n), len(expected_seeds))), "Mismatched seed-policy coverage.")
    for name in ("initial_buy", "reset_sha256", "schedule_sha256"):
        require((e[name].reshape(-1, n) == e[name][::n, None]).all(), f"Seed-specific reset differs in {name}.")
    length = e["decisions"].astype(np.int64)
    start = e["first_decision"].astype(np.int64)
    require((length >= 1).all() and (length <= STEPS).all() and length.sum() == len(step)
            and np.array_equal(start, np.r_[0, np.cumsum(length)[:-1]]), "Missing decisions or unstable offsets.")
    index = np.arange(len(step)) - np.repeat(start, length)
    end = start + length - 1
    time = index * DT
    is_last = np.zeros(len(step), dtype=bool)
    is_last[end] = True
    seen = np.searchsorted(plan, time, side="left")
    require(np.array_equal(step["time"], time) and np.array_equal(obs[:, 0], (time/HORIZON).astype("f4"))
            and np.array_equal(obs[:, 1], (step["volume_before"]/lots).astype("f4"))
            and (step["next_time"] >= time).all()
            and (step["next_time"][~is_last] == time[~is_last]+DT).all()
            and np.array_equal(step["next_time"][end], e["completion_seconds"])
            and np.array_equal(step["volume_after"][~is_last], step["volume_before"][np.flatnonzero(~is_last)+1])
            and (step["volume_before"][start] == lots).all()
            and (step["volume_after"] <= step["volume_before"]).all() and not step["volume_after"][end].any()
            and np.isfinite(e["completion_seconds"]).all() and (e["completion_seconds"] <= HORIZON).all()
            and np.array_equal(e["native_terminal_liquidation"], e["completion_seconds"] == HORIZON)
            and not e["terminal_inventory"].any() and (0 <= e["passive_fill_share"]).all() and (e["passive_fill_share"] <= 1).all()
            and np.array_equal(step["recent_reversal"], np.r_[-1, plan][seen])
            and np.array_equal(step["buy"], np.repeat(e["initial_buy"], length) ^ (seen % 2 == 1))
            and np.array_equal(e["final_buy"], e["initial_buy"] ^ (e["executed_reversals"] % 2 == 1))
            and (e["executed_reversals"] >= np.searchsorted(plan, e["completion_seconds"], side="left")).all()
            and (e["executed_reversals"] <= np.searchsorted(plan, e["completion_seconds"], side="right")).all(),
            "Incompatible native decision, exposure, inventory, or terminal ledger.")
    for init, observed in zip(e[::n], obs[start[::n]], strict=True):
        require(init["reset_sha256"].decode() == obs_sha(observed), "Recorded reset bytes differ from sealed digest.")
    require((obs[start].reshape(-1, n, obs.shape[-1]) == obs[start[::n], None]).all(), "Reset observations differ across policies.")
    raw_total = e["reward"]
    tick_steps, tick_total = ticks(step["reward"], lots), ticks(raw_total, lots)
    calc_cumulative = np.cumsum(tick_steps) - np.repeat(np.r_[0, np.cumsum(tick_steps)[end[:-1]]], length)
    require(np.array_equal(calc_cumulative, ticks(step["cumulative_reward"], lots))
            and np.array_equal(calc_cumulative[end], tick_total)
            and np.array_equal(step["cumulative_reward"][end], raw_total)
            and np.isfinite(step["action"]).all() and (step["action"] >= 0).all()
            and (np.abs(step["action"].sum(axis=-1) - 1.) < 1e-6).all(), "Native reward or action ledger mismatch.")
    return index, start, length


def path_match(part_a, part_b, fields):
    return len(part_a) == len(part_b) and all(np.array_equal(part_a[name], part_b[name]) for name in fields)


def static_parity(e, steps, obs, start, length, evid):
    cols = len(POLICIES)
    roots = start.reshape(-1, cols)
    require(np.array_equal(steps["probability_buy"][roots[:, ID["Static-5s"]]],
                           steps["probability_buy"][roots[:, ID["Hybrid-5s"]]])
            and np.array_equal(steps["expert"][roots[:, ID["Static-5s"]]], steps["expert"][roots[:, ID["Hybrid-5s"]]])
            and np.array_equal(steps["action"][roots[:, ID["Static-5s"]]], steps["action"][roots[:, ID["Hybrid-5s"]]]),
            "Static/Hybrid-5s t0 probability, route or action disagreed.")
    for base in range(0, len(e), cols):
        def get(policy):
            pos = base + policy
            return e[pos], slice(start[pos], start[pos]+length[pos])

        s_entry, ss = get(ID["Static-5s"])
        h_entry, hs = get(ID["Hybrid-5s"])
        expert = int(steps["expert"][ss.start])
        p_entry, ps = get(expert)
        s, h = steps[ss], steps[hs]
        if path_match(s, steps[ps], PATH_FIELDS) and np.array_equal(obs[ss], obs[ps]) and all(s_entry[name] == p_entry[name] for name in END_FIELDS):
            evid["static_exact_selected_pure_episode"] += 1
        else:
            evid["static_pure_mismatch"] += 1
        switched = np.flatnonzero(h["expert"][1:] != h["expert"][:-1])
        if not len(switched):
            evid["hybrid_no_switch"] += 1
            if path_match(h, s, PATH_FIELDS) and np.array_equal(obs[hs], obs[ss]) and all(h_entry[name] == s_entry[name] for name in END_FIELDS):
                evid["hybrid_no_switch_exact_static_episode"] += 1
            else:
                evid["hybrid_no_switch_static_mismatch"] += 1
        else:
            first = int(switched[0])+1
            evid["hybrid_with_switch"] += 1
            match = first < len(s) and path_match(h[:first], s[:first], PATH_FIELDS) and np.array_equal(
                obs[hs.start:hs.start+first+1], obs[ss.start:ss.start+first+1])
            evid["hybrid_equal_static_until_first_switch"] += int(match)
            evid["hybrid_pre_first_switch_mismatch"] += int(not match)


def coding_checks(e, step, index, active, start, length, lots, obs):
    pid = np.repeat(e["policy"], length)
    probability = step["probability_buy"]
    predicted = (pid >= 3) & ((index == 0) | np.isin(pid, (ID["Hybrid-Old"], ID["Hybrid-5s"])))
    require(np.isfinite(probability[predicted]).all() and ((0 <= probability[predicted]) & (probability[predicted] <= 1)).all()
            and np.isnan(probability[~predicted]).all() and (step["expert"][pid < 3] == pid[pid < 3]).all()
            and np.array_equal(step["nomination"][predicted], assigned(probability[predicted]))
            and (step["nomination"][~predicted] == -1).all(), "Archived probabilities and original routing thresholds disagree.")
    static = np.isin(pid, (ID["Static-Old"], ID["Static-5s"]))
    require(np.array_equal(step["expert"][static], np.repeat(active, length)[static]), "Static study policy changed expert.")
    mapped = (e["policy"] == ID["Static-5s"])
    raw_obs = obs[start[mapped]]
    raw = np.column_stack((raw_obs[:, -4], raw_obs[:, -1]*np.float32(10), raw_obs[:, 3]*np.float32(10))).astype(float)
    models = TRAINING / "models" / f"static{lots}"
    cfg, norm = read(models / "classifier.json"), read(models / "normalizer.json")
    require(cfg["normalizer_sha256"] == sha(models / "normalizer.json")
            and cfg["classes"] == {"sell": 0, "buy": 1} and cfg["window"] == 0
            and cfg["feature_names"] == ["total_mof_5s", "short_mid_drift_5s", "cumulative_mid_change"],
            "Frozen reset feature schema changed.")
    logit = (((raw - norm["mean"])/norm["scale"])*cfg["coefficient"]).sum(axis=-1) + cfg["intercept"]
    reconstructed = np.exp(-np.logaddexp(0., -logit))
    recorded = probability[start[mapped]]
    require(np.max(np.abs(reconstructed-recorded), initial=0.) <= 2e-15
            and np.array_equal(assigned(reconstructed), active[mapped]), "Frozen Static-5s P(BUY) reconstruction failed.")
    return (int(np.count_nonzero(reconstructed != recorded)), float(np.max(np.abs(reconstructed-recorded), initial=0.)))


def verify_event_csv(reader, e, step, start, length, where, cell_lots, scenario):
    counts = Counter()
    for ep, begin, n in zip(e, start, length, strict=True):
        local = step[begin:begin+n]
        key = (str(cell_lots), scenario, str(ep["seed"]), POLICIES[ep["policy"]])
        regime = "buy" if ep["initial_buy"] else "sell"

        def next_event(kind, t):
            row = next(reader, None)
            require(row is not None and (row["inventory"], row["scenario"], row["seed"], row["policy"]) == key
                    and row["event"] == kind and int(row["time_seconds"]) == t, f"Routing CSV differs: {where}/{key}/{kind}/{t}.")
            return row

        if key[-1] in HYBRIDS:
            seen = set()
            for at in np.flatnonzero(local["expert"][1:] != local["expert"][:-1]) + 1:
                current = int(local["recent_reversal"][at])
                doubled = current in seen
                seen.add(current)
                row = next_event("confirmed_switch", int(local["time"][at]))
                require(row["expert_before"] == NAME[local["expert"][at-1]] and row["expert_after"] == NAME[local["expert"][at]]
                        and row["true_regime"] == ("buy" if local["buy"][at] else "sell")
                        and row["repeat_within_regime"] == str(doubled)
                        and float(row["probability_buy"]) == local["probability_buy"][at],
                        f"Recorded expert switch ledger disagrees: {where}/{key}")
                counts[key[-1]+" recorded switches"] += 1
                counts[key[-1]+" recorded repeats"] += int(doubled)
        for turn, timestamp in enumerate(SCHEDULES[scenario]):
            row = next_event("requested_reversal", timestamp)
            regime = "sell" if regime == "buy" else "buy"
            executed = turn < ep["executed_reversals"]
            post = np.flatnonzero(local["recent_reversal"] == timestamp)
            require(row["executed"] == str(executed) and row["true_regime"] == (regime if executed else "")
                    and int(row["post_decisions"]) == len(post)
                    and row["first_post_decision_seconds"] == (str(local["time"][post[0]]) if len(post) else ""),
                    f"Reversal/censoring ledger disagrees: {where}/{key}")
            counts["requested reversal records"] += 1
            counts["executed reversal records"] += int(executed)
    return counts


def cells(source, protocol):
    roots = BENCHMARK / source["analysis_directory"]
    expected_layout = (list(POLICIES), {key: list(value) for key, value in SCHEDULES.items()}, 150, 5, 3,
                       {"A_probability_buy_lte": .2, "F_probability_buy_gte": .6, "otherwise": "G"}, 2)
    require(tuple(protocol[key] for key in ("policy_order", "schedules", "horizon_seconds", "decision_seconds",
                            "strategic_cadence_seconds", "thresholds", "consecutive_confirmations")) == expected_layout,
            "Benchmark schedule or routing semantics changed.")
    manifest = read(BENCHMARK / "manifests/seed_manifest.json")
    ix = read(roots / "decision_archive_index.json")["results"]
    require(set(ix) == set(source["native_shards_sha256"]) and len(ix) == 942, "Incomplete source archive catalog.")
    seen_seeds, used = set(), set()
    rows = total = 0
    with (roots / "episodes.csv").open(encoding="utf-8", newline="") as f, gzip.open(
            roots / "routing_events.csv.gz", "rt", encoding="utf-8", newline="") as g:
        csv_ep, csv_event = csv.DictReader(f), csv.DictReader(g)
        for lots, scenario in CELLS:
            key = f"{lots}/{scenario}/evaluation"
            seeds = manifest["seed_blocks"][key]["seeds"]
            require(len(seeds) == N and len(set(seeds)) == N and not seen_seeds.intersection(seeds)
                    and seeds == list(range(seeds[0], seeds[0]+N)), f"Registered seed coverage differs: {key}")
            seen_seeds.update(seeds)
            counts = Counter()
            raw_prob_error = 0.
            batch = protocol["batch_seeds"]
            for chunk in range(0, N, batch):
                population = seeds[chunk:chunk+batch]
                fname = f"batches/{lots}_{scenario}_{chunk:05d}.npz"
                expected = ix[fname]
                require(expected["sha256"] == source["native_shards_sha256"][fname]
                        and expected["first_seed"] == population[0] and expected["last_seed"] == population[-1],
                        "Decision archive index and seed manifest disagree.")
                header = dict(lots=lots, scenario=scenario, index=chunk, seeds=population,
                              configuration_sha256=sha_protocol(protocol), episodes=len(population)*len(POLICIES))
                e, step, obs = read_shard(BENCHMARK/fname, header, expected, lots)
                used.add(fname)
                index, start, length = native_steps_check(e, step, obs, SCHEDULES[scenario], population, lots)
                csv_episode_check(csv_ep, fname, lots, scenario, e)
                p_count, p_error = coding_checks(e, step, index, step["expert"][start], start, length, lots, obs)
                counts["reset_probability_nonexact_floats"] += p_count
                raw_prob_error = max(raw_prob_error, p_error)
                static_parity(e, step, obs, start, length, counts)
                counts.update(verify_event_csv(csv_event, e, step, start, length, fname, lots, scenario))
                if chunk == 0:
                    episode = np.empty((N, len(POLICIES)), dtype=e.dtype)
                    step_data = np.zeros((N*len(POLICIES), STEPS), dtype=step.dtype)
                episode[chunk:chunk+len(population)] = e.reshape(-1, len(POLICIES))
                epindex = np.repeat(np.arange(chunk*len(POLICIES), chunk*len(POLICIES)+len(e)), length)
                step_data[epindex, index] = step
                counts["episode_rows"] += len(e)
                counts["decision_rows"] += len(step)
            rows += counts["decision_rows"]
            total += counts["episode_rows"]
            evidence = dict(counts, reset_probability_max_absolute_error=raw_prob_error)
            yield Cell(lots, scenario, np.array(seeds, dtype=np.uint32), episode,
                       step_data.reshape(N, len(POLICIES), STEPS), evidence)
        require(next(csv_ep, None) is None and next(csv_event, None) is None, "Unexpected additional CSV records.")
    require(rows == source["decision_rows"] and total == source["native_episodes"]
            and len(seen_seeds) == source["unique_evaluation_seeds"] and used == set(ix), "Incomplete verified source coverage.")


def sha_protocol(protocol):
    # Cached by the stored source verification after establishing its sealed identity.
    if not hasattr(sha_protocol, "digest"):
        path = BENCHMARK / "protocol.json"
        require(read(path)["protocol"] == protocol, "Protocol changed after preflight.")
        sha_protocol.digest = sha(path)
    return sha_protocol.digest
