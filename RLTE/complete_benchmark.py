"""Complete the six PDF benchmark cases with the existing RLTE checkpoints.

Save this file in RLTE/, beside config/, simulation/, and rl_files/.
Run from the existing conda environment:

    python complete_benchmark.py --verify-only
    python complete_benchmark.py

The runner imports the existing evaluate() function. It never calls training or
router optimization. Existing document_20 results are verified and reused.
Interrupted runs resume automatically from completed batches in a new output
directory, benchmark_runs/pdf_complete. Each main case/policy has 10,000 episodes.
The default is serial CPU evaluation in stochastic mode. Optional worker counts
and batch sizes are execution settings; the PDFs do not prescribe them.
Use the same command to resume; only the worker count may change. Batches
already committed to disk are retained. Other queued/in-flight batches may
be recomputed after an interruption.

--verify-only checks saved files and provenance without importing torch/Gym or
running episodes. It does not certify model quality or complete missing cases.

The main comparison CSV reports MoE mean/std/SE/n, published LN mean/std,
signed and absolute reward differences, environment, checkpoint, seeds and mode.
The output also includes environment profiles, smoke-test trajectories, raw
rewards, summary CSV/JSON, training budgets and available Git commit hashes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np

VERSION = 2
EPISODES = 10000
MARKETS = ("noise", "flow", "strategic")
POLICIES = ("generalist", "favorable", "adverse", "moe")
SOURCES = ("simulation/agents.py", "simulation/market_gym.py", "config/config.py",
           "limit_order_book/limit_order_book.py", "rl_files/actor_critic.py",
           "rl_files/MOE.py", "rl_files/train_regime_moe.py",
           "initial_shape/noise_65.npz", "initial_shape/noise_flow_65.npz")
LN = {("noise", 20): (.61, 1.03), ("noise", 60): (-.72, .90),
      ("flow", 20): (.81, .64), ("flow", 60): (-.25, .67),
      ("strategic", 20): (1.13, 2.08), ("strategic", 60): (.23, 2.15)}
FIELDS = ("market", "seed", "reward", "discounted_return", "steps",
          "remaining_volume", "strategic_direction", "mean_weights", "mean_action",
          "passive_fill_rate", "inventory_path")
_OPTIONS = None
_BACKEND = None
_MODELS = {}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows_digest(rows):
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def case_name(lots, market):
    return "{}_{}".format(market, lots)


def key_for(lots, market, policy):
    return "{}_{}".format(case_name(lots, market), policy)


def seed_start(config, market):
    return int(config["seed"]) + 2000000 + MARKETS.index(market) * 1000000


def validate_rows(rows, lots, market, start, count):
    """Validate episode identity and recorded constraints, not only summaries."""
    if len(rows) != count:
        raise ValueError("Expected {} rows, found {}.".format(count, len(rows)))
    normalized = []
    for raw in rows:
        if not set(FIELDS).issubset(raw):
            raise ValueError("An episode is missing required fields.")
        row = {name: raw[name] for name in FIELDS}
        for name in ("mean_weights", "mean_action", "inventory_path"):
            if isinstance(row[name], str):
                row[name] = json.loads(row[name])
        for name in ("seed", "steps"):
            number = float(row[name])
            if not math.isfinite(number) or not number.is_integer():
                raise ValueError("Expected an integer episode field: " + name)
            row[name] = int(number)
        for name in ("reward", "discounted_return", "remaining_volume", "passive_fill_rate"):
            row[name] = float(row[name])
            if not math.isfinite(row[name]):
                raise ValueError("Non-finite episode value: " + name)
        if row["market"] != market or not 1 <= row["steps"] <= 10:
            raise ValueError("Incorrect market or decision count.")
        if row["remaining_volume"] != 0 or not 0 <= row["passive_fill_rate"] <= 1:
            raise ValueError("Invalid terminal inventory or passive fill rate.")
        if not math.isclose(row["reward"], row["discounted_return"], abs_tol=1e-7, rel_tol=1e-7):
            raise ValueError("Expected undiscounted benchmark with gamma=1.")
        direction = row["strategic_direction"] or None
        if (market == "strategic" and direction not in ("buy", "sell")) or (market != "strategic" and direction is not None):
            raise ValueError("Invalid strategic direction label.")
        if market == "strategic" and direction != np.random.default_rng(row["seed"]).choice(["buy", "sell"]):
            raise ValueError("Strategic benchmark direction differs from the original seeded BUY/SELL draw.")
        row["strategic_direction"] = direction
        for name, size in (("mean_weights", 3), ("mean_action", 7)):
            array = np.asarray(row[name], dtype=float)
            if array.shape != (size,) or not np.isfinite(array).all() or (array < 0).any() or not np.isclose(array.sum(), 1, atol=1e-6, rtol=0):
                raise ValueError("Invalid simplex vector: " + name)
            row[name] = array.tolist()
        path = np.asarray(row["inventory_path"], dtype=float)
        if (path.shape != (row["steps"] + 1, 2) or not np.isfinite(path).all()
                or path[0, 0] != 0 or path[0, 1] != lots or path[-1, 1] != 0
                or (path[:, 0] < 0).any() or (path[:, 0] > 150).any()
                or (np.diff(path[:, 0]) < 0).any() or (np.diff(path[:, 1]) > 0).any()
                or (path[:, 1] < 0).any() or (path[:, 1] > lots).any()):
            raise ValueError("Invalid recorded inventory trajectory.")
        row["inventory_path"] = path.tolist()
        normalized.append(row)
    normalized.sort(key=lambda row: row["seed"])
    if [row["seed"] for row in normalized] != list(range(start, start + count)):
        raise ValueError("Seeds are duplicated, missing, or from the wrong split.")
    return normalized


def read_rows(path, lots, market, start, count):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return validate_rows(list(csv.DictReader(stream)), lots, market, start, count)


def verify_npz(path, rows):
    if not Path(path).is_file():
        return
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"seeds", "rewards"}:
            raise ValueError("Unexpected raw reward archive: " + str(path))
        if data["seeds"].shape != (len(rows),) or data["rewards"].shape != (len(rows),):
            raise ValueError("Raw reward archive has the wrong episode count.")
        order = np.argsort(data["seeds"])
        if not np.array_equal(data["seeds"][order], [row["seed"] for row in rows]) or not np.allclose(data["rewards"][order], [row["reward"] for row in rows], atol=1e-10, rtol=0):
            raise ValueError("CSV and NPZ rewards/seeds disagree: " + str(path))


def summarize(rows, lots, market, policy, start, mode):
    rewards = np.asarray([row["reward"] for row in rows], dtype=float)
    sd = float(rewards.std(ddof=1)) if len(rewards) > 1 else 0.0
    ln_mean, ln_std = LN[(market, lots)]
    return {"case": case_name(lots, market), "policy": policy,
            "mean_reward": float(rewards.mean()), "std_reward": sd,
            "standard_error": sd / math.sqrt(len(rewards)), "episodes": len(rewards),
            "published_ln_mean": ln_mean, "published_ln_std": ln_std,
            "mean_minus_published_ln": float(rewards.mean()) - ln_mean,
            "absolute_reward_difference": abs(float(rewards.mean()) - ln_mean),
            "seed_start": start, "evaluation_mode": mode}


def verify_config(config, lots, sources, mode):
    expected = {"protocol": "strategic_direction_full_episode_native_v3", "num_lots": lots,
                "terminal_time": 150, "time_delta": 15, "drop_feature": None,
                "gamma": 1.0, "specialization": "full_episode_strategic_direction"}
    if any(config.get(name) != value for name, value in expected.items()) or config.get("smoke_test", False):
        raise ValueError("Checkpoint training configuration does not match the PDFs.")
    if sorted(config.get("market_types", [])) != sorted(MARKETS):
        raise ValueError("The generalist must have trained on all three markets.")
    if bool(config.get("deterministic_calibration", False)) != (mode == "deterministic"):
        raise ValueError("Evaluation mode must match the finalized router calibration.")
    if config.get("runtime", {}).get("source_sha256") != sources:
        raise ValueError("Current RLTE source differs from the checkpoint source. Use the matching project copy.")


def read_reusable(directory, config, checkpoint_sha, sources, lots, market, policy, mode, episodes):
    path = directory / (key_for(lots, market, policy) + "_episodes.csv")
    if not path.is_file():
        return None
    metadata = read_json(directory / "benchmark_metadata.json")
    if (metadata.get("kind") != "main_benchmark"
            or metadata.get("checkpoint_sha256") != checkpoint_sha
            or metadata.get("checkpoint_training_config") != config
            or metadata.get("evaluation_mode") != mode
            or metadata.get("episodes_per_case_per_policy") != episodes
            or metadata.get("runtime", {}).get("source_sha256") != sources):
        raise ValueError("Reuse metadata/checkpoint/source mismatch: " + str(directory))
    start = seed_start(config, market)
    rows = read_rows(path, lots, market, start, episodes)
    verify_npz(path.with_name(key_for(lots, market, policy) + "_rewards.npz"), rows)
    summary_path = directory / "benchmark_summary.csv"
    if summary_path.is_file():
        with summary_path.open(newline="", encoding="utf-8-sig") as stream:
            candidates = [r for r in csv.DictReader(stream)
                          if r["case"] == case_name(lots, market) and r["policy"] == policy]
        if len(candidates) > 1:
            raise ValueError("Duplicate policy entries in existing summary.")
        if candidates:
            computed = summarize(rows, lots, market, policy, start, mode)
            for name in ("mean_reward", "std_reward", "standard_error", "episodes"):
                if not math.isclose(float(candidates[0][name]), computed[name], abs_tol=1e-9, rel_tol=1e-9):
                    raise ValueError("Existing summary disagrees with its raw episodes.")
    return rows


class OutputLock:
    """OS lock is released even if the process crashes; no stale PID handling."""
    def __init__(self, directory):
        self.path = Path(directory) / "run.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, os.SEEK_END)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("Another benchmark process is using this output directory.")
        return self

    def __exit__(self, *unused):
        self.stream.close()


class Store:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.job_id = hashlib.sha256(encoded).hexdigest()
        manifest = self.directory / "completion_manifest.json"
        if manifest.exists() and read_json(manifest).get("job_id") != self.job_id:
            raise ValueError("Output belongs to another configuration/source/checkpoint. Choose another --output-dir.")
        self.manifest = manifest

    def initialize(self):
        if not self.manifest.exists():
            others = [p for p in self.directory.iterdir() if p.name != "run.lock"]
            if others:
                raise ValueError("Refusing to write into an unrelated nonempty output directory.")
            atomic_json(self.manifest, {"job_id": self.job_id, "identity": self.identity, "created_utc": stamp()})

    def marker(self, lots, market, policy):
        return self.directory / "completed" / (key_for(lots, market, policy) + ".json")

    def load_case(self, lots, market, policy, start, count):
        marker = self.marker(lots, market, policy)
        if not marker.exists():
            return None
        metadata = read_json(marker)
        name = key_for(lots, market, policy)
        expected_files = {name + "_episodes.csv", name + "_rewards.npz"}
        if (metadata.get("job_id") != self.job_id or metadata.get("case") != case_name(lots, market)
                or metadata.get("policy") != policy or metadata.get("episodes") != count
                or set(metadata.get("files", {})) != expected_files):
            raise ValueError("Completed policy belongs to another run.")
        for filename, digest in metadata["files"].items():
            if sha(self.directory / filename) != digest:
                raise ValueError("Completed result changed or is corrupt: " + filename)
        rows = read_rows(self.directory / (name + "_episodes.csv"), lots, market, start, count)
        verify_npz(self.directory / (name + "_rewards.npz"), rows)
        return rows

    def save_case(self, lots, market, policy, rows, origin):
        name = key_for(lots, market, policy)
        csv_path = self.directory / (name + "_episodes.csv")
        write_csv_atomic(csv_path, rows, FIELDS)
        npz_path = self.directory / (name + "_rewards.npz")
        temporary = npz_path.with_name(npz_path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, seeds=np.asarray([r["seed"] for r in rows], dtype=np.int64),
                     rewards=np.asarray([r["reward"] for r in rows], dtype=float))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(npz_path))
        atomic_json(self.marker(lots, market, policy), {"job_id": self.job_id,
                    "origin": origin, "case": case_name(lots, market), "policy": policy,
                    "episodes": len(rows),
                    "files": {csv_path.name: sha(csv_path), npz_path.name: sha(npz_path)}})

    def chunk_path(self, task):
        return self.directory / "batches" / key_for(task["lots"], task["market"], task["policy"]) / ("{:06d}.json".format(task["offset"]))

    def load_chunk(self, task):
        path = self.chunk_path(task)
        if not path.exists():
            return None
        data = read_json(path)
        if (data.get("job_id") != self.job_id or data.get("task") != task
                or data.get("rows_sha256") != rows_digest(data["rows"])):
            raise ValueError("Saved batch identity mismatch: " + str(path))
        return validate_rows(data["rows"], task["lots"], task["market"], task["start"], task["count"])

    def save_chunk(self, task, rows):
        rows = validate_rows(rows, task["lots"], task["market"], task["start"], task["count"])
        atomic_json(self.chunk_path(task), {"job_id": self.job_id, "task": task,
                    "rows_sha256": rows_digest(rows), "rows": rows})


def write_csv_atomic(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields or rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def register(done, lots, market, policy, rows, config, mode):
    done[(lots, market, policy)] = {
        "summary": summarize(rows, lots, market, policy, seed_start(config, market), mode),
        "rewards": np.asarray([r["reward"] for r in rows], dtype=float),
        "directions": [r["strategic_direction"] for r in rows]}


def report_provenance(store, lots, market, runtime):
    reference = store.identity["checkpoints"][str(lots)]
    config = reference["config"]
    return {"market": market, "num_lots": lots, "execution_direction": "sell",
            "terminal_time": 150, "decision_interval": 15, "max_decisions": 10,
            "drop_feature": "None", "initial_bid": 1000, "initial_ask": 1001,
            "initial_lob_file": "initial_shape/noise_65.npz" if market == "noise"
                                else "initial_shape/noise_flow_65.npz",
            "terminal": "forced_market_liquidation",
            "strategic_direction": "random_buy_sell_p_half" if market == "strategic" else "not_applicable",
            "checkpoint_sha256": reference["sha256"],
            "training_git_commit": config.get("runtime", {}).get("git_commit"),
            "evaluation_git_commit": (runtime or {}).get("git_commit"),
            "seed_end": seed_start(config, market) + store.identity["episodes"] - 1}


def write_reports(store, done, total_policies, cached_episodes, runtime=None, finalized=False):
    ordered = sorted(done, key=lambda k: (k[0], MARKETS.index(k[1]), POLICIES.index(k[2])))
    summaries = [dict(done[key]["summary"], **report_provenance(store, key[0], key[1], runtime))
                 for key in ordered]
    if summaries:
        write_csv_atomic(store.directory / "benchmark_summary.csv", summaries)
    comparisons = []
    for lots in (20, 60):
        for market in MARKETS:
            g, m = done.get((lots, market, "generalist")), done.get((lots, market, "moe"))
            if g is None or m is None:
                continue
            if market == "strategic" and g["directions"] != m["directions"]:
                raise ValueError("Strategic direction differs across matching policy seeds.")
            difference = m["rewards"] - g["rewards"]
            n = len(difference)
            se = float(difference.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
            comparisons.append({"case": case_name(lots, market), "episodes_per_policy": n,
                "generalist_mean": g["summary"]["mean_reward"], "moe_mean": m["summary"]["mean_reward"],
                "moe_std": m["summary"]["std_reward"], "moe_standard_error": m["summary"]["standard_error"],
                "moe_minus_generalist": float(difference.mean()), "paired_standard_error": se,
                "paired_ci95_low": float(difference.mean()) - 1.96 * se,
                "paired_ci95_high": float(difference.mean()) + 1.96 * se,
                "published_ln_mean": LN[(market, lots)][0], "published_ln_std": LN[(market, lots)][1],
                "moe_minus_published_ln": m["summary"]["mean_minus_published_ln"],
                "absolute_reward_difference": m["summary"]["absolute_reward_difference"],
                "seed_start": m["summary"]["seed_start"], "evaluation_mode": m["summary"]["evaluation_mode"],
                **report_provenance(store, lots, market, runtime)})
    if comparisons:
        write_csv_atomic(store.directory / "comparison_six_cases.csv", comparisons)
    complete = finalized and len(done) == total_policies
    metadata = {"job_id": store.job_id, "kind": "main_benchmark_six_cases", "complete": complete,
                "episodes_per_case_per_policy": store.identity["episodes"],
                "identity": store.identity, "evaluation_runtime": runtime,
                "std_convention": "sample standard deviation, ddof=1; SE=std/sqrt(n)",
                "published_ln_source": "Benchmark-Setup-RLTE, Table 1; published values, not rerun here",
                "training_budgets": {lots: reference["config"].get("training_stats", {})
                                     for lots, reference in store.identity["checkpoints"].items()},
                "environment_evidence": {name: sha(store.directory / name)
                                         for name in ("environment_profiles.json", "environment_validation.json", "smoke_test_results.json")
                                         if (store.directory / name).is_file()},
                "paired_interval_method": "mean difference +/- 1.96 * paired SE, conditional on these trained checkpoints"}
    atomic_json(store.directory / "benchmark_summary.json", {"metadata": metadata, "results": summaries})
    atomic_json(store.directory / "status.json", {"updated_utc": stamp(), "complete": complete,
                "completed_policy_cases": len(done), "expected_policy_cases": total_policies,
                "completed_cases": len(comparisons), "expected_cases": 6,
                "saved_episodes": cached_episodes, "expected_episodes": total_policies * store.identity["episodes"]})


def write_smoke_results(store):
    """Package the backend's actual environment rollouts, not a model-quality claim."""
    validation_path = store.directory / "environment_validation.json"
    profiles_path = store.directory / "environment_profiles.json"
    validation = read_json(validation_path)
    profiles = read_json(profiles_path)["profiles"]
    expected = {}
    for lots in (20, 60):
        for market, direction in (("strategic", "buy"), ("strategic", "sell"),
                                  ("noise", None), ("flow", None), ("strategic", None)):
            name = case_name(lots, market) + ("_" + direction if direction else "")
            expected[name] = (lots, market, direction)
    if (validation.get("status") != "passed"
            or validation.get("runtime", {}).get("source_sha256") != store.identity["source_sha256"]
            or len(profiles) != len(expected) or {p["case"] for p in profiles} != set(expected)):
        raise ValueError("Environment evidence is incomplete or belongs to different source.")
    for profile in profiles:
        lots, market, direction = expected[profile["case"]]
        required = {"num_lots": lots, "market": market, "forced_direction": direction,
                    "terminal_time": 150, "time_delta": 15, "drop_feature": None,
                    "action_dim": 7, "observation_dim": 27 + 2 * lots,
                    "execution_direction": "sell", "initial_bid": 1000, "initial_ask": 1001,
                    "terminal": "forced_market_liquidation"}
        if any(profile.get(name) != value for name, value in required.items()):
            raise ValueError("Environment profile differs from the benchmark setup.")
    checks = validation.get("checks", [])
    pairs = {(name, allocation) for name in expected for allocation in ("inactive", "uniform")}
    if len(checks) != len(pairs) or {(c["case"], c["allocation"]) for c in checks} != pairs:
        raise ValueError("Expected inactive/uniform smoke checks for all ten environment profiles.")
    for check in checks:
        lots = expected[check["case"]][0]
        trajectory = np.asarray(check["trajectory"], dtype=float)
        if (check.get("passed") is not True or trajectory.ndim != 2 or trajectory.shape[1] != 3
                or not 1 <= len(trajectory) <= 10 or not np.isfinite(trajectory).all()
                or not np.array_equal(trajectory[:, 0], np.arange(1, len(trajectory) + 1) * 15)
                or trajectory[-1, 1] != 0 or (trajectory[:, 1] < 0).any()
                or (trajectory[:, 1] > lots).any() or (np.diff(trajectory[:, 1]) > 0).any()):
            raise ValueError("Invalid recorded smoke-test trajectory.")
        if check["allocation"] == "inactive" and (len(trajectory) != 10 or not np.all(trajectory[:-1, 1] == lots)):
            raise ValueError("Inactive smoke test did not preserve inventory until terminal liquidation.")
    result = {"job_id": store.job_id, "status": "passed", "kind": "environment_smoke_test",
              "split": "technical_environment_validation_not_test", "used_for_model_selection": False,
              "environment_profiles": len(profiles), "checks_passed": len(checks),
              "rollouts_including_same_seed_replay": 2 * len(checks),
              "checked_by_backend": ["reset", "step", "termination", "terminal_inventory",
                                     "reward_accumulation", "finite_observation_and_action", "same_seed_replay"],
              "source_results": {validation_path.name: sha(validation_path), profiles_path.name: sha(profiles_path)},
              "runtime": validation["runtime"], "checks": checks}
    atomic_json(store.directory / "smoke_test_results.json", result)
    return result


def worker_setup(options):
    global _OPTIONS, _BACKEND, _MODELS
    _OPTIONS, _BACKEND, _MODELS = options, None, {}
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def backend_and_model(lots):
    global _BACKEND
    if _BACKEND is None:
        project = Path(_OPTIONS["project"])
        sys.path.insert(0, str(project))
        sys.path.insert(0, str(project / "rl_files"))
        spec = importlib.util.spec_from_file_location("_rlte_completion_backend", project / "rl_files/train_regime_moe.py")
        _BACKEND = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_BACKEND)
        _BACKEND.torch.set_num_threads(_OPTIONS["threads"])
    if lots not in _MODELS:
        reference = _OPTIONS["checkpoints"][str(lots)]
        model, config = _BACKEND.RegimeMoE.load(Path(reference["path"]), _OPTIONS["device"])
        if config != reference["config"]:
            raise ValueError("Checkpoint payload and training_config.json disagree.")
        args = selected_args(lots, config, "noise")
        _BACKEND.verify_checkpoint(config, model, args)
        _MODELS[lots] = model
    return _BACKEND, _MODELS[lots]


def selected_args(lots, config, market):
    return SimpleNamespace(num_lots=lots, terminal_time=150, time_delta=15, drop_feature=None,
        gamma=1.0, seed=int(config["seed"]), market_types=[market], device=_OPTIONS["device"],
        deterministic=_OPTIONS["mode"] == "deterministic")


def run_batch(task):
    backend, model = backend_and_model(task["lots"])
    config = _OPTIONS["checkpoints"][str(task["lots"])]["config"]
    args = selected_args(task["lots"], config, task["market"])
    result = backend.evaluate(model, args, task["count"], task["start"], task["policy"])
    return task, result["rows"]


def iterate_pool(tasks, options, workers):
    """Keep main process responsive; workers only return episode data."""
    pool = mp.get_context("spawn").Pool(workers, worker_setup, (options,))
    iterator = pool.imap_unordered(run_batch, tasks, chunksize=1)
    remaining, last_heartbeat = len(tasks), time.monotonic()
    try:
        while remaining:
            try:
                value = iterator.next(timeout=5)
            except mp.TimeoutError:
                if time.monotonic() - last_heartbeat >= 30:
                    print("[waiting] {} batches outstanding; no new batch finished in the last 30 seconds.".format(remaining), flush=True)
                    last_heartbeat = time.monotonic()
                continue
            remaining -= 1
            last_heartbeat = time.monotonic()
            yield value
        pool.close()
        pool.join()
    finally:
        # terminate/join also handles Ctrl+C without waiting for the full queue.
        pool.terminate()
        pool.join()


def parallel_parity(store, options, pending_lots, workers):
    path = store.directory / "parallel_validation.json"
    if path.exists():
        existing = read_json(path)
        if existing.get("job_id") == store.job_id and existing.get("passed"):
            return
    tasks = []
    for lots in sorted(pending_lots):
        config = options["checkpoints"][str(lots)]["config"]
        for market in MARKETS:
            for policy in ("generalist", "moe"):
                tasks.append({"lots": lots, "market": market, "policy": policy,
                    "offset": 0, "count": 2,
                    "start": int(config["seed"]) + 6000000 + lots * 10000 + MARKETS.index(market) * 100})
    print("[check] Comparing serial/parallel execution on separate technical-validation seeds...", flush=True)
    serial = {}
    for index, task in enumerate(tasks, 1):
        _, rows = run_batch(task)
        serial[key_for(task["lots"], task["market"], task["policy"])] = rows
        print("[check] serial {}/{}".format(index, len(tasks)), flush=True)
    checked = 0
    for task, rows in iterate_pool(tasks, options, workers):
        expected = serial[key_for(task["lots"], task["market"], task["policy"])]
        if rows != expected:
            raise ValueError("Serial/parallel results differ. Stop and investigate; use --workers 1 for serial execution.")
        checked += len(rows)
    atomic_json(path, {"job_id": store.job_id, "passed": True,
                      "episodes_compared": checked, "split": "technical_validation_not_test", "workers": workers})
    print("PARALLEL VALIDATION PASSED", flush=True)


def tasks_for(lots, market, policy, config, episodes, batch_size):
    start = seed_start(config, market)
    return [{"lots": lots, "market": market, "policy": policy, "offset": offset,
             "start": start + offset, "count": min(batch_size, episodes - offset)}
            for offset in range(0, episodes, batch_size)]


def complete(options, store, reuse_dirs, workers, batch_size, verify_only=False):
    configs = {int(lots): data["config"] for lots, data in options["checkpoints"].items()}
    episodes, done, scheduled, groups, counters = store.identity["episodes"], {}, [], {}, {}
    cached = 0
    runtime = read_json(store.directory / "evaluation_runtime.json") if (store.directory / "evaluation_runtime.json").exists() else None
    for lots in (20, 60):
        config = configs[lots]
        for market in MARKETS:
            for policy in POLICIES:
                key = (lots, market, policy)
                name = key_for(*key)
                rows = store.load_case(lots, market, policy, seed_start(config, market), episodes)
                origin = "completed_output"
                if rows is None:
                    for directory in reuse_dirs:
                        rows = read_reusable(directory, config, options["checkpoints"][str(lots)]["sha256"],
                                             store.identity["source_sha256"], lots, market, policy, options["mode"], episodes)
                        if rows is not None:
                            origin = {"kind": "reused_main_benchmark", "directory": str(directory.resolve()),
                                      "benchmark_metadata": read_json(directory / "benchmark_metadata.json")}
                            break
                if rows is not None:
                    if not verify_only and origin != "completed_output":
                        store.save_case(lots, market, policy, rows, origin)
                    register(done, lots, market, policy, rows, config, options["mode"])
                    cached += episodes
                    print("[reuse] {}: {} episodes verified".format(name, episodes), flush=True)
                    continue
                groups[key] = tasks_for(lots, market, policy, config, episodes, batch_size)
                counters[key] = 0
                for task in groups[key]:
                    rows = store.load_chunk(task)
                    if rows is None:
                        scheduled.append(task)
                    else:
                        counters[key] += len(rows)
                        cached += len(rows)
    print("[coverage] {}/24 policy cases complete; {}/{} episodes saved.".format(len(done), cached, 24 * episodes), flush=True)
    if verify_only:
        print("VERIFY PASSED. Missing cases require model evaluation; no episodes were run.", flush=True)
        return {"completed_policy_cases": len(done), "saved_episodes": cached, "scheduled_batches": len(scheduled)}
    write_reports(store, done, 24, cached, runtime)

    def finish_ready(key):
        if counters[key] != episodes:
            return
        rows = []
        for task in groups[key]:
            part = store.load_chunk(task)
            if part is None:
                raise ValueError("A completed policy is missing a batch.")
            rows.extend(part)
        lots, market, policy = key
        rows = validate_rows(rows, lots, market, seed_start(configs[lots], market), episodes)
        store.save_case(lots, market, policy, rows, "verified_batches")
        register(done, lots, market, policy, rows, configs[lots], options["mode"])
        result = done[key]["summary"]
        print("[{}] {}: mean={:.6f} std={:.6f} n={}".format(case_name(lots, market), policy,
                  result["mean_reward"], result["std_reward"], result["episodes"]), flush=True)
        write_reports(store, done, 24, cached, runtime)

    for key in groups:
        finish_ready(key)
    global _OPTIONS, _BACKEND, _MODELS
    _OPTIONS, _BACKEND, _MODELS = options, None, {}
    for lots in (20, 60):
        backend, _ = backend_and_model(lots)
    actual_runtime = backend.runtime_metadata()
    if runtime is not None and runtime["versions"] != actual_runtime["versions"]:
        raise ValueError("Runtime library versions changed during a resumed benchmark. Use the original environment.")
    runtime = actual_runtime
    atomic_json(store.directory / "evaluation_runtime.json", runtime)
    validation = store.directory / "environment_validation.json"
    if not validation.exists() or not (store.directory / "environment_profiles.json").exists():
        backend.validate_environments(selected_args(20, configs[20], "noise"), store.directory)
    write_smoke_results(store)
    if scheduled:
        pending_lots = {task["lots"] for task in scheduled}
        if workers > 1:
            parallel_parity(store, options, pending_lots, workers)
        started = time.monotonic()
        for task, rows in iterate_pool(scheduled, options, workers):
            store.save_chunk(task, rows)
            key = (task["lots"], task["market"], task["policy"])
            counters[key] += len(rows)
            cached += len(rows)
            print("[progress] {}: {}/{}; total {}/{}; elapsed {:.1f} min".format(
                  key_for(*key), counters[key], episodes, cached, 24 * episodes,
                  (time.monotonic() - started) / 60), flush=True)
            finish_ready(key)
            write_reports(store, done, 24, cached, runtime)
    if len(done) != 24:
        raise RuntimeError("Benchmark is incomplete; rerun the same command to continue.")
    for data in options["checkpoints"].values():
        if sha(data["path"]) != data["sha256"]:
            raise ValueError("A checkpoint changed while the benchmark was running.")
    current_sources = {name: sha(Path(options["project"]) / name) for name in SOURCES}
    if current_sources != store.identity["source_sha256"]:
        raise ValueError("RLTE source changed during evaluation; results need review.")
    write_reports(store, done, 24, cached, runtime, finalized=True)
    print("BENCHMARK COMPLETE: six market/inventory cases, four policies, {} episodes each.".format(episodes), flush=True)
    print("Output:", store.directory.resolve(), flush=True)
    print("Main comparison: comparison_six_cases.csv", flush=True)
    return {"completed_policy_cases": len(done), "saved_episodes": cached, "scheduled_batches": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint-20", type=Path, default=Path("moe_runs/document_20/moe_checkpoint.pt"))
    parser.add_argument("--checkpoint-60", type=Path, default=Path("moe_runs/document_60/moe_checkpoint.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_runs/pdf_complete"))
    parser.add_argument("--reuse-dir", type=Path, action="append", help="Repeat for existing main benchmark directories; defaults to document_20/document_60.")
    parser.add_argument("--workers", default="1", help="Default: 1 (serial). Optional auto uses at most four CPU processes.")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--evaluation-mode", choices=("stochastic", "deterministic"), default="stochastic")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    project = args.project.resolve()
    relative = lambda path: path.resolve() if path.is_absolute() else (project / path).resolve()
    try:
        workers = max(1, min(4, (os.cpu_count() or 1) // 2)) if args.workers == "auto" else int(args.workers)
        if workers < 1 or args.batch_size < 1 or args.batch_size > EPISODES or args.torch_threads < 1:
            raise ValueError("Worker/thread counts must be positive; batch size must be 1..10000.")
        if args.device == "cuda" and workers != 1:
            raise ValueError("Use --workers 1 with CUDA.")
        sources = {name: sha(project / name) for name in SOURCES}
        checkpoints = {}
        for lots, path in ((20, args.checkpoint_20), (60, args.checkpoint_60)):
            path = relative(path)
            config = read_json(path.parent / "training_config.json")
            verify_config(config, lots, sources, args.evaluation_mode)
            checkpoints[str(lots)] = {"path": str(path), "sha256": sha(path), "config": config}
        identity = {"version": VERSION, "runner_sha256": sha(Path(__file__)), "episodes": EPISODES,
                    "source_sha256": sources, "evaluation_mode": args.evaluation_mode,
                    "device": args.device, "torch_threads": args.torch_threads, "batch_size": args.batch_size,
                    "checkpoints": {lots: {k: value[k] for k in ("sha256", "config")} for lots, value in checkpoints.items()}}
        store = Store(relative(args.output_dir), identity)
        directories = args.reuse_dir or [Path("benchmark_runs/document_20"), Path("benchmark_runs/document_60")]
        if args.reuse_dir and any(not relative(p).is_dir() for p in directories):
            raise ValueError("An explicit --reuse-dir does not exist.")
        directories = [relative(p) for p in directories if relative(p).is_dir()]
        if store.directory.resolve() in directories:
            raise ValueError("Use a new output directory, not an original reuse directory.")
        options = {"project": str(project), "checkpoints": checkpoints, "device": args.device,
                   "threads": args.torch_threads, "mode": args.evaluation_mode}
        print("RLTE PDF completion: workers={}, episodes/policy={}, output={}".format(workers, EPISODES, store.directory), flush=True)
        if args.verify_only:
            complete(options, store, directories, workers, args.batch_size, True)
        else:
            with OutputLock(store.directory):
                # Check again under the lock, before touching any result files.
                store = Store(store.directory, identity)
                store.initialize()
                try:
                    complete(options, store, directories, workers, args.batch_size)
                except KeyboardInterrupt:
                    print("\nStopped. Completed batches are saved. Rerun the same command to resume.", flush=True)
                    return 130
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print("ERROR:", exc, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
