
"""Immutable protocol and checkpoint publication for a frozen Dynamic Strategic comparison."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

OWNER = Path(__file__).resolve().parents[1]
RUNS = OWNER.parent
ROOT = RUNS.parent
REPO = ROOT.parent
SOURCE = RUNS / "regime_classifier_5s_v1"
MANIFESTS = OWNER / "manifests"
SCHEMA = "dynamic_strategic_classifier5s_10k_v1"
TRAINING_RECEIPT_SHA256 = "d7c5f00344252f7f62d4d4f6206ac41a9c47f6e3a792695a7bab6868fef68654"
POLICIES = ("G", "F", "A", "Static-Old", "Hybrid-Old", "Static-5s", "Hybrid-5s")
LOTS = (20, 60)
SCHEDULES = {"single": (75,), "double": (45, 90), "triple": (30, 66, 102)}
CELLS = tuple((lots, scenario) for lots in LOTS for scenario in SCHEDULES)
PER_CELL = 10_000
BATCH = 64
WORKERS = 8
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 50271102
ALPHA = .05
CONTRASTS = (("Hybrid-5s", "Hybrid-Old"), ("Hybrid-5s", "Static-5s"),
             ("Hybrid-5s", "G"), ("Static-5s", "Static-Old"))
EVAL_START = 4_012_000_000
SMOKE_START = 4_012_100_000
SMOKE_PER_CELL = 2
TOTAL = PER_CELL * len(CELLS) * len(POLICIES)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        value = hashlib.file_digest(source, "sha256").hexdigest()
        after = os.fstat(source.fileno())
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"File changed during SHA-256: {path}")
    return value


def hash_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    require(record.pop("payload_sha256", None) == hash_value(record), f"Sealed receipt checksum mismatch: {path}")
    return record


@contextmanager
def atomic_file(path, text=False):
    """Publish a fresh immutable file without replacing an existing name."""
    require(path.resolve().is_relative_to(OWNER) and not path.exists() and not path.is_symlink(), f"Unsafe destination: {path}")
    mode = "w" if text else "wb"
    settings = dict(encoding="utf-8", newline="\n") if text else {}
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=".pending-", delete=False, **settings) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink()


def seal(path, record):
    with atomic_file(path, text=True) as stream:
        json.dump(dict(record, payload_sha256=hash_value(record)), stream, indent=2, allow_nan=False)
        stream.write("\n")


def blocks():
    return {f"{lots}/{scenario}/{role}": dict(start=start + i * count, capacity=count)
            for i, (lots, scenario) in enumerate(CELLS)
            for role, start, count in (("evaluation", EVAL_START, PER_CELL), ("smoke", SMOKE_START, SMOKE_PER_CELL))}


def source_receipt(full=False):
    path = SOURCE / "complete.json"
    require(sha(path) == TRAINING_RECEIPT_SHA256, "Training completion receipt changed or is not the sealed 5s experiment.")
    receipt = read(path)
    require(receipt["status"] == "complete" and receipt["reward_benchmark_run"] is False
            and set(receipt["fitted_models"]) == {"Static-5s20", "Static-5s60", "Temporal-5s20", "Temporal-5s60"},
            "Incomplete or incompatible frozen 5s input owner.")
    for name, digest in receipt["artifact_sha256"].items():
        item = SOURCE / name
        require(item.resolve().is_relative_to(SOURCE) and not item.is_symlink(), f"Invalid sealed training path: {name}")
        if full or name.startswith(("code/", "models/", "manifests/", "evaluation/run_config.json")):
            require(sha(item) == digest, f"Sealed training artifact changed: {name}")
    return receipt


def use_frozen_modules():
    require(sys.dont_write_bytecode and OWNER.name == SCHEMA and not OWNER.is_symlink(), "Run from the isolated owner with Python -B.")
    code = SOURCE / "code"
    if str(code) not in sys.path:
        # Child processes import the same sealed modules and are never given fitting entry points.
        source_receipt()
        sys.path.insert(1, str(code))
        sys.path.insert(1, str(ROOT))


def pristine_protocol():
    return {
        "schema": SCHEMA,
        "market": "native Dynamic Strategic",
        "lots_and_observation_width": {"20": 67, "60": 147},
        "execution_direction": "SELL", "initial_strategic_direction": "natural seeded BUY/SELL",
        "horizon_seconds": 150, "decision_seconds": 5, "warmup_seconds": 15, "strategic_cadence_seconds": 3,
        "schedules": {name: list(times) for name, times in SCHEDULES.items()},
        "expert_action_path": "sealed lot-specific deterministic CUDA batch-one inference",
        "workers": WORKERS, "policy_order": list(POLICIES), "action_dimension": 7,
        "thresholds": {"A_probability_buy_lte": .20, "F_probability_buy_gte": .60, "otherwise": "G"},
        "consecutive_confirmations": 2,
        "episodes": TOTAL, "seeds_per_cell": PER_CELL, "smoke_seeds_per_cell": SMOKE_PER_CELL,
        "seed_blocks": blocks(), "batch_seeds": BATCH, "training_receipt_sha256": TRAINING_RECEIPT_SHA256,
        "primary": {
            "contrasts": [list(pair) for pair in CONTRASTS], "population": "ALL seeds including early completion",
            "family": "24 two-sided comparisons across six inventory/schedule cells and four contrasts",
            "paired_bootstrap_replicates": BOOTSTRAPS, "unit": "matched seed within cell",
            "rng": "NumPy PCG64 with SeedSequence initialized from bootstrap seed, cell and population index",
            "bootstrap_seed": BOOTSTRAP_SEED, "alpha": ALPHA,
            "raw_interval": "percentile paired bootstrap CI95",
            "adjustment": "one familywise 95% simultaneous interval by maximum absolute centered bootstrap mean / observed SE",
            "subgroups": "Initial BUY/SELL descriptive, with raw intervals only",
        },
        "classification": "Old and new on identical observations. Reset one row per seed. Later and post-reversal on frozen G/F/A states, equal seed weight, then equal weight per observed source and decision in slice.",
        "switching": "Realized policy trajectories; opportunity requires the pre-reversal expert differ from the target and at least two post-reversal decisions before the next reversal; delays conditional on observed matches.",
        "tail": "Mean of ceil(5% * n) smallest rewards or paired differences; additionally report minimum.",
    }


def verify_sources(pins):
    require(pins and all(sha(OWNER / path) == expected for path, expected in pins.items()), "Benchmark implementation changed after registration.")
