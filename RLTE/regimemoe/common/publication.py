"""Pinned parameters and seed cohorts for the publication entry points."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path


PROTOCOL_DIR = Path(__file__).resolve().parents[2] / "experiments" / "protocols"
PROTOCOL_HASHES = {
    "expert_training": "4fb79b98b0f2485d0fb5c6e9838b6fa1540d713e38b332f8d7884b8bba014d00",
    "classifier_training": "fd4d764927a4891f01b051dfa8a2c43d77d812ca2cba6b5bf236c713c115664b",
    "evaluation": "97dc246d10ae212237ce7b9aa0fba5b7ab4133843012ff974d4ff7cded3dc779",
}


def load_protocol(name):
    expected = PROTOCOL_HASHES[name]
    raw = (PROTOCOL_DIR / f"{name}.json").read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Publication configuration is corrupted or has changed: {name}")
    config = json.loads(raw)
    if config["schema"] != 1:
        raise ValueError(f"Unknown publication configuration schema: {name}")
    return config


def cohort_seeds(block):
    count = block["count"]
    return list(block["seeds"]) if "seeds" in block else list(range(block["start"], block["start"] + count))


def require_unreserved(blocks):
    """Reject published seed reservations even when the run archives are absent."""
    expert = load_protocol("expert_training")
    classifier = load_protocol("classifier_training")
    reserved = [
        (f"expert/{q}/{role}", block)
        for q, plan in expert["seed_plans"].items() for role, block in plan.items()
    ]
    reserved.extend((f"classifier/{kind}/{q}/{role}", block)
                    for kind, inventories in classifier.items() if kind != "schema"
                    for q, spec in inventories.items() for role, block in spec["partitions"].items())
    reserved.extend(load_protocol("evaluation")["seed_cohorts"].items())
    for name, block in blocks.items():
        start, capacity = block["start"], block["capacity"]
        if type(start) is not int or type(capacity) is not int or not 0 <= start < start + capacity <= 2**32:
            raise ValueError(f"Invalid seed reservation: {name}")
        for role, prior in reserved:
            hit = (any(start <= seed < start + capacity for seed in prior["seeds"])
                   if "seeds" in prior else start < prior["start"] + prior["capacity"]
                   and prior["start"] < start + capacity)
            if hit:
                raise ValueError(f"Seed reservation {name} overlaps published {role}.")


@contextmanager
def seed_registration_lock(runs):
    """Serialize local seed audits and new ownership records."""
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / ".publication_seed_allocation.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
