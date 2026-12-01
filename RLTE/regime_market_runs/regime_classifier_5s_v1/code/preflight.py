"""Verify the historical inputs and register new seed roles before any simulation."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from integrity import digest, fingerprint, now, read_sealed, require, write_sealed
import protocol as p

sys.path.insert(0, str(p.ROOT))
from experiments.dynamic import evaluate_dynamic_strategic as native
from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor
from regimemoe.environments.dynamic import dynamic_strategic as dynamic


MANIFESTS = p.OWNER / "manifests"
PINS = dict(native.RECEIPT_PINS, **{
    "dynamic_strategic_phase1_validation_retry_v3": "33a2be97f30864b2c2dac28fafc97cd1e9292f373afa5e275464e092be2135c8",
    "dynamic_strategic_phase2a_pilot_v1": "73d4151ebe53476c16ea55c522329879e2f674e79b7424c2b9ae93e421a47668",
    "dynamic_strategic_phase2a_5s_pilot_v1": "b2a7fb1db5f14b2d09d94ae92c206fa536f318b7db1cb85841346468ad1fec22",
    "strategic20_10k_reproduction_postmigration_v1": "c863ae12ebbda9ffae07a6f215546300976a5f4989eba002cce9457d7ef512d2",
    "strategic60_10k_reproduction_postmigration_v1": "c62cad0f158443ee742c622dddfcca91997958f863cc7043ea397ac22ec4fcfd",
})


def git_state():
    def query(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(p.REPO),
                                        "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", *args],
                                       env=dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1"),
                                       text=True).splitlines()

    status = query("status", "--porcelain=v1", "--branch", "--untracked-files=normal")
    owner = p.OWNER.relative_to(p.REPO).as_posix() + "/"
    return dict(branch=query("symbolic-ref", "--short", "HEAD")[0], head=query("rev-parse", "HEAD")[0],
                status=[line for line in status if line.removeprefix("?? ") != owner])


def historical_receipts():
    result = {}
    for name, expected in PINS.items():
        owner = p.RUNS / name
        path = owner / "complete.json"
        require(not owner.is_symlink() and digest(path) == expected, f"Historical completion changed: {owner}")
        receipt = read_sealed(path)
        require(receipt["status"] in ("PASS", "complete", "frozen"), f"Incomplete historical owner: {owner}")
        for name_in_receipt, sha in receipt["artifact_sha256"].items():
            artifact = owner / name_in_receipt
            require(artifact.resolve().is_relative_to(owner) and not artifact.is_symlink() and digest(artifact) == sha,
                    f"Historical artifact changed: {artifact}")
        result[name] = dict(complete_sha256=expected, status=receipt["status"], artifacts=len(receipt["artifact_sha256"]))
    return result


def schedules(lots, split):
    for index, seed in enumerate(p.split_seeds(lots, split)):
        if split == "SMOKE" and index < 2:
            scenario = "timing_probe"
            config = dynamic.RegimeConfig(mode="fixed", switch_times_seconds=(15, 76, 105))
        else:
            scenario = p.SCENARIOS[index % len(p.SCENARIOS)]
            if scenario == "stationary":
                config = dynamic.RegimeConfig()
            elif scenario.startswith("fixed"):
                variants = p.FIXED_TIMES[int(scenario[-1])]
                config = dynamic.RegimeConfig(mode="fixed",
                    switch_times_seconds=variants[index // len(p.SCENARIOS) % len(variants)],
                    min_regime_duration_seconds=p.MIN_DWELL)
            else:
                config = dynamic.RegimeConfig(mode="seeded_random", num_switches=int(scenario[-1]),
                                               min_regime_duration_seconds=p.MIN_DWELL)
        yield scenario, dynamic.materialize_schedule(seed, config)


def verify_allocation(audit, baseline):
    require(audit["audit_schema"] == "specialist_seed_preflight_v2" and audit["roots"] == [str(p.REPO)]
            and audit["excluded"] == [str(p.OWNER)] and audit["global_history"] == "unverified"
            and not audit["machine_certifies_globally_unseen"] and not audit["source_references"],
            "Unexpected seed history scope or a proposed seed appears in historical source.")
    auditor.require_clean_audit(audit)
    skipped = {".git", "__pycache__", ".venv", "node_modules"}
    expected = {key: sha for key, sha in baseline["files"].items() if not (skipped & set(Path(key).parts))}
    checked = {Path(item["path"]).relative_to(p.REPO).as_posix(): item["sha256"] for item in audit["inventory"]}
    require(len(checked) == len(audit["inventory"]) and checked == expected,
            "The seed audit did not match the protected workspace inventory.")
    require(set(audit["candidates"]) == set(p.blocks()), "Missing or unexpected seed roles.")
    seen = set()
    for key, block in p.blocks().items():
        start, count = block["start"], block["capacity"]
        entry = audit["candidates"][key]
        require(entry == dict(seed_start=start, seed_end=start + count - 1, capacity=count,
                              overlaps=[], local_status="no_local_collision_found"), f"Unverified seed role: {key}")
        seeds = set(range(start, start + count))
        require(not seen & seeds and 0 <= start < start + count <= 2**32, f"Overlapping or invalid seed role: {key}")
        seen.update(seeds)


def verified_manifest():
    manifest = read_sealed(MANIFESTS / "seed_manifest.json")
    require(manifest["schema"] == p.SCHEMA and manifest["seed_audit_sha256"] == digest(MANIFESTS / "seed_audit.json")
            and manifest["baseline_sha256"] == digest(MANIFESTS / "workspace_before.json")
            and manifest["protocol_sha256"] == digest(p.OWNER / "code/protocol.py"), "Seed registration changed.")
    for lots in p.LOTS:
        for split in p.SIZES:
            saved = manifest["seed_blocks"][f"{lots}/{split}"]
            actual = [dict(scenario=scenario, schedule=plan.record()) for scenario, plan in schedules(lots, split)]
            require(saved["seeds"] == list(p.split_seeds(lots, split))
                    and fingerprint(saved["plans"]) == fingerprint(actual), f"Schedule manifest changed: {lots}/{split}")
    return manifest


def main():
    baseline_path = MANIFESTS / "workspace_before.json"
    baseline = read_sealed(baseline_path)
    require(sys.dont_write_bytecode and p.OWNER.name == "regime_classifier_5s_v1"
            and not (MANIFESTS / "seed_manifest.json").exists(), "Use the new isolated owner and -B once for seed registration.")
    start = git_state()
    git_record = MANIFESTS / "git_state_before.json"
    if git_record.exists():
        require(read_sealed(git_record) == start, "Git state changed since the first preflight.")
    else:
        write_sealed(git_record, start)
    histories = historical_receipts()
    write_sealed(MANIFESTS / "historical_receipts.json", dict(receipts=histories))
    print(f"[history] verified {len(histories)} sealed benchmark/model receipts at {start['head']}", flush=True)
    with native.allocation_locks():
        print("[seed audit] scanning the repository for training, development, test and smoke collisions", flush=True)
        audit = auditor.audit_seed_history([p.REPO], p.blocks(), exclude=[p.OWNER])
        write_sealed(MANIFESTS / "seed_audit.json", audit)
        verify_allocation(audit, baseline)
        roles = {}
        for lots in p.LOTS:
            for split in p.SIZES:
                key = f"{lots}/{split}"
                roles[key] = dict(**p.blocks()[key], count=p.SIZES[split], seeds=list(p.split_seeds(lots, split)),
                                  plans=[dict(scenario=name, schedule=plan.record()) for name, plan in schedules(lots, split)])
        write_sealed(MANIFESTS / "seed_manifest.json", dict(schema=p.SCHEMA, seed_blocks=roles,
            local_status="no_local_collision_found", global_history="unverified", history_gaps=len(audit["coverage_gaps"]),
            seed_audit_sha256=digest(MANIFESTS / "seed_audit.json"), baseline_sha256=digest(baseline_path),
            protocol_sha256=digest(p.OWNER / "code/protocol.py"), recorded_at_utc=now()))
    print(f"[seed audit] {sum(row['count'] for row in roles.values())} disjoint local seeds registered. "
          f"{len(audit['coverage_gaps'])} coverage gaps; global_history=unverified", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        failure = MANIFESTS / ("preflight_failure_02.json" if (MANIFESTS / "preflight_failure.json").exists()
                               else "preflight_failure.json")
        write_sealed(failure, dict(status="FAIL", error=str(error), verified_at_utc=now()))
        raise
