
"""Preflight, execute or resume the frozen 5-second Dynamic Strategic reward benchmark."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import numpy as np

import reward10k_protocol as spec
from reward10k_protocol import MANIFESTS, OWNER, require, seal, sha, read
from reward10k_integrity import git_verify, scientific_verify, utc, verified_seeds
import reward10k_native as native
from reward10k_storage import batch_header, batches, load_batch, validate, write_batch

CONFIG = OWNER / "protocol.json"
INPUTS = OWNER / "input_identity.json"
SMOKE = OWNER / "smoke_verification.json"
STARTED = OWNER / "evaluation_started.json"
TRACKED = ("reward10k_protocol.py", "reward10k_integrity.py", "reward10k_native.py",
           "reward10k_storage.py", "reward10k_results.py", "run_reward10k.py", "test_reward10k.py")


def source_pins():
    return {f"code/{name}": sha(OWNER / "code" / name) for name in TRACKED}


def require_wsl():
    require(sys.dont_write_bytecode and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
            "Use the no-bytecode WSL environment and the original deterministic CUDA settings.")
    require(OWNER.is_dir() and not OWNER.is_symlink() and not (OWNER / "complete.json").exists(),
            "Missing output owner or already complete.")


@contextmanager
def lock_owner():
    path = OWNER / ".benchmark.lock"
    try:
        file = path.open("xb")
    except FileExistsError:
        file = path.open("rb")
    with file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def frozen_models():
    receipts = read(MANIFESTS / "historical_receipts.json")["historical_receipts"]
    return native.load_inputs(receipts)


def replay_proof(output):
    # Canonicalize arrays by exact dtype, width and byte hashes just as the native trace runner does.
    trace = native.native5.native.trace.canonical_snapshot
    return spec.hash_value(trace({key: output[key] for key in ("reset", "steps", "terminal")}))


def verify_confirmations(output):
    active, pending = None, None
    for row in output["steps"]:
        decision = row["decision"]
        nominee = decision["classifier_expert"]
        if active is None or (nominee != active and pending == nominee):
            active = nominee
            pending = None
        else:
            pending = nominee if nominee != active else None
        require((active, pending, int(pending is not None))
                == (decision["selected_expert"], decision["pending_expert"], decision["pending_count"]),
                f"Frozen two-confirmation route disagrees at {output['job'].key}.")


def metadata_check(models, fitted, output):
    job = output["job"]
    reference = native.policy_route(job.lots, job.source, models, fitted)
    changed = native.policy_route(job.lots, job.source, models, fitted)
    for step in output["steps"]:
        before = step["frame"]
        after = dict(before, current_true_regime_label="sell" if before["current_true_regime_label"] == "buy" else "buy",
                     initial_regime_label="invalid-diagnostic", most_recent_executed_reversal_time=10_000,
                     private_schedule=(5, 10), terminal_reward=-1e12)
        left = reference(before["observation"])
        right = changed(after["observation"])
        require(left == right == step["decision"], f"Routing depends on diagnostic metadata: {job.key}")
        action = models.expert_action(job.lots, right["selected_expert"], after["observation"])
        require(np.array_equal(action, step["action"]), f"Action changed with diagnostic metadata: {job.key}")
    return len(output["steps"])


def smoke_and_register():
    require(not any(path.exists() for path in (CONFIG, INPUTS, SMOKE, STARTED)), "Preflight already registered or incomplete.")
    manifest = verified_seeds()
    candidates = read(MANIFESTS / "seed_audit.json")["candidates"]
    science_path = MANIFESTS / "scientific_preflight.json"
    science = read(science_path)
    require(science["status"] == "PASS" and science["baseline_sha256"] == sha(MANIFESTS / "scientific_before.json"),
            "Preflight scientific SHA-256 verification failed or is missing.")
    initial_sources = source_pins()
    unit = subprocess.run([sys.executable, "-B", str(OWNER / "code/test_reward10k.py"), "-v"],
                          capture_output=True, text=True)
    require(unit.returncode == 0 and "Ran 5 tests" in unit.stderr, f"Benchmark unit tests failed:\n{unit.stderr}")
    models, fitted, identity = frozen_models()
    planned = {}
    all_jobs = []
    for lots, scenario in spec.CELLS:
        key = f"{lots}/{scenario}/smoke"
        selected = manifest["seed_blocks"][key]["seeds"]
        require(not candidates[key]["overlaps"] and len(selected) == spec.SMOKE_PER_CELL, "Unregistered smoke cohort.")
        planned[lots, scenario] = selected
        all_jobs.extend(native.jobs_for(lots, scenario, selected))
    inspect = True
    with native.Pool(1, inspect) as one:
        reference = native.rollout(one, models, fitted, all_jobs, inspect=inspect, cache=False)
    probes = [job for lots, scenario in spec.CELLS for job in (
        *native.jobs_for(lots, scenario, planned[lots, scenario][:1], ("hold",)),
        *native.jobs_for(lots, scenario, planned[lots, scenario][-1:], ("sell_now",)))]
    reordered = all_jobs[1:] + all_jobs[:1]
    with native.Pool(spec.WORKERS, inspect) as eight:
        candidate = native.rollout(eight, models, fitted, reordered, inspect=inspect)
        checked_probes = native.rollout(eight, models, fitted, probes, inspect=inspect)
    by_key = {output["job"].key: output for output in candidate}
    equality = {}
    metadata_pairs = 0
    for output in reference:
        key = output["job"].key
        left, right = replay_proof(output), replay_proof(by_key[key])
        if left != right:
            detail = native.native5.native.trace.c.first_difference(
                native.native5.native.trace.canonical_snapshot({k: output[k] for k in ("reset", "steps", "terminal")}),
                native.native5.native.trace.canonical_snapshot({k: by_key[key][k] for k in ("reset", "steps", "terminal")}))
            raise RuntimeError(f"One/eight-worker native replay diverged: {key}: {detail}")
        equality[key] = left
        metadata_pairs += metadata_check(models, fitted, output)
        if output["job"].source.startswith("Hybrid-"):
            verify_confirmations(output)
    match_start = 0
    for (lots, scenario), seeds in planned.items():
        count = len(seeds) * len(spec.POLICIES)
        subset = reference[match_start:match_start + count]
        validate(batch_header(lots, scenario, 0, seeds, "preflight"), native.packed(lots, subset, seeds))
        match_start += count
    timing = []
    for output in checked_probes:
        job, steps, terminal = (output[key] for key in ("job", "steps", "terminal"))
        times = [step["frame"]["native_time"] for step in steps]
        reversals = [record["effective_strategic_event_time"] for record in terminal["transitions"]]
        if job.source == "hold":
            require(times == list(range(0, 150, 5)) and reversals == list(spec.SCHEDULES[job.scenario])
                    and terminal["terminal_inventory"] == 0 and terminal["liquidation"], f"Timing/liquidation probe failed: {job.key}")
        else:
            require(len(steps) == 1 and terminal["terminal_time"] == 0 and not reversals,
                    f"Early-completion probe failed: {job.key}")
        timing.append(dict(key=job.key, observation_seconds=times, actual_reversals=reversals,
                           observed_directions=[step["frame"]["current_true_regime_label"] for step in steps],
                           native_reset_direction=steps[0]["frame"]["initial_regime_label"],
                           strategic_events=terminal["strategic_events"], liquidation=terminal["liquidation"],
                           executed_market_and_limit_sides_verified=True))
    require(native.guard_models(models, fitted) == identity["in_memory"] and initial_sources == source_pins(),
            "Frozen inputs or runner changed in smoke validation.")
    git_path = MANIFESTS / "git_provenance_preflight.json"
    git_verify(git_path)
    seal(INPUTS, identity)
    seal(SMOKE, dict(status="PASS", worker_counts=[1, spec.WORKERS], changed_worker_slots=True,
                    jobs=len(all_jobs), native_episodes=2 * len(all_jobs) + len(probes), proof_sha256=equality,
                    unit_tests_passed=5, unit_test_output=unit.stderr, scientific_preflight_sha256=sha(science_path),
                    metadata_isolation_pairs=metadata_pairs, all_seven_paths_verified=True, timing=timing,
                    batch_one_cuda_cache_exact=True, input_identity_sha256=sha(INPUTS), git_sha256=sha(git_path),
                    frozen_models_unchanged=True, completed_at_utc=utc()))
    seal(CONFIG, dict(protocol=spec.pristine_protocol(), source_sha256=initial_sources, registered_at_utc=utc(),
                      seed_manifest_sha256=sha(MANIFESTS / "seed_manifest.json"),
                      input_identity_sha256=sha(INPUTS), smoke_sha256=sha(SMOKE), scientific_preflight_sha256=sha(science_path)))
    print(f"[preflight] PASS, {len(all_jobs)} exact 1-vs-8 matches, {len(probes)} timing probes, "
          f"{metadata_pairs} metadata-invariant decisions/actions", flush=True)


def registration():
    config = read(CONFIG)
    require(config["protocol"] == spec.pristine_protocol() and config["source_sha256"] == source_pins()
            and config["seed_manifest_sha256"] == sha(MANIFESTS / "seed_manifest.json")
            and config["input_identity_sha256"] == sha(INPUTS) and config["smoke_sha256"] == sha(SMOKE)
            and config["scientific_preflight_sha256"] == sha(MANIFESTS / "scientific_preflight.json")
            and read(SMOKE)["status"] == "PASS", "Frozen protocol, seed, input, smoke or source identity changed.")
    return config, verified_seeds()


def shard_entries(manifest):
    config_sha = sha(CONFIG)
    entries = [(batch_header(lots, scenario, index, seeds, config_sha), path)
               for lots, scenario, index, seeds, path in batches(manifest)]
    known = {path.name for _, path in entries}
    unknown = sorted(item.name for item in (OWNER / "batches").glob("*.npz") if item.name not in known)
    require(not unknown, f"Unregistered shards in the output owner: {unknown}")
    return entries


def evaluate():
    _, manifest = registration()
    entries = shard_entries(manifest)
    models, fitted, identity = frozen_models()
    require(spec.hash_value(identity) == spec.hash_value(read(INPUTS)),
            "The frozen inference environment differs from preflight.")
    started = read(STARTED) if STARTED.is_file() else None
    if started is None:
        require(not any(path.exists() for _, path in entries), "Native artifacts exist without an execution authorization receipt.")
        seal(STARTED, dict(config_sha256=sha(CONFIG), seed_manifest_sha256=sha(MANIFESTS / "seed_manifest.json"),
                          started_at_utc=utc(), expected_native_episodes=spec.TOTAL))
    else:
        require(started["config_sha256"] == sha(CONFIG) and started["expected_native_episodes"] == spec.TOTAL,
                "Resume requires the exact registered owner and protocol.")
    attempt = uuid4().hex
    git_verify(MANIFESTS / f"git_provenance_start_{attempt}.json")
    completed = 0
    pending = []
    for header, path in entries:
        if path.exists():
            load_batch(path, header)
            completed += header["episodes"]
        else:
            pending.append((header, path))
    print(f"[progress] {completed:,}/{spec.TOTAL:,} committed native episodes, {len(pending)} batches remain", flush=True)
    stop = False

    def finish_batch(signum, frame):
        nonlocal stop
        stop = True
        print("[progress] stop requested; the current matched batch will be sealed before exit", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, finish_batch)
    timer = time.monotonic()
    start = completed
    try:
        if pending:
            with native.Pool(spec.WORKERS, False) as pool:
                for index, (header, path) in enumerate(pending):
                    if stop:
                        break
                    lots, scenario, seeds = (header[key] for key in ("lots", "scenario", "seeds"))
                    jobs = native.jobs_for(lots, scenario, seeds)
                    outputs = native.rollout(pool, models, fitted, jobs)
                    write_batch(path, header, native.packed(lots, outputs, seeds))
                    completed += header["episodes"]
                    rate = (completed - start) / max(time.monotonic() - timer, .001)
                    print(f"[progress] {completed:,}/{spec.TOTAL:,} committed; {path.stem}; {(rate):.1f} episodes/s", flush=True)
                    if (index + 1) % 48 == 0:
                        require(native.guard_models(models, fitted) == identity["in_memory"], "Frozen models changed during evaluation.")
                        git_verify(MANIFESTS / f"git_provenance_{attempt}_{index + 1:04d}.json")
        require(native.guard_models(models, fitted) == identity["in_memory"], "Frozen model tensors or coefficients changed.")
        seal(OWNER / "attempts" / f"execution_{attempt}.json", dict(status="complete_rollouts" if completed == spec.TOTAL else "interrupted",
            exact_committed_episodes=completed, expected=spec.TOTAL, configuration_sha256=sha(CONFIG), timestamp=utc(),
            frozen_models_after=identity["in_memory"]))
    except BaseException as error:
        seal(OWNER / "attempts" / f"execution_{attempt}.json", dict(status="FAIL", exact_committed_episodes=completed,
             expected=spec.TOTAL, configuration_sha256=sha(CONFIG), error=str(error), timestamp=utc()))
        raise
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate-inputs", "preflight", "execute", "finalize", "run"))
    args = parser.parse_args()
    require_wsl()
    with lock_owner():
        if args.stage == "validate-inputs":
            _, _, identity = frozen_models()
            print(f"[inputs] all original and new classifier/normalizer identities and six CUDA checkpoints verified, "
                  f"state={spec.hash_value(identity['in_memory'])}", flush=True)
        elif args.stage == "preflight":
            smoke_and_register()
        else:
            if args.stage in ("run", "execute") and evaluate() != spec.TOTAL:
                return
            if args.stage in ("run", "finalize"):
                from reward10k_results import finalize
                finalize()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        print(f"[HOLD] {error}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
