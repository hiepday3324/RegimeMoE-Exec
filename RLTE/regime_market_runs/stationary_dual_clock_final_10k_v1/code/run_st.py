"""Run the only authorized policy and publish recoverable native Stationary partitions."""
from contextlib import contextmanager
import fcntl
import json
import signal
import subprocess
import sys
import time
import traceback

from st_io import (BATCH, CLOCK, COMPLETE, CONFIG, DIAG, DUAL, FINAL, HORIZON, LOTS, MAN, MATCHES, MODELS, NATIVE,
                   OWNER, PREFLIGHT, PROTOCOL, REGISTRY, ROOT, SCENARIO, SEEDS, SMOKE_N, SOURCES, TOTAL, WORKERS,
                   now, read, require, seal, sha, verified)

sys.path.insert(0, str(ROOT))
from st_native import Episode, Pool, environment, jobs, rollout
from st_store import ARRAYS, HistoricalResets, entries, load, pack, validate, write
from dc_models import guard, load_frozen
from df_native import fingerprint
from pilot_config import pressure

START = MAN / "scientific_before.json"
GIT = MAN / "git_provenance_start.json"
FILES = ("st_io.py", "st_sources.py", "st_native.py", "st_store.py", "run_st.py")


@contextmanager
def lock():
    with (OWNER / "runtime/benchmark.lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempt(stage, **data):
    p = OWNER / "attempts"
    n = len(list(p.glob(f"{stage}_*.json")))
    seal(p / f"{stage}_{n + 1:02d}.json", dict(data, observed_at=now()))


def verify_or_publish(path, doc):
    if path.exists():
        require(read(path) == json.loads(json.dumps(doc)), f"Previously sealed input changed: {path.name}.")
    else:
        seal(path, doc)


def verify_inputs():
    require(len(read(START)["files"]) > 44_000 and read(GIT)["status"] == "PASS"
            and read(SOURCES)["status"] == read(SEEDS)["status"] == "PASS" and read(REGISTRY)["status"] == "LOCKED"
            and read(SEEDS)["verified_sources_sha256"] == sha(SOURCES)
            and read(REGISTRY)["family_size"] == 10,
            "Scientific baseline, historical seed or inference registration gate is missing.")


def verify_configuration(roster):
    pins = read(SOURCES)["dynamic"]["final_artifacts"]
    finalized = read(verified(FINAL, "manifests/configuration_manifest.json", pins["manifests/configuration_manifest.json"]))
    clocks = {}
    for lot in LOTS:
        env = environment(jobs(lot, [roster[str(lot)]["reset_checks"][0]])[0])
        try:
            state = pressure(env)
            clock = state["clock"]
            require(state["market"] == finalized["native_pressure"]
                    and [clock[k] for k in ("horizon_s", "decision_interval_s", "first_decision_s",
                                            "last_pre_action_decision_s", "warmup_s", "decision_capacity", "observation_dimension")]
                    == [150, 15, 0, 135, 15, 10, 27 + 2 * lot],
                    "Original Stationary market pressure, native initialization or execution clock changed.")
            clocks[str(lot)] = clock
        finally:
            env.close()
    verify_or_publish(CONFIG, dict(status="PASS", policy=DUAL, market_factory="original native Stationary Strategic",
        parent_orders=list(LOTS), side="SELL", horizon_s=HORIZON, warmup_s=15, execution_clock_s=CLOCK,
        temporal_observation_interval_s=5, temporal_inference_interval_s=CLOCK, static_reset_lookback_s=15,
        maximum_model_execution_decisions=10, reversals=[], direction="original unforced constant StrategicAgent regime",
        binary_buy_threshold=.5, map={"BUY": "F", "SELL": "A"}, hysteresis=False, generalist_abstention=False,
        workers=WORKERS, natural_early_termination=True, market_pressure=finalized["native_pressure"], clocks=clocks,
        dynamic_final_configuration_sha256=pins["manifests/configuration_manifest.json"]))


def model_bank():
    pins = read(SOURCES)["dynamic"]["final_artifacts"]
    fixed = read(verified(FINAL, "manifests/frozen_model_identity.json", pins["manifests/frozen_model_identity.json"]))
    experts, models, identity = load_frozen()
    require(json.loads(json.dumps(identity)) == fixed, "Frozen checkpoint or normalizer identity differs from the finalized policy.")
    verify_or_publish(MODELS, identity)
    return experts, models, identity


def preflight(experts, models, identity, roster, historic):
    checks = subprocess.run([sys.executable, "-B", str(OWNER / "tests/run_checks.py")], cwd=ROOT,
                            capture_output=True, text=True)
    print(checks.stderr, flush=True)
    require(checks.returncode == 0 and "Ran 4 tests" in checks.stderr, "A sealed DualClock timing or routing check failed.")
    evidence, one_worker, smoke = {}, {}, 0
    probes = 0
    try:
        for lot in LOTS:
            k = str(lot)
            evidence[k] = dict(reset_only=[])
            for job in jobs(lot, roster[k]["reset_checks"]):
                episode = Episode(job, True, models)
                try:
                    frame = episode.reset()
                    historic.compare(lot, [job.seed], [frame["initial_regime_label"] == "buy"], [frame["observation_hash"]])
                    require(frame["native_time"] == 0 and not frame["execution_calls"] and not frame["orders"]
                            and not frame["priced_fills"], "An execution order arrived during the historical reset check.")
                    evidence[k]["reset_only"].append(dict(seed=job.seed, native_observation_sha256=frame["observation_hash"]))
                    probes += 1
                finally:
                    episode.env.close()
        with Pool(1, models, inspect=True) as p:
            for lot in LOTS:
                batch = rollout(p, experts, jobs(lot, roster[str(lot)]["smoke"]), inspect=True)
                smoke += len(batch)
                one_worker[lot] = {o["job"].key: fingerprint(o) for o in batch}
        with Pool(WORKERS, models, inspect=True) as p:
            for lot in LOTS:
                seeds = roster[str(lot)]["smoke"]
                batch = rollout(p, experts, jobs(lot, seeds), inspect=True)
                smoke += len(batch)
                fp = {o["job"].key: fingerprint(o) for o in batch}
                require(fp == one_worker[lot], f"Stationary one-vs-eight replay differs for Strategic{lot}.")
                h = dict(inventory=lot, scenario=SCENARIO, seeds=seeds, purpose="DualClock worker replay", policies=[DUAL])
                data = pack(lot, SCENARIO, batch, seeds)
                validate(h, data)
                path = DIAG / f"smoke_{lot}.npz"
                if path.exists():
                    existing = load(path, h)
                    require(all(existing[k].tobytes() == data[k].tobytes() for k in data),
                            "Earlier smoke tape differs from verified replay.")
                else:
                    write(path, h, data)
                evidence[str(lot)].update(native_worker_fingerprints=fp, archive_sha256=sha(path),
                    observer_state_guard_checks=sum(o["terminal"]["checked_pure"] for o in batch),
                    detached_native_observation_checks=sum(o["terminal"]["checked_shadow"] for o in batch))
                print(f"[replay] Strategic{lot} | {len(batch)} exact one-vs-eight pairs and {SMOKE_N} historical reset matches", flush=True)
    except BaseException:
        attempt("preflight", status="HOLD", completed_dualclock_smoke_episodes=smoke, completed_reset_only_probes=probes,
                error=traceback.format_exc())
        raise
    require(probes == len(LOTS) * SMOKE_N and smoke == 2 * probes
            and all(v["observer_state_guard_checks"] > 0 for v in evidence.values()),
            "Bounded Stationary replay or observation validation is incomplete.")
    archived = read(SOURCES)["dynamic"]
    seal(PREFLIGHT, dict(status="PASS", completed_native_smoke_episodes=smoke, reset_only_market_probes=probes,
         unit_tests=4, unit_output=checks.stderr, worker_pairs=probes, extra_baseline_or_oracle_rollouts=0,
         verified_dynamic_g15_oracle15_observer_pairs=archived["archived_g15_oracle15_probe_pairs"],
         verified_dynamic_boundary_inference_matches=archived["final_boundary_action_parity"],
         no_intermediate_orders_or_native_state_mutation=True, constant_native_direction=True, detail=evidence,
         frozen_guard=guard(experts, models, identity), finished_at=now()))
    print(f"[preflight] PASS | {smoke} separate DualClock smoke episodes and {probes} native reset-only probes", flush=True)


def protocol():
    paths = [*(OWNER / "code" / p for p in FILES), OWNER / "tests/run_checks.py"]
    pin = (SOURCES, SEEDS, REGISTRY, CONFIG, MODELS, PREFLIGHT, START, GIT)
    layout = {k: v.descr if v.names else v.str for k, v in ARRAYS.items()}
    verify_or_publish(PROTOCOL, dict(status="LOCKED", scenario=SCENARIO, policy=DUAL, main_episodes=TOTAL,
         matches_per_inventory=MATCHES, inventories=list(LOTS), workers=WORKERS, cuda=True, partition_size=BATCH,
         floor="same frozen 15s execution and restored 15s reset, causal 5s history and 15s boundary scoring",
         array_schema=layout, code={p.relative_to(OWNER).as_posix(): sha(p) for p in paths},
         pinned_inputs={p.relative_to(OWNER).as_posix(): sha(p) for p in pin}))


def execute(experts, models, identity, historic):
    observed = {}
    counts = {str(l): 0 for l in LOTS}
    stop_requested = False
    first = time.monotonic()
    current = None

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with Pool(WORKERS, models) as pool:
            for h, path in entries():
                k, seeds = str(h["inventory"]), h["seeds"]
                current = path.name
                resumed = path.exists()
                if resumed:
                    data = load(path, h)
                elif stop_requested:
                    break
                else:
                    outcome = rollout(pool, experts, jobs(h["inventory"], seeds))
                    data = pack(h["inventory"], SCENARIO, outcome, seeds)
                    historic.partition(h, data)
                    write(path, h, data)
                    del outcome
                if resumed:
                    historic.partition(h, data)
                counts[k] += len(data["episodes"])
                observed[path.relative_to(OWNER).as_posix()] = sha(path)
                n = sum(counts.values())
                if n % 500 == 0:
                    rate = n / (time.monotonic() - first)
                    print(f"[stationary native] {n:,}/{TOTAL:,} | Strategic{k} | {rate:.1f} episodes/s", flush=True)
                if stop_requested:
                    break
    except BaseException:
        attempt("native", status="HOLD", completed_archived_episodes=sum(counts.values()),
                active_partition=current, error=traceback.format_exc())
        raise
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    complete = counts == {str(l): MATCHES for l in LOTS} and len(observed) == TOTAL // BATCH
    if not complete:
        attempt("native", status="INTERRUPTED", completed_archived_episodes=sum(counts.values()), active_partition=current)
        raise InterruptedError("Preserved the verified partitions. Resume against this exact protocol.")
    final_guard = guard(experts, models, identity)
    require(final_guard == read(PREFLIGHT)["frozen_guard"], "Frozen model changed during native execution.")
    seal(NATIVE, dict(status="PASS", episodes=TOTAL, episodes_by_inventory=counts, policy=DUAL,
          partitions_sha256=observed, protocol_sha256=sha(PROTOCOL), all_native_resets_equal_archived=True,
          final_frozen_guard=final_guard, failed_or_missing_main_jobs=0, finished_at=now()))
    print(f"[native] sealed {TOTAL:,} unique DualClock episodes in {len(observed)} matched Stationary partitions", flush=True)


def main():
    require(sys.dont_write_bytecode and not COMPLETE.exists() and not NATIVE.exists(),
            "Use Python -B for an open native Stationary evaluation.")
    with lock():
        verify_inputs()
        roster = read(SEEDS)["cohorts"]
        verify_configuration(roster)
        historic = HistoricalResets()
        experts, models, identity = model_bank()
        if not PREFLIGHT.exists():
            preflight(experts, models, identity, roster, historic)
        else:
            require(read(PREFLIGHT)["status"] == "PASS"
                    and read(PREFLIGHT)["frozen_guard"] == guard(experts, models, identity),
                    "Resumption has a different preflight or model identity.")
        protocol()
        execute(experts, models, identity, historic)


if __name__ == "__main__":
    main()
