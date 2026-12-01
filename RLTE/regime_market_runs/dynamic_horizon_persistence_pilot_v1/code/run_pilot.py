"""Preflight and execute the preregistered eight-worker Dynamic 5s pilot."""
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
import fcntl
import signal
import subprocess
import sys
import traceback
from uuid import uuid4

import numpy as np

from pilot_io import (BATCH, BINARY, BOOTSTRAPS, BOOT_SEED, CELLS, CONFIG, CONTRASTS, DIAG, FIXED,
                      HORIZON, HYBRID, INTERVAL, LOTS, MANIFESTS, MATCHES, MATRIX, MODELS, OWNER, POLICIES,
                      PERSISTENCE_PAIRS, PREFLIGHT, PROTOCOL, ROOT, SCENARIOS, SEEDS, SOURCES, TOTAL,
                      WORKERS, now, read, require, seal, sha)
from pilot_native import PRACTICAL, Pool, frozen5, jobs_for, original, pack, rollout
from pilot_config import audit_constructors, publish_contract, scenario_records, stationary_resets
from pilot_storage import ResetComparison, load, partition_entries, publish, validate_market
from binary_native import native_models
from oracle_native import replay_fingerprint
from reset_static_models import load_models

CORE = ("code/pilot_io.py", "code/pilot_inputs.py", "code/pilot_native.py", "code/pilot_storage.py",
        "code/pilot_config.py", "code/run_pilot.py", "tests/test_pilot.py")
START = MANIFESTS / "execution_started.json"


@contextmanager
def lock():
    path = OWNER / ".pilot.lock"
    require(not path.is_symlink(), "The pilot lock must be an ordinary file.")
    try:
        f = path.open("xb")
    except FileExistsError:
        f = path.open("rb")
    with f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pins():
    return {p: sha(OWNER/p) for p in CORE}


def frozen_system():
    models, fitted, identity = native_models()
    statics = load_models()
    fixed = read(FIXED / "manifests/model_identity_manifest.json")
    static_identity = {f"{k[0]}/{k[1]}": v.identity for k,v in statics.items()}
    require(original.hash_value(identity) == original.hash_value(fixed["identity"])
            and original.hash_value(static_identity) == original.hash_value(fixed["old_and_new_static"]),
            "Frozen expert, Static or Temporal identity differs from the sealed FixedReset system.")
    manifest = dict(frozen_inputs=identity, static_models=static_identity,
                    selected_temporal_windows={str(lot): fitted[lot][1].window for lot in LOTS},
                    fixed_reset_model_manifest_sha256=sha(FIXED/"manifests/model_identity_manifest.json"),
                    oracle_nomination_inputs="only the currently visible native regime",
                    frozen_expert_state="same feed-forward deterministic CUDA action, no recurrent state")
    return models, fitted, statics, manifest


def plan():
    return dict(schema="dynamic_5s_horizon_persistence_pilot_v1", complete_matrix_episodes=TOTAL,
        seed_design="256 common previously unused seeds, same seed for every inventory, scenario and policy",
        seed_global_history="unverified", execution_side="SELL", interval_s=INTERVAL,
        warmup_s=15, strategic_cadence_s=3, native_workers=WORKERS, device="CUDA deterministic batch-one",
        policies=list(POLICIES), scenarios=scenario_records(), native_reward_unchanged=True,
        close_naturally=True, static_reset="frozen Static-Old on full warmup, frozen reset thresholds",
        temporal="original 5s features, trained rolling windows/normalizers and policy-specific confirmations",
        native_horizon_ood="absolute time unchanged; native normalized expert time x[0] depends on each horizon",
        batch_matched_seeds=BATCH, unit="whole initialization seed; per-policy trajectory generated independently",
        statistics=dict(bootstrap_reps=BOOTSTRAPS, bootstrap_seed=BOOT_SEED, ci="raw exploratory 95% whole-seed percentile",
            paired_policy_contrasts=[f"{POLICIES[i]} minus {POLICIES[j]}" for i,j in CONTRASTS],
            matched_scenario_contrasts=[f"{a} minus {b}" for a,b in PERSISTENCE_PAIRS],
            draws_shared_across_scenarios_and_policies=True, subgroup_by_initial_native_direction=True,
            advantage_capture_guard="positive Oracle advantage with both observed and bootstrap 95% lower bound > 0",
            no_multiplicity_claim=True, lower_tail="5th percentile and mean of bottom ceiling(n × 0.05) paired differences"),
        exposure=dict(observed="at least one valid pre-action observation strictly after the executed reversal and before or at next reversal",
            meaningful="positive inventory at the reversal and at least two such decisions in the same regime",
            inventory_at_turn="direct passive tap before StrategicAgent generates new-regime orders in native queue",
            quantity_at_end="from the native priced fill tape, including terminal liquidation",
            time_exposure="split intervals at actual native turn timestamps, end exactly at observed completion"))


def validate_live_temporal(results, fitted):
    count = 0
    for item in results:
        job, steps = item["job"], item["steps"]
        if job.source not in PRACTICAL:
            continue
        model = fitted[job.lots][1]
        history = deque(maxlen=model.window)
        for i, step in enumerate(steps):
            obs, route = step["frame"]["observation"], step["decision"]
            values = frozen5.signals(obs, job.lots)
            history.append(values[:2])
            if i:
                arr = np.array(history)
                features = np.r_[values, arr[:,0].mean(), arr[:,0].std(ddof=0), arr[:,1].std(ddof=0)]
                require(float(model.probability(features)) == route["probability_buy"],
                        "Frozen Temporal-5s probability changed under the horizon binding, including history initialization.")
                count += 1
    return count


def exact_reset_replay(results, expected):
    evidence = {}
    for item in results:
        job, frame = item["job"], item["reset"]
        ref = expected[job.lots, job.seed]
        require(frame["native_time"] == 0 and frame["pilot_reset_state"] == ref["physical"]
                and frame["pilot_restored_features"] == ref["features"] and frame["initial_regime_label"] == ref["regime"],
                f"{job.key} reset differs from the paired Stationary initial LOB/RNG or 15s Static representation.")
        if job.source in PRACTICAL:
            require(item["steps"][0]["decision"]["probability_buy"] == ref["p_buy"],
                    f"{job.key} restored old Static probability differs from the paired Stationary 15s inference.")
        evidence[job.lots, job.scenario, job.seed] = dict(
            inventory=job.lots, scenario=job.scenario, seed=job.seed, p_buy=ref["p_buy"],
            regime=ref["regime"], **frame["pilot_reset_state"], first_5s_observation_sha256=frame["observation_hash"])
    return list(evidence.values())


def preflight():
    require(isinstance(read(SOURCES), dict) and read(SOURCES)["status"] == read(SEEDS)["status"] ==
            read(MANIFESTS/"git_provenance_start.json")["status"] == "PASS", "Historical inputs and seed provenance must pass.")
    require(not PROTOCOL.exists() and not PREFLIGHT.exists(), "Preflight is already registered.")
    early_path=OWNER/"attempts/preflight_queue_comparison_hold.json"
    probe_path=DIAG/"observation_timer_reset_probe.json"
    early=read(early_path) if early_path.exists() else dict(completed_native_smoke_episodes=0,stationary_reset_only_probes=0)
    clock_probe=read(probe_path) if probe_path.exists() else dict(status="PASS",reset_only_probes=0)
    require(clock_probe["status"]=="PASS", "An observed timer discrepancy remains unexplained.")
    before = pins()
    tests = subprocess.run([sys.executable, "-B", str(OWNER/"tests/test_pilot.py")],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    require(tests.returncode == 0 and "Ran 9 tests" in tests.stdout, tests.stdout)
    seed_block = read(SEEDS)["seed_blocks"]["smoke_common"]["seeds"]
    require(len(seed_block) == 4, "Unexpected replay seeds.")
    constructors = audit_constructors(seed_block[0])
    models, fitted, statics, identity = frozen_system()
    old_resets = stationary_resets(seed_block, statics)
    observations = []
    live = []
    replay = {}
    counts = Counter()
    cross = ResetComparison()
    with Pool(1, inspect=True) as one, Pool(8, inspect=True) as eight:
        for lots, sc in CELLS:
            jobs = jobs_for(lots, sc, seed_block)
            first = rollout(one, models, fitted, statics, jobs, inspect=True, cache=False)
            second = rollout(eight, models, fitted, statics, jobs, inspect=True, cache=True)
            a = {item["job"].key: replay_fingerprint(item) for item in first}
            b = {item["job"].key: replay_fingerprint(item) for item in second}
            require(a == b and len(a) == len(jobs), f"{lots}/{sc} one versus eight worker replay changed.")
            head = dict(inventory=lots, scenario=sc, seeds=seed_block)
            arrays = pack(lots, second, seed_block)
            validate_market(head, arrays)
            cross.update(head, arrays)
            observations.extend(exact_reset_replay(second, old_resets))
            counts["replay_pairs"] += len(a)
            counts["exact_later_probabilities"] += validate_live_temporal(second, fitted)
            replay.update(a)
            row = dict(inventory=lots, scenario=sc, jobs=len(jobs), exact_replays=len(a),
                       latest_pre_action_s=int(arrays["decisions"]["time"].max()),
                       latest_completion_s=float(arrays["episodes"]["completion_seconds"].max()),
                       exact_native_observed_time_max=int(arrays["decisions"]["time"].max()),
                       reached_horizon=int(arrays["episodes"]["native_terminal_liquidation"].sum()),
                       executed_reversal_timestamps=np.unique(arrays["events"]["effective_seconds"]).tolist())
            live.append(row)
            print(f"[preflight] {lots}/{sc} matched {len(a)} replays, last observed {row['latest_pre_action_s']}s",flush=True)
    require(counts["replay_pairs"]==len(CELLS)*len(POLICIES)*4 and len(cross.cross_lot_checked)==4
            and original.guard_models(models,fitted)==identity["frozen_inputs"]["in_memory"]
            and pins()==before, "Frozen state, replay coverage or adapter source changed.")
    publish_contract(constructors, observations, live)
    seal(MODELS, identity)
    total_reset=len(old_resets)+early["stationary_reset_only_probes"]+clock_probe["reset_only_probes"]
    seal(PREFLIGHT, dict(status="PASS", isolated_tests=9, unit_test_log=tests.stdout, **counts,
         native_smoke_episodes=2*counts["replay_pairs"]+early["completed_native_smoke_episodes"],
         final_replay_native_episodes=2*counts["replay_pairs"],
         earlier_native_smoke_episodes=early["completed_native_smoke_episodes"],
         reset_only_probes=total_reset, stationary_reset_only_probes=total_reset-int(probe_path.exists()),
         max_later_observation_s=max(row["latest_pre_action_s"] for row in live), replays=replay,
         actual_native_oracle_rule_verified=True, restored_reset_15s_exact=True, source_sha256=before, verified_at=now()))
    seal(PROTOCOL, dict(protocol=plan(), source_sha256=before,
         references={path.name: sha(path) for path in (SOURCES, SEEDS, MODELS, CONFIG, MATRIX, HORIZON, PREFLIGHT)},
         registered_at=now()))
    print(f"[preflight] {counts['replay_pairs']} exact worker pairs and {len(old_resets)} stationary reset-only audits", flush=True)


def registered():
    rec = read(PROTOCOL)
    require(rec["protocol"] == plan() and rec["source_sha256"] == pins()
            and rec["references"] == {path.name: sha(path)
                for path in (SOURCES, SEEDS, MODELS, CONFIG, MATRIX, HORIZON, PREFLIGHT)}, "Registered protocol or inputs changed.")
    return rec


def execute():
    registered()
    require(read(MANIFESTS/"scientific_preflight.json")["status"] == "PASS"
            and read(PREFLIGHT)["status"] == "PASS", "Native execution requires protected baseline and preflight PASS.")
    receipt = OWNER/"attempts"/f"execution_{uuid4().hex}.json"
    committed = 0
    failed = 0
    interrupted = False
    cross = ResetComparison()
    status = dict(status="incomplete", expected=TOTAL, protocol_sha256=sha(PROTOCOL), started_at=now())

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig, interrupt)
    try:
        entries = list(partition_entries())
        require({p.name for p in (OWNER/"decisions").glob("*.npz")} <= {p.name for _,p in entries},
                "An unknown decision partition exists.")
        if START.is_file():
            require(read(START)["protocol_sha256"] == sha(PROTOCOL), "Resume protocol differs.")
        else:
            require(not any(p.exists() for _,p in entries), "Unregistered native output.")
            seal(START,dict(protocol_sha256=sha(PROTOCOL), expected=TOTAL, started_at=now()))
        models,fitted,statics,identity = frozen_system()
        require(original.hash_value(identity) == original.hash_value(read(MODELS)),
                "Verified frozen identities changed before evaluation.")
        missing = []
        for head,path in entries:
            if path.exists():
                data = load(path,head)
                cross.update(head,data)
                committed += len(data["episodes"])
            else:
                missing.append((head,path))
        if missing:
            with Pool(WORKERS) as pool:
                for head,path in missing:
                    if interrupted:
                        break
                    lot,sc,seeds = (head[k] for k in ("inventory","scenario","seeds"))
                    failed = len(seeds)*len(POLICIES)
                    result = rollout(pool,models,fitted,statics,jobs_for(lot,sc,seeds))
                    data = pack(lot,result,seeds)
                    cross.update(head,data)
                    publish(path,head,data)
                    committed += len(result)
                    failed = 0
                    print(f"[pilot] {committed:,}/{TOTAL:,} native episodes saved | {lot}/{sc}",flush=True)
        final = original.guard_models(models,fitted)
        require(final == identity["frozen_inputs"]["in_memory"] and frozen_system_static(statics) == identity["static_models"],
                "Frozen tensor/Static state changed.")
        if committed == TOTAL:
            require(len(cross.cross_lot_checked)==MATCHES and len(cross.local)==len(LOTS)*MATCHES,
                    "Cross-scenario/inventory reset audit incomplete.")
            status.update(status="rollouts_complete", audited_cross_inventory_seeds=len(cross.cross_lot_checked))
        else:
            status["status"] = "interrupted"
        status["frozen_after"] = final
    except BaseException:
        status.update(status="failed", cause=traceback.format_exc())
        raise
    finally:
        seal(receipt,dict(status, committed_native_episodes=committed,
             failed_or_uncommitted_partition_jobs=failed, finished_at=now()))


def frozen_system_static(models):
    return {f"{k[0]}/{k[1]}": v.identity for k,v in models.items()}


if __name__ == "__main__":
    require(sys.dont_write_bytecode and len(sys.argv)==2 and not (OWNER/"complete.json").exists(),
            "Use Python -B on this open isolated pilot.")
    with lock():
        {"preflight":preflight,"execute":execute}[sys.argv[1]]()

