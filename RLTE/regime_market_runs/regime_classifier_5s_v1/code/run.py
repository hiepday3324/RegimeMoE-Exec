"""Train once, lock the models, and evaluate only on precommitted held-out 5s seeds."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import numpy as np

from classifiers import export_model, features, load_model, select
import dataset
from evaluation import evaluate_probabilities, predictions, switching
from git_tier import record as record_git
from integrity import digest, now, read_sealed, require, write_sealed
from native5 import FrozenStack, Pool, native
from preflight import MANIFESTS, git_state, historical_receipts, verified_manifest
import protocol as p
from validation import hybrid_replay, timing_smoke


EVALUATION = p.OWNER / "evaluation"


def source_identity():
    return {str(file.relative_to(p.OWNER)): digest(file) for folder in ("code", "tests")
            for file in sorted((p.OWNER / folder).glob("*.py"))}


def check_models(identities):
    for name, expected in identities.items():
        folder = p.OWNER / "models" / name
        require({file.name: digest(file) for file in sorted(folder.iterdir())} == expected,
                f"Locked model or normalization changed: {name}")


def unit_tests():
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s", str(p.OWNER / "tests")],
                            cwd=p.ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with (EVALUATION / "unit_tests.log").open("x", encoding="utf-8") as log:
        log.write(result.stdout)
    require(result.returncode == 0 and "Ran " in result.stdout and "\nOK" in result.stdout, result.stdout)
    test_line = next(line for line in result.stdout.splitlines() if line.startswith("Ran "))
    print(f"[tests] {test_line}", flush=True)
    return dict(result="PASS", tests=int(test_line.split()[1]), log_sha256=digest(EVALUATION / "unit_tests.log"))


def config(frozen, test_record, sources):
    import torch

    require(torch.cuda.is_available() and torch.are_deterministic_algorithms_enabled()
            and not torch.backends.cuda.matmul.allow_tf32 and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8",
            "Require the existing deterministic CUDA expert path.")
    return dict(schema=p.SCHEMA, git=read_sealed(MANIFESTS / "git_state_before.json"),
        sources=sources, test_record=test_record, frozen_refs=frozen.identity,
        seed_manifest_sha256=digest(MANIFESTS / "seed_manifest.json"),
        historical_receipts_sha256=digest(MANIFESTS / "historical_receipts.json"),
        runtime=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(), packages={name: version(name) for name in
                         ("numpy", "torch", "scipy", "scikit-learn", "gymnasium")},
                     threads={name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
        market=dict(execution="sell", horizon=p.HORIZON, execution_decisions=p.INTERVAL, strategic_cadence=p.STRATEGIC_INTERVAL,
                    native_lookbacks=p.INTERVAL, warmup=p.WARMUP, observation_dimensions={str(k): v for k, v in p.LOTS.items()},
                    initial_direction="natural", workers=p.WORKERS, reward_objective=False),
        features=dict(static=p.STATIC_FEATURES, temporal=p.TEMPORAL_FEATURES, history_counts=p.WINDOWS,
                      full_window_first_to_last_seconds={str(w):(w-1)*p.INTERVAL for w in p.WINDOWS},
                      static_indices={str(lots):[dim-4, dim-1, 3] for lots, dim in p.LOTS.items()},
                      temporal_current_indices={str(lots):[dim-4, dim-1, 5, 3] for lots, dim in p.LOTS.items()},
                      outcome_and_private_metadata_as_inputs=False),
        classifier=dict(family="L2 logistic regression", candidate_C=p.C_GRID, random_state=p.FIT_RANDOM_STATE,
                        normalization="TRAIN only", selection="minimum DEVELOPMENT seed-weighted Brier",
                        temporal_training_weights="equal mass per regime/source, then per episode and per regime step",
                        positive_class="buy", thresholds=p.THRESHOLDS, confirmations=p.CONFIRMATIONS),
        bootstrap=dict(seed=p.BOOTSTRAP_SEED, replicates=p.BOOTSTRAP_REPLICATES, unit="whole seed with all source trajectories"))


def execute():
    require(not (EVALUATION / "run_config.json").exists() and not (EVALUATION / "test_exposure.json").exists()
            and not (p.OWNER / "complete.json").exists(), "This owner already contains execution evidence.")
    manifest = verified_manifest()
    require(manifest["local_status"] == "no_local_collision_found" and manifest["global_history"] == "unverified",
            "Seed registration must pass before running any new episode.")
    original_git = read_sealed(MANIFESTS / "git_state_before.json")
    require(git_state() == original_git, "The pre-existing Git working tree changed before execution.")
    workspace = read_sealed(MANIFESTS / "workspace_tiered_resume.json")
    git_resume = read_sealed(MANIFESTS / "git_metadata_tiered_resume.json")
    require(workspace["status"] == git_resume["status"] == "PASS"
            and workspace["before_sha256"] == manifest["baseline_sha256"], "Resume integrity checks did not pass.")
    record_git("git_before_native.json")
    references = read_sealed(MANIFESTS / "historical_receipts.json")["receipts"]
    require(historical_receipts() == references, "A historical receipt changed before execution.")
    sources = source_identity()
    tests = unit_tests()
    frozen = FrozenStack(references)
    initial = frozen.guard()
    write_sealed(MANIFESTS / "frozen_inputs_before.json", dict(identity=frozen.identity, state=initial))
    run_config = config(frozen, tests, sources)
    run_config["resume_integrity_sha256"] = {name: digest(MANIFESTS / name)
        for name in ("workspace_tiered_resume.json", "git_metadata_tiered_resume.json", "git_before_native.json")}
    manifest_hash = run_config["seed_manifest_sha256"]
    write_sealed(EVALUATION / "run_config.json", run_config)
    stage, collection = "timing_smoke", {}
    try:
        with Pool(p.WORKERS) as pool:
            timing = timing_smoke(pool, frozen)
            write_sealed(EVALUATION / "native_timing.json", timing)
            print(f"[timing] {timing['native_episodes']} native schedule probes passed", flush=True)
            stage = "train_development_collection"
            for lots in p.LOTS:
                collection[lots] = {}
                for split in ("TRAIN", "DEVELOPMENT"):
                    data, episodes, identity = dataset.collect(pool, frozen, lots, split, manifest_hash)
                    collection[lots][split] = dict(data=data, identity=identity, coverage=dataset.describe(data, episodes))
            require(frozen.guard() == initial, "Frozen expert or baseline model changed during data collection.")

            stage = "training_and_export"
            chosen, model_hashes, diagnostics = {}, {}, {}
            for lots, partitions in collection.items():
                train, dev = partitions["TRAIN"]["data"], partitions["DEVELOPMENT"]["data"]
                identities = {split: artifact["identity"] for split, artifact in partitions.items()}
                identities["seed_manifest"] = manifest_hash
                chosen[lots], diagnostics[str(lots)] = [], {}
                for kind in ("static", "temporal"):
                    model, selection = select(lots, train, dev, kind)
                    model_hashes[f"{kind}{lots}"] = export_model(model, selection, identities)
                    loaded = load_model(lots, kind)
                    mask, values = features(dev, kind, model.window)
                    require(loaded == model and np.array_equal(model.probability(values[mask]), loaded.probability(values[mask])),
                            "Reloaded parameters or repeat inference changed.")
                    chosen[lots].append(loaded)
                    diagnostics[str(lots)][kind] = selection
                    print(f"[model] {kind}{lots} selected {selection['selected']}", flush=True)
            write_sealed(MANIFESTS / "models_locked.json", dict(status="FROZEN", artifact_sha256=model_hashes,
                trained_on_test=False, selection=diagnostics, locked_at_utc=now()))
            check_models(model_hashes)
            stage = "hybrid_native_replay"
            replay = hybrid_replay(frozen, chosen)
            write_sealed(EVALUATION / "hybrid_replay.json", replay)
            print(f"[replay] {replay['matched_jobs']} jobs matched exactly across one and eight workers", flush=True)

            stage = "one_time_held_out_test"
            require(frozen.guard() == initial and source_identity() == sources and verified_manifest() == manifest,
                    "Inputs changed between training and held-out exposure.")
            record_git("git_before_test.json")
            check_models(model_hashes)
            write_sealed(EVALUATION / "test_exposure.json", dict(models_lock_sha256=digest(MANIFESTS / "models_locked.json"),
                samples={str(lots): list(p.split_seeds(lots, "TEST")) for lots in p.LOTS}, started_at_utc=now(),
                purpose="one-time classification and routing comparison on common frozen G/F/A traces"))
            all_coverage, all_metrics, all_switches, all_events = {}, {}, {}, {}
            for lots in p.LOTS:
                dataset.collect(pool, frozen, lots, "TEST", manifest_hash)
                # Read the persisted dataset used in the one-time comparison.
                values, episodes, identity = dataset.load(lots, "TEST", manifest_hash)
                code = str(lots)
                assigned = {part: collection[lots][part]["coverage"] for part in ("TRAIN", "DEVELOPMENT")}
                all_coverage[code] = dict(assigned, TEST=dataset.describe(values, episodes))
                probability, active = predictions(lots, values, episodes, frozen, chosen[lots])
                prediction_file = EVALUATION / f"test_predictions_{lots}.npz"
                with prediction_file.open("xb") as handle:
                    np.savez_compressed(handle, seed=values["seed"], episode_id=values["episode_id"],
                        decision_index=values["decision_index"], observation_hash=values["observation_hash"],
                        **{f"buy_probability_{name}": value for name, value in probability.items()},
                        **{f"active_expert_{name}": value for name, value in active.items()})
                write_sealed(EVALUATION / f"test_prediction_identity_{lots}.json", dict(test_dataset_receipt_sha256=identity,
                    predictions_sha256=digest(prediction_file), model_lock_sha256=digest(MANIFESTS / "models_locked.json")))
                all_metrics[code] = evaluate_probabilities(lots, values, episodes, probability, active)
                all_switches[code], all_events[code] = switching(values, episodes, probability, active)
                print(f"[held-out] Strategic{lots} scored {len(episodes)} native trajectories", flush=True)

        stage = "frozen_and_provenance_verification"
        check_models(model_hashes)
        final_frozen = frozen.guard()
        require(final_frozen == initial and historical_receipts() == references and git_state() == original_git
                and source_identity() == sources and verified_manifest() == manifest, "Frozen inputs or provenance changed.")
        write_sealed(EVALUATION / "dataset_coverage.json", all_coverage)
        write_sealed(EVALUATION / "classification_metrics.json", all_metrics)
        write_sealed(EVALUATION / "switching_metrics.json", all_switches)
        write_sealed(EVALUATION / "reversal_events.json", all_events)
        write_sealed(MANIFESTS / "frozen_inputs_after.json", dict(status="PASS", state=final_frozen))
        finished = {"tests": tests, "timing": timing["native_episodes"], "replay": replay["native_episodes"],
                    "datasets": sum(stats["episodes"] for by_lots in all_coverage.values() for stats in by_lots.values()),
                    "held_out": sum(item["TEST"]["episodes"] for item in all_coverage.values())}
        expected = len(p.LOTS)*len(p.SOURCES)*sum(p.SIZES[split] for split in p.PARTITIONS)
        require(finished["datasets"] == expected, "Unexpected native data budget.")
        artifacts = {str(file.relative_to(p.OWNER)): digest(file) for root in ("data", "models", "evaluation")
                     for file in sorted((p.OWNER / root).rglob("*")) if file.is_file()}
        write_sealed(MANIFESTS / "execution_verified.json", dict(status="PASS", **finished, artifact_sha256=artifacts))
        print(f"[evaluation] all four models and comparisons complete on {finished['held_out']} independent native TEST episodes", flush=True)
    except BaseException as error:
        write_sealed(EVALUATION / "execution_failure.json", dict(status="FAIL", stage=stage, error=str(error),
                     traceback=traceback.format_exc(), recorded_at_utc=now()))
        raise


def finalize():
    from report import render

    completed = p.OWNER / "complete.json"
    require(not completed.exists() and not (p.OWNER / "REPORT.md").exists(), "Already published.")
    execution = read_sealed(MANIFESTS / "execution_verified.json")
    snapshot = read_sealed(MANIFESTS / "workspace_after.json")
    git = read_sealed(MANIFESTS / "git_metadata_after.json")
    begin = read_sealed(MANIFESTS / "frozen_inputs_before.json")
    end = read_sealed(MANIFESTS / "frozen_inputs_after.json")
    require(execution["status"] == snapshot["status"] == git["status"] == end["status"] == "PASS"
            and begin["state"] == end["state"] and git_state() == read_sealed(MANIFESTS / "git_state_before.json")
            and source_identity() == read_sealed(EVALUATION / "run_config.json")["sources"]
            and historical_receipts() == read_sealed(MANIFESTS / "historical_receipts.json")["receipts"],
            "Integrity, replay or provenance gate is incomplete.")
    live_git = record_git("git_provenance_publish.json")
    for name, expected in execution["artifact_sha256"].items():
        require(digest(p.OWNER / name) == expected, f"Verified experiment artifact changed: {name}")
    report, disposition = render(execution, snapshot, live_git)
    with (p.OWNER / "REPORT.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
    artifacts = {str(file.relative_to(p.OWNER)): digest(file) for file in sorted(p.OWNER.rglob("*")) if file.is_file()}
    write_sealed(completed, dict(schema=p.SCHEMA, status="complete", research_disposition=disposition,
        fitted_models=["Static-5s20", "Temporal-5s20", "Static-5s60", "Temporal-5s60"],
        dataset_native_episodes=execution["datasets"], smoke_native_episodes=execution["timing"]+execution["replay"],
        held_out_classification_episodes=execution["held_out"], reward_benchmark_run=False, global_history="unverified",
        protected_files=snapshot["files_compared"], git_metadata_final_receipt_sha256=digest(MANIFESTS / "git_provenance_publish.json"),
        artifact_sha256=artifacts,
        completed_at_utc=now()))
    print(f"[complete] integrity and validation passed; research disposition {disposition}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("execute", "finalize"))
    args = parser.parse_args()
    require(sys.dont_write_bytecode and Path(os.environ["TMPDIR"]).resolve() == p.OWNER,
            "Use -B and an isolated owner-local TMPDIR.")
    with native.allocation_locks():
        if args.stage == "execute":
            execute()
        else:
            finalize()


if __name__ == "__main__":
    main()
