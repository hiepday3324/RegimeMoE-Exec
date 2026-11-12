"""Versioned validator correction for the isolated five-second Dynamic Strategic pilot."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType, SimpleNamespace
from xml.etree import ElementTree

import run_dynamic_strategic_5s as base

OWNER, c, phase1, analysis = base.OWNER, base.c, base.phase1, base.analysis
require, exact, stable_sha, write = base.require, base.exact, base.stable_sha, base.write
CONFIG = "config_v2.json"
RETRY_SCHEMA = "dynamic_strategic_phase2a_5s_validation_v2"


def bind(function, **bindings):
    """Reuse sealed logic with private bindings. Leave module globals unchanged."""
    method = FunctionType(function.__code__, dict(function.__globals__, **bindings),
                          function.__name__, function.__defaults__, function.__closure__)
    method.__kwdefaults__ = function.__kwdefaults__
    return method


def native_window(log, timestamp, seconds):
    values = base.native_window(log, timestamp, seconds)
    # Native cancellation imbalance is sell minus buy, unlike the two flow
    # imbalances. Preserve native positive zero for an empty or balanced window.
    if values[2] != 0.:
        values[2] = -values[2]
    return values


class Episode5(base.Episode5):
    frame = bind(base.Episode5.frame, native_window=native_window)


_worker = bind(base.worker, Episode5=Episode5)


def worker(connection, detailed):
    return _worker(connection, detailed)


class Pool5(base.Pool5):
    __init__ = bind(base.Pool5.__init__, worker=worker)


native_smoke = bind(base.smoke, Pool5=Pool5)


def git_inventory_paths(owner):
    files, directories, links = phase1.workspace_paths(owner)
    # The pre-run inventory starts its walk at .git and lists its descendants.
    # Confirm the same root independently before comparing every descendant.
    git_dir = base.REPO / ".git"
    require(directories.count(".git") == 1 and git_dir.is_dir() and not git_dir.is_symlink(),
            "Git metadata root does not match the audited directory.")
    return files, [name for name in directories if name != ".git"], links


_git_integrity = bind(base.workspace_integrity, phase1=SimpleNamespace(workspace_paths=git_inventory_paths))


def integrity():
    return dict(status="PASS", scientific=base.workspace_integrity(), git=_git_integrity(git=True))


def retry_config(inputs):
    prior = c.read_sealed(OWNER / "config.json")
    exact(base.configuration(inputs), prior, "Original 5-second precommit changed")
    failure = c.read_sealed(OWNER / "smoke_failure.json")
    require(failure["status"] == "NO-GO" and failure["stage"] == "native_smoke_and_replay"
            and failure["pilot_native_completed"] == 0
            and "independent fifteen-second window reconstruction" in failure["error"]
            and "'path': '$.bytes_hex'" in failure["error"],
            "Versioned validator retry is scoped to the recorded window-reconstruction failure.")
    test = OWNER / "unit_tests_v2.xml"
    suites = ElementTree.parse(test).getroot().findall("testsuite")
    counts = {key: sum(int(suite.get(key, "0")) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    require(counts["tests"] > 0 and not any(counts[key] for key in ("failures", "errors", "skipped")),
            "Corrected validator test receipt is incomplete or failed.")
    return dict(prior, validation_retry=dict(schema=RETRY_SCHEMA,
        parent_config_sha256=stable_sha(OWNER / "config.json"),
        parent_failure_sha256=stable_sha(OWNER / "smoke_failure.json"),
        reason="Use native sell-minus-buy cancellation imbalance and match Git traversal-root representation.",
        scientific_configuration_unchanged=True, seed_manifest_sha256=stable_sha(OWNER / "seed_manifest.json"),
        schedule_manifest_sha256=stable_sha(OWNER / "schedule_manifest.json"),
        input_identity_sha256=stable_sha(OWNER / "input_identity.json"),
        focused_unit_tests=counts, unit_test_sha256=stable_sha(test),
        source_sha256={name: stable_sha(OWNER / name) for name in (
            "run_dynamic_strategic_5s_v2.py", "test_dynamic_strategic_5s_v2.py")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot"))
    args = parser.parse_args()
    require(OWNER == phase1.RUNS / base.SCHEMA and sys.dont_write_bytecode
            and Path(os.environ["TMPDIR"]).resolve() == OWNER, "Use the isolated owner, -B and owner-local TMPDIR.")
    require(not (OWNER / "complete.json").exists()
            and not (OWNER / f"{args.stage}_v2_failure.json").exists(), "This attempt has already finished.")
    stage, pool = "preflight", None
    started = time.monotonic()
    try:
        inputs = base.verify_reference()
        exact(inputs, c.read_sealed(OWNER / "input_identity.json"), "Precommitted scientific input identity changed")
        config = retry_config(inputs)
        _, schedules, plans = base.plans_from_reference()
        seed_manifest = c.read_sealed(OWNER / "seed_manifest.json")
        require(seed_manifest["source_sha256"] == base.SEED_SHA and seed_manifest["new_reservations"] is False
                and not seed_manifest["final_evaluation_seed_roles"], "Unexpected seed allocation.")
        exact(base.plans_to_seeds(plans), {key: row["seeds"] for key, row in seed_manifest["seed_blocks"].items()},
              "The precommitted reuse seed manifest changed")
        stored = c.read_sealed(OWNER / "schedule_manifest.json")
        require(stored.pop("source_sha256") == inputs["schedule_manifest_sha256"], "Schedule source seal differs.")
        exact(schedules, stored, "The precommitted materialized schedule changed")
        prior, prior_steps, prior_adaptation = analysis.reference_records(base.REFERENCE, plans)
        if args.stage == "smoke":
            write(CONFIG, config)
        else:
            exact(config, c.read_sealed(OWNER / CONFIG), "Corrected configuration differs from smoke")
            require(c.read_sealed(OWNER / "smoke_verification.json")["status"] == "PASS"
                    and c.read_sealed(OWNER / "smoke_integrity.json")["status"] == "PASS"
                    and not (OWNER / "batches").exists(), "The corrected smoke/integrity gates or owner check failed.")
            write("pilot_started.json", dict(config_sha256=stable_sha(OWNER / CONFIG),
                smoke_sha256=stable_sha(OWNER / "smoke_verification.json"),
                smoke_integrity_sha256=stable_sha(OWNER / "smoke_integrity.json"), started_at_utc=phase1.utc_now()))

        stage = "frozen_cuda_load"
        models = base.load_models(inputs)
        before = models.guard()
        if args.stage == "smoke":
            stage = "native_smoke_and_replay"
            jobs, selected = base.smoke_jobs(prior, plans)
            result = native_smoke(models, jobs, selected, prior_steps)
            exact(before, models.guard(), "Frozen model changed in corrected smoke")
            write("smoke_verification.json", dict(result, validation_schema=RETRY_SCHEMA, frozen_state_sha256=before))
            print(f"[5s smoke] {result['native_5s_episodes']} complete episodes, exact worker replay passed", flush=True)
            stage = "smoke_integrity"
            write("smoke_integrity.json", integrity())
            print("[5s smoke] Protected SHA-256 and independent Git checks passed", flush=True)
            return

        stage = "matched_native_pilot"
        summary, paired, adaptation, classifiers, invariants = {}, {}, {}, {}, {}
        pool = Pool5(base.WORKERS)
        with pool:
            for lots, scenario in base.PILOT_CELLS:
                cell = f"{lots}/{scenario}"
                episodes, steps, events, invariants[cell] = base.run_cell(pool, models, lots, scenario, plans[cell], prior[cell])
                summary[cell], paired[cell], adaptation[cell], classifiers[cell] = analysis.analyze_cell(
                    cell, episodes, steps, events, prior[cell], prior_steps[cell], prior_adaptation[cell])
        require(pool.completed == base.TOTAL, "Incorrect completed episode count.")
        stage = "frozen_and_output_checks"
        after = models.guard()
        exact(before, after, "Frozen inputs changed during evaluation")
        exact(inputs, base.verify_reference(), "Historical Phase 1/2A references changed")
        exact(config, retry_config(inputs), "Experimental source, retry evidence or baseline changed")
        write("frozen_model_verification.json", dict(status="PASS", before=before, after=after,
                                                       training_metadata_unchanged=True))
        analysis.export_csvs(OWNER, plans, base.TOTAL)
        write("summary_metrics.json", dict(native_episodes=base.TOTAL, cells=summary, invariants=invariants,
                                            elapsed_seconds=time.monotonic() - started))
        write("paired_comparisons.json", dict(bootstrap_replicates=analysis.REPLICATES,
            bootstrap_seed=analysis.BOOTSTRAP_SEED, bootstrap_unit="matched episode seed",
            tie_tolerance=analysis.TIE, exploratory=True, cells=paired))
        write("adaptation_diagnostics.json", dict(definitions=analysis.legacy.ADAPTATION_SPEC, cells=adaptation))
        write("classifier_diagnostics.json", classifiers)
        stage = "historical_integrity"
        verification = integrity()
        write("integrity_verification.json", dict(verification, preserved_historical_pilot_sha256=base.PARENT_SHA))
        stage = "seal_results"
        report = analysis.render_report(config, summary, paired, adaptation, classifiers,
                                        verification["scientific"], verification["git"],
                                        c.read_sealed(OWNER / "smoke_verification.json"))
        count = config["validation_retry"]["focused_unit_tests"]["tests"]
        report += (f"\nThe first smoke attempt caught a reversed cancellation-imbalance sign in the independent validation "
                   f"code. The retained failure receipt and corrected validator are linked by the v2 configuration. "
                   f"All {count} additional retry tests passed. The market, model and seed configuration stayed the same.\n")
        c.write_new(OWNER / "REPORT.md", report.encode("utf-8"))
        hashes = {path.relative_to(OWNER).as_posix(): stable_sha(path) for path in sorted(OWNER.rglob("*"))
                  if path.is_file() and path.suffix in (".json", ".csv", ".md", ".py", ".xml")
                  and not path.name.startswith(".")}
        write("complete.json", dict(status="PASS", schema=base.SCHEMA, validation_schema=RETRY_SCHEMA,
            native_episodes=base.TOTAL, matched_seeds_per_cell=base.MATCHED_PER_CELL, cells=len(base.PILOT_CELLS),
            exploratory=True, phase2b_run=False, final_evaluation_seed_roles=[], config_artifact=CONFIG,
            config_sha256=hashes[CONFIG], artifact_sha256=hashes, completed_at_utc=phase1.utc_now()))
        print(f"[5s pilot] Sealed {base.TOTAL} complete native episodes and "
              f"verified {verification['scientific']['files_compared']} protected files", flush=True)
    except BaseException as exc:
        write(f"{args.stage}_v2_failure.json", dict(status="NO-GO", stage=stage, error=str(exc),
            traceback=traceback.format_exc(), pilot_native_completed=pool.completed if pool else 0))
        raise


if __name__ == "__main__":
    main()
