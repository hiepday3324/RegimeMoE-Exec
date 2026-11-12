
"""Retry orchestration for the existing bounded Phase 1 validation gates."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import traceback

OWNER = Path(__file__).resolve().parent
ROOT = OWNER.parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_dynamic_strategic as validation

c = validation.c
PARENT = validation.RUNS / "dynamic_strategic_phase1_validation_v1"
V2 = validation.RUNS / "dynamic_strategic_phase1_validation_retry_v2"


def receipt(name, value):
    c.write_json(OWNER / name, value, sealed=True)


class CountedPool(validation.NativePool):
    """Count completed native episodes through the original worker interface."""
    def __init__(self, workers, counts, stage):
        super().__init__(workers)
        self.counts = counts
        self.stage = stage

    def exchange(self, command, entries):
        rows = super().exchange(command, entries)
        if command == "step":
            self.counts[self.stage] += sum(row[3] for row in rows)
        return rows


def main():
    counts = Counter(stationary_parity=0, dynamic_smoke=0, deterministic_replay=0)
    stage = "preflight"
    try:
        validation.require(OWNER == validation.RUNS / "dynamic_strategic_phase1_validation_retry_v3",
                           "Unexpected validation owner")
        validation.require(sys.dont_write_bytecode and Path(os.environ["TMPDIR"]).resolve() == OWNER,
                           "Set -B and TMPDIR to the new validation owner")
        scientific = c.read_json(OWNER / "scientific_inventory_before.json")
        git_preflight = c.read_json(OWNER / "git_metadata_preflight.json")
        validation.require(git_preflight["status"] == "PASS", "Git metadata gate did not pass")
        with validation.allocation_locks():
            original = c.read_json(PARENT / "workspace_inventory_before.json")
            manifest, provenance = validation.verified_seeds(PARENT, original)
            source = validation.source_identity()
            dependency = validation.authorized_trace_retry(PARENT, source, manifest)
            for name, digest in dependency["previous_files_sha256"].items():
                expected = scientific["files"][(PARENT / name).relative_to(validation.REPO).as_posix()]
                validation.require(digest == expected, f"Original Phase 1 artifact changed: {name}")
            for name, digest in source["new_sources"].items():
                expected = scientific["files"][(ROOT / name).relative_to(validation.REPO).as_posix()]
                validation.require(digest == expected, f"Phase 1 source or test changed: {name}")
            for name in ("failure.json", "integrity_audit.json"):
                path = V2 / name
                validation.require(validation.stable_sha(path) == scientific["files"][path.relative_to(validation.REPO).as_posix()],
                                   f"Previous v2 report changed: {name}")

            seeds = manifest["seed_blocks"]["phase1_smoke"]["seeds"]
            receipt("seed_manifest.json", dict(schema="dynamic_strategic_repeat_smoke_v3",
                purpose="repeat_validation", seeds=seeds, smoke_block=manifest["seed_blocks"]["phase1_smoke"],
                original_manifest_sha256=validation.stable_sha(PARENT / "seed_manifest.json"),
                original_provenance_sha256=validation.stable_sha(PARENT / "seed_provenance.json"),
                independent_sample=False, global_history=manifest["global_history"], local_coverage_gaps=len(provenance["coverage_gaps"]),
                new_seeds_reserved=[], final_evaluation_seed_roles=[]))
            config = dict(schema="dynamic_strategic_phase1_validation_retry_v3",
                audited_head=validation.AUDITED_HEAD, inventories=validation.d.LOTS,
                horizon=validation.d.HORIZON, decision_interval=validation.d.DECISION_INTERVAL,
                strategic_interval=validation.d.STRATEGIC_INTERVAL, execution_direction="sell", device="cuda",
                workers=[1, 8], deterministic=True, fixed_cases=validation.FIXED_CASES, random_switch_counts=[1, 2, 3],
                frozen_policies=validation.POLICIES, python_executable=sys.executable,
                original_owner_dependency=dependency, original_inventory_sha256=validation.stable_sha(PARENT / "workspace_inventory_before.json"),
                scientific_baseline_sha256=validation.stable_sha(OWNER / "scientific_inventory_before.json"),
                git_metadata_preflight_sha256=validation.stable_sha(OWNER / "git_metadata_preflight.json"),
                final_evaluation_seed_roles=[])
            receipt("config.json", config)
            receipt("source_identity.json", source)

            stage = "existing_unit_tests"
            env = dict(os.environ)
            env.pop("DYNAMIC_PHASE1_OWNER", None)
            tests = subprocess.run([sys.executable, "-B", "-m", "pytest", "-s", "-p", "no:cacheprovider", "-q",
                "tests/test_dynamic_strategic.py", "tests/test_dynamic_strategic_native.py"],
                cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            c.write_new(OWNER / "unit_tests.log", tests.stdout.encode())
            print(tests.stdout, flush=True)
            validation.require(tests.returncode == 0, "Existing Dynamic Strategic unit tests failed")

            stage = "frozen_inputs"
            references = validation.verify_references()
            policies = validation.FrozenPolicies("cuda", references)
            frozen_before = policies.guard()
            validation.exact(c.read_sealed(PARENT / "frozen_model_identity.json"), c.plain(policies.identity),
                             "Frozen policy inputs differ from the original validation")
            receipt("frozen_model_identity.json", policies.identity)

            with CountedPool(1, counts, "stationary_parity") as pool:
                stage = "stationary_parity"
                exposures, representatives = validation.direction_seeds(pool, seeds)
                resets = dict(exposures=exposures, representatives=representatives)
                validation.exact(c.read_json(PARENT / "reset_exposures.json"), resets, "Repeat smoke direction differs at native reset")
                receipt("reset_exposures.json", resets)
                parity, replay_jobs, stationary = validation.stationary_gate(pool, policies, representatives)
                validation.require(counts[stage] == parity["native_episodes"], "Stationary completion count differs")
                receipt("stationary_parity.json", parity)
                print("[phase1] Exact stationary parity passed for Strategic20 and Strategic60", flush=True)

                stage = pool.stage = "dynamic_smoke"
                jobs = validation.dynamic_jobs(representatives)
                plans = {f"{job.plan.seed}/{job.key.split('/')[2]}": job.plan.record() for job in jobs}
                receipt("schedule_manifest.json", plans)
                runs = validation.run_batches(pool, policies, jobs, "dynamic smoke")
                smoke, ordering, verified_plans, metadata_decisions = validation.validate_smoke(jobs, runs, policies, stationary)
                validation.exact(plans, verified_plans, "Post-rollout schedules differ from precommitted schedules")
                validation.require(counts[stage] == len(smoke), "Dynamic completion count differs")
                receipt("event_order_verification.json", dict(status="PASS", transitions=ordering))
                receipt("dynamic_smoke_results.json", dict(status="PASS", episodes=smoke,
                    metadata_mutation_verified_decisions=metadata_decisions))

            stage = "deterministic_replay"
            with CountedPool(8, counts, stage) as pool:
                rerun = validation.run_batches(pool, policies, list(reversed(replay_jobs + jobs)), "8-worker reversed-order replay")
            for job in replay_jobs + jobs:
                validation.exact((stationary if job.key in stationary else runs)[job.key], rerun[job.key],
                                 f"Seed {job.plan.seed}, {job.key} replay (1 vs 8 workers, reversed slots/batches)")
            validation.require(counts[stage] == len(rerun), "Replay completion count differs")
            receipt("replay_verification.json", dict(status="PASS", tolerance=0, workers=[1, 8],
                reversed_jobs=True, native_episodes=len(rerun),
                trace_sha256={key: c.fingerprint(value) for key, value in rerun.items()}))

            stage = "frozen_integrity"
            frozen_after = policies.guard()
            validation.exact(frozen_before, frozen_after, "Frozen weights, buffers, normalizers or classifier changed")
            validation.exact(source, validation.source_identity(), "Audited Phase 1 source or tests changed")
            validation.exact(references, validation.verify_references(), "Historical benchmark changed during validation")
            receipt("frozen_model_verification.json", dict(status="PASS", unchanged=True, before=frozen_before,
                after=frozen_after, identity_sha256=validation.stable_sha(OWNER / "frozen_model_identity.json")))
            receipt("native_validation.json", dict(status="PASS", counts=dict(counts),
                native_episodes=sum(counts.values()), reset_only_seeds=len(exposures), final_evaluation_seed_roles=[]))
            print(f"[phase1] Native checks passed for {sum(counts.values())} completed episodes", flush=True)
    except BaseException as exc:
        receipt("native_validation_failure.json", dict(status="NO-GO", stage=stage, error=str(exc),
            counts=dict(counts), native_episodes=sum(counts.values()), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
