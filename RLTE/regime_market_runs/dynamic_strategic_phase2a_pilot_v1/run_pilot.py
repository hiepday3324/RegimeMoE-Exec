
"""Execute the fixed Phase 2A pilot with unchanged native Phase 1 rollouts."""
from collections import Counter
from pathlib import Path
import os
import sys
import time
import traceback

from preflight_pilot import OWNER, ROOT, PARENT, PILOT_CELLS, MATCHED_PER_CELL, verify_parent, phase1, c, require
import analyze_pilot as analysis

SCHEMA = "dynamic_strategic_phase2a_pilot_v1"
WORKERS = 8
MATCHED_PER_BATCH = 16
TOTAL = len(PILOT_CELLS) * MATCHED_PER_CELL * len(analysis.POLICIES)


def write(name, value):
    c.write_json(OWNER / name, value, sealed=True)


class PilotPool(phase1.NativePool):
    """Count completed episodes through the original pool without changing any worker."""
    def __init__(self):
        super().__init__(WORKERS)
        self.completed = 0

    def exchange(self, command, entries):
        rows = super().exchange(command, entries)
        if command == "step":
            self.completed += sum(row[3] for row in rows)
        return rows


def records(job, result, scenario):
    switches = phase1.transition_evidence(job, result)
    seed = job.plan.seed
    base = dict(lots=job.lots, scenario=scenario, seed=seed, policy=job.policy, episode_id=job.key)
    initial = result["initial"]
    initial_direction = initial["info"]["native_direction"]
    require(initial_direction in analysis.TARGET, f"Invalid natural initial direction at {job.key}")
    terminal = result["terminal"]
    require(0 <= terminal["time"] <= phase1.d.HORIZON, f"Terminal time exceeds native horizon at {job.key}")
    previous = initial
    step_rows = []
    for index, step in enumerate(result["steps"]):
        decision = step["decision"]
        after = step["after"]
        execution_orders = after["snapshot"]["execution_order_log"]
        for order in execution_orders:
            if order["type"] in ("market", "limit"):
                expected = "bid" if order["type"] == "market" else "ask"
                require(order["side"] == expected, f"Native execution stopped selling at {job.key}")
        step_rows.append(dict(base, decision_index=index, time_before=step["time_before"],
            observed_direction=previous["info"]["native_direction"], direction_after_step=after["info"]["native_direction"],
            inventory_before=step["inventory_before"], inventory_after=after["info"]["volume"],
            step_reward=step["reward"], cumulative_reward=after["info"]["reward"], terminal=step["done"],
            expert=decision["selected_expert"], nominee=decision["classifier_expert"],
            classifier_source=decision.get("classifier_source"), probability_buy=decision["probability_buy"],
            routing_probability_buy=decision["routing_probability_buy"], pending_expert=decision.get("pending_expert"),
            pending_count=decision.get("pending_count"), features=decision["features"], action=step["action"],
            observation_sha256=c.fingerprint(previous["observation"]),
            native_order_sequence_sha256_after=after["snapshot"]["native_order_sequence_sha256"],
            native_event_log_sha256_after=after["snapshot"]["native_event_logs_sha256"],
            rng_sha256_after=after["snapshot"]["rng_sha256"]))
        previous = after
    episode = dict(base, initial_direction=initial_direction, terminal_direction=terminal["native_direction"],
        initial_observation_sha256=c.fingerprint(initial["observation"]), initial_frame_sha256=c.fingerprint(initial),
        schedule_sha256=job.plan.record()["sha256"], reward=terminal["reward"],
        completion_time_s=terminal["time"], passive_fill_share=terminal["passive_fill_rate"],
        terminal_inventory=terminal["volume"], native_terminal_liquidation=terminal["time"] == phase1.d.HORIZON,
        decisions=len(step_rows), initial_expert=step_rows[0]["expert"],
        initial_probability_buy=step_rows[0]["probability_buy"], expert_path=[s["expert"] for s in step_rows],
        requested_switches=len(switches), executed_switches=sum(r["actual_transition_executed"] for r in switches),
        censored_switches=sum(not r["actual_transition_executed"] for r in switches),
        trace_sha256=c.fingerprint(result))
    events = analysis.routing_events(episode, step_rows, switches)
    episode["expert_switches"] = sum(r["event_type"] == "confirmed_expert_switch" for r in events)
    return episode, step_rows, events


def verify_manifest():
    manifest = c.read_sealed(OWNER / "seed_manifest.json")
    audit = c.read_sealed(OWNER / "seed_provenance.json")
    require(manifest["purpose"] == "phase2a_pilot_only" and manifest["owner"] == OWNER.name
            and not manifest["final_evaluation_seed_roles"] and manifest["global_history"] == "unverified"
            and manifest["provenance_sha256"] == phase1.stable_sha(OWNER / "seed_provenance.json")
            and all(not row["overlaps"] for row in audit["candidates"].values()),
            "Pilot seed provenance failed")
    keys = {f"{lots}/{scenario}" for lots, scenario in PILOT_CELLS}
    require(set(manifest["seed_blocks"]) == set(audit["candidates"]) == keys, "Unexpected pilot cell or seed role")
    seen = set()
    for key, row in manifest["seed_blocks"].items():
        first, seeds = row["start"], row["seeds"]
        require(row["count"] == row["capacity"] == MATCHED_PER_CELL
                and seeds == list(range(first, first + MATCHED_PER_CELL))
                and set(seeds).isdisjoint(seen), f"Invalid matched pilot seed cell {key}")
        require(audit["candidates"][key]["seed_start"] == first and
                audit["candidates"][key]["seed_end"] == seeds[-1], f"Seed block not covered by audit {key}")
        seen.update(seeds)
    require(len(seen) == 1536, "Incorrect pilot seed count")
    return manifest


def run_cell(pool, policies, lots, scenario, seeds, plans, verified):
    cell = f"{lots}/{scenario}"
    all_episodes, all_steps, all_events, groups = [], [], [], []
    metadata_decisions = 0
    for start in range(0, MATCHED_PER_CELL, MATCHED_PER_BATCH):
        batch_seeds = seeds[start:start + MATCHED_PER_BATCH]
        jobs = [phase1.Job(f"{lots}/{scenario}/{seed}/{policy}", lots, plans[seed], policy)
                for seed in batch_seeds for policy in analysis.POLICIES]
        native = phase1.rollout_batch(pool, policies, jobs)
        eps, steps, events = [], [], []
        for offset, seed in enumerate(batch_seeds):
            cohort = jobs[offset * len(analysis.POLICIES):(offset + 1) * len(analysis.POLICIES)]
            initial = native[cohort[0].key]["initial"]
            phase1.initial_routes_exact(native[cohort[3].key], native[cohort[4].key], f"{cell}/{seed}")
            group = {}
            for job in cohort:
                result = native[job.key]
                phase1.exact(initial, result["initial"], f"Matched native reset at {job.key}")
                if start == offset == 0 and job.policy in (analysis.STATIC, analysis.HYBRID):
                    metadata_decisions += phase1.metadata_isolation(policies, job, result)
                episode, step_rows, routing_rows = records(job, result, scenario)
                group[job.policy] = episode
                eps.append(episode)
                steps.extend(step_rows)
                events.extend(routing_rows)
            require(set(group) == set(analysis.POLICIES), f"Missing matched policy at {cell}/{seed}")
            groups.append(group)
        require(len(eps) == len(jobs) and len({row["episode_id"] for row in eps}) == len(jobs), "Batch episode count differs")
        part = dict(cell=cell, matched_seeds=batch_seeds, native_episodes=len(eps), episodes=eps, steps=steps, routing_events=events)
        write(f"batches/{lots}_{scenario}_{start:03d}.json", part)
        verified[cell] += len(eps)
        all_episodes.extend(eps)
        all_steps.extend(steps)
        all_events.extend(events)
        print(f"[pilot] {cell} {start+len(batch_seeds)}/{MATCHED_PER_CELL} matched seeds, "
              f"{sum(verified.values())}/{TOTAL} native episodes verified", flush=True)
    require(metadata_decisions >= 2 and len(groups) == MATCHED_PER_CELL
            and len(all_episodes) == MATCHED_PER_CELL * len(analysis.POLICIES),
            f"Insufficient policy isolation checks or missing matched episodes for {cell}")
    require({row["initial_direction"] for row in all_episodes} == {"buy", "sell"}, f"Missing natural directions for {cell}")
    return groups, all_episodes, all_steps, all_events, metadata_decisions


def main():
    stage = "dependencies"
    verified = Counter()
    pool = None
    started = time.monotonic()
    try:
        require(OWNER.name == SCHEMA and sys.dont_write_bytecode and Path(os.environ["TMPDIR"]).resolve() == OWNER,
                "Run the dedicated pilot owner with -B and owner-local TMPDIR")
        require(not (OWNER / "complete.json").exists() and not (OWNER / "config.json").exists()
                and not (OWNER / "batches").exists() and not (OWNER / "preflight_failure.json").exists(),
                "Pilot owner already has an attempt or preflight failed")
        require(c.read_json(OWNER / "git_metadata_preflight.json")["status"] == "PASS", "Git preflight did not pass")
        with phase1.allocation_locks():
            manifest = verify_manifest()
            inputs = c.read_sealed(OWNER / "input_identity.json")
            phase1.exact(inputs, verify_parent(), "Verified Phase 1 dependency changed before execution")
            stage = "frozen_inputs"
            policies = phase1.FrozenPolicies("cuda", inputs["reference_receipts"])
            phase1.exact(c.plain(policies.identity), inputs["frozen_policy_identity"], "Frozen model identity differs")
            before = policies.guard()
            phase1.exact(before, inputs["frozen_state_sha256"], "Frozen model state differs from Phase 1")
            stage = "precommit"
            schedules = {}
            plans_by_cell = {}
            for lots, scenario in PILOT_CELLS:
                cell = f"{lots}/{scenario}"
                cfg = phase1.d.RegimeConfig(mode="fixed", switch_times_seconds=phase1.FIXED_CASES[scenario])
                plans = {seed: phase1.d.materialize_schedule(seed, cfg) for seed in manifest["seed_blocks"][cell]["seeds"]}
                plans_by_cell[cell] = plans
                schedules[cell] = [plan.record() for plan in plans.values()]
                require(all(plan.config.initial_direction is None for plan in plans.values()),
                        f"Pilot schedule forces a regime in {cell}")
            write("schedule_manifest.json", dict(schema=phase1.d.SCHEDULE_SCHEMA, natural_initial_direction=True,
                cells=schedules, selection_based_on_outcome=False))
            config = dict(schema=SCHEMA, mode="exploratory_pilot", phase1_complete_sha256=inputs["phase1_complete_sha256"],
                policy_order=analysis.POLICIES, scenario_times={s: phase1.FIXED_CASES[s] for _, s in PILOT_CELLS},
                matched_seeds_per_cell=MATCHED_PER_CELL, expected_native_episodes=TOTAL, device="cuda",
                simulator_workers=WORKERS, matched_seeds_per_batch=MATCHED_PER_BATCH, horizon=phase1.d.HORIZON,
                decision_interval=phase1.d.DECISION_INTERVAL, strategic_interval=phase1.d.STRATEGIC_INTERVAL,
                execution_direction="sell", forced_initial_direction=None, deterministic=True,
                confirmations=2, thresholds=dict(t_A=.2, t_F=.6),
                bootstrap_replicates=analysis.BOOTSTRAP_REPLICATES, bootstrap_seed=analysis.BOOTSTRAP_SEED,
                tie_tolerance=analysis.TIE_TOLERANCE, primary_population="all precommitted matched seeds",
                bootstrap_unit="whole matched episode seed", adaptation_definitions=analysis.ADAPTATION_SPEC,
                seed_manifest_sha256=phase1.stable_sha(OWNER / "seed_manifest.json"),
                schedule_manifest_sha256=phase1.stable_sha(OWNER / "schedule_manifest.json"),
                input_identity_sha256=phase1.stable_sha(OWNER / "input_identity.json"),
                scientific_inventory_before_sha256=phase1.stable_sha(OWNER / "scientific_inventory_before.json"),
                git_metadata_preflight_sha256=phase1.stable_sha(OWNER / "git_metadata_preflight.json"),
                pilot_runner_sha256={name: phase1.stable_sha(OWNER / name) for name in
                                     ("run_pilot.py", "analyze_pilot.py", "preflight_pilot.py", "test_pilot.py")},
                final_evaluation_seed_roles=[], python_executable=sys.executable)
            write("config.json", config)
            performance, paired, adaptation, diagnostics = {}, {}, {}, {}
            all_episodes, all_steps, all_events = [], [], []
            stage = "native_pilot"
            pool = PilotPool()
            with pool:
                for lots, scenario in PILOT_CELLS:
                    cell = f"{lots}/{scenario}"
                    groups, episodes, steps, events, metadata_decisions = run_cell(
                        pool, policies, lots, scenario, manifest["seed_blocks"][cell]["seeds"], plans_by_cell[cell], verified)
                    paired[cell], performance[cell] = analysis.paired_cell(cell, groups)
                    adaptation[cell] = analysis.adaptation_cell(episodes, steps, events)
                    diagnostics[cell] = dict(exact_matched_initial_frames=len(groups), exact_static_hybrid_t0=len(groups),
                                             metadata_mutation_verified_decisions=metadata_decisions)
                    all_episodes.extend(episodes)
                    all_steps.extend(steps)
                    all_events.extend(events)
            require(pool.completed == len(all_episodes) == sum(verified.values()) == TOTAL and
                    len({r["episode_id"] for r in all_episodes}) == TOTAL,
                    "Missing, duplicated or additional native episodes")
            stage = "frozen_integrity"
            after = policies.guard()
            phase1.exact(before, after, "Frozen weights, buffers, classifiers or normalizers changed")
            phase1.exact(inputs, verify_parent(), "Phase 1 or historical benchmark artifact changed")
            write("frozen_model_verification.json", dict(status="PASS", unchanged=True, before=before, after=after,
                    original_identity_sha256=phase1.stable_sha(PARENT / "frozen_model_identity.json")))
            stage = "publish_native_evidence"
            c.write_csv(OWNER / "episodes.csv", all_episodes)
            c.write_csv(OWNER / "steps.csv", all_steps)
            c.write_csv(OWNER / "routing_events.csv", all_events)
            write("paired_comparisons.json", dict(primary="Hybrid-Temporal minus Static-Old",
                exploratory=True, confidence_intervals="paired percentile, unadjusted across cells",
                bootstrap_replicates=analysis.BOOTSTRAP_REPLICATES, bootstrap_seed=analysis.BOOTSTRAP_SEED,
                bootstrap_unit="whole matched episode seed", sample_std_ddof=1, tie_tolerance=analysis.TIE_TOLERANCE,
                cells=paired))
            write("adaptation_diagnostics.json", dict(definitions=analysis.ADAPTATION_SPEC, cells=adaptation))
            write("summary_metrics.json", dict(status="PASS", native_episodes=len(all_episodes),
                expected_native_episodes=TOTAL, cells=performance, native_invariant_checks=diagnostics,
                counts=dict(verified), steps=len(all_steps), routing_events=len(all_events),
                global_history=manifest["global_history"], seconds=time.monotonic() - started, final_evaluation_seed_roles=[]))
            print(f"[pilot] All {TOTAL} native episodes and frozen identity checks passed", flush=True)
    except BaseException as exc:
        write("native_pilot_failure.json", dict(status="NO-GO", stage=stage, error=str(exc), traceback=traceback.format_exc(),
            completed_native_episodes=pool.completed if pool is not None else 0,
            verified_native_episodes=sum(verified.values()), counts=dict(verified)))
        raise


if __name__ == "__main__":
    main()
