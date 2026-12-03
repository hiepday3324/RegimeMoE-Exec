"""Prepare a seed file for the existing isolated evaluation entry points."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from regimemoe.common.paths import ROOT, new_run_owner
from regimemoe.common.publication import (
    PROTOCOL_HASHES, cohort_seeds, load_protocol, require_unreserved, seed_registration_lock,
)


def study_cohort(manifest, study, inventory, scenario):
    if scenario not in manifest["market"]["reversals"] or (
        study == "stationary" and scenario != "Stationary"
        or study == "dynamic" and scenario == "Stationary"
    ):
        raise ValueError("Scenario does not belong to this evaluation entry point.")
    name = f"stationary{inventory}" if scenario == "Stationary" else "dynamic"
    return name, manifest["seed_cohorts"][name]


def seed_blocks(seeds):
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected a nonempty JSON array of unique uint32 seeds.")
    blocks = {}
    first = previous = None
    for seed in sorted(seeds):
        if first is None:
            first = seed
        elif seed != previous + 1:
            blocks[f"research_{first}"] = dict(start=first, capacity=previous - first + 1)
            first = seed
        previous = seed
    blocks[f"research_{first}"] = dict(start=first, capacity=previous - first + 1)
    return blocks


def write_registration(output, seeds, record, *, audit=None):
    output.mkdir(exist_ok=False, parents=True)
    raw = (json.dumps(seeds, separators=(",", ":")) + "\n").encode()
    record.update(seed_count=len(seeds), seed_file_sha256=sha256(raw).hexdigest())
    if audit is not None:
        # The original auditor skips reports containing "audit_schema".
        # Keep the reservation visible in its own file.
        audit_bytes = json.dumps(audit, indent=2, allow_nan=False).encode()
        with (output / "seed_audit.json").open("xb") as stream:
            stream.write(audit_bytes)
        record["seed_audit_sha256"] = sha256(audit_bytes).hexdigest()
    # Record ownership before exposing the seed file to another command.
    with (output / "registration.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    with (output / "seeds.json").open("xb") as stream:
        stream.write(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--study", required=True, choices=("stationary", "dynamic", "baselines"))
    parser.add_argument("--inventory", type=int, choices=(20, 60), required=True)
    parser.add_argument("--scenario", required=True, choices=("Stationary", "S1", "S4", "S5"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reproduce-published", action="store_true", help="Explicitly reuse the exact published cohort")
    mode.add_argument("--research-seeds", type=Path, help="Register a disjoint proposed seed file")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = load_protocol("evaluation")
    name, cohort = study_cohort(manifest, args.study, args.inventory, args.scenario)
    output = new_run_owner(args.output_dir, prefix="publication_evaluation_")
    if output.exists():
        raise FileExistsError(output)

    record = dict(study=args.study, inventory=args.inventory, scenario=args.scenario, global_history="unverified",
                  protocol_sha256=PROTOCOL_HASHES["evaluation"], policies=manifest["policies"][args.study])
    if args.reproduce_published:
        seeds = cohort_seeds(cohort)
        record.update(mode="published_reproduction", reused_cohort=name, seed_source=cohort["source"],
                      local_novelty_claim=False)
        write_registration(output, seeds, record)
    else:
        from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history, require_clean_audit

        seeds = json.loads(args.research_seeds.read_bytes())
        blocks = seed_blocks(seeds)
        require_unreserved(blocks)
        with seed_registration_lock(output.parent):
            audit = audit_seed_history([ROOT], blocks)
            require_clean_audit(audit)
            record.update(mode="new_research", seed_blocks=blocks)
            write_registration(output, seeds, record, audit=audit)


if __name__ == "__main__":
    main()
