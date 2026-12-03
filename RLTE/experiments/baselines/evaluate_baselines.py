"""Evaluate one frozen baseline cell on explicit seeds into a new JSONL file."""

import argparse
import json
from pathlib import Path

from regimemoe.baselines.execution import POLICIES, EpisodeSpec, evaluate_episode
from regimemoe.baselines.market import LOTS, SCENARIOS
from regimemoe.common.frozen_models import MODELS_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=int, choices=tuple(LOTS), required=True)
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    parser.add_argument("--seeds", type=Path, required=True, help="JSON array of unique uint32 seeds")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file, one summary and trace per seed")
    args = parser.parse_args(argv)

    seeds = json.loads(args.seeds.read_bytes())
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        parser.error("--seeds must contain a nonempty JSON array of unique uint32 seeds.")
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in seeds:
            job = EpisodeSpec(args.inventory, args.scenario, args.policy, seed)
            result = evaluate_episode(job, models_root=args.models_root)
            stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
