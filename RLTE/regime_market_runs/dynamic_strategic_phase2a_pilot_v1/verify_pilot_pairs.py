
"""Verify Phase 2A matched action prefixes and recompute paired intervals from the CSV."""
import csv
from collections import Counter, defaultdict

import numpy as np

from run_pilot import OWNER, PILOT_CELLS, MATCHED_PER_CELL, TOTAL, analysis, c, phase1, require


def read_csv(name):
    with (OWNER / name).open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def check_pairs():
    episodes = read_csv("episodes.csv")
    episode_by_id = {r["episode_id"]: r for r in episodes}
    steps_by_id = defaultdict(list)
    for row in read_csv("steps.csv"):
        if row["policy"] in (analysis.STATIC, analysis.HYBRID):
            steps_by_id[row["episode_id"]].append(row)
    require(len(episodes) == len(episode_by_id) == TOTAL, "Episode CSV contains missing or duplicate records")
    paired = c.read_sealed(OWNER / "paired_comparisons.json")
    manifest = c.read_sealed(OWNER / "seed_manifest.json")
    require(paired["bootstrap_replicates"] == 20000, "Paired bootstrap count differs")
    before = ("time_before", "observed_direction", "inventory_before", "observation_sha256")
    after = ("inventory_after", "direction_after_step", "step_reward", "cumulative_reward", "terminal",
             "native_order_sequence_sha256_after", "native_event_log_sha256_after", "rng_sha256_after")
    final = ("reward", "completion_time_s", "passive_fill_share", "terminal_inventory", "terminal_direction")
    checks = {}
    for lots, scenario in PILOT_CELLS:
        cell = f"{lots}/{scenario}"
        counts = Counter()
        earliest = []
        deltas, initial = [], []
        for seed in manifest["seed_blocks"][cell]["seeds"]:
            prefix = f"{cell}/{seed}"
            h, s = [episode_by_id[f"{prefix}/{p}"] for p in (analysis.HYBRID, analysis.STATIC)]
            require(all(h[k] == s[k] for k in ("initial_direction", "initial_frame_sha256", "schedule_sha256")),
                    f"Seed or initial frame differs at {prefix}")
            path_h, path_s = steps_by_id[h["episode_id"]], steps_by_id[s["episode_id"]]
            require(len(path_h) == int(h["decisions"]) and len(path_s) == int(s["decisions"]), f"Missing steps at {prefix}")
            first_switch = next((float(y["time_before"]) for x,y in zip(path_h, path_h[1:]) if x["expert"] != y["expert"]), None)
            require(sum(x["expert"] != y["expert"] for x,y in zip(path_h, path_h[1:])) == int(h["expert_switches"]),
                    f"Expert switch ledger differs at {prefix}")
            first_action = None
            for h_step, s_step in zip(path_h, path_s):
                require(all(h_step[k] == s_step[k] for k in before), f"Matched prefix observation differs at {prefix}")
                if h_step["action"] != s_step["action"]:
                    first_action = float(h_step["time_before"])
                    break
                require(all(h_step[k] == s_step[k] for k in after), f"Same action changed the native transition at {prefix}")
            if first_action is None:
                require(len(path_h) == len(path_s) and all(h[k] == s[k] for k in final),
                        f"Identical action prefix ended differently at {prefix}")
                counts["identical_execution_trajectories"] += 1
            else:
                require(first_switch is not None and first_action >= first_switch, f"Action diverged before expert change at {prefix}")
                earliest.append(first_action)
                counts["different_action_trajectories"] += 1
            if first_switch is None:
                counts["episodes_without_expert_change"] += 1
            counts["episodes_with_different_rewards"] += int(float(h["reward"]) != float(s["reward"]))
            deltas.append(float(h["reward"]) - float(s["reward"]))
            initial.append(h["initial_direction"].upper())
        require(len(deltas) == MATCHED_PER_CELL and sum(counts[k] for k in
            ("identical_execution_trajectories", "different_action_trajectories")) == MATCHED_PER_CELL,
            f"Missing matched action trajectory at {cell}")
        for population in ("ALL", "BUY", "SELL"):
            expected = paired["cells"][cell][population]
            x = np.asarray([d for d, direction in zip(deltas, initial) if population == "ALL" or direction == population])
            boot = analysis.stats.bootstrap_means(x[:, None], 20000, expected["bootstrap_seed"])[:, 0] if len(x) >= 2 else []
            observed = analysis.stats.paired_statistics(x, boot, tolerance=analysis.TIE_TOLERANCE)
            phase1.exact({k: expected[k] for k in observed}, observed, f"CSV paired statistics at {cell}/{population}")
        checks[cell] = dict(**dict(counts), matched_seeds=MATCHED_PER_CELL,
            first_action_divergence_s=analysis.stats.distribution(earliest), intervals_recomputed=["ALL", "BUY", "SELL"])
    c.write_json(OWNER / "matched_action_verification.json", dict(status="PASS", cells=checks,
        verified_matched_seeds=1536, prefix_checks_include_native_orders_events_rng_and_rewards=True), sealed=True)
    print("[pilot] Recomputed paired bootstrap intervals and checked matched action prefixes for 1,536 seeds", flush=True)


if __name__ == "__main__":
    check_pairs()
