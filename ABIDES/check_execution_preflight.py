"""Report actual opening books and execution timestamps; never write outputs.

The default performs one seeded reset. --full-day runs an inactive allocation
through the session (potentially slow); it does not train or evaluate a policy.
An exchange-book read is diagnostic only and never enters the observation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
for package in ("abides-core", "abides-markets", "abides-gym"):
    sys.path.insert(0, str(root / package))


def collect_report(env, seed, full_day=False, max_age_ns=None):
    import numpy as np
    from abides_gym.execution.timing import book_readiness, summarize_boundaries

    env.seed(seed)
    env.reset()
    agent = env.gym_agent
    now = int(env.kernel.current_time)
    observed = dict(agent.parsed_mkt_data)
    exchange = next(
        item for item in env.kernel.agents
        if hasattr(item, "order_books") and agent.symbol in item.order_books
    )
    book = exchange.order_books[agent.symbol]
    depth = agent.subscribe_num_levels
    live = {
        "bids": book.get_l2_bid_data(depth),
        "asks": book.get_l2_ask_data(depth),
        "last_update_time_ns": int(book.last_update_ts),
        "read_at_kernel_time_ns": now,
    }
    matches = all(
        [list(level) for level in observed.get(side, [])]
        == [list(level) for level in live[side]]
        for side in ("bids", "asks")
    )
    observed_readiness = book_readiness(observed, now, max_age_ns)
    # last_update_ts describes book changes, not delivery of a subscriber copy.
    live_validity = book_readiness({**live, "exchange_ts": now}, now)
    start = int(agent.mkt_open + env.first_interval)
    deadline = min(int(agent.mkt_close), start + int(env.execution_window))
    planned = list(range(start, deadline, int(env.timestep_duration))) + [deadline]
    planned_summary = summarize_boundaries(planned, agent.mkt_open, agent.mkt_close)
    report = {
        "seed": seed,
        "scope": "inactive_full_day" if full_day else "opening_reset_only",
        "population": dict(Counter(type(item).__name__ for item in env.kernel.agents
                                   if item is not agent)),
        "opening": {
            "kernel_time_ns": now,
            "agent_time_ns": int(agent.current_time),
            "market_open_ns": int(agent.mkt_open),
            "observed_book": observed,
            "observed_readiness": observed_readiness,
            "live_exchange_book": live,
            "live_exchange_two_sided_valid": live_validity["two_sided_valid"],
            "observed_matches_live_depth": matches,
            "entry_price_cents": float(env.entry_price),
            "entry_reference_note": "Inherited environment reference; one-sided fallback is not a proven Xu reference.",
        },
        "requested_snapshot_age_limit_ns": max_age_ns,
        "planned_timing": planned_summary,
        "execution_deadline_ns": deadline,
        "actual_timing": None,
        "terminal_fill_receipt_drain_verified": False,
    }
    if full_day:
        boundaries = [int(agent.current_time)]
        transitions = []
        action = np.zeros(env.num_actions, dtype=np.float64)
        action[-1] = 1.0
        # Bound the diagnostic even if an environment fails to terminate.
        for _ in range(len(planned) + 2):
            _, _, done, info = env.step(action)
            boundaries.append(int(agent.current_time))
            transitions.append(info["timing"])
            if done:
                break
        report["actual_timing"] = summarize_boundaries(
            boundaries, agent.mkt_open, agent.mkt_close,
        )
        report["transitions"] = transitions
    opening_ok = observed_readiness["ready_under_probe_criteria"]
    if not planned_summary["matches_full_session_grid"] or not opening_ok:
        report["strict_timing_and_opening_status"] = "FAIL"
    elif not full_day:
        report["strict_timing_and_opening_status"] = "UNVERIFIED"
    else:
        report["strict_timing_and_opening_status"] = (
            "PASS" if report["actual_timing"]["matches_full_session_grid"] else "FAIL"
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--profile", choices=("xu2025", "rmsc04"), default="xu2025")
    parser.add_argument("--full-day", action="store_true")
    parser.add_argument("--max-book-age-seconds", type=float, default=None,
                        help="optional diagnostic age threshold; not a Xu freshness specification")
    parser.add_argument("--require-compliant", action="store_true",
                        help="exit 2 unless actual opening/full-period checks pass")
    args = parser.parse_args(argv)
    if args.seed < 0 or (args.max_book_age_seconds is not None and
                         not 0 <= args.max_book_age_seconds < float("inf")):
        parser.error("seed and optional finite age limit must be nonnegative")
    from abides_gym.envs.markets_execution_allocation import OriginalGymAllocationEnv
    from abides_gym.execution.config import market_environment_kwargs
    env = OriginalGymAllocationEnv(**market_environment_kwargs(args.profile))
    try:
        report = collect_report(
            env, args.seed, args.full_day,
            None if args.max_book_age_seconds is None
            else int(args.max_book_age_seconds * 1_000_000_000),
        )
        print(json.dumps(report, indent=2, default=lambda value: value.item()
                         if hasattr(value, "item") else value.tolist(), allow_nan=False))
    finally:
        env.close()
    return 2 if args.require_compliant and report["strict_timing_and_opening_status"] != "PASS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
