"""Read-only diagnostics for execution timing and causal book observations."""
import math


def book_readiness(book, now_ns, max_age_ns=None):
    """Describe validity without substituting quotes or changing the observation.

    Snapshot age is separate from structural validity: unchanged exchange books
    may legitimately have old snapshot times. max_age_ns is an explicit probe
    threshold, not a claim about the Xu benchmark's freshness specification.
    """
    def positive_levels(side):
        levels = book.get(side, [])
        try:
            return len(levels) > 0 and all(
                len(level) >= 2 and all(
                    math.isfinite(float(value)) and float(value) > 0
                    for value in level[:2]
                ) for level in levels
            )
        except (TypeError, ValueError):
            return False

    bids_valid, asks_valid = positive_levels("bids"), positive_levels("asks")
    spread_valid = bool(
        bids_valid and asks_valid and book["bids"][0][0] < book["asks"][0][0]
    )
    timestamp = book.get("exchange_ts")
    causal = timestamp is not None and 0 <= int(timestamp) <= int(now_ns)
    age = int(now_ns) - int(timestamp) if timestamp is not None else None
    within_age = causal and (max_age_ns is None or age <= max_age_ns)
    return {
        "positive_bid_depth": bids_valid,
        "positive_ask_depth": asks_valid,
        "positive_spread": spread_valid,
        "two_sided_valid": spread_valid,
        "causal_snapshot": bool(causal),
        "snapshot_time_ns": int(timestamp) if timestamp is not None else None,
        "snapshot_age_ns": age,
        "within_requested_age_limit": bool(within_age),
        "ready_under_probe_criteria": bool(spread_valid and within_age),
    }


def summarize_boundaries(boundaries_ns, market_open_ns, market_close_ns,
                         step_ns=300_000_000_000):
    """Check actual boundaries, including the opening and final transition."""
    actual = [int(value) for value in boundaries_ns]
    expected = list(range(int(market_open_ns), int(market_close_ns) + 1, step_ns))
    durations = [right - left for left, right in zip(actual, actual[1:])]
    return {
        "boundaries_ns": actual,
        "period_durations_ns": durations,
        "period_count": len(durations),
        "starts_at_market_open": bool(actual and actual[0] == market_open_ns),
        "ends_at_market_close": bool(actual and actual[-1] == market_close_ns),
        "all_periods_full_length": bool(durations and all(
            duration == step_ns for duration in durations
        )),
        "matches_full_session_grid": actual == expected,
    }
