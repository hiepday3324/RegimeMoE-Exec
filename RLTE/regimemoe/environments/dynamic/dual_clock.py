"""Read-only 5s probes around the unchanged native Dynamic 15s market."""

from bisect import bisect_left

import numpy as np

from regimemoe.environments.dynamic.dynamic_strategic import (
    DECISION_INTERVAL,
    HORIZON,
    LOTS,
    STRATEGIC_ID,
    RegimeConfig,
    make_dynamic_strategic_market,
    materialize_schedule,
)
from regimemoe.routing.temporal.dual_clock import OBSERVATION_INTERVAL


SCENARIOS = {"S1": (75,), "S4": (36, 111), "S5": (36, 75, 114)}


def build_market(inventory, scenario, seed):
    """Construct the registered native market without resetting or processing events."""
    if scenario not in SCENARIOS:
        raise ValueError("Expected Dynamic scenario S1, S4 or S5.")
    schedule = SCENARIOS[scenario]
    plan = materialize_schedule(seed, RegimeConfig(mode="fixed", switch_times_seconds=schedule))
    if plan.requested_times != schedule or plan.effective_times != schedule:
        raise ValueError("The registered reversal schedule left the native Strategic grid.")
    market = make_dynamic_strategic_market(inventory, plan)
    execution, observer = market.agents["rl_agent"], market.agents["observation_agent"]
    if (market.execution_agent_id != "rl_agent" or execution.initial_volume != inventory
            or (execution.start_time, execution.time_delta, execution.terminal_time, execution.priority,
                execution.drop_feature) != (0, DECISION_INTERVAL, HORIZON, 0, None)
            or (observer.start_time, observer.time_delta, observer.terminal_time, observer.priority)
                != (0, DECISION_INTERVAL, HORIZON - DECISION_INTERVAL, -1)
            or any(market.agents[key].start_time != -DECISION_INTERVAL
                   for key in ("initial_agent", "noise_agent", STRATEGIC_ID))
            or market.transform_action
            or market.observation_space.shape != (LOTS[inventory],) or market.action_space.shape != (7,)):
        market.close()
        raise ValueError("Native market configuration differs from the sealed Dynamic benchmark.")
    return market


def compact_observation(log, reference_mid, time, inventory, remaining, levels=5):
    """Read the exact 5s inputs from already processed native log rows."""
    stamps = log.time_stamps
    left_time = time - OBSERVATION_INTERVAL
    if (inventory not in LOTS or not 0 < remaining <= inventory or int(time) != time
            or not 0 <= time < HORIZON or time % OBSERVATION_INTERVAL
            or not stamps or stamps[0] > left_time or stamps[-1] > time):
        raise ValueError("Expected a causal native 5s snapshot within active execution.")
    left = bisect_left(stamps, left_time)
    mid = (log.best_bid_prices[-1] + log.best_ask_prices[-1]) / 2
    bid, ask = log.bid_volumes[-1][:levels], log.ask_volumes[-1][:levels]
    old_mid = (log.best_bid_prices[left] + log.best_ask_prices[left]) / 2
    buys, sells = np.sum(log.market_buy[left:]), np.sum(log.market_sell[left:])
    mof = (buys - sells) / (buys + sells) if buys + sells else 0.
    total = np.sum(bid + ask)
    obi = np.sum(bid - ask) / total if total else 0.
    result = np.array((time / HORIZON, remaining / inventory, mof, (mid - old_mid) / 10, obi,
                       0. if time == 0 else (mid - reference_mid) / 10), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite causal Dynamic observation.")
    return result


def restore_static_features(log, observation):
    """Recover Static-15s from the native reset observation and complete warmup."""
    raw = np.asarray(observation)
    if (raw.ndim != 1 or raw.shape[0] not in LOTS.values() or raw.dtype != np.float32
            or not np.isfinite(raw).all() or raw[0] != 0 or raw[1] != 1 or raw[3] != 0):
        raise ValueError("Expected the first native pre-action observation.")
    times = log.time_stamps
    if (not times or times[0] != -DECISION_INTERVAL or times[-1] > 0
            or any(a > b for a, b in zip(times, times[1:]))
            or any(len(values) != len(times) for values in (
                log.market_buy, log.market_sell, log.best_bid_prices, log.best_ask_prices))):
        raise ValueError("Incomplete or noncausal native warmup log.")
    first = bisect_left(times, -DECISION_INTERVAL)
    buys, sells = np.sum(log.market_buy[first:]), np.sum(log.market_sell[first:])
    mof = (buys - sells) / (buys + sells) if buys + sells else 0.
    bid, ask = log.best_bid_prices, log.best_ask_prices
    drift = np.float32((((bid[-1] + ask[-1]) / 2) - ((bid[first] + ask[first]) / 2)) / 10) * np.float32(10)
    features = np.array((np.float32(mof), drift, raw[3] * np.float32(10)), dtype=np.float32)
    native = np.array((raw[-4], raw[-1] * np.float32(10), raw[3] * np.float32(10)), dtype=np.float32)
    if features.tobytes() != native.tobytes():
        raise ValueError("Restored Static features differ from the native 15s reset fields.")
    return features


class IntermediateClock:
    """Read at 5s and 10s offsets before popping the next native event."""

    def __init__(self):
        self.next_time = OBSERVATION_INTERVAL

    def before_event(self, event_time, observe):
        while self.next_time <= event_time and self.next_time < HORIZON:
            time = self.next_time
            self.next_time += OBSERVATION_INTERVAL if time % DECISION_INTERVAL == OBSERVATION_INTERVAL else 2 * OBSERVATION_INTERVAL
            observe(time)


class DualClockObserver:
    """Attach the history reader to one market instance, leaving native transitions in place."""

    def __init__(self, market, route):
        self.market, self.route = market, route
        self.execution = market.agents[market.execution_agent_id]
        self.strategic = market.agents[STRATEGIC_ID]
        self.clock = IntermediateClock()
        self.ticks = []
        self.reset_features = None
        self._native_observation = self.execution.get_observation
        self.execution.get_observation = self._observe_native

    def reset(self):
        self.clock = IntermediateClock()
        self.route.reset()
        self.ticks.clear()
        self.reset_features = None
        observation, info = self.market.reset()
        self._attach_agenda()
        return observation, info

    def _compact(self, time, lob):
        reference = self.execution.reference_mid_price if time else None
        return compact_observation(lob.data, reference, time, self.route.inventory,
                                   self.execution.volume, self.execution.observation_book_levels)

    def _record(self, time, compact, reset_features=None):
        if self.strategic.transitions and self.strategic.transitions[-1].effective_strategic_event_time >= time:
            raise RuntimeError("A Dynamic probe saw a reversal before its native event order.")
        tick = self.route.observe(time, compact, reset_features=reset_features)
        self.ticks.append(dict(tick, compact_observation=compact.tolist(),
                               latest_native_log_time=float(self.market.lob.data.time_stamps[-1])))

    def _observe_native(self, time, lob):
        if not (0 <= time < HORIZON and self.execution.volume > 0):
            return self._native_observation(time, lob)
        if time % DECISION_INTERVAL != 0:
            raise RuntimeError("Unexpected native expert observation outside the 15s clock.")
        compact = self._compact(time, lob)
        # Keep this single native call after the projection. Its depth-log
        # update must remain visible to the market after the observation.
        raw = self._native_observation(time, lob)
        if time == 0:
            self.reset_features = restore_static_features(lob.data, raw)
        self._record(time, compact, self.reset_features if time == 0 else None)
        return raw

    def _observe_intermediate(self, time):
        if (self.execution.volume <= 0 or self.route.activation_time is None
                or self.route.activation_time >= time or time % DECISION_INTERVAL not in (5, 10)):
            raise RuntimeError("Intermediate observation outside active native execution.")
        self._record(time, self._compact(time, self.market.lob))

    def _attach_agenda(self):
        # Peek at the unmodified native queue head. Never enqueue virtual ticks.
        agenda = self.market.pq
        native_get = agenda.get

        def get(*args, **kwargs):
            if not agenda.queue:
                raise RuntimeError("Native event queue unexpectedly empty.")
            self.clock.before_event(agenda.queue[0][0], self._observe_intermediate)
            return native_get(*args, **kwargs)

        agenda.get = get
