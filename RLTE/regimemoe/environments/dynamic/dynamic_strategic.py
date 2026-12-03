"""Opt-in, event-aligned Strategic20/60 direction schedules for native RLTE."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json

import numpy as np

from simulation.agents import StrategicAgent


HORIZON = 150
DECISION_INTERVAL = 15
STRATEGIC_INTERVAL = 3
STRATEGIC_ID = "strategic_agent"
DIRECTIONS = ("buy", "sell")
LOTS = {20: 67, 60: 147}
SCHEDULE_SCHEMA = "strategic_event_schedule_v1"
SCHEDULE_RNG = "numpy.PCG64/SeedSequence/dynamic_strategic_v1"
RNG_DOMAIN = 0x44594E31


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _min_gap_ticks(duration):
    return (duration + STRATEGIC_INTERVAL - 1) // STRATEGIC_INTERVAL


def _validate_times(times, duration):
    _require(all(type(t) is int and 0 < t < HORIZON for t in times),
             "Switch times must be integer seconds strictly inside (0, 150).")
    _require(all(a < b for a, b in zip(times, times[1:])),
             "Requested switch times must be strictly increasing.")
    effective = tuple(_min_gap_ticks(t) * STRATEGIC_INTERVAL for t in times)
    _require(not effective or effective[-1] < HORIZON,
             "A switch cannot first take effect at terminal time.")
    _require(len(set(effective)) == len(effective),
             "Multiple requests resolve to the same StrategicAgent event.")
    for points in (times, effective):
        boundaries = (0, *points, HORIZON)
        _require(all(b - a >= duration for a, b in zip(boundaries, boundaries[1:])),
                 "Requested and effective regimes must both meet the minimum duration.")
    return effective


@dataclass(frozen=True)
class RegimeConfig:
    mode: str = "stationary"
    initial_direction: str | None = None
    switch_times_seconds: tuple[int, ...] = ()
    num_switches: int = 0
    min_regime_duration_seconds: int = 15

    def __post_init__(self):
        _require(type(self.mode) is str and self.mode in ("stationary", "fixed", "seeded_random"),
                 "Unknown regime schedule mode.")
        _require(self.initial_direction is None or
                 (type(self.initial_direction) is str and self.initial_direction in DIRECTIONS),
                 "Initial direction must be None (native sampling), buy, or sell.")
        _require(type(self.switch_times_seconds) in (tuple, list),
                 "Fixed switch times must be a list or tuple of integer seconds.")
        object.__setattr__(self, "switch_times_seconds", tuple(self.switch_times_seconds))
        _require(type(self.num_switches) is int and self.num_switches >= 0,
                 "num_switches must be a nonnegative integer.")
        duration = self.min_regime_duration_seconds
        _require(type(duration) is int and STRATEGIC_INTERVAL <= duration <= HORIZON,
                 "Minimum regime duration must be an integer between 3 and 150 seconds.")
        _require(self.mode == "fixed" or not self.switch_times_seconds,
                 "Explicit times are only valid in fixed mode.")
        _require(self.mode == "seeded_random" or self.num_switches == 0,
                 "num_switches is only valid in seeded_random mode.")
        max_switches = HORIZON // STRATEGIC_INTERVAL // _min_gap_ticks(duration) - 1
        _require(self.num_switches <= max_switches,
                 f"At most {max_switches} switches fit the StrategicAgent grid and minimum duration.")
        _validate_times(self.switch_times_seconds, duration)


@dataclass(frozen=True)
class SchedulePlan:
    seed: int
    config: RegimeConfig
    requested_times: tuple[int, ...] = field(init=False)
    effective_times: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        _validate_seed(self.seed)
        _require(type(self.config) is RegimeConfig, "Expected a validated RegimeConfig.")
        times = _requested_times(self.seed, self.config)
        object.__setattr__(self, "requested_times", times)
        object.__setattr__(self, "effective_times", _validate_times(times, self.config.min_regime_duration_seconds))

    def record(self):
        payload = dict(schema=SCHEDULE_SCHEMA, rng=SCHEDULE_RNG if
                       self.config.mode == "seeded_random" and self.requested_times else None,
                       seed=self.seed, configuration=asdict(self.config),
                       requested_times=self.requested_times, effective_times=self.effective_times)
        return dict(payload, sha256=sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest())


def _validate_seed(seed):
    _require(type(seed) is int and 0 <= seed < 2**32, "Expected a uint32 episode seed.")


def _requested_times(seed, config):
    times = config.switch_times_seconds
    if config.mode == "seeded_random" and config.num_switches:
        count = config.num_switches
        gap = _min_gap_ticks(config.min_regime_duration_seconds)
        last_tick = HORIZON // STRATEGIC_INTERVAL - gap
        # Remove compulsory interior gaps, sample a uniform subset, then restore the gaps.
        available = np.arange(gap, last_tick - (count - 1) * (gap - 1) + 1)
        sequence = np.random.SeedSequence(
            [seed, RNG_DOMAIN, 1, count, config.min_regime_duration_seconds])
        rng = np.random.Generator(np.random.PCG64(sequence))
        ticks = sorted(rng.choice(available, size=count, replace=False))
        times = tuple(STRATEGIC_INTERVAL * (int(tick) + i * (gap - 1))
                      for i, tick in enumerate(ticks))
    return times


def materialize_schedule(seed: int, config: RegimeConfig = RegimeConfig()) -> SchedulePlan:
    """Commit the event grid before reset. Empty modes never initialize a schedule RNG."""
    return SchedulePlan(seed, config)


@dataclass(frozen=True)
class Transition:
    requested_switch_time: int
    effective_strategic_event_time: int
    direction_before: str
    direction_after: str


class DynamicStrategicAgent(StrategicAgent):
    """Retain native cadence, order construction and RNG. Only order direction can change."""

    def __init__(self, original: StrategicAgent, plan: SchedulePlan):
        _require(type(original) is StrategicAgent and original.direction is None
                 and original.agent_id == STRATEGIC_ID
                 and original.start_time == -DECISION_INTERVAL
                 and original.time_delta == STRATEGIC_INTERVAL
                 and original.terminal_time == HORIZON and original.priority == 2
                 and (original.market_order_volume, original.limit_order_volume) == (1, 2)
                 and original.forced_direction == plan.config.initial_direction
                 and bool(plan.effective_times), "Incompatible native StrategicAgent or schedule.")
        super().__init__(original.start_time, original.time_delta, original.market_order_volume,
                         original.limit_order_volume, original.terminal_time, original.rng,
                         priority=original.priority, forced_direction=original.forced_direction)
        self.plan = plan
        self.transitions: list[Transition] = []

    def reset(self):
        self.transitions.clear()
        return super().reset()

    def generate_order(self, lob, time):
        index = len(self.transitions)
        if index == len(self.plan.effective_times) or time < self.plan.effective_times[index]:
            return super().generate_order(lob, time)
        _require(time == self.plan.effective_times[index],
                 f"Missed a precommitted StrategicAgent event at {self.plan.effective_times[index]}.")
        _require(self.direction in DIRECTIONS, "Native StrategicAgent direction is invalid.")
        before = str(self.direction)
        self.direction = "sell" if before == "buy" else "buy"
        orders = super().generate_order(lob, time)
        self.transitions.append(Transition(self.plan.requested_times[index], int(time), before, self.direction))
        return orders


def native_strategic_market(lots: int, seed: int, initial_direction: str | None = None):
    """Construct the original V6 RLTE market without resetting or drawing a direction."""
    from rl_files.MOE import make_market

    _require(type(lots) is int and lots in LOTS, "Only Strategic20 and Strategic60 are supported.")
    _validate_seed(seed)
    return make_market(market_type="strategic", num_lots=lots, terminal_time=HORIZON,
                       time_delta=DECISION_INTERVAL, drop_feature=None,
                       seed=seed, forced_direction=initial_direction)


def make_dynamic_strategic_market(lots: int, plan: SchedulePlan):
    """Return an untouched native instance for zero switches, or replace just one agent."""
    _require(type(plan) is SchedulePlan, "Materialize the schedule before constructing the environment.")
    env = native_strategic_market(lots, plan.seed, plan.config.initial_direction)
    if plan.effective_times:
        env.agents[STRATEGIC_ID] = DynamicStrategicAgent(env.agents[STRATEGIC_ID], plan)
    return env
