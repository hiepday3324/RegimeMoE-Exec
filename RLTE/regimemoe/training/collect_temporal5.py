"""Native 5s data collection for the original Temporal-5s classifier protocol."""

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import math

import numpy as np

from regimemoe.common.frozen_models import MODELS_ROOT, deterministic_expert_action, load_expert
from regimemoe.environments.dynamic import dynamic_strategic as dynamic
from regimemoe.routing.static.strategic60_selector_common import array_hash, require
from regimemoe.training import temporal5 as p
from regimemoe.training.temporal5 import History, reset_features
from rl_files.MOE import make_market


PRIORITIES = {"initial_agent": -2, "observation_agent": -1, "rl_agent": 0, "noise_agent": 1, dynamic.STRATEGIC_ID: 2}


def make_environment(lots, plan):
    """Use the pilot's five-second decision clock and original market warm-up."""
    require(lots in p.LOTS and isinstance(plan, dynamic.SchedulePlan) and plan.config.initial_direction is None,
            "Require a precommitted schedule and natural Strategic direction.")
    env = make_market("strategic", lots, p.HORIZON, p.INTERVAL, None, plan.seed, forced_direction=None)
    try:
        # This is the pilot's instance-local warm-up adjustment. The 5s native
        # RL/observation clock is left as constructed by the native backend.
        background = ("initial_agent", "noise_agent", dynamic.STRATEGIC_ID)
        require(all(env.agents[name].start_time == -p.INTERVAL for name in background), "Unexpected native warm-up.")
        for name in background:
            env.agents[name].start_time = -p.WARMUP
        strategic = env.agents[dynamic.STRATEGIC_ID]
        execution = env.agents["rl_agent"]
        observation = env.agents["observation_agent"]
        require(type(strategic) is dynamic.StrategicAgent and strategic.direction is None
                and strategic.forced_direction is None and strategic.time_delta == p.STRATEGIC_INTERVAL
                and (strategic.market_order_volume, strategic.limit_order_volume, strategic.terminal_time) == (1, 2, p.HORIZON)
                and env.execution_agent_id == "rl_agent" and not env.transform_action
                and execution.initial_volume == lots and execution.drop_feature is None
                and (execution.start_time, execution.time_delta, execution.terminal_time) == (0, p.INTERVAL, p.HORIZON)
                and (observation.start_time, observation.time_delta, observation.terminal_time) == (0, p.INTERVAL, p.HORIZON-p.INTERVAL)
                and env.observation_space.shape == (p.LOTS[lots],) and env.observation_space.dtype == np.float32
                and env.action_space.shape == (7,) and {k: a.priority for k, a in env.agents.items()} == PRIORITIES,
                "Native five-second environment differs from the validated pilot contract.")
        if plan.effective_times:
            env.agents[dynamic.STRATEGIC_ID] = dynamic.DynamicStrategicAgent(strategic, plan)
        require(env.agents[dynamic.STRATEGIC_ID].rng is strategic.rng,
                "Native factory replaced the seeded Strategic RNG.")
        return env
    except BaseException:
        env.close()
        raise


def five_second_window(log, timestamp):
    """Independent check of both classifier inputs that depend on the native lookback."""
    require(log.time_stamps[-1] <= timestamp, "Future orders in the pre-action book log.")
    first = bisect_left(log.time_stamps, timestamp - p.INTERVAL)
    buys, sells = np.sum(log.market_buy[first:]), np.sum(log.market_sell[first:])
    flow = (buys - sells) / (buys + sells) if buys + sells else 0.
    current = (log.best_bid_prices[-1] + log.best_ask_prices[-1]) / 2
    earlier = (log.best_bid_prices[first] + log.best_ask_prices[first]) / 2
    return np.asarray((flow, (current - earlier) / 10), dtype=np.float32)


def visible_direction(initial, transitions, timestamp):
    direction = initial
    previous = -1
    for turn in transitions:
        effective = turn["effective_strategic_event_time"]
        require(previous < effective and turn["direction_before"] == direction
                and turn["direction_after"] in dynamic.DIRECTIONS and turn["direction_after"] != direction,
                "Malformed executed reversal ledger.")
        if effective >= timestamp:
            break
        previous = effective
        direction = turn["direction_after"]
    return direction


@dataclass(frozen=True)
class Job:
    lots: int
    scenario: str
    plan: dynamic.SchedulePlan
    source: str

    @property
    def key(self):
        return f"{self.lots}/{self.plan.seed}/{self.source}"


class Episode:
    def __init__(self, job):
        self.job = job
        self.env = make_environment(job.lots, job.plan)
        self.strategic = self.env.agents[dynamic.STRATEGIC_ID]
        self.initial = None
        self.index = 0

    def direction(self):
        value = str(self.strategic.direction)
        require(value in dynamic.DIRECTIONS, "Missing native Strategic direction.")
        return value

    def transitions(self):
        return [asdict(record) for record in getattr(self.strategic, "transitions", ())]

    def observation_record(self, observation, info):
        timestamp = self.index * p.INTERVAL
        require(timestamp < p.HORIZON and timestamp == info["time"] and info["volume"] > 0
                and self.env.pq.queue[0] == (timestamp, PRIORITIES["rl_agent"], "rl_agent")
                and observation.dtype == np.float32 and observation.shape == (p.LOTS[self.job.lots],)
                and np.isfinite(observation).all() and observation[0] == np.float32(timestamp / p.HORIZON)
                and observation[1] == np.float32(info["volume"] / self.job.lots),
                f"{self.job.key}: invalid five-second pre-action observation or equal-time queue order at {timestamp}")
        require(np.array_equal(observation[[-4, -1]], five_second_window(self.env.lob.data, timestamp)),
                f"{self.job.key}: native MOF or mid-drift input differs from the 5-second log window at {timestamp}")
        executed = self.transitions()
        times = tuple(turn["effective_strategic_event_time"] for turn in executed)
        expected = tuple(effective for effective in self.job.plan.effective_times if effective < timestamp)
        label = self.direction()  # the actual order-generating agent state at the observation pause
        require(times == expected and label == visible_direction(self.initial, executed, timestamp),
                f"{self.job.key}: observed label disagrees with executed reversals at {timestamp}")
        frame = dict(observation=observation.copy(), observation_hash=array_hash(observation),
                     decision_index=self.index, native_time=timestamp, actual_observation_time=int(info["time"]),
                     current_true_regime_label=label, initial_regime_label=self.initial,
                     most_recent_executed_reversal_time=times[-1] if times else None,
                     time_since_reversal=timestamp-times[-1] if times else None,
                     reversal_exposure_status=("stationary" if not self.job.plan.effective_times else
                                               "post_reversal" if times else "pre_first_reversal"))
        return frame

    def reset(self):
        observation, info = self.env.reset()
        self.initial = self.direction()
        require(info["time"] == 0 and info["volume"] == self.job.lots and info["reward"] == 0
                and observation[3] == 0 and not self.transitions(), "Invalid native reset or cumulative drift.")
        return self.observation_record(observation, info)

    def terminal(self, observation, info):
        end = float(info["time"])
        strategic_orders = defaultdict(list)
        for order in self.env.lob.data.orders:
            if order.agent_id == dynamic.STRATEGIC_ID:
                require(float(order.time).is_integer(), f"{self.job.key}: strategic order left the integer event grid.")
                strategic_orders[int(order.time)].append((order.type, order.side))
            elif order.agent_id == "rl_agent" and order.type in ("market", "limit"):
                require(order.side == ("bid" if order.type == "market" else "ask"), "Native execution generated a non-SELL order.")
        times = list(strategic_orders)
        require(times and times == list(range(-p.WARMUP, times[-1]+1, p.STRATEGIC_INTERVAL))
                and times[-1] <= end <= times[-1]+p.STRATEGIC_INTERVAL, f"{self.job.key}: invalid strategic cadence.")
        executed = self.transitions()
        switch_map = {turn["effective_strategic_event_time"]: turn for turn in executed}
        plan = self.job.plan
        require(tuple(switch_map) == plan.effective_times[:len(executed)] and all(t in times for t in switch_map)
                and all(t in switch_map for t in plan.effective_times if t < end), "Missing or unexpected native reversal.")
        regime = self.initial
        for timestamp, orders in strategic_orders.items():
            if timestamp in switch_map:
                turn = switch_map[timestamp]
                require(turn["direction_before"] == regime and turn["direction_after"] != regime,
                        "Invalid executed reversal direction.")
                regime = turn["direction_after"]
            expected = [("market", "ask"), ("limit", "bid")] if regime == "buy" else [("market", "bid"), ("limit", "ask")]
            require(orders == expected, f"{self.job.key}: strategic orders contradict the regime at {timestamp}")
        require(regime == self.direction() and info["volume"] == 0 and math.isfinite(info["reward"]),
                "Incorrect terminal regime, inventory or reward.")
        result = dict(terminal_time=end, terminal_inventory=int(info["volume"]), direction=self.direction(),
                      transitions=executed, strategic_events=len(times), observation_hash=array_hash(observation))
        return result

    def step(self, action):
        observation, reward, done, truncated, info = self.env.step(action)
        require(not truncated and bool(info["terminated"]) == bool(done) and math.isfinite(reward),
                "Unexpected native truncation or invalid reward.")
        self.index += 1
        return self.terminal(observation, info) if done else self.observation_record(observation, info), bool(done)


FIELDS = ("inventory", "split", "seed", "episode_id", "policy_source", "scenario", "decision_index", "native_time",
          "actual_observation_time", "observation_hash", "observation", "static_features", "temporal_features_3",
          "temporal_features_7", "current_true_regime_label", "initial_regime_label", "most_recent_executed_reversal_time",
          "time_since_reversal", "reversal_exposure_status")


def pack(lots, split, results):
    rows = {key: [] for key in FIELDS}
    episodes, reset = [], {}
    for result in results:
        job, frames, terminal = (result[key] for key in ("job", "rows", "terminal"))
        seed = job.plan.seed
        first = frames[0]
        identity = first["observation_hash"], first["initial_regime_label"]
        require(identity == reset.setdefault(seed, identity), "The source policies disagree at reset.")
        history = History(lots)
        for row in frames:
            obs = row["observation"]
            windows = history.observe(obs)
            identity_fields = dict(inventory=lots, split=split, seed=seed, episode_id=job.key,
                                   policy_source=job.source, scenario=job.scenario)
            signal_values = windows[3][[0, 1, 3]]
            reversal = row["most_recent_executed_reversal_time"]
            elapsed = row["time_since_reversal"]
            if row["decision_index"] == 0:
                require(np.array_equal(reset_features(obs, lots), signal_values), "Reset feature mismatch.")
            values = dict(row, **identity_fields, static_features=signal_values, temporal_features_3=windows[3],
                          temporal_features_7=windows[7], most_recent_executed_reversal_time=-1 if reversal is None else reversal,
                          time_since_reversal=-1 if elapsed is None else elapsed)
            for key in FIELDS:
                rows[key].append(values[key])
        episodes.append(dict(inventory=lots, split=split, seed=seed, episode_id=job.key, policy_source=job.source,
            scenario=job.scenario, initial_regime_label=identity[1], observation_hash_at_reset=identity[0],
            schedule=job.plan.record(), terminal_time=terminal["terminal_time"], terminal_inventory=terminal["terminal_inventory"],
            executed_reversals=terminal["transitions"], strategic_events=terminal["strategic_events"], decisions=len(frames)))
    return {key: np.asarray(value) for key, value in rows.items()}, episodes


def validate(arrays, episodes, lots, split):
    require(set(arrays) == set(FIELDS) and arrays["observation"].dtype == np.float32, "Unexpected dataset schema.")
    count = len(arrays["seed"])
    shapes = dict(observation=(count, p.LOTS[lots]), static_features=(count, 3),
                  temporal_features_3=(count, 7), temporal_features_7=(count, 7))
    require(all(arrays[key].shape == shapes.get(key, (count,)) for key in FIELDS)
            and all(np.isfinite(arrays[key]).all() for key in shapes)
            and set(arrays["inventory"]) == {lots} and set(arrays["split"]) == {split}
            and np.array_equal(arrays["decision_index"]*p.INTERVAL, arrays["native_time"])
            and np.array_equal(arrays["native_time"], arrays["actual_observation_time"])
            and set(arrays["current_true_regime_label"]) == {"buy", "sell"}
            and set(arrays["initial_regime_label"]) == {"buy", "sell"}, "Invalid five-second records or label coverage.")
    expected = {(seed, source) for seed in p.split_seeds(lots, split) for source in p.SOURCES}
    actual = {(episode["seed"], episode["policy_source"]) for episode in episodes}
    require(actual == expected and len(episodes) == len(expected) and set(arrays["seed"]) == set(p.split_seeds(lots, split)),
            "Missing, duplicated or extra episode identities.")
    expected_scenarios = {name: p.SIZES[split] // len(p.SCENARIOS) for name in p.SCENARIOS}
    require(Counter(e["scenario"] for e in episodes if e["policy_source"] == "G") == expected_scenarios,
            "Incorrect stationary/dynamic allocation.")
    first = 0
    for episode in episodes:
        decisions = episode["decisions"]
        selection = slice(first, first + decisions)
        require(0 < decisions <= p.DECISIONS and episode["terminal_inventory"] == 0
                and np.all(arrays["episode_id"][selection] == episode["episode_id"])
                and np.all(arrays["seed"][selection] == episode["seed"])
                and np.array_equal(arrays["decision_index"][selection], np.arange(decisions))
                and arrays["observation_hash"][first] == episode["observation_hash_at_reset"],
                "Episode rows drifted from their provenance.")
        first += decisions
    require(first == count, "Incomplete decision rows.")


def collect(inventory, split, device, *, models_root=MODELS_ROOT):
    """Collect the registered seed-major, batch-one G/F/A trajectories."""
    experts = {source: load_expert(inventory, source, device=device, models_root=models_root) for source in p.SOURCES}
    results = []
    for scenario, plan in p.schedules(inventory, split):
        for source, model in experts.items():
            job = Job(inventory, scenario, plan, source)
            episode = Episode(job)
            with closing(episode.env):
                frame = episode.reset()
                rows = []
                for _ in range(p.DECISIONS):
                    rows.append(frame)
                    action = deterministic_expert_action(model, frame["observation"])
                    frame, done = episode.step(action)
                    if done:
                        break
                require(done, "Incomplete native five-second trajectory.")
                results.append(dict(job=job, rows=rows, terminal=frame))
    arrays, episodes = pack(inventory, split, results)
    validate(arrays, episodes, inventory, split)
    return arrays, episodes
