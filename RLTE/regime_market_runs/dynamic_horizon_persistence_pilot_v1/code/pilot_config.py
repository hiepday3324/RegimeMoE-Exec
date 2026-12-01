"""Compare realized native parameters and the sealed stationary and 5s clocks."""
from types import SimpleNamespace

import numpy as np

from pilot_io import (CONFIG, HORIZON, INTERVAL, LOTS, MATRIX, ROOT, SCENARIOS, SOURCES,
                      STRATEGIC_INTERVAL, WARMUP, now, read, require, seal)
from pilot_native import RESET_HASH_FIELDS, clock, native5, reset_snapshot, schedule_plan, trace
from reset_static_models import features


def pressure(env):
    from config import config as origin

    a = env.agents
    first, noise, strategic, execution, observation = (a[k] for k in
        ("initial_agent", "noise_agent", "strategic_agent", "rl_agent", "observation_agent"))
    n = origin.noise_agent_config
    require(noise.level == first.n_inital_levels == 30 and noise.intensity_scaling == .85
            and noise.imbalance_reaction and noise.imbalance_factor == 2.
            and noise.market_intensity == n["market_intensity"] * .85
            and np.array_equal(noise.limit_intensities, np.pad(n["limit_intensities"], (0, 17)) * .85)
            and np.array_equal(noise.cancel_intensities, np.pad(n["cancel_intensities"], (0, 17)) * .85),
            "Actual NoiseAgent rates or market depth differ from the native Stationary specification.")
    require((strategic.market_order_volume, strategic.limit_order_volume, strategic.time_delta,
             strategic.forced_direction) == (1, 2, STRATEGIC_INTERVAL, None)
            and first.start_time == noise.start_time == strategic.start_time == -WARMUP
            and (first.initial_bid, first.initial_ask) == (1000, 1001)
            and not env.transform_action and execution.action_book_levels == execution.observation_book_levels == 5
            and execution.start_at_best_price and execution.drop_feature is None, "Native warmup, pressure, or action semantics changed.")
    require({k: v.priority for k, v in a.items()} == native5.native.PRIORITIES,
            "Native event tie order differs.")
    horizon, every = execution.terminal_time, execution.time_delta
    require(noise.terminal_time == strategic.terminal_time == horizon
            and (observation.start_time, observation.terminal_time, observation.time_delta) == (0, horizon-every, every)
            and execution.start_time == 0, "Inconsistent native execution and background terminal clocks.")
    return dict(market={
        "strategic_market_lots": strategic.market_order_volume, "strategic_limit_lots": strategic.limit_order_volume,
        "strategic_cadence_s": strategic.time_delta, "strategic_warmup_start_s": strategic.start_time,
        "strategic_forced_direction": strategic.forced_direction,
        "initial_bid": first.initial_bid, "initial_ask": first.initial_ask, "initial_depth_levels_per_side": first.n_inital_levels,
        "initial_depth_lots_on_each_side": first.initial_shape.tolist(), "initial_depth_owner": "initial_shape/noise_flow_65.npz",
        "noise_agent_count": int("noise_agent" in a), "strategic_agent_count": int("strategic_agent" in a),
        "initial_agent_count": int("initial_agent" in a), "observation_clock_agent_count": int("observation_agent" in a),
        "native_agent_priorities": {k: v.priority for k, v in a.items()},
        "noise_depth_levels": noise.level, "noise_warmup_start_s": noise.start_time,
        "noise_intensity_scaling": noise.intensity_scaling, "noise_market_intensity": noise.market_intensity,
        "noise_limit_intensities_by_level": noise.limit_intensities.tolist(),
        "noise_cancel_intensities_by_level": noise.cancel_intensities.tolist(),
        "noise_volume_distribution": noise.volume_distribution, "noise_volume_limits": [noise.volume_min, noise.volume_max],
        "noise_volume_parameters": {k: [getattr(noise, k+"_mean"), getattr(noise, k+"_std")]
                                    for k in ("market", "limit", "cancel")},
        "noise_unit_volume": noise.unit_volume, "noise_damping_factor": noise.damping_factor,
        "noise_imbalance_reaction": noise.imbalance_reaction, "noise_imbalance_factor": noise.imbalance_factor,
        "noise_empty_side_fallback_lots": noise.fall_back_volume, "noise_min_wait_s": noise.default_waiting_time,
        "rng": "separate native numpy PCG64 generators for StrategicAgent and NoiseAgent, initialized from the same seed",
        "action_shape": list(env.action_space.shape), "gym_action_low": env.action_space.low.tolist(),
        "gym_action_high": env.action_space.high.tolist(), "actor_action": "seven nonnegative simplex coordinates",
        "action_book_levels": execution.action_book_levels, "observation_book_levels": execution.observation_book_levels,
        "reward": "sum[(fill price − initial native reference bid) × filled lots] / initial parent-order lots",
        "native_terminal_sell": "remaining lots sold at the configured horizon by the unchanged RLAgent",
    }, clock={"horizon_s": horizon, "decision_interval_s": every, "first_decision_s": 0,
              "last_pre_action_decision_s": observation.terminal_time, "warmup_s": WARMUP,
              "decision_capacity": horizon // every, "observation_dimension": int(env.observation_space.shape[0])})


def stationary(lots, seed):
    settings = SimpleNamespace(num_lots=lots, terminal_time=150, time_delta=15, drop_feature=None)
    return native5.native.backend().environment(settings, "strategic", seed)


def audit_constructors(seed):
    source = read(SOURCES)
    require(source["status"] == "PASS", "Missing stationary and Dynamic source lineage.")
    details = {}
    for lots in LOTS:
        env = stationary(lots, seed)
        try:
            reference = pressure(env)
        finally:
            env.close()
        record = {"stationary": reference["clock"], "pressure": reference["market"], "dynamic": {}}
        for scenario, (horizon, _) in SCENARIOS.items():
            env = clock(horizon).environment(lots, schedule_plan(seed, scenario))
            try:
                attrs = pressure(env)
                require(reference["market"] == attrs["market"]
                        and attrs["clock"]["horizon_s"] == horizon and attrs["clock"]["decision_interval_s"] == INTERVAL,
                        f"Stationary market-pressure discrepancy in lot{lots} {scenario}.")
                record["dynamic"][scenario] = attrs["clock"]
            finally:
                env.close()
        details[str(lots)] = record
    require(details["20"]["pressure"] == details["60"]["pressure"], "Unexpected inventory-dependent market pressure.")
    return details


def stationary_resets(seeds, statics):
    reference = {}
    for lots in LOTS:
        for seed in seeds:
            env = stationary(lots, seed)
            try:
                obs, info = env.reset()
                snapshot = reset_snapshot(env)
                require(info["time"] == obs[0] == 0 and info["volume"] == lots and info["reward"] == 0
                        and not snapshot["execution_order_log"], "Stationary calibration already executed an order.")
                raw = features(obs)
                _, _, p = statics[lots, "Static-Old"].predict(raw)
                reference[lots, seed] = dict(physical={k: snapshot[k] for k in (*RESET_HASH_FIELDS, "account_sha256")},
                    regime=trace.canonical_native_direction(env.agents["strategic_agent"].direction),
                    features=tuple(map(float, raw)), p_buy=float(p))
            finally:
                env.close()
    return reference


def scenario_records():
    out = []
    for scenario, (horizon, turns) in SCENARIOS.items():
        widths = [b-a for a,b in zip((0,*turns),(*turns,horizon),strict=True)]
        out.append(dict(scenario=scenario,horizon_s=horizon,requested_s=list(turns),effective_s=list(turns),
                        regime_durations_s=widths,initial_regime_duration_s=widths[0],
                        initial_side_nominal_seconds=sum(widths[::2]),opposite_side_nominal_seconds=sum(widths[1::2]),
                        maximum_decisions=horizon//INTERVAL, supported=True))
    return out


def publish_contract(details, evidence, native_rows):
    source = read(SOURCES)
    seal(CONFIG, dict(status="PASS", per_inventory=details, paper_provenance=source["paper_comparison"],
        sealed_stationary_exact_reproduction=source["stationary_exact_reproductions"],
        strategic_placement={
            "BUY": "market takes ask for 1 lot, then 2-lot bid at current best ask minus one",
            "SELL": "market takes bid for 1 lot, then 2-lot ask at current best bid plus one",
            "cadence": "native schedule begins at -15 and advances by 3 seconds",
            "source": "simulation/agents.py StrategicAgent.generate_order and new_event",
        },
        documented_differences=["5s dynamic decision/observation clock versus original stationary 15s",
            "After t=0 only the next ObservationAgent marker is excluded from the cross-clock book-and-queue hash",
            "native short order-flow aggregations and short midpoint drift follow the respective decision interval",
            "reset Static-Old restores the 15s classification input separately",
            "Dynamic Strategic reverses direction at scheduled native events",
            "225s/300s extend native market and execution stop times and change the expert time fraction"],
        paired_stationary_reset_probes=len(LOTS)*len({row["seed"] for row in evidence}),
        cross_protocol_reset_evidence=evidence, pressure_scaled_by_inventory=False, checked_at=now()))
    seal(MATRIX, dict(status="PASS", native_grid_s=STRATEGIC_INTERVAL, observation_interval_s=INTERVAL,
          scenarios=scenario_records(), inventories=list(LOTS), schedule_offsets_native_episode_relative=True))
    seal(HORIZON, dict(status="PASS", supported_horizons_s=sorted({h for h,_ in SCENARIOS.values()}),
         unsupported=[], native_replay_clocks=native_rows, training_horizon_s=150, frozen_policy_ood=True,
         expert_observation_time="x[0] = float32(native_time / episode_horizon), consumed by the unchanged feed-forward actor",
         expert_inventory_fraction="x[1] = remaining_lots / initial_parent_order_lots",
         no_absolute_clock_input=True, absolute_time_used_by_native_scheduler=True,
         full_observation_rescaled=False, reward_changed=False,
         temporal_time_guard="Only the horizon-dependent expected index/fraction and maximum index were bound to 30/45/60",
         temporal_features="MOF, 5s short-mid drift, OBI, cumulative mid drift, and original rolling statistics",
         temporal_features_include_clock=False, temporal_windows_unchanged=True,
         action_quantization="Native simplex drives present inventory, first-five limit levels and inactive component",
         inference_change="Longer decision sequences, different physical-time meaning of expert x[0] and later states outside training occupancy",
         verified_at=now()))

