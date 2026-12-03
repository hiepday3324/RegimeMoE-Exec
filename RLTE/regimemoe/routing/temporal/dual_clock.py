"""Frozen Dynamic routing on causal observations and native execution boundaries."""

from collections import deque

import numpy as np

from regimemoe.common.frozen_models import (
    MODELS_ROOT,
    deterministic_expert_action,
    load_classifier,
    load_expert,
    load_routing_configuration,
)
from regimemoe.environments.dynamic.dynamic_strategic import DECISION_INTERVAL, HORIZON, LOTS


OBSERVATION_INTERVAL = 5
FIXED_EXPERTS = {"G15": "G", "F15": "F", "A15": "A"}
DUAL_CLOCK = "DualClock MoE"
ORACLE = "Oracle15"
POLICIES = (*FIXED_EXPERTS, DUAL_CLOCK, ORACLE)


class DualClockRoute:
    """Keep the 5s history, score Static at reset, and score Temporal at 15s boundaries."""

    def __init__(self, inventory, *, models_root=MODELS_ROOT):
        self.inventory = inventory
        config = load_routing_configuration(inventory, "dynamic_dual_clock", models_root=models_root)
        if (config["observation_interval_s"], config["execution_interval_s"],
                config["inference_interval_s"], config["p_buy_F_gte"], config["otherwise"]) != (
                    OBSERVATION_INTERVAL, DECISION_INTERVAL, DECISION_INTERVAL, 0.5, "A"):
            raise ValueError("Incompatible frozen Dynamic routing configuration.")
        self.static = load_classifier(inventory, config["static_model"], models_root=models_root)
        self.temporal = load_classifier(inventory, config["temporal_model"], models_root=models_root)
        if self.temporal.window != 3:
            raise ValueError("Expected the frozen three-observation Temporal history.")
        self.threshold = config["p_buy_F_gte"]
        self.reset()

    def reset(self):
        self.recent = deque(maxlen=self.temporal.window)
        self.last_time = None
        self.activation_time = None
        self.expert = None
        self.temporal_calls = 0

    def observe(self, time, compact, *, reset_features=None):
        """Consume one tick. Intermediate observations have no classifier result."""
        expected = 0 if self.last_time is None else self.last_time + OBSERVATION_INTERVAL
        x = np.asarray(compact)
        if (time != expected or time >= HORIZON or (time == 0) != (reset_features is not None)
                or x.shape != (6,) or x.dtype != np.float32 or not np.isfinite(x).all()
                or x[0] != np.float32(time / HORIZON)
                or not 0 < x[1] <= 1 or abs(x[2]) > 1.000001 or abs(x[4]) > 1.000001):
            raise ValueError("Invalid or out-of-order Dynamic 5s causal observation.")

        values = np.asarray((x[2], x[3] * np.float32(10), x[4], x[5] * np.float32(10)), dtype=float)
        self.recent.append(values[:2])
        window = np.asarray(self.recent)
        features = np.r_[values, window[:, 0].mean(), window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)]
        boundary = bool(time % DECISION_INTERVAL == 0)
        probability = nomination = normalized = None
        if boundary:
            model, inputs = (self.static, reset_features) if time == 0 else (self.temporal, features)
            normalized = model.normalize(inputs)
            probability = float(model.probability(inputs))
            if not 0 <= probability <= 1:
                raise ValueError("Invalid frozen P(BUY).")
            nomination = "F" if probability >= self.threshold else "A"
            self.expert, self.activation_time = nomination, int(time)
            self.temporal_calls += int(time != 0)
        self.last_time = int(time)
        return dict(time=int(time), boundary=boundary, probability_buy=probability, nomination=nomination,
                    active_expert=self.expert, activation_time=self.activation_time,
                    temporal_features=features.tolist(),
                    normalized_features=None if normalized is None else normalized.tolist())


class DynamicPolicy:
    """One of the registered Dynamic policies, with no schedule input to inference."""

    def __init__(self, inventory, policy, *, device="cuda", models_root=MODELS_ROOT):
        if type(inventory) is not int or inventory not in LOTS or policy not in POLICIES:
            raise ValueError("Expected Strategic20 or Strategic60 and a registered Dynamic policy.")
        self.inventory, self.policy = inventory, policy
        experts = (FIXED_EXPERTS[policy],) if policy in FIXED_EXPERTS else ("F", "A")
        self.experts = {name: load_expert(inventory, name, device=device, models_root=models_root)
                        for name in experts}
        self.router = DualClockRoute(inventory, models_root=models_root) if policy == DUAL_CLOCK else None

    def decide(self, time, observation, *, oracle_direction=None):
        x = np.asarray(observation)
        if (not 0 <= time < HORIZON or time % DECISION_INTERVAL != 0
                or x.shape != (LOTS[self.inventory],) or x.dtype != np.float32
                or not np.isfinite(x).all() or x[0] != np.float32(time / HORIZON)
                or not 0 < x[1] <= 1):
            raise ValueError("Expected a native 15s pre-action observation.")
        if self.policy == ORACLE:
            if oracle_direction not in ("buy", "sell"):
                raise ValueError("Oracle15 requires the current native pre-action regime.")
            expert = "F" if oracle_direction == "buy" else "A"
        else:
            if oracle_direction is not None:
                raise ValueError("Current regime labels are only accepted by Oracle15.")
            if self.router is None:
                expert = FIXED_EXPERTS[self.policy]
            else:
                if self.router.activation_time != time or self.router.last_time != time:
                    raise ValueError("Missing DualClock nomination at the current boundary.")
                expert = self.router.expert
        action = deterministic_expert_action(self.experts[expert], x)
        if action.shape != (7,) or (action < 0).any() or abs(float(action.sum()) - 1) >= 1e-6:
            raise ValueError("Invalid native simplex action.")
        return expert, action
