"""Frozen Stationary inference on native RLTE pre-action observations."""

from collections import deque

import numpy as np

from regimemoe.common.frozen_models import (
    MODELS_ROOT,
    deterministic_expert_action,
    load_classifier,
    load_expert,
    load_routing_configuration,
)
from regimemoe.routing.r1.strategic_router_r1_signals import extract_r1_total


HORIZON = 150
INTERVAL = 15
EXPERTS = ("G", "F", "A")
STATIC = "Static-Old"
HYBRID = "Hybrid-Temporal"
POLICIES = (*EXPERTS, STATIC, HYBRID)


def _static60_later_score(classifier, raw):
    # The original Static-Old60 tape scores later states for diagnostics. The
    # frozen bundle's Static scorer has a reset-only guard on cumulative drift.
    raw = np.asarray(raw, dtype=np.float32)
    z = (raw - np.asarray(classifier.mean, np.float32)) / np.asarray(classifier.scale, np.float32)
    logit = float(z.astype(float) @ np.asarray(classifier.coefficient, dtype=float) + classifier.intercept)
    return z, float(np.exp(-np.logaddexp(0., -logit)))


class StationaryPolicy:
    """One policy's frozen models and episode-local routing state."""

    def __init__(self, inventory, policy, *, device="cuda", models_root=MODELS_ROOT):
        if type(inventory) is not int or inventory not in (20, 60) or policy not in POLICIES:
            raise ValueError("Expected inventory 20 or 60 and one of the Stationary policies.")
        self.inventory = inventory
        self.policy = policy
        self.config = None
        self.static = None
        self.temporal = None
        if policy not in EXPERTS:
            self.config = load_routing_configuration(inventory, "stationary_hybrid_temporal", models_root=models_root)
            if self.config["observation_interval_s"] != INTERVAL or self.config["execution_interval_s"] != INTERVAL:
                raise ValueError("The frozen Stationary route requires the native 15s clock.")
            self.static = load_classifier(inventory, self.config["static_model"], models_root=models_root)
            if policy == HYBRID:
                self.temporal = load_classifier(inventory, self.config["temporal_model"], models_root=models_root)
        self.experts = {name: load_expert(inventory, name, device=device, models_root=models_root)
                        for name in ((policy,) if policy in EXPERTS else EXPERTS)}
        self.reset()

    def reset(self):
        """Start an episode without reloading models or retaining old nominations."""
        self.timestep = 0
        self.selected = self.policy if self.policy in EXPERTS else None
        self.initial_probability = None
        self.challenger = None
        self.streak = 0
        self.recent = deque(maxlen=self.temporal.window) if self.temporal is not None else None

    def _features(self, observation):
        if self.static is None or (self.policy == STATIC and self.inventory == 20 and self.selected is not None):
            return None
        if self.inventory == 20:
            raw = extract_r1_total(observation)
        else:
            # Same 147D projection as strategic60_selector_common.extract_features.
            raw = np.stack((observation[143], observation[146] * np.float32(10),
                            observation[3] * np.float32(10))).astype(np.float32)
        mof, drift, cumulative = raw
        if abs(mof) > 1.000001:
            raise ValueError("Invalid native total market-order flow imbalance.")
        if self.recent is None:
            return raw
        if abs(observation[5]) > 1.000001:
            raise ValueError("Invalid native book imbalance.")
        # Include the reset in the rolling window even though Static chooses there.
        self.recent.append((float(mof), float(drift)))
        if self.selected is None:
            return raw
        window = np.asarray(self.recent, dtype=float)
        return np.asarray([mof, drift, observation[5], cumulative, window[:, 0].mean(),
                           window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)], dtype=float)

    def _route_features(self, features):
        previous = self.selected
        candidate = probability = normalized = source = None
        if features is not None:
            if self.temporal is not None and previous is not None:
                normalized = self.temporal.normalize(features)
                probability = float(self.temporal.probability(features))
                source = "Temporal20" if self.inventory == 20 else "Temporal"
            elif self.policy == STATIC and self.inventory == 60 and previous is not None:
                normalized, probability = _static60_later_score(self.static, features)
            else:
                normalized = self.static.normalize(features)
                probability = float(self.static.probability(features))
                if self.inventory == 20:
                    source = "Static-Old20"
                elif self.policy == HYBRID:
                    source = STATIC

            if probability <= self.config["p_buy_A_lte"]:
                candidate = "A"
            elif probability >= self.config["p_buy_F_gte"]:
                candidate = "F"
            else:
                candidate = self.config["otherwise"]

            if previous is None:
                self.selected, self.initial_probability = candidate, probability
            elif self.temporal is not None:
                if candidate == previous:
                    self.challenger, self.streak = None, 0
                else:
                    self.streak = self.streak + 1 if candidate == self.challenger else 1
                    self.challenger = candidate
                    if self.streak == self.config["confirmations"]:
                        self.selected, self.challenger, self.streak = candidate, None, 0

        return dict(selected_expert=self.selected, classifier_expert=candidate, probability_buy=probability,
                    routing_probability_buy=self.initial_probability if self.policy == STATIC else probability,
                    features=features.tolist() if features is not None else None,
                    normalized_features=normalized.tolist() if normalized is not None else None,
                    classifier_source=source, pending_expert=self.challenger, pending_count=self.streak,
                    switched=previous is not None and previous != self.selected)

    def decide(self, observation):
        """Return the route record and a batch-one deterministic native action."""
        x = np.asarray(observation, dtype=np.float32)
        decisions = HORIZON // INTERVAL
        if (x.shape != (27 + 2 * self.inventory,) or not np.isfinite(x).all()
                or self.timestep >= decisions or x[0] != np.float32(self.timestep / decisions)
                or not 0 < x[1] <= 1):
            raise ValueError("Expected the next valid native 15s pre-action observation.")
        if self.timestep == 0 and (x[1] != 1 or x[3] != 0):
            raise ValueError("The initial native observation must have full inventory and zero cumulative drift.")
        route = self._route_features(self._features(x))
        action = deterministic_expert_action(self.experts[route["selected_expert"]], x)
        if action.shape != (7,) or (action < 0).any() or abs(float(action.sum()) - 1) >= 1e-6:
            raise ValueError("Invalid native simplex action.")
        self.timestep += 1
        return route, action
