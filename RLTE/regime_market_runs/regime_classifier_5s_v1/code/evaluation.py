"""Matched classification and switching evaluation on the same untouched 5s trajectories."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from classifiers import Hybrid5, nomination, reset_mask, seed_weights
from integrity import require
import protocol as p


SYSTEMS = {"static": ("Static-15s", "Static-5s"), "temporal": ("Temporal-15s", "Temporal-5s"),
           "hybrid": ("Hybrid-15s", "Hybrid-5s")}
METRICS = ("auc", "brier", "accuracy", "wrong_specialist_rate", "G_rate")


def episode_slices(episodes):
    offset = 0
    for episode in episodes:
        stop = offset + episode["decisions"]
        yield episode, slice(offset, stop)
        offset = stop


def predictions(lots, arrays, episodes, frozen, fitted):
    """Run inference from only observations and the candidate's own causal state."""
    static, temporal = fitted
    length = len(arrays["seed"])
    probabilities = {name: np.full(length, np.nan) for systems in SYSTEMS.values() for name in systems}
    active = {name: np.full(length, "", dtype="U1") for name in SYSTEMS["hybrid"]}
    for _, section in episode_slices(episodes):
        original_history = frozen.history[lots]()
        original_route, new_route = frozen.old_hybrid(lots), Hybrid5(lots, static, temporal)
        for row in range(section.start, section.stop):
            observation = arrays["observation"][row]
            x = original_history.observe(observation)
            require(np.array_equal(x, arrays["temporal_features_3"][row]), "Published and new three-step feature semantics differ.")
            probabilities["Temporal-15s"][row] = frozen.old_temporal[lots].probability(x)
            old, new = original_route.decide(observation), new_route.decide(observation)
            for name, route in zip(SYSTEMS["hybrid"], (old, new), strict=True):
                active[name][row] = route["selected_expert"]
                probabilities[name][row] = route["probability_buy"]
            if row == section.start:
                choice = frozen.old_static[lots].decide(observation)
                require(np.array_equal(choice.raw, arrays["static_features"][row]), "Published reset feature semantics differ.")
                probabilities["Static-15s"][row] = choice.probability_buy
                probabilities["Static-5s"][row] = static.probability(arrays["static_features"][row])
                require(old["selected_expert"] == choice.expert, "Published Hybrid reset routing differs.")
            else:
                require(old["probability_buy"] == probabilities["Temporal-15s"][row]
                        and old["classifier_expert"] == nomination(old["probability_buy"]), "Published Hybrid temporal path differs.")
    probabilities["Temporal-5s"] = temporal.probability(arrays[f"temporal_features_{temporal.window}"])
    reset = arrays["decision_index"] == 0
    for age, earlier, later in (("15s", "Static-15s", "Temporal-15s"), ("5s", "Static-5s", "Temporal-5s")):
        name = f"Hybrid-{age}"
        require(np.array_equal(probabilities[name][reset], probabilities[earlier][reset])
                and np.array_equal(probabilities[name][~reset], probabilities[later][~reset])
                and set(active[name]) <= set(p.SOURCES), "Hybrid used the wrong probability or expert path.")
    return probabilities, active


def nominations(probabilities):
    return np.where(probabilities <= p.THRESHOLDS["A_probability_buy_lte"], "A",
                    np.where(probabilities >= p.THRESHOLDS["F_probability_buy_gte"], "F", "G"))


def weighted_rate(mask, weights):
    return float(np.average(mask, weights=weights)) if len(weights) and weights.sum() else None


def assignments_stats(y, assignments, weights):
    target = np.where(y, "F", "A")
    wrong = (assignments != "G") & (assignments != target)
    correct = assignments == target
    return dict(correct_specialist_rate=weighted_rate(correct, weights), wrong_specialist_rate=weighted_rate(wrong, weights),
        G_rate=weighted_rate(assignments == "G", weights), correct_specialist_count=int(correct.sum()),
        wrong_specialist_count=int(wrong.sum()), A_on_BUY=int(((assignments == "A") & y).sum()),
        F_on_SELL=int(((assignments == "F") & ~y).sum()), assignments={x: int((assignments == x).sum()) for x in p.SOURCES},
        by_true_regime={label: {expert: int(((y == bit) & (assignments == expert)).sum()) for expert in p.SOURCES}
                        for bit, label in ((0, "sell"), (1, "buy"))})


def calibration(y, probabilities, weights):
    result = []
    bucket = np.minimum(9, (probabilities*10).astype(int))
    mass = weights.sum()
    for index in range(10):
        mask = bucket == index
        observed = weighted_rate(y[mask], weights[mask])
        pred = weighted_rate(probabilities[mask], weights[mask])
        result.append(dict(low=index/10, high=(index+1)/10, count=int(mask.sum()),
                           mean_probability=pred, observed_buy=observed, weight_fraction=float(weights[mask].sum()/mass)))
    ece = sum(row["weight_fraction"] * abs(row["mean_probability"] - row["observed_buy"])
              for row in result if row["count"])
    return dict(bins=result, expected_calibration_error=float(ece))


def classification(y, probabilities, weights, active=None):
    require(len(y) and np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all(),
            "Nonfinite or incomplete held-out predictions.")
    buy = probabilities >= .5
    confusion = [[int(((y == truth) & (buy == predicted)).sum()) for predicted in (0, 1)] for truth in (0, 1)]
    result = dict(auc=float(roc_auc_score(y, probabilities, sample_weight=weights)) if np.unique(y).size == 2 else None,
        brier=weighted_rate((probabilities - y)**2, weights), accuracy=weighted_rate(buy == y, weights),
        confusion_matrix_sell_buy=confusion, buy_precision=weighted_rate(y[buy], weights[buy]),
        sell_precision=weighted_rate((~y)[~buy], weights[~buy]), buy_recall=weighted_rate(buy[y], weights[y]),
        sell_recall=weighted_rate((~buy)[~y], weights[~y]), calibration=calibration(y, probabilities, weights),
        nominations=assignments_stats(y, nominations(probabilities), weights))
    if active is not None:
        result["active_experts"] = assignments_stats(y, active, weights)
    return result


@dataclass(frozen=True)
class RankedAuc:
    order: np.ndarray
    groups: np.ndarray
    labels: np.ndarray

    @classmethod
    def build(cls, y, probability):
        order = np.argsort(probability, kind="stable")
        sorted_p = probability[order]
        groups = np.r_[0, np.flatnonzero(sorted_p[1:] != sorted_p[:-1]) + 1]
        return cls(order, groups, y[order])

    def score(self, weights):
        w = weights[self.order]
        positive = np.add.reduceat(w * self.labels, self.groups)
        negative = np.add.reduceat(w * ~self.labels, self.groups)
        divisor = positive.sum() * negative.sum()
        return float(positive @ (negative.cumsum() - .5 * negative) / divisor) if divisor else np.nan


def confidence(lots, kind, name, y, seeds, weights, probability, routes):
    from integrity import fingerprint

    tag = int(fingerprint([p.BOOTSTRAP_SEED, lots, kind, name])[:16], 16)
    rng = np.random.default_rng(tag)
    unique, indexes = np.unique(seeds, return_inverse=True)
    require(len(unique) >= 2 and len(np.unique(y)) == 2, "Insufficient held-out seed support for primary bootstrap.")
    target = np.where(y, "F", "A")
    vectors, ranks = [], []
    for prediction, route in zip(probability, routes, strict=True):
        a = nominations(prediction) if route is None else route
        vectors.append(np.vstack(((prediction - y)**2, (prediction >= .5) == y, (a != "G") & (a != target), a == "G")))
        ranks.append(RankedAuc.build(y, prediction))
    results = np.empty((p.BOOTSTRAP_REPLICATES, 2, len(METRICS)))
    for index in range(p.BOOTSTRAP_REPLICATES):
        weights_draw = weights * np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))[indexes]
        for j, (vector, ranker) in enumerate(zip(vectors, ranks, strict=True)):
            results[index, j] = np.r_[ranker.score(weights_draw), (vector @ weights_draw)/weights_draw.sum()]
    distribution = {"frozen_15s": results[:, 0], "new_5s": results[:, 1], "paired_5s_minus_15s": results[:, 1] - results[:, 0]}
    return dict(seed=tag, replicates=p.BOOTSTRAP_REPLICATES, unit="unique episode seed including all source-policy trajectories",
                intervals={key: {label: (np.quantile(column[np.isfinite(column)], (.025, .975)).tolist()
                                          if np.isfinite(column).any() else None)
                                 for label, column in zip(METRICS, draws.T, strict=True)} for key, draws in distribution.items()})


def subsets(data, episodes):
    scenario, exposure = data["scenario"], data["reversal_exposure_status"]
    age = data["time_since_reversal"]
    declared = {"all": np.ones(len(scenario), dtype=bool), "stationary": scenario == "stationary",
                "dynamic": scenario != "stationary", "initial_time": data["decision_index"] == 0,
                "after_reset": data["decision_index"] > 0, "pre_first_dynamic_reversal": exposure == "pre_first_reversal",
                "post_reversal": age > 0, "since_1_to_5_s": (age > 0) & (age <= 5),
                "since_6_to_10_s": (age > 5) & (age <= 10), "since_11_to_20_s": (age > 10) & (age <= 20),
                "since_21_plus_s": age > 20}
    for case in p.SCENARIOS:
        declared[f"scenario/{case}"] = scenario == case
    for count in range(4):
        mask = np.zeros(len(scenario), dtype=bool)
        for episode, section in episode_slices(episodes):
            mask[section] = len(episode["executed_reversals"]) == count
        declared[f"executed_reversal_count/{count}"] = mask
    for source in p.SOURCES:
        declared[f"source/{source}"] = data["policy_source"] == source
    for label in ("buy", "sell"):
        declared[f"initial/{label}"] = data["initial_regime_label"] == label
        declared[f"current/{label}"] = data["current_true_regime_label"] == label
    return declared


def evaluate_probabilities(lots, arrays, episodes, probability, active):
    results = {}
    subsets_by_name = subsets(arrays, episodes)
    for kind, models in SYSTEMS.items():
        results[kind] = {}
        base = reset_mask(arrays) if kind == "static" else np.ones(len(arrays["seed"]), dtype=bool)
        for name, selection in subsets_by_name.items():
            mask = selection & base
            if not mask.any():
                continue
            y = arrays["current_true_regime_label"][mask] == "buy"
            seeds, sources = arrays["seed"][mask], arrays["policy_source"][mask]
            weights = seed_weights(seeds, sources)
            forecasts = [probability[model][mask] for model in models]
            routes = [active[model][mask] if model in active else None for model in models]
            results[kind][name] = row = dict(rows=int(mask.sum()), seeds=len(np.unique(seeds)), buy_rows=int(y.sum()),
                sell_rows=int((~y).sum()), models={model: classification(y, forecast, weights, selected)
                                                  for model, forecast, selected in zip(models, forecasts, routes, strict=True)})
            if name == "all" or (kind == "temporal" and name == "post_reversal"):
                row["uncertainty"] = confidence(lots, kind, name, y, seeds, weights, forecasts, routes)
    return results


def first_delay(times, matches, event_time):
    indexes = np.flatnonzero(matches)
    return int(times[indexes[0]] - event_time) if len(indexes) else None


def summarize_delays(delay):
    present = [item for item in delay if item is not None]
    return dict(matched=len(present), missed=len(delay)-len(present),
                median_seconds=float(np.median(present)) if present else None)


def switching(arrays, episodes, probability, active):
    names = (*SYSTEMS["temporal"], *SYSTEMS["hybrid"])
    counts = {name: Counter() for name in names}
    evidence = {name: [] for name in names}
    hybrid_by_seed = {name: defaultdict(Counter) for name in active}
    summary = {}
    for episode, section in episode_slices(episodes):
        times = arrays["native_time"][section]
        recent = arrays["most_recent_executed_reversal_time"][section]
        y = arrays["current_true_regime_label"][section] == "buy"
        target = np.where(y, "F", "A")
        for name in names:
            c = counts[name]
            forecast = probability[name][section]
            predicted_buy = forecast >= .5
            suggested = nominations(forecast)
            c["binary_false_regime_changes"] += int(((predicted_buy[1:] != predicted_buy[:-1]) & (predicted_buy[1:] != y[1:])).sum())
            c["initial_correct_specialist"] += int(suggested[0] == target[0])
            c["initial_wrong_specialist"] += int(suggested[0] not in (target[0], "G"))
            c["initial_G"] += int(suggested[0] == "G")
            experts = active[name][section] if name in active else None
            if experts is not None:
                switched = np.r_[False, experts[1:] != experts[:-1]]
                c["confirmed_switches"] += int(switched.sum())
                c["correct_regime_matched_switches"] += int((switched & (experts == target)).sum())
                c["false_wrong_specialist_switches"] += int((switched & (experts != target) & (experts != "G")).sum())
                c["switches_to_G"] += int((switched & (experts == "G")).sum())
                c["episodes_with_switch"] += int(switched.any())
                c["repeat_switches_within_regime"] += sum(max(0, int(switched[recent == event].sum()) - 1)
                                                         for event in np.unique(recent))
                seed_stats = hybrid_by_seed[name][episode["seed"]]
                seed_stats["switches"] += int(switched.sum())
                seed_stats["wrong"] += int((switched & (experts != target) & (experts != "G")).sum())
                seed_stats["repeat"] += sum(max(0, int(switched[recent == event].sum()) - 1) for event in np.unique(recent))
            for turn in episode["executed_reversals"]:
                event_time = turn["effective_strategic_event_time"]
                post = recent == event_time
                require(not post.any() or np.all(times[post] > event_time), "Noncausal reversal row in evaluation.")
                row = dict(episode_id=episode["episode_id"], seed=episode["seed"], source=episode["policy_source"],
                           scenario=episode["scenario"], reversal_time=event_time, direction_after=turn["direction_after"],
                           observations=int(post.sum()), binary_detection_delay=None, specialist_nomination_delay=None,
                           needed_switch=None, confirmed_delay=None)
                if not post.any():
                    c["executed_without_later_observation"] += 1
                else:
                    row["binary_detection_delay"] = first_delay(times[post], predicted_buy[post] == y[post], event_time)
                    row["specialist_nomination_delay"] = first_delay(times[post], suggested[post] == target[post], event_time)
                    if experts is not None:
                        first = int(np.flatnonzero(post)[0])
                        row["needed_switch"] = bool(experts[first-1] != target[first])
                        if row["needed_switch"]:
                            row["confirmed_delay"] = first_delay(times[post], switched[post] & (experts[post] == target[post]), event_time)
                evidence[name].append(row)
    for name in names:
        rows = evidence[name]
        visible = [row for row in rows if row["observations"]]
        summary[name] = dict(counts[name], executed_reversals=len(rows), visible_reversals=len(visible),
                             planned_reversals=sum(len(e["schedule"]["effective_times"]) for e in episodes),
                             binary_detection=summarize_delays([row["binary_detection_delay"] for row in visible]),
                             specialist_nomination=summarize_delays([row["specialist_nomination_delay"] for row in visible]))
        if name in active:
            sufficient = [row for row in visible if row["needed_switch"] and row["observations"] >= 2]
            summary[name].update(need_switch_but_less_than_two_observations=sum(row["needed_switch"] and row["observations"] < 2
                                  for row in visible), already_target_at_reversal=sum(not row["needed_switch"] for row in visible),
                                 sufficient_switching_opportunities=len(sufficient),
                                 missed_switching_opportunities=sum(row["confirmed_delay"] is None for row in sufficient),
                                 confirmations_after_reversal=summarize_delays([row["confirmed_delay"] for row in sufficient]))
            for row in sufficient:
                counter = hybrid_by_seed[name][row["seed"]]
                counter["sufficient"] += 1
                counter["missed"] += int(row["confirmed_delay"] is None)
    names = SYSTEMS["hybrid"]
    seeds = sorted(hybrid_by_seed[names[0]])
    require(seeds and set(seeds) == set(hybrid_by_seed[names[1]]), "Missing seeds for switching bootstrap.")
    keys = ("switches", "wrong", "repeat", "sufficient", "missed")
    counts_by_seed = np.asarray([[[hybrid_by_seed[name][seed][key] for key in keys]
                                  for name in names] for seed in seeds])
    rng_seed = p.BOOTSTRAP_SEED + int(arrays["inventory"][0])
    rng = np.random.default_rng(rng_seed)
    draws = counts_by_seed[rng.integers(len(seeds), size=(p.BOOTSTRAP_REPLICATES, len(seeds)))].sum(axis=1)
    deltas = (draws[:, 1, :3] - draws[:, 0, :3]) / len(seeds)
    both = (draws[:, :, 3] > 0).all(axis=1)
    missed = (draws[both, :, 4] / draws[both, :, 3]) if both.any() else np.empty((0, 2))
    summary["paired_seed_bootstrap"] = dict(seed=rng_seed, draws=p.BOOTSTRAP_REPLICATES, unit="whole seed", new_minus_frozen=True,
        delta_switches_per_seed_95=np.quantile(deltas[:, 0], (.025, .975)).tolist(),
        delta_wrong_specialist_switches_per_seed_95=np.quantile(deltas[:, 1], (.025, .975)).tolist(),
        delta_repeat_switches_per_seed_95=np.quantile(deltas[:, 2], (.025, .975)).tolist(),
        delta_miss_rate_95=np.quantile(missed[:, 1] - missed[:, 0], (.025, .975)).tolist() if len(missed) else None,
        note="Miss rate denominator is sufficient opportunities separately under each stack.")
    return summary, evidence
