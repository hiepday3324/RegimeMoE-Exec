"""Causal observations, train-only normalization and frozen binary logistic models."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from integrity import digest, read_sealed, require, write_sealed
import protocol as p


def signals(observation, lots):
    x = np.asarray(observation)
    require(x.shape == (p.LOTS[lots],) and x.dtype == np.float32 and np.isfinite(x).all()
            and abs(x[-4]) <= 1.000001 and abs(x[5]) <= 1.000001 and 0 < x[1] <= 1,
            "Expected one finite native pre-action observation.")
    return np.asarray([x[-4], x[-1] * np.float32(10), x[5], x[3] * np.float32(10)], dtype=float)


def reset_features(observation, lots):
    values = signals(observation, lots)
    require(observation[0] == 0 and observation[1] == 1 and observation[3] == 0,
            "Static classifier requires the first actionable native observation.")
    return values[[0, 1, 3]]


class History:
    def __init__(self, lots):
        self.lots = lots
        self.index = 0
        self.recent = deque(maxlen=max(p.WINDOWS))

    def observe(self, observation):
        values = signals(observation, self.lots)
        require(self.index < p.DECISIONS and observation[0] == np.float32(self.index / p.DECISIONS),
                "Out-of-order five-second history.")
        self.index += 1
        self.recent.append(values[:2])
        data = np.asarray(self.recent)
        features = {}
        for count in p.WINDOWS:
            window = data[-count:]
            features[count] = np.r_[values, window[:, 0].mean(), window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)]
        return features


def nomination(probability):
    require(0 <= probability <= 1 and np.isfinite(probability), "Invalid P(BUY).")
    if probability <= p.THRESHOLDS["A_probability_buy_lte"]:
        return "A"
    return "F" if probability >= p.THRESHOLDS["F_probability_buy_gte"] else "G"


@dataclass(frozen=True)
class Logistic:
    lots: int
    kind: str
    window: int
    mean: tuple
    scale: tuple
    coefficient: tuple
    intercept: float

    def __post_init__(self):
        require(self.lots in p.LOTS and (self.kind, self.window) in {("static", 0), *(("temporal", w) for w in p.WINDOWS)},
                "Unknown classifier type or inventory.")
        expected = len(p.STATIC_FEATURES) if self.kind == "static" else len(p.TEMPORAL_FEATURES)
        require(all(type(v) is tuple and len(v) == expected for v in (self.mean, self.scale, self.coefficient))
                and np.isfinite([self.mean, self.scale, self.coefficient]).all() and np.isfinite(self.intercept)
                and min(self.scale) >= p.FLOOR, "Invalid frozen logistic weights or normalization.")

    def probability(self, values):
        x = np.asarray(values, dtype=float)
        require(x.ndim in (1, 2) and x.shape[-1] == len(self.mean) and np.isfinite(x).all(), "Incorrect logistic features.")
        logit = (((x - self.mean) / self.scale) * self.coefficient).sum(axis=-1) + self.intercept
        return np.exp(-np.logaddexp(0., -logit))


class Hybrid5:
    """Instance-local state machine with the original two consecutive nominations."""

    def __init__(self, lots, static, temporal):
        require(static.lots == temporal.lots == lots and static.kind == "static" and temporal.kind == "temporal",
                "Use matching frozen static and temporal models.")
        self.static, self.temporal = static, temporal
        self.history = History(lots)
        self.selected, self.pending, self.count = None, None, 0

    def decide(self, observation):
        first = self.history.index == 0
        if first:
            raw = reset_features(observation, self.static.lots)
        history = self.history.observe(observation)
        model = self.static if first else self.temporal
        probability = float(model.probability(raw if first else history[model.window]))
        suggested = nomination(probability)
        if first:
            self.selected = suggested
        elif self.selected == suggested:
            self.pending, self.count = None, 0
        else:
            self.count = self.count + 1 if suggested == self.pending else 1
            self.pending = suggested
            if self.count == p.CONFIRMATIONS:
                self.selected, self.pending, self.count = suggested, None, 0
        return dict(selected_expert=self.selected, classifier_expert=suggested, probability_buy=probability,
                    pending_expert=self.pending, pending_count=self.count, classifier_source="Static-5s" if first else "Temporal-5s")


def reset_mask(dataset):
    # Every frozen source has the same reset. Keeping G once per seed makes
    # the static classifier independent of the number of downstream policies.
    return (dataset["decision_index"] == 0) & (dataset["policy_source"] == "G")


def features(dataset, kind, window):
    if kind == "static":
        return reset_mask(dataset), dataset["static_features"]
    return np.ones(len(dataset["seed"]), dtype=bool), dataset[f"temporal_features_{window}"]


def fit_weights(dataset, mask, kind):
    if kind == "static":
        return np.ones(int(mask.sum()))
    labels = dataset["current_true_regime_label"][mask]
    sources, episodes = dataset["policy_source"][mask], dataset["episode_id"][mask]
    episode_counts = Counter(zip(labels, sources, episodes))
    cells = Counter((label, source) for label, source, _ in episode_counts)
    require(set(cells) == {(label, source) for label in ("buy", "sell") for source in p.SOURCES},
            "Both regimes and all source policies must appear in TRAIN.")
    mass = len(np.unique(dataset["seed"][mask])) / len(cells)
    return np.asarray([mass / (cells[label, source] * episode_counts[label, source, episode])
                       for label, source, episode in zip(labels, sources, episodes, strict=True)])


def seed_weights(seeds, sources):
    """Equal seed mass, equal represented policies per seed, equal steps per policy."""
    pairs = Counter(zip(seeds, sources, strict=True))
    n_sources = Counter(seed for seed, _ in pairs)
    return np.asarray([1. / (n_sources[seed] * pairs[seed, source]) for seed, source in zip(seeds, sources, strict=True)])


def settings(c):
    return dict(penalty="l2", solver="lbfgs", C=c, max_iter=2000, tol=1e-10,
                fit_intercept=True, class_weight=None, random_state=p.FIT_RANDOM_STATE)


def fit(lots, dataset, kind, window, c):
    require(set(dataset["split"]) == {"TRAIN"} and set(dataset["seed"]) == set(p.split_seeds(lots, "TRAIN")),
            "Fit and normalization may use the preregistered TRAIN population only.")
    mask, values = features(dataset, kind, window)
    x, y = values[mask], (dataset["current_true_regime_label"][mask] == "buy").astype(int)
    require(set(y) == {0, 1}, "TRAIN must contain BUY and SELL labels.")
    weights = fit_weights(dataset, mask, kind)
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(p.FLOOR, np.sqrt(np.average((x - mean)**2, axis=0, weights=weights)))
    estimator = LogisticRegression(**settings(c))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit((x - mean) / scale, y, sample_weight=weights)
    require(estimator.classes_.tolist() == [0, 1], "Expected SELL=0 and BUY=1.")
    model = Logistic(lots, kind, window, tuple(mean.tolist()), tuple(scale.tolist()), tuple(estimator.coef_[0].tolist()),
                     float(estimator.intercept_[0]))
    require(np.max(abs(model.probability(x) - estimator.predict_proba((x - mean) / scale)[:, 1])) <= 2e-14,
            "Exported logistic probability differs beyond floating-point operation order.")
    return model


def select(lots, train, development, kind):
    require(set(development["split"]) == {"DEVELOPMENT"}
            and set(development["seed"]) == set(p.split_seeds(lots, "DEVELOPMENT"))
            and not set(train["seed"]) & set(development["seed"]), "Model selection requires disjoint DEVELOPMENT seeds.")
    windows = (0,) if kind == "static" else p.WINDOWS
    candidates = []
    for window in windows:
        mask, values = features(development, kind, window)
        labels = development["current_true_regime_label"][mask] == "buy"
        require(set(labels) == {False, True}, "DEVELOPMENT must contain BUY and SELL labels.")
        weights = seed_weights(development["seed"][mask], development["policy_source"][mask])
        for c in p.C_GRID:
            model = fit(lots, train, kind, window, c)
            probability = model.probability(values[mask])
            metrics = dict(window=window, C=c,
                           development_brier=float(np.average((probability - labels)**2, weights=weights)),
                           development_auc=float(roc_auc_score(labels, probability, sample_weight=weights)))
            candidates.append((model, metrics))
    chosen, criterion = min(candidates, key=lambda row: (row[1]["development_brier"], row[1]["window"], row[1]["C"]))
    require(fit(lots, train, kind, chosen.window, criterion["C"]) == chosen, "Repeated TRAIN fit changed parameters.")
    return chosen, dict(criterion="minimum DEVELOPMENT seed-weighted Brier; ties by shorter history, then smaller C",
                        candidates=[metrics for _, metrics in candidates], selected=criterion, exact_refit=True)


def export_model(model, selection, identities):
    path = p.OWNER / "models" / f"{model.kind}{model.lots}"
    path.mkdir(exist_ok=False)
    feature_names = p.STATIC_FEATURES if model.kind == "static" else p.TEMPORAL_FEATURES
    write_sealed(path / "normalizer.json", dict(schema=p.SCHEMA, inventory=model.lots, kind=model.kind, window=model.window,
        feature_names=feature_names, mean=model.mean, scale=model.scale, floor=p.FLOOR, fit_partition="TRAIN",
        train_artifact_sha256=identities["TRAIN"], variance="weighted population variance"))
    write_sealed(path / "classifier.json", dict(schema=p.SCHEMA, inventory=model.lots, kind=model.kind, window=model.window,
        feature_names=feature_names, coefficient=model.coefficient, intercept=model.intercept, classes={"sell": 0, "buy": 1},
        fit_settings=settings(selection["selected"]["C"]), thresholds=p.THRESHOLDS, fit_partition="TRAIN",
        selection_partition="DEVELOPMENT", identities=identities, normalizer_sha256=digest(path / "normalizer.json")))
    write_sealed(path / "selection.json", selection)
    return {file.name: digest(file) for file in sorted(path.iterdir())}


def load_model(lots, kind):
    path = p.OWNER / "models" / f"{kind}{lots}"
    config, normalizer = (read_sealed(path / name) for name in ("classifier.json", "normalizer.json"))
    names = list(p.STATIC_FEATURES if kind == "static" else p.TEMPORAL_FEATURES)
    require(config["normalizer_sha256"] == digest(path / "normalizer.json")
            and config["classes"] == {"sell": 0, "buy": 1} and config["thresholds"] == p.THRESHOLDS
            and all(meta["schema"] == p.SCHEMA and meta["inventory"] == lots and meta["kind"] == kind
                    and meta["fit_partition"] == "TRAIN" and meta["feature_names"] == names
                    and meta["window"] == config["window"] for meta in (config, normalizer))
            and config["identities"]["TRAIN"] == normalizer["train_artifact_sha256"], "Serialized model provenance changed.")
    return Logistic(lots, kind, config["window"], tuple(normalizer["mean"]), tuple(normalizer["scale"]),
                    tuple(config["coefficient"]), config["intercept"])
