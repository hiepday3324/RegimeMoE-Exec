"""Temporal-5s training math and collection schedule from the sealed 5s study."""

from collections import Counter, deque
from dataclasses import dataclass
import warnings

import numpy as np

from regimemoe.common.publication import cohort_seeds, load_protocol
from regimemoe.environments.dynamic import dynamic_strategic as dynamic
from regimemoe.routing.static.strategic60_selector_common import require


HORIZON = 150
INTERVAL = 5
WARMUP = 15
STRATEGIC_INTERVAL = 3
LOTS = {20: 67, 60: 147}
SOURCES = ("G", "F", "A")
PARTITIONS = ("TRAIN", "DEVELOPMENT", "TEST")
SIZES = {"TRAIN": 336, "DEVELOPMENT": 112, "TEST": 224, "SMOKE": 8}
FIXED_TIMES = {
    1: ((15,), (27,), (45,), (60,)),
    2: ((15, 45), (24, 54), (30, 75), (45, 96)),
    3: ((15, 36, 66), (24, 51, 78), (30, 60, 90), (39, 69, 105)),
}
SCENARIOS = ("stationary", "fixed1", "fixed2", "fixed3", "random1", "random2", "random3")
MIN_DWELL = 15
STATIC_FEATURES = ("total_mof_5s", "short_mid_drift_5s", "cumulative_mid_change")
TEMPORAL_FEATURES = ("total_mof_5s", "short_mid_drift_5s", "obi_5_levels", "cumulative_mid_change",
                     "rolling_mof_mean", "rolling_mof_population_sd", "rolling_drift_population_sd")
WINDOWS = (3, 7)
C_GRID = (0.1, 1.0, 10.0)
FIT_RANDOM_STATE = 20261121
THRESHOLDS = {"A_probability_buy_lte": 0.20, "F_probability_buy_gte": 0.60, "otherwise": "G"}
CONFIRMATIONS = 2
FLOOR = 1e-6
DECISIONS = HORIZON // INTERVAL


def split_seeds(lots, split):
    return cohort_seeds(load_protocol("classifier_training")["temporal_5s"][str(lots)]["partitions"][split])


def schedules(lots, split):
    for index, seed in enumerate(split_seeds(lots, split)):
        if split == "SMOKE" and index < 2:
            scenario = "timing_probe"
            config = dynamic.RegimeConfig(mode="fixed", switch_times_seconds=(15, 76, 105))
        else:
            scenario = SCENARIOS[index % len(SCENARIOS)]
            if scenario == "stationary":
                config = dynamic.RegimeConfig()
            elif scenario.startswith("fixed"):
                variants = FIXED_TIMES[int(scenario[-1])]
                config = dynamic.RegimeConfig(mode="fixed",
                    switch_times_seconds=variants[index // len(SCENARIOS) % len(variants)],
                    min_regime_duration_seconds=MIN_DWELL)
            else:
                config = dynamic.RegimeConfig(mode="seeded_random", num_switches=int(scenario[-1]),
                                               min_regime_duration_seconds=MIN_DWELL)
        yield scenario, dynamic.materialize_schedule(seed, config)


def signals(observation, lots):
    x = np.asarray(observation)
    require(x.shape == (LOTS[lots],) and x.dtype == np.float32 and np.isfinite(x).all()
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
        self.recent = deque(maxlen=max(WINDOWS))

    def observe(self, observation):
        values = signals(observation, self.lots)
        require(self.index < DECISIONS and observation[0] == np.float32(self.index / DECISIONS),
                "Out-of-order five-second history.")
        self.index += 1
        self.recent.append(values[:2])
        data = np.asarray(self.recent)
        features = {}
        for count in WINDOWS:
            window = data[-count:]
            features[count] = np.r_[values, window[:, 0].mean(), window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)]
        return features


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
        require(self.lots in LOTS and (self.kind, self.window) in {("static", 0), *(("temporal", w) for w in WINDOWS)},
                "Unknown classifier type or inventory.")
        expected = len(STATIC_FEATURES) if self.kind == "static" else len(TEMPORAL_FEATURES)
        require(all(type(v) is tuple and len(v) == expected for v in (self.mean, self.scale, self.coefficient))
                and np.isfinite([self.mean, self.scale, self.coefficient]).all() and np.isfinite(self.intercept)
                and min(self.scale) >= FLOOR, "Invalid frozen logistic weights or normalization.")

    def probability(self, values):
        x = np.asarray(values, dtype=float)
        require(x.ndim in (1, 2) and x.shape[-1] == len(self.mean) and np.isfinite(x).all(), "Incorrect logistic features.")
        logit = (((x - self.mean) / self.scale) * self.coefficient).sum(axis=-1) + self.intercept
        return np.exp(-np.logaddexp(0., -logit))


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
    require(set(cells) == {(label, source) for label in ("buy", "sell") for source in SOURCES},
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
                fit_intercept=True, class_weight=None, random_state=FIT_RANDOM_STATE)


def fit(lots, dataset, kind, window, c):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    require(set(dataset["split"]) == {"TRAIN"} and set(dataset["seed"]) == set(split_seeds(lots, "TRAIN")),
            "Fit and normalization may use the preregistered TRAIN population only.")
    mask, values = features(dataset, kind, window)
    x, y = values[mask], (dataset["current_true_regime_label"][mask] == "buy").astype(int)
    require(set(y) == {0, 1}, "TRAIN must contain BUY and SELL labels.")
    weights = fit_weights(dataset, mask, kind)
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(FLOOR, np.sqrt(np.average((x - mean)**2, axis=0, weights=weights)))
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
    from sklearn.metrics import roc_auc_score

    require(set(development["split"]) == {"DEVELOPMENT"}
            and set(development["seed"]) == set(split_seeds(lots, "DEVELOPMENT"))
            and not set(train["seed"]) & set(development["seed"]), "Model selection requires disjoint DEVELOPMENT seeds.")
    windows = (0,) if kind == "static" else WINDOWS
    candidates = []
    for window in windows:
        mask, values = features(development, kind, window)
        labels = development["current_true_regime_label"][mask] == "buy"
        require(set(labels) == {False, True}, "DEVELOPMENT must contain BUY and SELL labels.")
        weights = seed_weights(development["seed"][mask], development["policy_source"][mask])
        for c in C_GRID:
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
