"""Causal Temporal-15s rows and weighted fitting shared by both inventories."""

from collections import Counter, deque
from dataclasses import dataclass
import math
import warnings

import numpy as np

from regimemoe.common.publication import load_protocol
from regimemoe.routing.r1.strategic_router_r1_signals import extract_r1_total
from regimemoe.routing.static import strategic60_selector_common as c


FEATURE_NAMES = ('mof', 'short_mid_drift', 'obi', 'cumulative_mid_change',
                 'mof_mean_last3', 'mof_std_last3', 'short_mid_drift_std_last3')
N_DECISIONS = c.MARKET['terminal_time'] // c.MARKET['time_delta']
MODEL_SETTINGS = dict(penalty='l2', C=1., solver='lbfgs', max_iter=2000, tol=1e-10,
                      fit_intercept=True, class_weight=None, random_state=c.CV_SEED)
RAW_FIELDS = ('seed', 'episode_id', 'policy_source', 'timestep', 'direction', 'native_time',
              'observation', 'observation_sha256')


def sources(inventory):
    return tuple(load_protocol("classifier_training")["temporal_15s"][str(inventory)]["sources"])


class CausalHistory:
    def __init__(self, inventory):
        self.inventory = inventory
        self.recent = deque(maxlen=3)
        self.timestep = 0

    def observe(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        c.require(x.shape == (27 + 2 * self.inventory,) and self.timestep < N_DECISIONS
                  and x[0] == np.float32(self.timestep / N_DECISIONS)
                  and 0 < x[1] <= 1 and abs(x[5]) <= 1.000001, 'Invalid or out-of-order pre-action observation.')
        if self.inventory == 20:
            mof, drift, cumulative = extract_r1_total(x)
            c.require(abs(mof) <= 1.000001, 'Invalid native MOF.')
        else:
            mof, drift, cumulative = c.extract_features(x, initial=self.timestep == 0)
        self.recent.append((float(mof), float(drift)))
        self.timestep += 1
        window = np.asarray(self.recent, dtype=float)
        return np.array([mof, drift, x[5], cumulative, window[:, 0].mean(),
                         window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)], dtype=float)


@dataclass(frozen=True)
class TemporalClassifier:
    mean: tuple
    scale: tuple
    coefficient: tuple
    intercept: float

    def __post_init__(self):
        values = (self.mean, self.scale, self.coefficient)
        c.require(all(type(v) is tuple and len(v) == len(FEATURE_NAMES) for v in values)
                  and np.isfinite(values).all() and np.all(np.asarray(self.scale) >= c.FLOOR)
                  and math.isfinite(self.intercept), 'Invalid frozen temporal classifier.')

    def probability(self, features):
        x = np.asarray(features, dtype=float)
        c.require(x.ndim in (1, 2) and x.shape[-1] == len(FEATURE_NAMES) and np.isfinite(x).all(),
                  'Invalid causal feature vector.')
        logit = ((x - self.mean) / self.scale) @ self.coefficient + self.intercept
        return np.exp(-np.logaddexp(0., -logit))


@dataclass(frozen=True)
class Rows:
    x: np.ndarray
    y: np.ndarray
    seed: np.ndarray
    episode_id: np.ndarray
    source: np.ndarray
    timestep: np.ndarray


def prepare_dataset(inventory, raw, expected_seeds):
    c.require(set(raw) == set(RAW_FIELDS), 'Raw observation fields changed.')
    n = len(raw['seed'])
    obs = raw['observation']
    c.require(n > 0 and obs.shape == (n, 27 + 2 * inventory) and obs.dtype == np.float32 and np.isfinite(obs).all()
              and all(raw[k].shape == (n,) for k in RAW_FIELDS if k != 'observation')
              and raw['seed'].dtype.kind in 'iu' and raw['timestep'].dtype.kind in 'iu'
              and set(raw['direction']) <= {'buy', 'sell'} and set(raw['policy_source']) == set(sources(inventory))
              and set(raw['seed']) == set(expected_seeds), 'Invalid raw data or seed split.')
    episodes = {}
    for i, (seed, source, eid) in enumerate(zip(raw['seed'], raw['policy_source'], raw['episode_id'])):
        c.require(eid == f'{source}:{seed}', 'Invalid episode ID.')
        episodes.setdefault((seed, source), []).append(i)
    c.require(len(episodes) == len(expected_seeds) * len(sources(inventory)), 'Missing seed-policy trajectories.')
    initial = {}
    x = np.empty((n, len(FEATURE_NAMES)), dtype=float)
    for (seed, source), indices in episodes.items():
        indices.sort(key=lambda i: raw['timestep'][i])
        first = indices[0]
        direction = raw['direction'][first]
        initial_state = (direction, raw['observation_sha256'][first])
        c.require(initial.setdefault(seed, initial_state) == initial_state, 'Unmatched reset direction or observation.')
        history = CausalHistory(inventory)
        for timestep, i in enumerate(indices):
            c.require(raw['timestep'][i] == timestep and raw['direction'][i] == direction
                      and raw['native_time'][i] == timestep * c.MARKET['time_delta']
                      and raw['observation_sha256'][i] == c.array_hash(obs[i]), 'Broken pre-action trajectory provenance.')
            x[i] = history.observe(obs[i])
    return Rows(x, (raw['direction'] == 'buy').astype(int), raw['seed'],
                raw['episode_id'], raw['policy_source'], raw['timestep'])


def training_weights(rows, mask, source_names):
    """Equal mass per regime/source, then per seed in that cell and per valid step."""
    labels, sources, episodes, seeds = rows.y[mask], rows.source[mask], rows.episode_id[mask], rows.seed[mask]
    cells = {(y, s): set() for y in (0, 1) for s in source_names}
    steps = Counter(episodes)
    for y, source, episode in zip(labels, sources, episodes):
        cells[y, source].add(episode)
    c.require(all(cells.values()), 'Both regimes and all four sources are required in fitting seeds.')
    mass = len(set(seeds)) / len(cells)
    return np.array([mass / (len(cells[y, source]) * steps[episode])
                     for y, source, episode in zip(labels, sources, episodes)], dtype=float)


def fit_classifier(rows, mask, source_names):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    x = rows.x[mask]
    weights = training_weights(rows, mask, source_names)
    mean = np.average(x, weights=weights, axis=0)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, weights=weights, axis=0)), c.FLOOR)
    estimator = LogisticRegression(**MODEL_SETTINGS)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        estimator.fit((x - mean) / scale, rows.y[mask], sample_weight=weights)
    c.require(estimator.classes_.tolist() == [0, 1], 'Classifier BUY/SELL orientation changed.')
    return TemporalClassifier(tuple(mean.tolist()), tuple(scale.tolist()), tuple(estimator.coef_[0].tolist()),
                              float(estimator.intercept_[0]))


def cross_validate(rows, n_folds, source_names):
    from sklearn.model_selection import StratifiedKFold

    seeds, first = np.unique(rows.seed, return_index=True)
    y = rows.y[first]
    c.require(set(y) == {0, 1} and np.bincount(y).min() >= n_folds,
              'Insufficient unique seeds per regime for stratified cross-validation.')
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=c.CV_SEED)
    predictions = np.full(len(rows.y), np.nan)
    records = []
    for fold, (fit_idx, held_idx) in enumerate(splitter.split(seeds, y)):
        fit_seeds, held_seeds = seeds[fit_idx], seeds[held_idx]
        train_mask = np.isin(rows.seed, fit_seeds)
        held_mask = np.isin(rows.seed, held_seeds)
        c.require(not (train_mask & held_mask).any() and np.isnan(predictions[held_mask]).all(), 'Seed leakage in CV.')
        model = fit_classifier(rows, train_mask, source_names)
        predictions[held_mask] = model.probability(rows.x[held_mask])
        records.append(dict(fold=fold, fitting_seeds=fit_seeds.tolist(), held_out_seeds=held_seeds.tolist(),
                            normalizer=dict(mean=model.mean, scale=model.scale)))
    c.require(np.isfinite(predictions).all(), 'Missing out-of-fold predictions.')
    return predictions, records


def classifier_metrics(rows, probabilities):
    from sklearn.metrics import roc_auc_score

    probabilities = np.asarray(probabilities, dtype=float)
    c.require(probabilities.shape == rows.y.shape and np.isfinite(probabilities).all()
              and ((0 <= probabilities) & (probabilities <= 1)).all(), 'Invalid classifier probabilities.')

    def metrics(mask):
        y, p, episode = rows.y[mask], probabilities[mask], rows.episode_id[mask]
        if not len(y):
            return dict(samples=0)
        counts = Counter(episode)
        w = np.array([1. / counts[e] for e in episode])
        is_buy, predicted_buy = y == 1, p >= .5
        a_on_buy, f_on_sell = is_buy & (p <= .20), ~is_buy & (p >= .60)
        bins = np.minimum((p * 10).astype(int), 9)
        calibration = []
        for index in range(10):
            in_bin = bins == index
            if in_bin.any():
                calibration.append(dict(lower=index / 10, upper=(index + 1) / 10, samples=int(in_bin.sum()),
                    weight_share=float(w[in_bin].sum() / w.sum()),
                    mean_probability=float(np.average(p[in_bin], weights=w[in_bin])),
                    buy_frequency=float(np.average(y[in_bin], weights=w[in_bin]))))

        def conditional(values, subset):
            return float(np.average(values[subset], weights=w[subset])) if subset.any() else None

        return dict(samples=len(y), episodes=len(counts), distinct_seeds=len(set(rows.seed[mask])),
            buy_samples=int(is_buy.sum()), sell_samples=int((~is_buy).sum()),
            accuracy=float(np.average(predicted_buy == is_buy, weights=w)),
            roc_auc=float(roc_auc_score(y, p, sample_weight=w)) if set(y) == {0, 1} else None,
            brier_score=float(np.average((p - y) ** 2, weights=w)),
            buy_recall=conditional(predicted_buy, is_buy), sell_recall=conditional(~predicted_buy, ~is_buy),
            wrong_specialist_rate=float(np.average(a_on_buy | f_on_sell, weights=w)),
            A_on_BUY=conditional(a_on_buy, is_buy), F_on_SELL=conditional(f_on_sell, ~is_buy),
            A_on_BUY_count=int(a_on_buy.sum()), F_on_SELL_count=int(f_on_sell.sum()),
            calibration=dict(bins=calibration, ece=sum(b['weight_share'] * abs(b['mean_probability'] - b['buy_frequency'])
                                                      for b in calibration)))

    return dict(weighting='Equal weight per observed episode within each reported slice. Natural regime frequencies.',
        all=metrics(np.ones(len(rows.y), dtype=bool)), t0=metrics(rows.timestep == 0), later=metrics(rows.timestep > 0),
        by_timestep={str(t): metrics(rows.timestep == t) for t in range(N_DECISIONS)})
