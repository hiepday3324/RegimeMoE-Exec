"""Causal features, weighted logistic regression, and native Strategic60 rollouts."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
import warnings

import numpy as np

from experiments.ablations import evaluate_strategic60_selector_ablation as old
from regimemoe.routing.static import strategic60_selector_common as c


SOURCES = ('G60', 'F60', 'A60', 'Static-Old')
POLICIES = ('Always-G', 'Static-Old', 'Stepwise-Old', 'Static-Temporal',
            'Dynamic-Temporal', 'Dynamic-Temporal-Hysteresis')
TEMPORAL_POLICIES = POLICIES[3:]
PURE_EXPERTS = {'G60': 'G', 'F60': 'F', 'A60': 'A', 'Always-G': 'G'}
HYSTERESIS_CANDIDATES = (2, 3)
FEATURE_NAMES = ('mof', 'short_mid_drift', 'obi', 'cumulative_mid_change',
                 'mof_mean_last3', 'mof_std_last3', 'short_mid_drift_std_last3')
N_DECISIONS = c.MARKET['terminal_time'] // c.MARKET['time_delta']
MODEL_SETTINGS = dict(penalty='l2', C=1., solver='lbfgs', max_iter=2000, tol=1e-10,
                      fit_intercept=True, class_weight=None, random_state=c.CV_SEED)
RAW_FIELDS = ('seed', 'episode_id', 'policy_source', 'timestep', 'direction', 'native_time',
              'observation', 'observation_sha256')


def feature_schema():
    return dict(observation_shape=[147], dtype='float32', market=c.MARKET,
        features=[
            dict(name='mof', index=143, scale=1, unit='imbalance',
                 market_input='Native requested market-order flow in [t-15,t], including own orders. A live trade tape may not expose this quantity.'),
            dict(name='short_mid_drift', index=146, scale=10, unit='native price',
                 market_input='Public book midpoint change using the native 15s log window. Previous executions can move the quotes.'),
            dict(name='obi', index=5, scale=1, unit='imbalance',
                 market_input='Public five-level bid/ask depth imbalance before depth normalization. Own resting orders and fills can change the book.'),
            dict(name='cumulative_mid_change', index=3, scale=10, unit='native price',
                 market_input='Public book midpoint relative to its reset-time value. Own actions can move the quotes. Zero at t=0.'),
            dict(name='mof_mean_last3', source='mof', statistic='mean'),
            dict(name='mof_std_last3', source='mof', statistic='population_std'),
            dict(name='short_mid_drift_std_last3', source='short_mid_drift', statistic='population_std')],
        window=dict(max_observations=3, includes_current=True, episode_local=True,
                    startup='Use available observations. At t=0 both standard deviations are zero.',
                    execution_influence='Rolling features inherit the influence of execution on their source signals.'),
        timing='One returned native pre-action observation per decision. No terminal observations.',
        excluded=['private StrategicAgent direction at inference', 'time and inventory as predictors',
                  'own order allocation/queue fields as predictors', 'future observations', 'rewards'],
        native_sources=['simulation/agents.py:1056-1235', 'simulation/market_gym.py:192-282',
                        'config/config.py:93'])


class CausalHistory:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.timestep = 0

    def observe(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        c.require(x.shape == (147,), 'Expected one native Strategic60 observation.')
        mof, drift, cumulative = c.extract_features(x, initial=self.timestep == 0)
        c.require(self.timestep < N_DECISIONS and x[0] == np.float32(self.timestep / N_DECISIONS)
                  and 0 < x[1] <= 1 and abs(x[5]) <= 1.000001, 'Invalid or out-of-order pre-action observation.')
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


def prepare_dataset(raw, expected_seeds):
    c.require(set(raw) == set(RAW_FIELDS), 'Raw observation fields changed.')
    n = len(raw['seed'])
    obs = raw['observation']
    c.require(n > 0 and obs.shape == (n, 147) and obs.dtype == np.float32 and np.isfinite(obs).all()
              and all(raw[k].shape == (n,) for k in RAW_FIELDS if k != 'observation')
              and raw['seed'].dtype.kind in 'iu' and raw['timestep'].dtype.kind in 'iu'
              and set(raw['direction']) <= {'buy', 'sell'} and set(raw['policy_source']) == set(SOURCES)
              and set(raw['seed']) == set(expected_seeds), 'Invalid raw data or seed split.')
    episodes = {}
    for i, (seed, source, eid) in enumerate(zip(raw['seed'], raw['policy_source'], raw['episode_id'])):
        c.require(eid == f'{source}:{seed}', 'Invalid episode ID.')
        episodes.setdefault((seed, source), []).append(i)
    c.require(len(episodes) == len(expected_seeds) * len(SOURCES), 'Missing seed-policy trajectories.')
    initial = {}
    x = np.empty((n, len(FEATURE_NAMES)), dtype=float)
    for (seed, source), indices in episodes.items():
        indices.sort(key=lambda i: raw['timestep'][i])
        first = indices[0]
        direction = raw['direction'][first]
        initial_state = (direction, raw['observation_sha256'][first])
        c.require(initial.setdefault(seed, initial_state) == initial_state, 'Unmatched reset direction or observation.')
        history = CausalHistory()
        for timestep, i in enumerate(indices):
            c.require(raw['timestep'][i] == timestep and raw['direction'][i] == direction
                      and raw['native_time'][i] == timestep * c.MARKET['time_delta']
                      and raw['observation_sha256'][i] == c.array_hash(obs[i]), 'Broken pre-action trajectory provenance.')
            x[i] = history.observe(obs[i])
    return Rows(x, (raw['direction'] == 'buy').astype(int), raw['seed'],
                raw['episode_id'], raw['policy_source'], raw['timestep'])


def training_weights(rows, mask):
    """Equal mass per regime/source, then per seed in that cell and per valid step."""
    labels, sources, episodes, seeds = rows.y[mask], rows.source[mask], rows.episode_id[mask], rows.seed[mask]
    cells = {(y, s): set() for y in (0, 1) for s in SOURCES}
    steps = Counter(episodes)
    for y, source, episode in zip(labels, sources, episodes):
        cells[y, source].add(episode)
    c.require(all(cells.values()), 'Both regimes and all four sources are required in fitting seeds.')
    mass = len(set(seeds)) / len(cells)
    return np.array([mass / (len(cells[y, source]) * steps[episode])
                     for y, source, episode in zip(labels, sources, episodes)], dtype=float)


def fit_classifier(rows, mask):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    x = rows.x[mask]
    weights = training_weights(rows, mask)
    mean = np.average(x, weights=weights, axis=0)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, weights=weights, axis=0)), c.FLOOR)
    estimator = LogisticRegression(**MODEL_SETTINGS)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        estimator.fit((x - mean) / scale, rows.y[mask], sample_weight=weights)
    c.require(estimator.classes_.tolist() == [0, 1], 'Classifier BUY/SELL orientation changed.')
    return TemporalClassifier(tuple(mean.tolist()), tuple(scale.tolist()), tuple(estimator.coef_[0].tolist()),
                              float(estimator.intercept_[0]))


def cross_validate(rows, n_folds):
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
        model = fit_classifier(rows, train_mask)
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


class EpisodeRouter:
    def __init__(self, policy, frozen_old=None, temporal=None, confirmations=None):
        c.require(policy in set(SOURCES) | set(POLICIES), 'Unknown router policy.')
        self.policy = policy
        self.old = frozen_old
        self.temporal = temporal
        self.confirmations = confirmations
        self.history = CausalHistory() if policy in TEMPORAL_POLICIES else None
        self.selected = None
        self.initial_probability = None
        self.challenger = None
        self.streak = 0
        if policy == 'Dynamic-Temporal-Hysteresis':
            c.require(confirmations in HYSTERESIS_CANDIDATES, 'Hysteresis was not frozen on development.')

    def decide(self, observation):
        if self.policy in PURE_EXPERTS:
            return dict(selected_expert=PURE_EXPERTS[self.policy], classifier_expert=None,
                        probability_buy=None, routing_probability_buy=None, features=None)
        if self.history is None:
            probability, suggested, features, _ = old.score_observation(self.old, observation)
            if self.selected is None:
                initial = self.old.decide(observation)
                c.require((probability, suggested) == (initial.probability_buy, initial.expert), 'Static-Old reset disagrees.')
        else:
            x = self.history.observe(observation)
            probability = float(self.temporal.probability(x))
            suggested, features = c.choose_probability(probability), x.tolist()
        if self.selected is None:
            self.selected, self.initial_probability = suggested, probability
        elif self.policy in ('Stepwise-Old', 'Dynamic-Temporal'):
            self.selected = suggested
        elif self.policy == 'Dynamic-Temporal-Hysteresis':
            if suggested == self.selected:
                self.challenger, self.streak = None, 0
            else:
                self.streak = self.streak + 1 if self.challenger == suggested else 1
                self.challenger = suggested
                if self.streak == self.confirmations:
                    self.selected, self.challenger, self.streak = suggested, None, 0
        routing_p = self.initial_probability if self.policy in ('Static-Old', 'Static-Temporal') else probability
        return dict(selected_expert=self.selected, classifier_expert=suggested, probability_buy=probability,
                    routing_probability_buy=routing_p, features=features)


def rollout_batch(pool, provider, seeds, policy, *, frozen_old=None, temporal=None, confirmations=None,
                  capture_observations=False, probe_native=False):
    c.require(seeds and len(set(seeds)) == len(seeds), 'Invalid rollout seeds.')
    exchange = lambda command, entries: old.native_exchange(pool, command, entries)
    jobs = [(slot, 'strategic', seed, None) for slot, seed in enumerate(seeds)]
    current, episodes, routers = {}, {}, {}
    for slot, obs, info, _, evidence in exchange('start', jobs):
        direction = info['native_direction']
        c.require(type(direction) is str and direction in ('buy', 'sell') and info['time'] == 0 and info['volume'] == 60
                  and info['reward'] == 0 and evidence['native_feature_match'] is True, 'Invalid natural Strategic60 reset.')
        current[slot] = obs, info
        episodes[slot] = dict(seed=seeds[slot], episode_id=f'{policy}:{seeds[slot]}', policy=policy,
                              native_direction=direction, steps=[])
        routers[slot] = EpisodeRouter(policy, frozen_old, temporal, confirmations)

    for timestep in range(N_DECISIONS):
        if not current:
            break
        entries = [(slot,) for slot in sorted(current)]
        native_before = dict(exchange('probe', entries)) if probe_native else {}
        rng_before = c.decision_rng_identity(provider)
        actions = []
        for slot, in entries:
            obs, info = current[slot]
            episode = episodes[slot]
            obs_sha = c.array_hash(obs)
            route = routers[slot].decide(obs)
            expert = route['selected_expert']
            action = provider.action(expert, obs)
            c.require(c.array_hash(obs) == obs_sha, 'Routing or inference mutated the observation.')
            previous = episode['steps'][-1] if episode['steps'] else None
            c.require(info['time'] == timestep * c.MARKET['time_delta']
                      and (previous is None or (info['volume'], obs_sha) ==
                           (previous['inventory_after'], previous['observation_after_sha256'])), 'Broken native state continuity.')
            switched = previous is not None and previous['selected_expert'] != expert
            direction = episode['native_direction']
            row = dict(seed=episode['seed'], episode_id=episode['episode_id'], policy=policy, timestep=timestep,
                time_before=info['time'], inventory_before=info['volume'], observation_before_sha256=obs_sha,
                native_direction=direction, action=action.tolist(), switched=switched,
                switch_transition=f'{previous["selected_expert"]}->{expert}' if switched else None,
                specialist_error=(expert, direction) in (('A', 'buy'), ('F', 'sell')), **route)
            if capture_observations:
                row['observation'] = obs.copy()
            episode['steps'].append(row)
            actions.append((slot, action))
        c.require(c.decision_rng_identity(provider) == rng_before, 'Routing or inference consumed RNG.')
        if probe_native:
            for slot, snapshot in exchange('probe', entries):
                difference = c.first_difference(native_before[slot], snapshot)
                c.require(difference is None, f'Native state/RNG changed during routing at {seeds[slot]}/{policy}/{timestep}: {difference}')
                episodes[slot]['steps'][-1]['native_rng_probe_sha256'] = snapshot['rng_sha256']

        next_current = {}
        # A live native slot receives only its action, including after an expert switch.
        for slot, obs, reward, done, info, _, evidence in exchange('step', actions):
            episode, before = episodes[slot], current[slot][1]
            c.require(evidence['native_feature_match'] is True and info['native_direction'] == episode['native_direction']
                      and 0 <= info['volume'] <= before['volume'] and math.isfinite(reward)
                      and before['time'] <= info['time'] <= min(before['time'] + c.MARKET['time_delta'],
                                                                  c.MARKET['terminal_time'])
                      and abs(before['reward'] + reward - info['reward']) < 1e-8, 'Invalid native transition.')
            episode['steps'][-1].update(time_after=info['time'], inventory_after=info['volume'],
                observation_after_sha256=c.array_hash(obs), step_reward=reward, cumulative_reward=info['reward'], done=done)
            if done:
                c.require(info['volume'] == 0 and 0 <= info['passive_fill_rate'] <= 1, 'Invalid terminal inventory/fill.')
                episode.update(reward=info['reward'], completion_time=info['time'], remaining_inventory=info['volume'],
                    passive_fill_share=info['passive_fill_rate'], completed_before_horizon=info['time'] < c.MARKET['terminal_time'],
                    decisions=len(episode['steps']), expert_switches=sum(r['switched'] for r in episode['steps']),
                    specialist_errors=sum(r['specialist_error'] for r in episode['steps']))
            else:
                next_current[slot] = obs, info
        current = next_current
    c.require(not current, 'Native episode exceeded horizon.')
    return [episodes[slot] for slot in range(len(seeds))]


def matched_episodes(episodes, seeds, policies):
    groups = {seed: {} for seed in seeds}
    c.require(len(groups) == len(seeds), 'Duplicate matched seed.')
    for episode in episodes:
        group = groups[episode['seed']]
        c.require(episode['policy'] not in group, 'Duplicate native episode.')
        group[episode['policy']] = episode
    for seed, group in groups.items():
        c.require(set(group) == set(policies)
                  and len({e['native_direction'] for e in group.values()}) == 1
                  and len({e['steps'][0]['observation_before_sha256'] for e in group.values()}) == 1,
                  f'Unmatched native episode set or reset at seed {seed}.')
        for family in (TEMPORAL_POLICIES, ('Static-Old', 'Stepwise-Old')):
            initial = [group[p]['steps'][0] for p in family if p in group]
            for key in ('probability_buy', 'selected_expert', 'action'):
                c.require(not initial or all(r[key] == initial[0][key] for r in initial), f'T0 {key} mismatch at seed {seed}.')
    return list(groups.values())


def native_prefix(static, dynamic):
    """Assert exact native equivalence until the first distinct submitted action."""
    fields = ('observation_after_sha256', 'step_reward', 'inventory_after', 'time_after', 'done')
    first_expert = None
    for a, b in zip(static['steps'], dynamic['steps']):
        c.require(a['observation_before_sha256'] == b['observation_before_sha256'], 'Same-action prefix reset/state mismatch.')
        if first_expert is None and a['selected_expert'] != b['selected_expert']:
            first_expert = a['timestep']
        if a['action'] != b['action']:
            return dict(first_expert_divergence=first_expert, first_action_divergence=a['timestep'],
                        identical_prefix_transitions=a['timestep'])
        c.require(all(a[key] == b[key] for key in fields), 'Identical actions produced different native transitions.')
    c.require(len(static['steps']) == len(dynamic['steps']), 'Identical actions produced different episode lengths.')
    return dict(first_expert_divergence=first_expert, first_action_divergence=None,
                identical_prefix_transitions=len(static['steps']))


def switching_reward(episodes):
    distribution = c.helpers().distribution
    return {label: distribution([e['reward'] for e in episodes if bool(e['expert_switches']) == switched])
            for label, switched in (('with_switches', True), ('without_switches', False))}


def summarize_evaluation(groups):
    helper = c.helpers()
    primary = ('Dynamic-Temporal', 'Static-Temporal')
    pairs = [primary] + [(p, 'Always-G') for p in POLICIES[1:]] + [(p, 'Static-Old') for p in POLICIES[2:]]
    diagnostics = []
    for group in groups:
        dynamic, static = group[primary[0]], group[primary[1]]
        diagnostics.append(dict(seed=dynamic['seed'], native_direction=dynamic['native_direction'],
            dynamic_switches=dynamic['expert_switches'], dynamic_minus_static=dynamic['reward'] - static['reward'],
            **native_prefix(static, dynamic), **{f'reward_{p}': group[p]['reward'] for p in POLICIES}))
    populations = {}
    for label in ('ALL', 'BUY', 'SELL'):
        subset = [(group, row) for group, row in zip(groups, diagnostics)
                  if label == 'ALL' or row['native_direction'].upper() == label]
        result = dict(matched_seeds=len(subset), policies={}, paired={})
        populations[label] = result
        if not subset:
            continue
        rewards = np.array([[g[p]['reward'] for p in POLICIES] for g, _ in subset], dtype=float)
        bootstrap = helper.bootstrap_means(rewards, old.BOOTSTRAP_REPLICATES,
                                          c.metrics20.derived_seed(c.BOOTSTRAP_SEED, 'temporal60', label))
        for left, right in pairs:
            a, b = POLICIES.index(left), POLICIES.index(right)
            result['paired'][f'{left} minus {right}'] = helper.paired_statistics(rewards[:, a] - rewards[:, b],
                                                                                bootstrap[:, a] - bootstrap[:, b])
        for policy in POLICIES:
            episodes = [g[policy] for g, _ in subset]
            counts = Counter(r['switch_transition'] for e in episodes for r in e['steps'] if r['switched'])
            result['policies'][policy] = dict(old.policy_metrics(episodes),
                switch_transitions={f'{a}->{b}': counts[f'{a}->{b}'] for a in 'FGA' for b in 'FGA' if a != b},
                reward_by_switching=switching_reward(episodes))
        result['divergence'] = {}
        for field in ('first_expert_divergence', 'first_action_divergence'):
            values = [r[field] for _, r in subset if r[field] is not None]
            result['divergence'][field] = dict(no_divergence=len(subset) - len(values), timestep=helper.distribution(values))
        result['paired_delta_by_dynamic_switching'] = {
            name: helper.distribution([r['dynamic_minus_static'] for _, r in subset if bool(r['dynamic_switches']) == switched])
            for name, switched in (('with_switches', True), ('without_switches', False))}
    classifier_paths = {}
    for policy in TEMPORAL_POLICIES:
        steps = [step for group in groups for step in group[policy]['steps']]
        rows = Rows(np.array([r['features'] for r in steps]), np.array([int(r['native_direction'] == 'buy') for r in steps]),
                    np.array([r['seed'] for r in steps]), np.array([r['episode_id'] for r in steps]),
                    np.array([policy] * len(steps)), np.array([r['timestep'] for r in steps]))
        classifier_paths[policy] = classifier_metrics(rows, [r['probability_buy'] for r in steps])
    return dict(primary='Dynamic-Temporal minus Static-Temporal', bootstrap_replicates=old.BOOTSTRAP_REPLICATES,
        bootstrap_seed=c.BOOTSTRAP_SEED, bootstrap_unit='matched episode seed',
        quantile_levels=[0, .01, .05, .25, .5, .75, .95, .99, 1],
        switching_subgroups='Descriptive strata conditional on observed switching.',
        populations=populations, classifier_diagnostics_on_evaluation_paths=classifier_paths), diagnostics
