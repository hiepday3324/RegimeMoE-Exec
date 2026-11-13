"""Causal Temporal20 features, frozen execution, and native Strategic20 rollouts."""
from __future__ import annotations

from collections import deque
import math
import os
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

from experiments.stationary import evaluate_strategic_router_phase4b as trace20
from regimemoe.routing.static import strategic_router_phase4b as c
from regimemoe.routing.r1 import strategic_router_r1_common as native
from regimemoe.routing.r1.strategic_router_r1_signals import extract_r1_total
from regimemoe.routing.temporal import temporal_router60 as phase1
from regimemoe.training.legacy.train_regime_moe_market_v6 import CpuMarketPool


MARKET = c.MARKET
N_DECISIONS = MARKET['terminal_time'] // MARKET['time_delta']
EXPERTS = {'G20': 'G', 'F20': 'F', 'A20': 'A'}
STATIC, HYBRID = 'Static-Old20', 'Hybrid-Temporal20'
SOURCES = (*EXPERTS, STATIC)
POLICIES = (*SOURCES, HYBRID)
CONFIRMATIONS = 2
FEATURE_NAMES = phase1.FEATURE_NAMES
MODEL_SETTINGS = dict(phase1.MODEL_SETTINGS)
CV_SEED = MODEL_SETTINGS['random_state']
FLOOR = 1e-6
TemporalClassifier = phase1.TemporalClassifier
native_prefix = phase1.native_prefix  # trajectory comparison, independent of market shape


def feature_schema():
    return dict(market=MARKET, dtype='float32', feature_names=FEATURE_NAMES,
        first_four_indices=[63, 66, 5, 3], first_four_multipliers=[1., 10., 1., 10.],
        observation_layout='16 base/depth + 7 order allocation + 20 levels + 20 queues + 4 final features',
        sources=['simulation/agents.py:1063-1097,1173-1180,1198-1233', 'simulation/market_gym.py:192-282',
                 'strategic_router_r1_signals.py:extract_r1_total'],
        mof='Native requested market volume including own orders, inclusive processed logs [t-15,t].',
        obi='Native five-level imbalance before depth normalization, including own resting orders.',
        short_drift='Native bisect_left(t-15) log-window midpoint change in price units.',
        cumulative='Native reset midpoint after warm-up. Raw change is zero at t=0.',
        rolling=dict(max_observations=3, includes_current=True, episode_local=True, std_ddof=0),
        timing='Use only native returned pre-action observations, without terminal padding.',
        private_direction='Offline binary training target and evaluation stratification only.')


class CausalHistory:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.timestep = 0

    def observe(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        c.require(x.shape == (MARKET['observation_dim'],) and self.timestep < N_DECISIONS
                  and x[0] == np.float32(self.timestep / N_DECISIONS)
                  and 0 < x[1] <= 1 and abs(x[5]) <= 1.000001, 'Invalid or out-of-order Strategic20 decision observation.')
        mof, drift, cumulative = extract_r1_total(x)
        c.require(abs(mof) <= 1.000001, 'Invalid native MOF.')
        self.recent.append((float(mof), float(drift)))
        self.timestep += 1
        window = np.asarray(self.recent, dtype=float)
        return np.array([mof, drift, x[5], cumulative, window[:, 0].mean(),
                         window[:, 0].std(ddof=0), window[:, 1].std(ddof=0)], dtype=float)


def pack_observations(episodes):
    rows = [row for episode in episodes for row in episode['steps']]
    keys = dict(seed='seed', episode_id='episode_id', policy_source='policy', timestep='timestep',
                direction='native_direction', native_time='time_before', observation='observation',
                observation_sha256='observation_before_sha256')
    return {key: np.asarray([row[field] for row in rows]) for key, field in keys.items()}


def prepare_dataset(raw, seeds):
    c.require(set(raw) == set(phase1.RAW_FIELDS), 'Unexpected Temporal20 data fields.')
    obs = raw['observation']
    n = len(raw['seed'])
    c.require(n > 0 and obs.shape == (n, MARKET['observation_dim']) and obs.dtype == np.float32 and np.isfinite(obs).all()
              and all(raw[k].shape == (n,) for k in raw if k != 'observation')
              and raw['seed'].dtype.kind in 'iu' and raw['timestep'].dtype.kind in 'iu'
              and set(raw['direction']) <= {'buy', 'sell'} and set(raw['policy_source']) == set(SOURCES)
              and set(raw['seed']) == set(seeds) and len(seeds) == len(set(seeds)), 'Invalid Temporal20 split or observation data.')
    episodes, initial = {}, {}
    for i, (seed, policy, eid) in enumerate(zip(raw['seed'], raw['policy_source'], raw['episode_id'])):
        c.require(eid == f'{policy}:{seed}', 'Invalid Temporal20 episode ID.')
        episodes.setdefault((seed, policy), []).append(i)
    c.require(set(episodes) == {(seed, policy) for seed in seeds for policy in SOURCES}, 'Incomplete seed-policy training trajectories.')
    x = np.empty((n, len(FEATURE_NAMES)), dtype=float)
    for (seed, _), indices in episodes.items():
        indices.sort(key=lambda i: raw['timestep'][i])
        first = indices[0]
        direction = raw['direction'][first]
        reset = (direction, raw['observation_sha256'][first])
        c.require(initial.setdefault(seed, reset) == reset, 'Mismatched training reset for the same seed.')
        history = CausalHistory()
        for step, i in enumerate(indices):
            c.require(raw['timestep'][i] == step and raw['direction'][i] == direction
                      and raw['native_time'][i] == step * MARKET['time_delta']
                      and raw['observation_sha256'][i] == c.array_hash(obs[i]), 'Broken Temporal20 pre-action history.')
            x[i] = history.observe(obs[i])
    return phase1.Rows(x, (raw['direction'] == 'buy').astype(int), raw['seed'],
                       raw['episode_id'], raw['policy_source'], raw['timestep'])


# Share the Phase 1 statistical kernels, with a private set of source labels
# and fit constants. These functions receive feature rows, never a 60-lot environment.
_stats = dict(phase1.fit_classifier.__globals__, SOURCES=SOURCES, N_DECISIONS=N_DECISIONS,
              MODEL_SETTINGS=MODEL_SETTINGS, c=SimpleNamespace(require=c.require, FLOOR=FLOOR, CV_SEED=CV_SEED))
for _name in ('training_weights', 'fit_classifier', 'cross_validate', 'classifier_metrics'):
    _function = getattr(phase1, _name)
    _stats[_name] = FunctionType(_function.__code__, _stats, _name, _function.__defaults__, _function.__closure__)
training_weights = _stats['training_weights']
fit_classifier = _stats['fit_classifier']
cross_validate = _stats['cross_validate']
classifier_metrics = _stats['classifier_metrics']


class EpisodeRoute:
    def __init__(self, policy, old=None, model=None):
        c.require(policy in POLICIES and (policy in EXPERTS or old is not None)
                  and (policy != HYBRID or model is not None), 'Missing frozen router input or unknown policy.')
        self.policy = policy
        self.session = c.SelectorSession(old) if policy not in EXPERTS else None
        self.history = CausalHistory() if policy == HYBRID else None
        self.model = model
        self.selected = EXPERTS.get(policy)
        self.challenger = None
        self.streak = 0

    def decide(self, observation):
        suggested, probability, features, source, routing_probability = None, None, None, None, None
        if self.session is not None:
            if self.session.choice is None:
                choice = self.session.begin(observation)
                suggested, probability, features, source = choice.expert, choice.probability_buy, list(choice.raw), STATIC
                self.selected = choice.expert
                if self.history is not None:
                    self.history.observe(observation)
            elif self.history is not None:
                x = self.history.observe(observation)
                probability = float(self.model.probability(x))
                suggested, features, source = c.choose_probability(probability), x.tolist(), 'Temporal20'
                if suggested == self.selected:
                    self.challenger, self.streak = None, 0
                else:
                    self.streak = self.streak + 1 if suggested == self.challenger else 1
                    self.challenger = suggested
                    if self.streak == CONFIRMATIONS:
                        self.selected, self.challenger, self.streak = suggested, None, 0
            routing_probability = self.session.choice.probability_buy if self.policy == STATIC else probability
        return dict(selected_expert=self.selected, classifier_expert=suggested, probability_buy=probability,
                    routing_probability_buy=routing_probability, features=features, classifier_source=source,
                    pending_expert=self.challenger, pending_count=self.streak)

    def action(self, observation, pure_expert_action):
        if self.policy == STATIC:
            return self.session.action(observation, pure_expert_action)
        return pure_expert_action(self.selected, observation)


class FrozenExperts20:
    def __init__(self, device):
        c.require(device == 'cuda' and torch.cuda.is_available(), 'The requested deterministic CUDA runtime is unavailable.')
        c.require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Use the Phase4B cuBLAS workspace configuration.')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.inputs = native.load_experts(device)
        self.device = device
        self.identity = native.PINS
        for model in self.inputs.experts.values():
            c.require(not any(any(x in type(m).__name__ for x in ('RNN', 'LSTM', 'GRU', 'Dropout', 'BatchNorm'))
                              for m in model.modules()), 'Stateful expert requires an equivalence protocol.')

    def action(self, expert, observation):
        x = torch.as_tensor(np.array(observation, copy=True), dtype=torch.float32, device=self.device)[None, :]
        c.require(x.shape == (1, 67), 'Use exactly the original Phase4B batch-one expert path.')
        with torch.inference_mode():
            value = self.inputs.experts[c.EXPERT_KEYS[expert]].sample(x, True)[0]
        a = value.detach().cpu().numpy()[0].copy()
        c.require(a.shape == (7,) and np.isfinite(a).all() and (a >= 0).all() and abs(float(a.sum()) - 1) < 1e-6,
                  'Invalid native allocation action.')
        return a

    def guard(self):
        native.guard_experts(self.inputs)
        for name, model in self.inputs.experts.items():
            c.require(all(p.grad is None for p in model.parameters())
                      and c.sha(c.ROOT / self.identity[name]['path']) == self.identity[name]['file_sha256'],
                      'Frozen expert file or gradient changed.')
        return {key: native.state_hash(model) for key, model in self.inputs.experts.items()}

    def rng_identity(self):
        return native.training.old.tree_hash(native.training.old.capture_rng())


class NativePool20:
    """Normalize the existing V6 and Phase4B native worker envelopes."""
    def __init__(self, workers, *, traced=False):
        self.traced = traced
        self.pool = trace20.NativeTracePool(workers) if traced else CpuMarketPool(
            c.ROOT, MARKET['num_lots'], workers, backend_module='regimemoe.routing.r1.strategic_router_r1_common', allowed_market='strategic')

    def close(self):
        self.pool.close()

    def exchange(self, command, entries):
        rows = self.pool.exchange(command, entries)
        c.require(len(rows) == len(entries) and {r[0] for r in rows} == {r[0] for r in entries}, 'Incomplete native worker exchange.')
        if self.traced:
            return rows
        if command == 'start':
            return [(slot, obs, trace20.canonical_native_info(info, info['strategic_direction']), None)
                    for slot, obs, _, info in rows]
        return [(slot, obs, reward, done, trace20.canonical_native_info(info, info['strategic_direction']), None)
                for slot, obs, reward, done, _, info in rows]


def rollout_batch(pool, provider, seeds, policy, old, model=None, *, capture=False):
    c.require(seeds and len(set(seeds)) == len(seeds), 'Duplicate or empty native seed batch.')
    current, episodes, routes = {}, {}, {}
    jobs = [(slot, 'strategic', seed, None) for slot, seed in enumerate(seeds)]
    for slot, obs, info, snapshot in pool.exchange('start', jobs):
        c.require(obs.shape == (67,) and obs.dtype == np.float32 and np.isfinite(obs).all()
                  and info['time'] == info['reward'] == 0 and info['volume'] == MARKET['num_lots']
                  and type(info['native_direction']) is str and info['native_direction'] in ('buy', 'sell'), 'Invalid native Strategic20 reset.')
        seed = seeds[slot]
        current[slot] = obs, info
        episodes[slot] = dict(seed=seed, episode_id=f'{policy}:{seed}', policy=policy,
                              native_direction=info['native_direction'], steps=[])
        if snapshot is not None:
            episodes[slot]['native_reset_sha256'] = c.fingerprint(snapshot)
        routes[slot] = EpisodeRoute(policy, old, model)
    for timestep in range(N_DECISIONS):
        if not current:
            break
        rng = provider.rng_identity()
        actions = []
        for slot, (obs, info) in sorted(current.items()):
            obs_hash = c.array_hash(obs)
            route = routes[slot].decide(obs)
            action = routes[slot].action(obs, provider.action)
            c.require(c.array_hash(obs) == obs_hash and info['time'] == timestep * MARKET['time_delta'],
                      'Inference mutated native observation or changed decision timing.')
            episode = episodes[slot]
            steps = episode['steps']
            expert, direction = route['selected_expert'], episode['native_direction']
            previous = steps[-1]['selected_expert'] if steps else None
            switched = previous is not None and expert != previous
            if steps:
                c.require(obs_hash == steps[-1]['observation_after_sha256']
                          and info['volume'] == steps[-1]['inventory_after'], 'Discontinuous native state.')
            row = dict(seed=episode['seed'], episode_id=episode['episode_id'], policy=policy, timestep=timestep,
                native_direction=direction, time_before=info['time'], inventory_before=info['volume'],
                observation_before_sha256=obs_hash, action=action.tolist(), switched=switched,
                switch_transition=f'{previous}->{expert}' if switched else None,
                specialist_error=(expert, direction) in (('A', 'buy'), ('F', 'sell')), **route)
            if capture:
                row['observation'] = obs.copy()
            steps.append(row)
            actions.append((slot, action))
        c.require(provider.rng_identity() == rng, 'Routing or deterministic expert inference consumed RNG.')
        next_current = {}
        for slot, obs, reward, done, info, snapshot in pool.exchange('step', actions):
            episode, before = episodes[slot], current[slot][1]
            c.require(obs.shape == (67,) and obs.dtype == np.float32 and np.isfinite(obs).all()
                      and math.isfinite(reward) and info['native_direction'] == episode['native_direction']
                      and 0 <= info['volume'] <= before['volume']
                      and before['time'] <= info['time'] <= min(before['time'] + MARKET['time_delta'], MARKET['terminal_time'])
                      and abs(before['reward'] + reward - info['reward']) < 1e-8, 'Invalid native Strategic20 transition.')
            steps = episode['steps']
            steps[-1].update(time_after=info['time'], inventory_after=info['volume'], observation_after_sha256=c.array_hash(obs),
                             step_reward=reward, cumulative_reward=info['reward'], done=done)
            if snapshot is not None:
                steps[-1].update(native_snapshot_sha256=c.fingerprint(snapshot), native_rng_sha256=snapshot['rng_sha256'])
            if done:
                c.require(info['volume'] == 0 and 0 <= info['passive_fill_rate'] <= 1, 'Native terminal inventory/fill mismatch.')
                episode.update(reward=info['reward'], completion_time=info['time'], remaining_inventory=info['volume'],
                    passive_fill_share=info['passive_fill_rate'], completed_before_horizon=info['time'] < MARKET['terminal_time'],
                    decisions=len(steps), expert_switches=sum(r['switched'] for r in steps),
                    specialist_errors=sum(r['specialist_error'] for r in steps))
            else:
                next_current[slot] = obs, info
        current = next_current
    c.require(not current and all('reward' in e for e in episodes.values()), 'Incomplete native Strategic20 episode.')
    return [episodes[slot] for slot in range(len(seeds))]


def matched_episodes(episodes, seeds, policies):
    groups = {seed: {} for seed in seeds}
    c.require(len(groups) == len(seeds), 'Duplicate matched seed.')
    for e in episodes:
        seed, policy = e['seed'], e['policy']
        c.require(seed in groups and policy in policies and policy not in groups[seed], 'Duplicate or unexpected native episode.')
        c.require(e['remaining_inventory'] == 0 and math.isfinite(e['reward'])
                  and 0 < len(e['steps']) == e['decisions'] <= N_DECISIONS and e['steps'][-1]['done'] is True
                  and e['steps'][-1]['cumulative_reward'] == e['reward'], 'Invalid completed native episode.')
        groups[seed][policy] = e
    for seed, group in groups.items():
        resets = {(e['native_direction'], e['steps'][0]['observation_before_sha256'], e.get('native_reset_sha256')) for e in group.values()}
        c.require(set(group) == set(policies) and len(resets) == 1, f'Unmatched coverage or seeded native initialization at {seed}.')
        if STATIC in group and HYBRID in group:
            a, b = group[STATIC]['steps'][0], group[HYBRID]['steps'][0]
            c.require(all(a[k] == b[k] for k in ('probability_buy', 'routing_probability_buy', 'selected_expert',
                          'classifier_expert', 'action', 'features', 'classifier_source'))
                      and b['pending_count'] == 0 and b['pending_expert'] is None, f'Static/Hybrid t=0 mismatch at {seed}.')
    return groups
