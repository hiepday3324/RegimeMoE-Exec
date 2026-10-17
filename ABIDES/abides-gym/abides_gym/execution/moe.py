"""Inference-only Logistic-Normal experts and RegimeMoE(1).pdf's weighted-evidence symbolic router.

No optimiser or simulator step is called here. A convex mixture of sampled
allocations is not asserted to have a Logistic-Normal density.
"""
from collections import deque
import numpy as np
from .allocation import validate_simplex
from .distributions import logistic_transform


FLOW_DEFINITION = 'aggressive_executed_volume_excluding_agent'


def observed_flow_volumes(flow):
    """Return buy/sell aggressor-executed volume and whether own flow is excluded.

    Include both MarketOrder and marketable LimitOrder executions. The RMSC
    background agents (also used by xu2025) submit limit orders, including orders
    that cross the spread. Counting only MarketOrder objects therefore discards
    their trading activity. Resting/unfilled limit quantities are never counted.

    Exclusion removes trades initiated by the subscribing agent. Strict
    MarketOrder counters remain available as diagnostics but do not define this
    signal, even when nonzero; the definition must stay fixed across episodes.
    """
    if (
        "bid_volume_excluding_agent" in flow
        and "ask_volume_excluding_agent" in flow
        and flow["bid_volume_excluding_agent"] is not None
        and flow["ask_volume_excluding_agent"] is not None
    ):
        return (
            float(flow["bid_volume_excluding_agent"]),
            float(flow["ask_volume_excluding_agent"]),
            True,
        )
    # Compatibility for old recorded fixtures/messages; same aggressive-volume
    # definition, but self-exclusion is unavailable and is reported as False.
    return float(flow["bid_volume"]), float(flow["ask_volume"]), False


class LogisticNormalPolicy:
    """Gaussian latent head; optional observation-dependent linear mean.

    Supply trained parameters here, or another expert implementing act(obs, rng).
    Default parameters are an UNTRAINED integration fixture.
    """
    def __init__(self, mean, scale=0.3, observation_weights=None):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.scale = np.broadcast_to(scale, self.mean.shape).astype(float).copy()
        if self.mean.ndim != 1 or not self.mean.size or not np.all(np.isfinite(self.mean)):
            raise ValueError('mean must be a finite nonempty vector')
        if not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError('scale must be finite and positive')
        self.weights = None if observation_weights is None else np.asarray(observation_weights, dtype=float).copy()
        if self.weights is not None and (self.weights.ndim != 2 or self.weights.shape[0] != len(self.mean) or not np.all(np.isfinite(self.weights))):
            raise ValueError('observation weights must have one row per latent dimension')
        self.action_dim = len(self.mean) + 1

    def act(self, observation, rng):
        mean = self.mean.copy()
        if self.weights is not None:
            mean += self.weights @ np.asarray(observation, dtype=float).reshape(-1)
        if not np.all(np.isfinite(mean)):
            raise ValueError('nonfinite latent mean')
        return logistic_transform(rng.normal(mean, self.scale))


class SignalNormalizer:
    """Eq. (33): frozen training-set mean/std; identity is DEMO ONLY.

    Population std (ddof=0). A constant training feature uses scale 1 to avoid
    division by zero; its training z-scores are zero. No online fitting occurs.
    """
    def __init__(self, mean=(0., 0., 0.), scale=(1., 1., 1.),
                 sample_count=0, source='demo_identity'):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.scale = np.asarray(scale, dtype=float).copy()
        if self.mean.shape != (3,) or self.scale.shape != (3,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError('normalizer needs three finite means and positive scales')
        self.sample_count, self.source = int(sample_count), str(source)
        self.mean.setflags(write=False)
        self.scale.setflags(write=False)

    @classmethod
    def from_training(cls, samples):
        x = np.asarray(samples, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.all(np.isfinite(x)):
            raise ValueError('at least two finite training signal rows required')
        std = x.std(axis=0, ddof=0)
        return cls(x.mean(axis=0), np.where(std > 0., std, 1.), len(x), 'training_only')

    def transform(self, signals):
        x = np.asarray(signals, dtype=float)
        if x.shape != (3,) or not np.all(np.isfinite(x)):
            raise ValueError('three finite raw router signals required')
        return (x - self.mean) / self.scale

    def as_dict(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(),
                    sample_count=self.sample_count, source=self.source)


class SymbolicRouter:
    """RegimeMoE(1).pdf eqs. (33), (39)-(70), not Report2 methodology.

    Nine parameters in order beta[3], theta[3], tau[3]; F/G/A expert order.
    Default normalization is explicitly uncalibrated and only for demo use.
    """
    FORMULA = 'RegimeMoE(1):weighted-evidence-v1'

    def __init__(self, thresholds=(.5, .5, .5), temperatures=(1., 1., 1.),
                 betas=(0., 0., 0.), normalizer=None):
        self.thresholds = np.asarray(thresholds, dtype=float).copy()
        self.temperatures = np.asarray(temperatures, dtype=float).copy()
        self.betas = np.asarray(betas, dtype=float).copy()
        for name, vector in [('thresholds', self.thresholds), ('temperatures', self.temperatures), ('betas', self.betas)]:
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError(name + ' must contain three finite values')
        if np.any(self.thresholds <= 0) or np.any(self.temperatures <= 0):
            raise ValueError('theta and tau must be strictly positive')
        self.normalizer = normalizer if normalizer is not None else SignalNormalizer()
        for vector in (self.thresholds, self.temperatures, self.betas):
            vector.setflags(write=False)

    @classmethod
    def from_vector(cls, parameters, normalizer):
        p = np.asarray(parameters, dtype=float)
        if p.shape != (9,):
            raise ValueError('router needs 9 parameters: beta[3], theta[3], tau[3]')
        return cls(p[3:6], p[6:9], p[:3], normalizer)

    def as_dict(self):
        return dict(thresholds=self.thresholds.tolist(), temperatures=self.temperatures.tolist(),
                    betas=self.betas.tolist(), normalizer=self.normalizer.as_dict())

    def route(self, signals):
        if signals is None:
            return np.array([0., 1., 0.]), {'normalized_signals': None, 'evidence': None}
        z = self.normalizer.transform(signals)
        alpha = np.exp(self.betas - self.betas.max())
        alpha /= alpha.sum()  # Eq. (50)
        sigmoid = lambda x: np.exp(-np.logaddexp(0., -x))
        mf = sigmoid((z - self.thresholds) / self.temperatures)
        ma = sigmoid((-z - self.thresholds) / self.temperatures)
        favorable, adverse = float(alpha @ mf), float(alpha @ ma)  # (52), (54)
        generalist = 1. - abs(favorable - adverse)  # (56)
        scores = np.array([favorable, generalist, adverse])
        weights = scores / scores.sum()  # (64)-(69)
        return weights, {'normalized_signals': z.tolist(), 'signal_importance': alpha.tolist(),
                         'favorable_membership': mf.tolist(), 'adverse_membership': ma.tolist(),
                         'evidence': scores.tolist()}

    def weights(self, signals):
        return self.route(signals)[0]


class ObservableSignals:
    """Causal decision-time drift and last received rolling-window trade flow.

    Call once before each decision. Duplicate decision timestamps are cached.
    Reset for every episode. Missing/stale volume yields generalist fallback.
    """
    def __init__(self, depth=5, drift_steps=1, max_age_ns=60_000_000_000):
        if depth < 1 or drift_steps < 1 or max_age_ns <= 0:
            raise ValueError('depth, drift_steps and max_age_ns must be positive')
        self.depth, self.drift_steps, self.max_age_ns = depth, drift_steps, max_age_ns
        self.reset()

    def reset(self):
        self.mids = deque(maxlen=self.drift_steps + 1)
        self.last_time = None
        self.cached = None
        self.flow_excludes_agent = False

    def observe(self, agent):
        now = int(agent.current_time)
        if self.last_time == now:
            return self.cached
        if self.last_time is not None and now < self.last_time:
            raise ValueError('reset signals between episodes')
        self.last_time, self.cached = now, None
        self.flow_excludes_agent = False
        book, flow = agent.parsed_mkt_data, agent.parsed_volume_data
        bids, asks = book.get('bids', []), book.get('asks', [])
        if not bids or not asks:
            self.mids.clear()
            return None
        self.mids.append((float(bids[0][0]) + float(asks[0][0])) / 2)
        if len(self.mids) <= self.drift_steps:
            return None
        for data in (book, flow):
            if 'exchange_ts' not in data or not 0 <= now - int(data['exchange_ts']) <= self.max_age_ns:
                return None
        if 'bid_volume' not in flow or 'ask_volume' not in flow:
            return None
        bid = sum(float(q) for _, q in bids[:self.depth])
        ask = sum(float(q) for _, q in asks[:self.depth])
        # OrderBook records incoming BID executions as buy_transactions.
        buy, sell, self.flow_excludes_agent = observed_flow_volumes(flow)
        if min(bid, ask, buy, sell) < 0:
            raise ValueError('negative observed volume')
        self.cached = np.array([(bid-ask)/(bid+ask+1e-12),
                                (buy-sell)/(buy+sell+1e-12),
                                self.mids[-1]-self.mids[0]])
        if not np.all(np.isfinite(self.cached)):
            raise ValueError('nonfinite observed signal')
        return self.cached


class RegimeMoEPolicy:
    def __init__(self, experts, router=None, seed=7):
        if len(experts) != 3 or len({e.action_dim for e in experts}) != 1:
            raise ValueError('three experts with the same action dimension required')
        self.experts = tuple(experts)
        self.action_dim = experts[0].action_dim
        self.router = router if router is not None else SymbolicRouter()
        self.seed(seed)

    def seed(self, seed):
        self.rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]

    def act(self, observation, signals=None):
        weights, router_details = self.router.route(signals)
        actions = np.stack([validate_simplex(e.act(observation, rng), self.action_dim)
                            for e, rng in zip(self.experts, self.rngs)])
        action = validate_simplex(weights @ actions, self.action_dim)
        return action, {**router_details, 'router_formula': self.router.FORMULA,
                        'normalization_source': self.router.normalizer.source,
                        'router_weights': weights.tolist(), 'expert_actions': actions.tolist(),
                        'signals': None if signals is None else np.asarray(signals).tolist(),
                        'generalist_fallback': signals is None}


def demo_experts(action_dim):
    """Three independent untrained heads; biases only exercise integration."""
    means = np.zeros((3, action_dim - 1))
    means[0, 0], means[2, 0] = 1., -1.
    return [LogisticNormalPolicy(mean) for mean in means]
