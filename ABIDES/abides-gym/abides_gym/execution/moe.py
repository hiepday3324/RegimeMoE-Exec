"""Inference-only Logistic-Normal experts and Report2's product symbolic router.

No optimiser or simulator step is called here. A convex mixture of sampled
allocations is not asserted to have a Logistic-Normal density.
"""
from collections import deque
import numpy as np
from .allocation import validate_simplex
from .distributions import logistic_transform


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


class SymbolicRouter:
    """F/G/A order; signals are imbalance, signed trade flow, midprice drift.

    Thresholds use native signal units (drift is in native price units).
    Default thresholds/temperature are demo choices, not tuned parameters.
    """
    def __init__(self, thresholds=(0., 0., 0.), temperature=1.):
        self.thresholds = np.asarray(thresholds, dtype=float)
        self.temperature = float(temperature)
        if self.thresholds.shape != (3,) or not np.all(np.isfinite(self.thresholds)) or np.any(self.thresholds < 0):
            raise ValueError('three finite nonnegative thresholds required')
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('temperature must be positive')

    def weights(self, signals):
        if signals is None:
            return np.array([0., 1., 0.])
        z = np.asarray(signals, dtype=float)
        if z.shape != (3,) or not np.all(np.isfinite(z)):
            raise ValueError('three finite router signals required')
        sigmoid = lambda x: np.exp(-np.logaddexp(0., -x))
        favorable = np.prod(sigmoid((z - self.thresholds) / self.temperature))
        adverse = np.prod(sigmoid((-z - self.thresholds) / self.temperature))
        scores = np.array([favorable, 1. - max(favorable, adverse), adverse])
        return scores / scores.sum()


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

    def observe(self, agent):
        now = int(agent.current_time)
        if self.last_time == now:
            return self.cached
        if self.last_time is not None and now < self.last_time:
            raise ValueError('reset signals between episodes')
        self.last_time, self.cached = now, None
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
        buy, sell = float(flow['bid_volume']), float(flow['ask_volume'])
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
        weights = self.router.weights(signals)
        actions = np.stack([validate_simplex(e.act(observation, rng), self.action_dim)
                            for e, rng in zip(self.experts, self.rngs)])
        action = validate_simplex(weights @ actions, self.action_dim)
        return action, {'router_weights': weights.tolist(), 'expert_actions': actions.tolist(),
                        'signals': None if signals is None else np.asarray(signals).tolist(),
                        'generalist_fallback': signals is None}


def demo_experts(action_dim):
    """Three independent untrained heads; biases only exercise integration."""
    means = np.zeros((3, action_dim - 1))
    means[0, 0], means[2, 0] = 1., -1.
    return [LogisticNormalPolicy(mean) for mean in means]
