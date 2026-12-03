"""Strategic60 causal selector contracts, frozen experts and native evidence.

No router/BO implementation is imported. Pure classifier mathematics is reused
from Phase4A; explicitly allowlisted read-only snapshot/comparison/statistical
functions are compiled from the current Phase4B modules, without their R1/R2 loaders.
Only observations enter prediction. Native direction is a diagnostic/target.
Research collection is opt-in; --check-pipeline uses different private owners,
seeds and budgets and cannot produce research-compatible classifier artifacts.
"""
from __future__ import annotations

from regimemoe.common.paths import recorded_location, source_path, verify_recorded_files

from regimemoe.common.paths import ROOT as PROJECT_ROOT

import ast
import bisect
import copy
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import traceback
from types import SimpleNamespace

import numpy as np
from experiments.classification import analyze_strategic_router_phase4a as metrics20

ROOT = PROJECT_ROOT
SCHEMA = 'strategic60_causal_selector_v1'
FEATURES = ('total_mof', 'short_term_price_drift', 'cumulative_price_change')
MARKET = dict(market='strategic', execution_direction='sell', num_lots=60,
              terminal_time=150, time_delta=15, drop_feature=None, forced_direction=None,
              observation_dim=147, action_dim=7, hidden_dim=128)
RULE = dict(A_probability_buy_lte=.20, F_probability_buy_gte=.60, otherwise='G',
            selected_before_first_action=True, switching=False, tuned_on_strategic60=False)
FLOOR = 1e-6
CV_SEED = 20261104
BOOTSTRAP_SEED = 20261106
ROLES = ('calibration', 'development', 'secondary', 'equivalence', 'confirmation', 'future_final')
EVALUATION_ROLES = ('equivalence', 'confirmation')
SOURCE_NAMES = ('strategic60_selector_common.py', 'train_strategic60_causal_selector.py',
                'evaluate_strategic60_causal_selector.py')
METHOD_SOURCES = (
    'analyze_strategic_router_phase4a.py',
    'strategic_router_phase4b.py',
    'evaluate_strategic_router_phase4b.py',
    'analyze_strategic_router_phase4b.py',
    'strategic60_training_common.py',
)
EXPERT_PATHS = {
    'G': 'regime_market_runs/strategic60_G400_seed0/strategic_lots_60/generalist_checkpoint.pt',
    'F': 'regime_market_runs/strategic60_FA300_from_G400_seed0/favorable/best_checkpoint.pt',
    'A': 'regime_market_runs/strategic60_FA300_from_G400_seed0/adverse/best_checkpoint.pt',
}
EXPERT_SHA = dict(G='556abbce08708f6e9fe75e06828b1e6adb275d6f3ea74904dcb5a6001ac356df',
                  F='a2f0e12f9a9ce1b5280b283ec0201a9bd17ee6565665d0950e8db3ec56d42191',
                  A='cc0a523d0ec2a67e424c1147d218ffca2adcb39214699101c28f05576350886a')
SELECTED_UPDATES = dict(G=320, F=180, A=300)
CLASSIFIER_OWNER = ROOT / 'regime_market_runs/strategic60_causal_selector_classifier_v1'
CLASSIFIER_RECEIPT_SHA = 'dfaaa895066b6618bc9248424c141cdc939dff955a1cfa3f22e98bf7f4dc9a57'
EVALUATION_OWNER = ROOT / 'regime_market_runs/strategic60_causal_selector_evaluation_v1'
CHECK_CLASSIFIER_OWNER = ROOT / 'regime_market_runs/strategic60_causal_selector_classifier_check_v1'
CHECK_EVALUATION_OWNER = ROOT / 'regime_market_runs/strategic60_causal_selector_evaluation_check_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def array_hash(value):
    a = np.ascontiguousarray(value)
    return fingerprint(dict(dtype=str(a.dtype), shape=list(a.shape), bytes_sha256=hashlib.sha256(a.tobytes()).hexdigest()))


def read_json(path, sealed=False):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if sealed:
        payload = {k: v for k, v in value.items() if k != 'payload_sha256'}
        require(value.get('payload_sha256') == fingerprint(payload), 'Payload checksum mismatch: ' + str(path))
        return payload
    return value


def write_new(path, data):
    """Exclusive atomic commit; a crash leaves no authoritative partial file."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.selector60-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value, *, sealed=True, same=False):
    value = plain(value)
    require('payload_sha256' not in value, 'Do not seal an envelope twice.')
    if sealed:
        value = dict(value, payload_sha256=fingerprint(value))
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if same and Path(path).exists():
        require(Path(path).read_bytes() == data, 'Immutable artifact differs: ' + str(path))
    else:
        write_new(path, data)


def write_csv(path, rows):
    require(bool(rows), 'Empty CSV population.')
    stream = io.StringIO(newline='')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(plain(v), allow_nan=False) if isinstance(v, (dict, list, tuple, np.ndarray)) else v
                         for k, v in row.items()})
    data = stream.getvalue().encode()
    if Path(path).exists():
        require(Path(path).read_bytes() == data, 'Immutable CSV differs: ' + str(path))
    else:
        write_new(path, data)


def inside(owner, name):
    owner = Path(owner).resolve()
    require(isinstance(name, str) and bool(name), 'Missing artifact reference.')
    path = (owner / name).resolve()
    require(path != owner and path.is_relative_to(owner), 'Artifact reference escapes owner.')
    return path


@lru_cache(None)
def helpers():
    """Allowlist pure functions only: no historical models, R1, R2 or BO imports."""
    selected = {
        'evaluate_strategic_router_phase4b.py': {'canonical_native_direction', 'canonical_native_info',
            'canonical_snapshot', 'order_copy', 'native_snapshot', 'target_replica'},
        'strategic_router_phase4b.py': {'first_difference'},
        'analyze_strategic_router_phase4b.py': {'bootstrap_means', 'interval', 'distribution', 'paired_statistics'},
    }
    namespace = dict(np=np, math=math, copy=copy,
                     c=SimpleNamespace(require=require, fingerprint=fingerprint, array_hash=array_hash))
    for name, functions in selected.items():
        path = source_path(name)
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        nodes = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        require({n.name for n in nodes} == functions, 'Missing allowlisted methodology function.')
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), namespace)
    return SimpleNamespace(**{k: v for k, v in namespace.items() if callable(v)})


def first_difference(a, b, label='$'):
    return helpers().first_difference(a, b, label)


def signal_schema():
    return dict(schema=SCHEMA, market=MARKET, ordered_features=list(FEATURES),
        indices=[143, 146, 3], multipliers=[1., 10., 10.], signs=[1., 1., 1.],
        units=['native_total_requested_market_order_imbalance', 'native_price', 'native_price'],
        observation_layout='16 base/depth + 7 order allocation + 60 levels + 60 queues + 4 final features',
        mof_window='inclusive native processed logs [t-15,t]; zero for empty window; includes own market orders',
        short_drift='native bisect_left(timestamp,t-15) log window; may be nonzero at reset',
        cumulative='native reset reference after warm-up; obs[3]*10; raw C0=0; not info[drift]',
        prediction_timing='first pre-action returned observation at time0; no future/reward/private direction input',
        native_source_locations=['simulation/agents.py:1063-1097,1173-1180,1198-1233',
                                 'simulation/market_gym.py:192-209,217-282'])


def extract_features(observation, *, initial=False):
    x = np.asarray(observation)
    require(x.ndim in (1, 2) and x.shape[-1] == 147 and np.isfinite(x).all(), 'Expected finite native 147D observations.')
    if initial:
        require(np.all(x[..., 0] == 0.) and np.all(x[..., 1] == 1.) and np.all(x[..., 3] == 0.),
                'Only the first pre-action observation is a classifier input.')
    # Same float32 restoration/ordering as frozen Strategic20 Phase4B.
    raw = np.stack((x[..., 143], x[..., 146] * np.float32(10.), x[..., 3] * np.float32(10.)), axis=-1).astype(np.float32)
    require(np.all(np.abs(raw[..., 0]) <= 1.000001), 'Invalid native Total MOF.')
    return raw.copy()


class StreamingMoments:
    def __init__(self):
        self.count = 0
        self.mean = np.zeros(3, dtype=np.float64)
        self.m2 = np.zeros(3, dtype=np.float64)

    def update(self, rows):
        x = np.asarray(rows, dtype=np.float64)
        require(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), 'Invalid calibration rows.')
        if not len(x):
            return
        n = len(x)
        mean = x.mean(0)
        delta = mean - self.mean
        total = self.count + n
        self.m2 += ((x - mean) ** 2).sum(0) + delta * delta * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def statistics(self):
        require(self.count >= 2, 'Not enough valid calibration decisions.')
        std = np.sqrt(np.maximum(self.m2 / self.count, 0.))
        return dict(count=self.count, mean=self.mean.tolist(), population_std=std.tolist(),
                    effective_std=np.maximum(std, FLOOR).tolist(), signs=[1., 1., 1.], std_floor=FLOOR, ddof=0)


@dataclass(frozen=True)
class FrozenNormalizer:
    mean: tuple
    std: tuple
    identity: str

    def __post_init__(self):
        require(type(self.mean) is tuple and type(self.std) is tuple
                and np.asarray(self.mean).shape == np.asarray(self.std).shape == (3,)
                and np.isfinite([self.mean, self.std]).all()
                and np.all(np.asarray(self.std) >= float(np.float32(FLOOR))), 'Invalid frozen normalizer.')

    def normalize(self, raw):
        x = np.asarray(raw, dtype=np.float32)
        require(x.shape[-1:] == (3,) and np.isfinite(x).all(), 'Invalid raw three-feature vector.')
        return ((x - np.asarray(self.mean, dtype=np.float32)) / np.asarray(self.std, dtype=np.float32)).copy()


def normalizer_from_statistics(statistics, identity):
    s = statistics
    require(s['count'] >= 2 and s['signs'] == [1., 1., 1.] and s['std_floor'] == FLOOR and s['ddof'] == 0,
            'Normalizer statistical contract mismatch.')
    raw = np.asarray(s['population_std'], dtype=float)
    require(raw.shape == (3,) and np.isfinite(raw).all() and (raw >= 0).all()
            and np.array_equal(np.maximum(raw, FLOOR), s['effective_std']), 'Invalid population standard deviation.')
    return FrozenNormalizer(tuple(map(float, np.asarray(s['mean'], dtype=np.float32))),
                            tuple(map(float, np.asarray(s['effective_std'], dtype=np.float32))), identity)


def choose_probability(probability):
    require(math.isfinite(probability) and 0 <= probability <= 1, 'Invalid P(BUY).')
    return 'A' if probability <= .20 else 'F' if probability >= .60 else 'G'


@dataclass(frozen=True)
class Choice:
    expert: str
    probability_buy: float
    raw: tuple
    normalized: tuple
    initial_observation_sha256: str

    def record(self):
        return plain(vars(self))


@dataclass(frozen=True)
class FrozenClassifier:
    coefficient: tuple
    intercept: float
    normalizer: FrozenNormalizer
    identity: str

    def __post_init__(self):
        require(type(self.coefficient) is tuple and len(self.coefficient) == 3
                and np.isfinite(self.coefficient).all() and math.isfinite(self.intercept), 'Invalid frozen classifier.')

    def decide(self, observation):
        raw = extract_features(observation, initial=True)
        require(raw.shape == (3,), 'One initial observation per selector session.')
        z = self.normalizer.normalize(raw)
        logit = float(z.astype(float) @ np.asarray(self.coefficient, dtype=float) + self.intercept)
        probability = float(np.exp(-np.logaddexp(0., -logit)))
        return Choice(choose_probability(probability), probability, tuple(map(float, raw)), tuple(map(float, z)),
                      array_hash(np.asarray(observation, dtype=np.float32)))


class SelectorSession:
    def __init__(self, classifier):
        self._classifier = classifier
        self._choice = None
        self._commitment = None

    @property
    def choice(self):
        return self._choice

    def begin(self, observation):
        require(self._choice is None, 'One selection per episode; mid-episode switching prohibited.')
        self._choice = self._classifier.decide(observation)
        self._commitment = fingerprint(self._choice.record())
        return self._choice

    def action(self, observation, pure_action):
        require(self._choice is not None and fingerprint(self._choice.record()) == self._commitment,
                'Missing or mutated episode commitment.')
        return pure_action(self._choice.expert, observation)


def source_identity():
    names = SOURCE_NAMES + METHOD_SOURCES + ('train_regime_moe_market_v6.py', 'train_regime_moe_specialists.py',
        'strategic_training_common.py', 'evaluate_regime_moe_specialists_v2.py', 'simulation/agents.py',
        'simulation/market_gym.py', 'config/config.py', 'rl_files/MOE.py', 'rl_files/actor_critic.py',
        'limit_order_book/limit_order_book.py', 'initial_shape/noise_65.npz', 'initial_shape/noise_flow_65.npz')
    return {name: sha(source_path(name)) for name in (*names, 'regimemoe/common/paths.py')}


class FrozenExperts:
    def __init__(self, device='cpu'):
        import torch
        from regimemoe.training.strategic60 import strategic60_training_common as t
        torch.set_num_threads(1)
        require(device in ('cpu', 'cuda') and (device != 'cuda' or torch.cuda.is_available()), 'Requested device unavailable.')
        self.t = t
        self.torch = torch
        self.device = device
        self.files = {}
        for key, relative in EXPERT_PATHS.items():
            require(sha(ROOT / relative) == EXPERT_SHA[key], 'Pinned selected expert changed: ' + key)
        self.base, g, info = t.load_strategic60_g(ROOT / EXPERT_PATHS['G'], device)
        require(info['training_config']['mode'] == 'research' and info['training_config']['generalist_updates'] == 400,
                'Expected completed research G60.')
        self.files.update(info['checked_artifacts'])
        fa_owner = (ROOT / EXPERT_PATHS['F']).parent.parent
        record = read_json(fa_owner / 'run_config.json')
        cfg = record['config']
        require(record['config_sha256'] == t.v6.configuration_fingerprint(cfg)
                and cfg['mode'] == 'research' and cfg['updates_per_expert'] == 300
                and cfg['generalist_file_sha256'] == info['checkpoint_sha256']
                and cfg['generalist_state_sha256'] == info['expert_sha256']
                and cfg['generalist_config_sha256'] == info['config_sha256'], 'F/A60 parent/configuration mismatch.')
        complete, checked = t._verify_complete(fa_owner, cfg)
        initialization = read_json(fa_owner / 'initialization.json')
        require(complete['generalist_unchanged'] is True
                and initialization['parent_generalist_file_sha256'] == EXPERT_SHA['G']
                and initialization['parent_generalist_sha256'] == info['expert_sha256']
                and set(initialization['initial_clone_sha256']) == {'favorable', 'adverse'}
                and all(v == info['expert_sha256'] for v in initialization['initial_clone_sha256'].values())
                and initialization['forced_direction'] is None and initialization['architecture'] == t.ARCHITECTURE,
                'F/A initialization/frozen-parent evidence mismatch.')
        self.files.update(checked)
        for path in (fa_owner / 'run_config.json', fa_owner / 'complete.json', fa_owner / 'initialization.json', fa_owner / 'seed_reservations.json'):
            self.files[str(path)] = sha(path)
        self.models = {'G': g}
        identities = {}
        for key, stage in (('F', 'favorable'), ('A', 'adverse')):
            stage_done = complete['stages'][stage]
            require(stage_done['updates'] == 300 and stage_done['provenance']['parent_generalist_sha256'] == info['expert_sha256'],
                    'Specialist60 is incomplete or has a different parent.')
            model, payload = t.load_specialist(ROOT / EXPERT_PATHS[key], cfg, stage, 'validation_best', self.base, device)
            require(payload['selected_update'] == stage_done['best_update'] == SELECTED_UPDATES[key], 'Selected specialist update mismatch.')
            self.models[key] = model
        g_complete = read_json(Path(info['owner']) / 'complete.json')
        require(g_complete['selected_update'] == SELECTED_UPDATES['G'], 'Selected G update mismatch.')
        for key, model in self.models.items():
            require((model.observation_dim, model.action_dim, model.hidden_dim) == (147, 7, 128), 'Wrong expert architecture.')
            model.eval().requires_grad_(False)
            identities[key] = dict(path=EXPERT_PATHS[key], file_sha256=EXPERT_SHA[key],
                state_sha256=t.old.state_hash(model), selected_update=SELECTED_UPDATES[key],
                variance=float(model.variance), architecture=MARKET)
        self.identity = identities
        self.initial_states = {key: t.old.state_hash(model) for key, model in self.models.items()}
        self.sources = source_identity()
        self.guard(files=True)

    def guard(self, files=False):
        state = {}
        for key, model in self.models.items():
            require(not model.training and not any(p.requires_grad or p.grad is not None for p in model.parameters()), 'Expert unfrozen/gradient detected.')
            digest = self.t.old.state_hash(model)
            require(digest == self.initial_states[key] and float(model.variance) == self.identity[key]['variance'], 'Expert tensors/variance changed.')
            state[key] = digest
        if files:
            for name, digest in self.files.items():
                require(sha(name) == digest, 'Frozen expert artifact changed: ' + name)
        for name, digest in self.sources.items():
            require(sha(source_path(name)) == digest, 'Source changed during registered run: ' + name)
        return state

    def action(self, key, observation):
        require(key in self.models, 'Unknown expert.')
        x = np.asarray(observation, dtype=np.float32)
        require(x.shape == (147,) and np.isfinite(x).all(), 'Bad expert observation.')
        with self.torch.inference_mode():
            result = self.models[key].sample(self.torch.as_tensor(x[None], device=self.device), True)[0][0].cpu().numpy().copy()
        require(result.shape == (7,) and np.isfinite(result).all() and (result >= 0).all()
                and np.isclose(result.sum(), 1., atol=1e-6, rtol=0), 'Invalid native simplex action.')
        return result


def native_feature_evidence(env, time, observation, *, initial=False):
    """Read native logs once; mirror native timestamp and float32 units exactly."""
    lob = env.lob
    agent = env.agents[env.execution_agent_id]
    buys = sum(v for v, t in zip(lob.data.market_buy, lob.data.time_stamps) if time - 15 <= t <= time)
    sells = sum(v for v, t in zip(lob.data.market_sell, lob.data.time_stamps) if time - 15 <= t <= time)
    mof = 0. if buys + sells == 0 else (buys - sells) / (buys + sells)
    index = bisect.bisect_left(lob.data.time_stamps, time - 15)
    now = (lob.data.best_bid_prices[-1] + lob.data.best_ask_prices[-1]) / 2
    old = (lob.data.best_bid_prices[index] + lob.data.best_ask_prices[index]) / 2
    expected = np.asarray([np.float32(mof), np.float32((now - old) / 10) * np.float32(10),
                           np.float32((now - agent.reference_mid_price) / 10) * np.float32(10)], dtype=np.float32)
    raw = extract_features(observation, initial=initial)
    require(np.array_equal(raw, expected), 'Native feature mapping/units differ; stop rather than replace scientific inputs.')
    if initial:
        require(agent.volume == 60 and agent.active_volume == 0 and agent.market_sells == 0 and agent.limit_sells == 0,
                'Execution activity before initial classifier observation.')
    return dict(native_feature_match=True, raw=raw.tolist(), native_window_start=float(time - 15),
                old_log_index=int(index), raw_cumulative_zero_at_reset=bool(raw[2] == 0) if initial else None)


def trace_worker(connection, root, traced):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path.insert(0, root)
    from regimemoe.training.legacy import train_regime_moe_market_v6 as v6
    base = v6.load_backend(root)
    settings = SimpleNamespace(num_lots=60, terminal_time=150, time_delta=15, drop_feature=None)
    environments, totals, cursors = {}, {}, {}
    helper = helpers()
    try:
        while True:
            command, entries = connection.recv()
            if command == 'close':
                break
            rows = []
            if command == 'start':
                for env in environments.values():
                    env.close()
                environments.clear(); totals.clear(); cursors.clear()
                for slot, market, seed, direction in entries:
                    require(market == 'strategic' and direction is None, 'Natural Strategic60 only.')
                    env = base.environment(settings, market, seed, None)
                    base.verify_environment(env, settings, market, None)
                    obs, info = env.reset()  # exactly one native observation, never queried again
                    obs = np.array(obs, dtype=np.float32, copy=True)
                    require(info['time'] == 0 and info['volume'] == 60 and info['reward'] == 0, 'Bad initial execution state.')
                    evidence = native_feature_evidence(env, info['time'], obs, initial=True)
                    environments[slot] = env; totals[slot] = 0.; cursors[slot] = len(env.lob.data.orders)
                    snap = helper.native_snapshot(env) if traced else None
                    rows.append((slot, obs, helper.canonical_native_info(info, env.agents['strategic_agent'].direction), snap, evidence))
            elif command == 'probe':
                for entry in entries:
                    slot = entry[0]
                    rows.append((slot, helper.native_snapshot(environments[slot])))
            elif command == 'step':
                for slot, action in entries:
                    env = environments[slot]
                    obs, reward, terminated, truncated, info = env.step(action)
                    require(not truncated, 'Unexpected truncation.')
                    obs = np.array(obs, dtype=np.float32, copy=True)
                    require(np.isfinite(obs).all() and math.isfinite(float(reward)), 'Invalid native output.')
                    evidence = native_feature_evidence(env, info['time'], obs)
                    snap = helper.native_snapshot(env, cursors[slot]) if traced else None
                    cursors[slot] = len(env.lob.data.orders)
                    totals[slot] += float(reward)
                    done = bool(terminated)
                    terminal = helper.canonical_native_info(info, env.agents['strategic_agent'].direction)
                    if done:
                        require(info['volume'] == 0 and abs(totals[slot] - info['reward']) < 1e-8, 'Incomplete episode/reward mismatch.')
                        env.close(); del environments[slot]; del totals[slot]; del cursors[slot]
                    rows.append((slot, obs, float(reward), done, terminal, snap, evidence))
            else:
                raise ValueError('Unknown native operation.')
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        for env in environments.values():
            env.close()
        connection.close()


class NativePool:
    def __init__(self, workers, traced=False):
        import multiprocessing as mp
        from regimemoe.training.legacy import train_regime_moe_market_v6 as v6
        self.transport = v6.CpuMarketPool
        self.allowed_market = 'strategic'
        self.connections, self.processes = [], []
        context = mp.get_context('spawn')
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=trace_worker, args=(child, str(ROOT), traced), daemon=True)
                process.start(); child.close()
                self.connections.append(parent); self.processes.append(process)
        except BaseException:
            self.close()
            raise

    def exchange(self, command, entries):
        return self.transport.exchange(self, command, entries)

    def close(self):
        return self.transport.close(self)


def plan_for(args):
    counts = dict(calibration=4, development=32, secondary=8, equivalence=32, confirmation=4, future_final=0) if args.check_pipeline else dict(
        calibration=1024, development=256, secondary=512, equivalence=32, confirmation=512, future_final=0)
    blocks = {role: dict(start=getattr(args, role + '_seed_start'),
                         capacity=10000, count=counts[role]) for role in ROLES}
    validate_plan(blocks)
    return blocks


def validate_plan(plan, *, roles=ROLES):
    require(set(plan) == set(roles), 'Missing/unknown seed role.')
    spans = []
    # Protect known final reservations even if a historical registry disappears.
    fixed = [(s, s + 9999) for s in (310000000, 420000000, 450000000)]
    if roles == EVALUATION_ROLES:
        fixed += [(3050000000, 3050009999), (3150000000, 3150009999)]
    for role, block in plan.items():
        a, cap, n = block['start'], block['capacity'], block['count']
        require(all(type(v) is int for v in (a, cap, n)) and cap == 10000 and 0 <= n <= cap
                and 0 <= a < a + cap <= 2**32, 'Invalid seed capacity.')
        require(role != 'future_final' or n == 0, 'Final-test execution is prohibited.')
        require(all(a + cap - 1 < c or e < a for c, e in fixed), 'Protected final-test range collision.')
        spans.append((a, a + cap - 1, role))
    for i, (a, b, role) in enumerate(spans):
        for c, d, other in spans[i + 1:]:
            require(b < c or d < a, 'Seed-role overlap: ' + role + '/' + other)


def role_seeds(config, role):
    require(role in ROLES and role != 'future_final', 'Final/unknown role is non-executable.')
    block = config['plan'][role]
    return list(range(block['start'], block['start'] + block['count']))


def evaluation_plan(args, parent):
    starts = {role: getattr(args, role + '_seed_start', None) for role in EVALUATION_ROLES}
    require(all(value is not None for value in starts.values()),
            'Specify fresh --equivalence-seed-start and --confirmation-seed-start for evaluation.')
    counts = dict(equivalence=32, confirmation=4 if args.check_pipeline else 512)
    plan = {role: dict(start=starts[role], capacity=10_000, count=counts[role]) for role in EVALUATION_ROLES}
    validate_plan(plan, roles=EVALUATION_ROLES)
    for block in plan.values():
        require(all(block['start'] + block['capacity'] <= old['start']
                    or old['start'] + old['capacity'] <= block['start'] for old in parent['config']['plan'].values()),
                'New evaluation seed block overlaps the frozen classifier reservation.')
    return plan


class OwnerLock:
    def __init__(self, owner, name='.selector60.lock'):
        self.path = Path(owner) / name

    def __enter__(self):
        import fcntl
        self.stream = self.path.open('a+b')
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *args):
        self.stream.close()


def make_config(args, provider, kind, parent=None):
    if parent is None:
        plan = plan_for(args)
    else:
        require(parent['config']['mode'] == ('pipeline_check' if args.check_pipeline else 'research'), 'Smoke classifier cannot seed research evaluation.')
        plan = evaluation_plan(args, parent)
    torch = provider.torch
    hardware = dict(device=args.device, torch_threads=torch.get_num_threads(),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    float32_matmul_precision=torch.get_float32_matmul_precision(),
                    environment={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                        'OPENBLAS_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')})
    if args.device == 'cuda':
        hardware.update(name=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                        cuda_version=torch.version.cuda, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return dict(schema=SCHEMA, kind=kind, market=MARKET, signal_schema=signal_schema(), plan=plan,
        mode='pipeline_check' if args.check_pipeline else 'research', rule=RULE, device=args.device, workers=args.workers,
        policy_inference_batch_size=1, collection_batch_size=8, std_floor=FLOOR, ddof=0, signs=[1., 1., 1.],
        classifier=dict(penalty='l2', C=1., solver='lbfgs', max_iter=2000, tol=1e-10,
                        folds=5, cv_seed=CV_SEED, preprocessing='frozen independent training-side moments only'),
        classifier_bootstrap_replicates=100 if args.check_pipeline else 10000,
        execution_bootstrap_replicates=20000, bootstrap_seed=BOOTSTRAP_SEED,
        source_sha256=provider.sources, experts=provider.identity,
        classifier_parent=None if parent is None else parent['identity'],
        versions=provider.base.runtime_metadata()['versions'], hardware=hardware,
        no_router_or_bo=True, final_test_run=False)


def seed_manifest(owner, config):
    return dict(schema=SCHEMA, config_sha256=fingerprint(config), owner=str(Path(owner).resolve()),
                seed_blocks=config['plan'], seeds={r: role_seeds(config, r) for r in config['plan'] if r != 'future_final'},
                global_history='unverified', future_final_executable=False)


def check_config(owner, config):
    registered = read_json(Path(owner) / 'run_config.json', sealed=True)
    require(registered == dict(config=config, config_sha256=fingerprint(config)), 'Resume source/config/runtime/expert/classifier mismatch.')
    manifest = read_json(Path(owner) / 'seed_manifest.json', sealed=True)
    manifest['owner'] = str(recorded_location(manifest['owner']))
    expected = seed_manifest(owner, config)
    require(manifest == expected, 'Seed manifest changed.')
    return manifest


def seed_audit(owner, config, parent=None, resume=False):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor
    exclusions, reasons = [], []
    if resume and Path(owner).exists():
        check_config(owner, config)
        exclusions.append(Path(owner))
        reasons.append(dict(path=str(owner), reason='Verified identical same-owner resume'))
    if parent is not None:
        validate_plan(config['plan'], roles=EVALUATION_ROLES)
    print('[preflight] full capacities, including unused/final reservations; global history remains unverified', flush=True)
    report = auditor.audit_seed_history([ROOT], config['plan'], exclude=exclusions)
    report['verified_owner_exclusions'] = reasons
    auditor.require_clean_audit(report)
    return report


def check_owner_path(owner):
    path = Path(owner)
    owner = path.resolve()
    require(not path.is_symlink() and owner.parent == ROOT / 'regime_market_runs'
            and owner.name.startswith('strategic60_causal_selector_'),
            'Use a separate Strategic60 selector owner under regime_market_runs.')
    return owner


def prepare_owner(owner, config, provider, *, resume=False, parent=None, preflight=False):
    owner = check_owner_path(owner)
    if owner.exists():
        require(resume, 'Output exists; explicit identical --resume required.')
        check_config(owner, config)
    if owner.exists() and (owner / 'complete.json').exists():
        verify_complete(owner, config)
        if preflight:
            print('[preflight] completed owner and immutable evidence verified; no new allocation or native execution', flush=True)
        return owner
    if preflight:
        report = seed_audit(owner, config, parent, resume)
        print(json.dumps(dict(config_sha256=fingerprint(config), plan=config['plan'], files=len(report['inventory']),
            coverage_gaps=report['coverage_gaps'], collisions={r: len(v['overlaps']) for r, v in report['candidates'].items()},
            global_history='unverified', output_created=False), indent=2), flush=True)
        return owner
    # No reallocation on a verified completed owner. Native callers return after
    # verify_complete; this supports classifier -> evaluation resumes safely.
    with OwnerLock(ROOT / 'regime_market_runs', '.strategic60_selector_allocation.lock'):
        require(resume or not owner.exists(), 'Output exists; explicit identical --resume required.')
        report = seed_audit(owner, config, parent, resume)
        require(source_identity() == config['source_sha256'], 'Sources changed during preflight.')
        provider.guard(files=True)
        if parent is not None:
            guard_classifier_parent(parent)
        if not owner.exists():
            owner.mkdir(parents=True, exist_ok=False)
            write_json(owner / 'run_config.json', dict(config=config, config_sha256=fingerprint(config)))
            write_json(owner / 'seed_manifest.json', seed_manifest(owner, config))
            write_json(owner / 'seed_provenance.json', report, sealed=False)
            write_json(owner / 'input_sha256.json', dict(files=provider.files, sources=config['source_sha256']))
    return owner


def verify_complete(owner, config=None):
    owner = Path(owner).resolve()
    record = read_json(owner / 'complete.json', sealed=True)
    cfg = read_json(owner / 'run_config.json', sealed=True)
    if config is not None:
        require(cfg == dict(config=config, config_sha256=fingerprint(config)), 'Completed owner config mismatch.')
    require(record['schema'] == SCHEMA and record['kind'] == cfg['config']['kind'] and record['config_sha256'] == cfg['config_sha256']
            and record['complete'] is True and record['final_test_run'] is False, 'Invalid completion receipt.')
    scientific = cfg['config']
    mandatory = {'run_config.json', 'seed_manifest.json', 'seed_provenance.json', 'input_sha256.json'}
    if scientific['kind'] == 'classifier':
        mandatory.update(('normalizer.json', 'calibration_statistics.json', 'classifier.json', 'cross_validation_membership.json',
            'cross_validation_metrics.csv', 'classifier_metrics.json', 'classification_predictions.csv',
            'dataset_provenance.json', 'provenance.json', 'CLASSIFIER60_REPORT.md'))
        jobs = [(role, 'G') for role in ('calibration', 'development', 'secondary')]
    else:
        require(scientific['kind'] == 'evaluation', 'Unknown completed owner kind.')
        mandatory.update(('equivalence_verification.json', 'cpu_cuda_inference.json', 'summary_metrics.json',
                          'selection_decisions.csv', 'matched_episode_results.csv', 'SELECTOR60_RESULTS.md'))
        jobs = [('confirmation', policy) for policy in ('G', 'F', 'A')]
    for role, policy in jobs:
        mandatory.update((trajectory_directory(owner, role, policy, seed) / 'result.json').relative_to(owner).as_posix()
                         for seed in role_seeds(scientific, role))
    require(mandatory <= set(record['artifact_sha256']), 'Completion receipt omits required outputs/episode evidence.')
    for name, digest in record['artifact_sha256'].items():
        require(sha(inside(owner, name)) == digest, 'Committed artifact changed: ' + name)
    return record


def finish_owner(owner, config, extra):
    files = {}
    # Seal authoritative receipts + their exact referenced attempts, not locks,
    # operational logs or abandoned uncommitted attempts.
    for path in Path(owner).rglob('result.json'):
        record = read_json(path, sealed=True)
        for p in (path, inside(owner, record['trajectory']), inside(owner, record['attempt'])):
            files[p.relative_to(owner).as_posix()] = sha(p)
    for name in ('run_config.json', 'seed_manifest.json', 'seed_provenance.json', 'input_sha256.json') + tuple(extra):
        path = inside(owner, name)
        require(path.is_file(), 'Missing completion artifact: ' + name)
        files[name] = sha(path)
    write_json(Path(owner) / 'complete.json', dict(schema=SCHEMA, kind=config['kind'], config_sha256=fingerprint(config), complete=True,
        artifact_sha256=files, final_test_run=False,
        research_evaluation=config['kind'] == 'evaluation' and config['mode'] == 'research'), same=True)


def trajectory_directory(owner, role, policy, seed):
    return Path(owner) / 'episodes' / role / policy / ('seed_' + str(seed))


def descriptor(config, role, policy, seed):
    require(role in ('calibration', 'development', 'secondary', 'equivalence', 'confirmation'), 'Non-executable seed role.')
    require(seed in role_seeds(config, role), 'Seed outside registered role prefix.')
    require((config['kind'] == 'classifier' and role in ('calibration', 'development', 'secondary') and policy == 'G')
            or (config['kind'] == 'evaluation' and role == 'equivalence' and policy in ('Reference', 'Selector'))
            or (config['kind'] == 'evaluation' and role == 'confirmation' and policy in ('G', 'F', 'A')),
            'Invalid stage/policy/role.')
    return dict(schema=SCHEMA, config_sha256=fingerprint(config), role=role, policy=policy, seed=int(seed),
                expert_identity_sha256=fingerprint(config['experts']), classifier_identity=config['classifier_parent'])


def verify_trajectory(trajectory, spec):
    require(trajectory['descriptor'] == spec and trajectory['market'] == MARKET, 'Trajectory descriptor/market mismatch.')
    obs = np.asarray(trajectory['initial_observation'], dtype=np.float32)
    raw = extract_features(obs, initial=True)
    require(trajectory['initial_raw'] == raw.tolist() and trajectory['initial_info']['time'] == 0.
            and trajectory['initial_info']['volume'] == 60., 'Initial-state mismatch.')
    rows = trajectory['transitions']
    require(1 <= len(rows) <= 10, 'Incomplete/oversized episode.')
    last_hash = array_hash(obs)
    last_volume = 60.
    direction = trajectory['initial_info']['native_direction']
    require(type(direction) is str and direction in ('buy', 'sell'), 'Invalid native direction type/label.')
    for index, row in enumerate(rows):
        action = np.asarray(row['action'], dtype=np.float32)
        require(row['decision'] == index and row['time_before'] == float(index * 15)
                and row['observation_before_sha256'] == last_hash and row['inventory_before'] == last_volume,
                'Broken trajectory chain.')
        require(action.shape == (7,) and np.isfinite(action).all() and (action >= 0).all()
                and np.isclose(action.sum(), 1., atol=1e-6, rtol=0), 'Invalid native action.')
        require(row['target_lots'] == helpers().target_replica(action, row['inventory_before'])
                and math.isfinite(row['step_reward']) and row['native_feature_match'] is True, 'Action/reward/feature evidence mismatch.')
        expected_expert = trajectory['choice']['expert'] if spec['policy'] in ('Reference', 'Selector') else spec['policy']
        require(row['effective_policy'] == expected_expert, 'Mid-episode expert switch/wrong pure expert.')
        if spec['role'] == 'calibration':
            observation = np.asarray(row['observation_before'], dtype=np.float32)
            require(array_hash(observation) == row['observation_before_sha256']
                    and extract_features(observation).tolist() == row['raw'], 'Calibration observation/signal mismatch.')
        require(row['done'] == (index == len(rows) - 1), 'Incomplete episode prefix.')
        last_hash, last_volume = row['observation_after_sha256'], row['inventory_after']
    terminal = trajectory['terminal']
    require(terminal['volume'] == 0. and last_volume == 0. and terminal['time'] == rows[-1]['time_after']
            and terminal['native_direction'] == direction and type(terminal['native_direction']) is str
            and math.isfinite(terminal['reward']) and abs(sum(r['step_reward'] for r in rows) - terminal['reward']) < 1e-8,
            'Terminal reward/inventory/direction mismatch.')
    return trajectory


def read_episode(owner, config, role, policy, seed):
    spec = descriptor(config, role, policy, seed)
    directory = trajectory_directory(owner, role, policy, seed)
    result = read_json(directory / 'result.json', sealed=True)
    require(set(result) == {'descriptor', 'attempt', 'attempt_sha256', 'trajectory', 'trajectory_sha256',
                            'frozen_before', 'frozen_after'} and result['descriptor'] == spec, 'Receipt schema/descriptor mismatch.')
    for key in ('attempt', 'trajectory'):
        require(sha(inside(owner, result[key])) == result[key + '_sha256'], 'Committed episode changed: ' + result[key])
    attempt_path, trajectory_path = inside(owner, result['attempt']), inside(owner, result['trajectory'])
    require(attempt_path.parent.parent == directory.resolve() and trajectory_path.parent == attempt_path.parent
            and attempt_path.name == 'attempt.json' and trajectory_path.name == 'trajectory.json'
            and attempt_path.parent.name.startswith('attempt_'), 'Episode references a different attempt/seed directory.')
    attempt = read_json(inside(owner, result['attempt']), sealed=True)
    require(attempt == dict(descriptor=spec, attempt=Path(result['attempt']).parent.name), 'Attempt metadata mismatch.')
    require(result['frozen_before'] == result['frozen_after']
            == {k: v['state_sha256'] for k, v in config['experts'].items()}, 'Frozen expert evidence mismatch.')
    return verify_trajectory(read_json(inside(owner, result['trajectory']), sealed=True), spec)


def new_attempt(owner, config, role, policy, seed, resume):
    directory = trajectory_directory(owner, role, policy, seed)
    if directory.exists():
        require(resume, 'Episode attempt exists; explicit --resume required.')
    directory.mkdir(parents=True, exist_ok=True)
    index = len(list(directory.glob('attempt_*')))
    if index:
        print(f'[resume] preserve {index} uncommitted attempt(s); replay same-owner seed {seed}', flush=True)
    attempt = directory / f'attempt_{index:04d}'
    attempt.mkdir(exist_ok=False)
    spec = descriptor(config, role, policy, seed)
    write_json(attempt / 'attempt.json', dict(descriptor=spec, attempt=attempt.name))
    return attempt, spec


def decision_rng_identity(provider):
    return provider.t.old.tree_hash(provider.t.old.capture_rng())


def collect_batch(pool, provider, owner, config, role, policy, seeds, *, classifier=None, resume=False):
    require(len(seeds) == len(set(seeds)), 'Duplicate collection seeds.')
    before = provider.guard()
    paths, specs = {}, {}
    for slot, seed in enumerate(seeds):
        paths[slot], specs[slot] = new_attempt(owner, config, role, policy, seed, resume)
    starts = pool.exchange('start', [(slot, 'strategic', seed, None) for slot, seed in enumerate(seeds)])
    require({r[0] for r in starts} == set(range(len(seeds))), 'Wrong reset slots.')
    current, trajectories, sessions = {}, {}, {}
    for slot, obs, info, snapshot, evidence in starts:
        raw = extract_features(obs, initial=True)
        choice = None
        if classifier is not None:
            rng_before = decision_rng_identity(provider)
            session = SelectorSession(classifier)
            selected = session.begin(obs)
            require(decision_rng_identity(provider) == rng_before, 'Selector consumed Python/NumPy/Torch RNG.')
            choice = selected.record()
            if policy == 'Selector':
                sessions[slot] = session
        trajectories[slot] = dict(descriptor=specs[slot], market=MARKET, initial_observation=obs.tolist(),
            initial_raw=raw.tolist(), initial_info=info, initial_snapshot=snapshot, choice=choice,
            transitions=[], terminal=None, decision_probe_passed=False)
        if snapshot is not None:
            probe = pool.exchange('probe', [(slot,)])[0][1]
            require(first_difference(snapshot, probe) is None, 'Initial feature/selector read changed native state/RNG.')
            trajectories[slot]['decision_probe_passed'] = True
        if role == 'confirmation':
            require(classifier is not None and choice is not None, 'Missing confirmation classifier commitment.')
            precommit = Path(owner) / 'choices' / ('seed_' + str(seeds[slot]) + '.json')
            expected = dict(seed=seeds[slot], config_sha256=fingerprint(config), choice=choice)
            if policy == 'G':
                write_json(precommit, expected, same=True)  # before first action/reward
            else:
                require(read_json(precommit, sealed=True) == expected, 'Cross-policy initial features/choice mismatch.')
        current[slot] = (obs, info, snapshot)
    for decision in range(10):
        if not current:
            break
        entries = []
        for slot in sorted(current):
            obs, info, snapshot = current[slot]
            if policy == 'Selector':
                action = sessions[slot].action(obs, provider.action)
                effective = sessions[slot].choice.expert
            else:
                effective = trajectories[slot]['choice']['expert'] if policy == 'Reference' else policy
                action = provider.action(effective, obs)
            trajectories[slot]['transitions'].append(dict(decision=decision, time_before=info['time'],
                inventory_before=info['volume'], observation_before_sha256=array_hash(obs), raw=extract_features(obs).tolist(),
                action=action.tolist(), effective_policy=effective, target_lots=helpers().target_replica(action, info['volume']),
                native_before=snapshot))
            if role == 'calibration':
                trajectories[slot]['transitions'][-1]['observation_before'] = obs.tolist()
            entries.append((slot, action))
        next_current = {}
        for slot, obs, reward, done, info, snapshot, evidence in pool.exchange('step', entries):
            row = trajectories[slot]['transitions'][-1]
            row.update(time_after=info['time'], inventory_after=info['volume'], step_reward=reward, done=done,
                observation_after_sha256=array_hash(obs), native_after=snapshot, native_feature_match=evidence['native_feature_match'])
            if done:
                trajectories[slot]['terminal'] = info
                verify_trajectory(trajectories[slot], specs[slot])
                path = paths[slot]
                write_json(path / 'trajectory.json', trajectories[slot])
                after = provider.guard()
                require(before == after, 'Frozen experts changed during native execution.')
                write_json(path.parent / 'result.json', dict(descriptor=specs[slot],
                    attempt=(path / 'attempt.json').relative_to(owner).as_posix(), attempt_sha256=sha(path / 'attempt.json'),
                    trajectory=(path / 'trajectory.json').relative_to(owner).as_posix(), trajectory_sha256=sha(path / 'trajectory.json'),
                    frozen_before=before, frozen_after=after))
            else:
                next_current[slot] = (obs, info, snapshot)
        current = next_current
    require(not current, 'Native episode exceeded 10 decisions.')
    return trajectories


class CollectionStopped(Exception):
    pass


def collect_role(pool, provider, owner, config, role, policy='G', classifier=None, *, resume=False, budget=None):
    seeds = role_seeds(config, role)
    committed = []
    for seed in seeds:
        result = trajectory_directory(owner, role, policy, seed) / 'result.json'
        if result.exists():
            require(resume, 'Committed collection exists; use --resume.')
            read_episode(owner, config, role, policy, seed)
            committed.append(seed)
    pending = [s for s in seeds if s not in set(committed)]
    for first in range(0, len(pending), config['collection_batch_size']):
        part = pending[first:first + config['collection_batch_size']]
        if budget is not None and budget[0] is not None:
            require(budget[0] >= 0, 'Invalid operational collection budget.')
            if budget[0] < len(part):
                part = part[:budget[0]]
            if not part:
                raise CollectionStopped('Stopped at committed episode boundary; --resume reuses committed records.')
        collect_batch(pool, provider, owner, config, role, policy, part, classifier=classifier, resume=resume)
        if budget is not None and budget[0] is not None:
            budget[0] -= len(part)
        # A partial batch caused by an operational limit is checkpointed, then
        # stop; do not skip the remainder when using the outer fixed stride.
        if len(part) < len(pending[first:first + config['collection_batch_size']]):
            raise CollectionStopped('Stopped at committed episode boundary.')
        print(f'[{role}] {policy}: {len(committed) + min(first + len(part), len(pending))}/{len(seeds)}', flush=True)
    return [read_episode(owner, config, role, policy, seed) for seed in seeds]


def load_classifier(owner, provider):
    owner = check_owner_path(owner)
    if owner == CLASSIFIER_OWNER:
        require(sha(owner / 'complete.json') == CLASSIFIER_RECEIPT_SHA,
                'Published frozen classifier receipt changed.')
    cfg = read_json(owner / 'run_config.json', sealed=True)['config']
    require(cfg['schema'] == SCHEMA and cfg['kind'] == 'classifier' and cfg['market'] == MARKET
            and cfg['signal_schema'] == signal_schema() and cfg['rule'] == RULE
            and cfg['experts'] == provider.identity, 'Classifier market/features/experts mismatch.')
    expected = set(provider.sources) - {'regimemoe/common/paths.py'}
    require(expected <= set(cfg['source_sha256']) <= set(provider.sources), 'Classifier source provenance incomplete.')
    verify_recorded_files(cfg['source_sha256'], sha)
    require(cfg['mode'] in ('research', 'pipeline_check'), 'Unknown classifier mode.')
    counts = tuple(cfg['plan'][r]['count'] for r in ('calibration', 'development', 'secondary'))
    require(counts == ((1024, 256, 512) if cfg['mode'] == 'research' else (4, 32, 8)), 'Classifier research/smoke budget mismatch.')
    require(cfg['classifier'] == dict(penalty='l2', C=1., solver='lbfgs', max_iter=2000, tol=1e-10,
        folds=5, cv_seed=CV_SEED, preprocessing='frozen independent training-side moments only'), 'Unapproved classifier configuration.')
    check_config(owner, cfg)
    complete = verify_complete(owner, cfg)
    normalizer_record = read_json(owner / 'normalizer.json', sealed=True)
    require(normalizer_record['schema'] == SCHEMA and normalizer_record['signal_schema'] == signal_schema()
            and normalizer_record['config_sha256'] == fingerprint(cfg)
            and normalizer_record['population']['role'] == 'calibration'
            and normalizer_record['population']['episodes'] == cfg['plan']['calibration']['count']
            and normalizer_record['population']['policy'] == provider.identity['G']
            and normalizer_record['population']['filtering'] == 'none; all valid pre-termination decisions',
            'Invalid normalization provenance; old normalizer is incompatible.')
    normalizer = normalizer_from_statistics(normalizer_record['statistics'], sha(owner / 'normalizer.json'))
    record = read_json(owner / 'classifier.json', sealed=True)
    require(record['schema'] == SCHEMA and record['signal_schema'] == signal_schema()
            and record['config_sha256'] == fingerprint(cfg) and record['rule'] == RULE
            and record['normalizer_sha256'] == normalizer.identity
            and record['development_seeds'] == role_seeds(cfg, 'development')
            and record['fit_configuration'] == cfg['classifier'], 'Frozen classifier/provenance mismatch.')
    model = record['model']
    require(model['model'] == 'logistic_3' and model['feature_order'] == list(FEATURES)
            and model['selected_features'] == list(FEATURES) and model['fit_population'] == metrics20.DEV
            and all(model[k] == cfg['classifier'][k] for k in ('penalty', 'C', 'solver', 'max_iter', 'tol')),
            'Wrong classifier family, ordering or fitting population.')
    classifier = FrozenClassifier(tuple(model['coefficient']), float(model['intercept']), normalizer, sha(owner / 'classifier.json'))
    identity = dict(owner=str(owner), classifier_sha256=classifier.identity, normalizer_sha256=normalizer.identity,
                    complete_sha256=sha(owner / 'complete.json'), config_sha256=fingerprint(cfg),
                    seed_manifest_sha256=sha(owner / 'seed_manifest.json'))
    return dict(owner=owner, config=cfg, classifier=classifier, identity=identity, complete=complete)


def guard_classifier_parent(parent):
    for name, key in (('classifier.json', 'classifier_sha256'), ('normalizer.json', 'normalizer_sha256'),
                      ('complete.json', 'complete_sha256'), ('seed_manifest.json', 'seed_manifest_sha256')):
        require(sha(parent['owner'] / name) == parent['identity'][key], 'Frozen classifier parent identity changed: ' + name)
    verify_complete(parent['owner'], parent['config'])


def add_common_arguments(parser, *, training):
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-pipeline', action='store_true', help='Private functional budgets/seeds; not research.')
    parser.add_argument('--stop-after-episodes', type=int, help='Operational new-episode limit per invocation, not a scientific budget change.')
    if training:
        for index, role in enumerate(ROLES):
            parser.add_argument('--' + role.replace('_', '-') + '-seed-start', type=int,
                                help='Actual start, used literally. Defaults are separate for research/private check modes.')
    else:
        parser.add_argument('--classifier-dir', type=Path)
        for role in EVALUATION_ROLES:
            parser.add_argument(f'--{role}-seed-start', type=int, help='Start of an independent evaluation reservation.')


def validate_arguments(args):
    require(args.workers > 0, 'Workers must be positive.')
    require(args.stop_after_episodes is None or args.stop_after_episodes > 0, 'Invalid operational stop.')
    return args
