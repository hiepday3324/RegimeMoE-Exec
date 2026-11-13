"""Phase4B contracts, immutable frozen selector and artifact governance.

Importing this module never imports a simulator, expert model or BO entrypoint.
Native libraries are loaded only by an explicitly invoked execution stage.
"""
from __future__ import annotations

from regimemoe.common.paths import historical_dependency, project_path, source_path, verify_recorded_files

from regimemoe.common.paths import ROOT as PROJECT_ROOT

import copy
import csv
from dataclasses import dataclass
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = PROJECT_ROOT
SCHEMA = 'strategic_phase4b_frozen_episode_selector_v1'
PHASE1 = ROOT / 'regime_market_runs/strategic20_R1_total_phase1'
PHASE2 = ROOT / 'regime_market_runs/strategic20_R1_total_BO96'
PHASE3 = ROOT / 'regime_market_runs/strategic20_R2_total_BO96'
PHASE4A = ROOT / 'regime_market_runs/strategic20_phase4a_causal_feasibility_v1'
OWNER = ROOT / 'regime_market_runs/strategic20_phase4b_frozen_selector_v1'
SOURCES = ('strategic_router_phase4b.py', 'evaluate_strategic_router_phase4b.py',
           'analyze_strategic_router_phase4b.py', 'tests/test_strategic_router_phase4b.py')
FEATURES = ('total_mof', 'short_term_price_drift', 'cumulative_price_change')
NATIVE_POLICIES = ('G', 'F', 'A', 'R1', 'R2')
ALL_POLICIES = NATIVE_POLICIES + ('Selector', 'Oracle_FA')
EXPERT_KEYS = {'G': 'generalist', 'F': 'favorable', 'A': 'adverse'}
MARKET = dict(market='strategic', execution_direction='sell', num_lots=20, terminal_time=150,
    time_delta=15, drop_feature=None, forced_direction=None, observation_dim=67, action_dim=7, hidden_dim=128)
PINS = dict(
    phase4a_complete='dc0be6d0d3217f7f1f1564a280c6a9c584558311a14942ac3fb6f92c73060ebc',
    classifier='6494ced9e354305d6dbb74dde5bb9751f725a7dc54f949a9b970c77d8c100bb9',
    selection='4282d31bdee10f34795abf969df2fb98e2cf706ab643ade445caba74d9257259',
    phase4a_config='c07449aea0ef0302ea7a802baf95059ec8d058590bad61ce78b0d6ab23a00f51',
    normalizer='410ca3044cba0d2a6290e15b41775b18988466b1ab2481c00c305501d35df8f5',
    normalizer_state='70398c4aad9c7577a4e13b91b78d890942d0d0e51f2b26e715fc4c3457fc7561',
    R1='2aa960f6f9c59cbea45a2a3be2820c0959b9412ccd6537d5250ffa8cdc88c8d6',
    R2='e065336f9114f980a738eb9acf32436efece7ebc74790ed85b11ad148c6445dc')
# These historical capacities are non-negotiable even if a registry disappears.
FORBIDDEN = [(v, v + 9999) for v in (280000000, 290000000, 300000000, 310000000,
    320000000, 330000000, 340000000, 380000000, 390000000, 400000000, 410000000,
    420000000, 430000000, 440000000, 450000000)]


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
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seal(value):
    require(isinstance(value, dict) and 'payload_sha256' not in value, 'Cannot seal an envelope twice.')
    return dict(plain(value), payload_sha256=fingerprint(value))


def unseal(value):
    require(isinstance(value, dict), 'Expected sealed mapping.')
    payload = {k: v for k, v in value.items() if k != 'payload_sha256'}
    require(value.get('payload_sha256') == fingerprint(payload), 'Payload checksum mismatch.')
    return payload  # envelope checksum is never compared to an unsealed spec


def read_sealed(path):
    return unseal(read_json(path))


def write_new(path, data):
    """Exclusive atomic publication. Interrupted temp files remain nonauthoritative."""
    import tempfile
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.phase4b-', delete=False) as stream:
            temporary = Path(stream.name); stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value, sealed=False):
    write_new(path, (json.dumps(seal(value) if sealed else plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def write_csv(path, rows):
    require(bool(rows), 'No CSV rows.')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(plain(v), allow_nan=False) if isinstance(v, (dict, list, tuple, np.ndarray)) else v for k, v in row.items()})
    write_new(path, stream.getvalue().encode())


def inside(owner, relative):
    require(isinstance(relative, str) and relative, 'Missing artifact reference.')
    owner = Path(owner).resolve(); result = (owner / relative).resolve()
    require(result.is_relative_to(owner) and result != owner, 'Reference escapes owner.')
    return result


def recorded_path(value):
    return project_path(value)


class InputLedger:
    def __init__(self):
        self.hashes = {}

    def add(self, path, expected=None):
        path = Path(path).resolve(); digest = sha(path)
        require(expected is None or digest == expected, 'Input SHA-256 mismatch: ' + str(path))
        require(str(path) not in self.hashes or self.hashes[str(path)] == digest, 'Input changed during preflight.')
        self.hashes[str(path)] = digest
        return path

    def json(self, path, expected=None, sealed=False):
        value = read_json(self.add(path, expected))
        return unseal(value) if sealed else value

    def unchanged(self):
        for path, digest in self.hashes.items():
            require(sha(path) == digest, 'Immutable input changed: ' + path)


@dataclass(frozen=True)
class Choice:
    expert: str
    probability_buy: float
    raw: tuple
    normalized: tuple
    initial_observation_sha256: str

    def record(self):
        return plain(vars(self))


def choose_probability(probability):
    require(math.isfinite(probability) and 0 <= probability <= 1, 'Invalid probability.')
    return 'A' if probability <= .2 else 'F' if probability >= .6 else 'G'


@dataclass(frozen=True)
class FrozenClassifier:
    coefficient: tuple
    intercept: float
    mean: tuple
    std: tuple
    identity: str

    def __post_init__(self):
        require(all(isinstance(v, tuple) for v in (self.coefficient, self.mean, self.std)), 'Frozen parameters must be immutable tuples.')
        require(np.asarray(self.coefficient).shape == np.asarray(self.mean).shape == np.asarray(self.std).shape == (3,), 'Wrong classifier dimensions.')
        require(np.isfinite([self.coefficient, self.mean, self.std]).all() and math.isfinite(self.intercept)
                and np.all(np.asarray(self.std) >= 1e-6), 'Nonfinite/invalid frozen classifier.')

    def from_raw(self, raw):
        x = np.asarray(raw, dtype=np.float32)
        require(x.shape == (3,) and np.isfinite(x).all() and -1.000001 <= x[0] <= 1.000001 and x[2] == 0., 'Invalid initial [M,D,C].')
        # Same float32 Phase1 preprocessing followed by Phase4A float64 logit.
        z = (x - np.asarray(self.mean, dtype=np.float32)) / np.asarray(self.std, dtype=np.float32)
        logit = float(z.astype(float) @ np.asarray(self.coefficient, dtype=float) + self.intercept)
        p = float(np.exp(-np.logaddexp(0., -logit)))
        return z, p, choose_probability(p)

    def decide(self, observation):
        x = np.asarray(observation)
        require(x.shape == (67,) and np.isfinite(x).all() and x[0] == 0. and x[1] == 1., 'Selector requires the first pre-action observation.')
        raw = np.array([x[63], x[66] * np.float32(10.), x[3] * np.float32(10.)], dtype=np.float32)
        z, p, expert = self.from_raw(raw)
        return Choice(expert, p, tuple(map(float, raw)), tuple(map(float, z)), array_hash(x.astype(np.float32)))


class SelectorSession:
    """One immutable choice; API never accepts info, labels, rewards or returns."""
    def __init__(self, classifier):
        self.classifier = classifier; self._choice = None; self._choice_hash = None

    @property
    def choice(self):
        return self._choice

    def begin(self, observation):
        require(self._choice is None, 'Expert already selected; mid-episode reselection prohibited.')
        self._choice = self.classifier.decide(observation)
        self._choice_hash = fingerprint(self._choice.record())
        return self._choice

    def action(self, observation, pure_expert_action):
        require(self._choice is not None and fingerprint(self._choice.record()) == self._choice_hash, 'Missing or mutated episode commitment.')
        return pure_expert_action(self._choice.expert, observation)


def array_hash(value):
    x = np.ascontiguousarray(value)
    return fingerprint(dict(dtype=str(x.dtype), shape=list(x.shape), bytes_sha256=hashlib.sha256(x.tobytes()).hexdigest()))


def load_static_inputs():
    """No models, Torch imports, environment, probability fitting or new episodes."""
    ledger = InputLedger()
    done = ledger.json(PHASE4A / 'complete.json', PINS['phase4a_complete'])
    require(done['kind'] == 'phase4a_offline_analysis_complete' and done['inputs_unchanged'] is True
        and done['new_market_episodes'] == 0 and done['expert_inference_run'] is False and done['final_test_run'] is False,
        'Phase4A successful completion is mandatory.')
    for name, digest in done['artifact_sha256'].items():
        ledger.add(inside(PHASE4A, name), digest)
    cfg4 = ledger.json(PHASE4A / 'analysis_config.json')
    require(done['config_sha256'] == fingerprint(cfg4) == PINS['phase4a_config'], 'Wrong Phase4A configuration.')
    for path, digest in ledger.json(PHASE4A / 'input_sha256.json').items():
        if not historical_dependency(path):
            ledger.add(recorded_path(path), digest)
    provenance = ledger.json(PHASE4A / 'dataset_provenance.json')
    integrity = ledger.json(PHASE4A / 'integrity_verification.json')
    require(integrity['status'] == 'PASS' and integrity['cross_policy_t0_raw_exact'] is True
        and integrity['cross_policy_direction_exact'] is True and integrity['secondary_used_for_fitting_or_thresholds'] is False,
        'Missing Phase4A dataset/source integrity evidence.')
    for name, digest in provenance['implementation_sha256'].items():
        if not historical_dependency(name):
            ledger.add(inside(ROOT, name), digest)
    artifact = ledger.json(PHASE4A / 'classifier_development_only.json', PINS['classifier'])
    selection = ledger.json(PHASE4A / 'selective_routing_diagnostics.json', PINS['selection'])
    require(artifact['approval'] == 'OFFLINE RESEARCH ONLY - NOT APPROVED FOR DEPLOYMENT'
        and artifact['feature_order'] == list(FEATURES) and artifact['config'] == cfg4
        and artifact['frozen_normalizer_sha256'] == PINS['normalizer']
        and artifact['development_dataset_sha256'] == provenance['dataset_sha256']['development_oof'], 'Wrong classifier provenance.')
    model = artifact['models']['logistic_3']; thresholds = selection['thresholds']
    require(model['model'] == 'logistic_3' and model['feature_order'] == list(FEATURES)
        and model['selected_features'] == list(FEATURES) and model['fit_population'] == 'development_oof'
        and model['additional_preprocessing'] == 'none; frozen Phase1 moments only', 'Wrong classifier orientation/population.')
    require(thresholds['mode'] == 'selective' and thresholds['selected_on'] == 'development_oof'
        and thresholds['t_A'] == .2 and thresholds['t_F'] == .6
        and selection['secondary_feedback_guard'] is True, 'Unapproved operating point.')
    # Prove class1 is BUY from the sealed prediction table, never a classifier input.
    with (PHASE4A / 'classification_predictions.csv').open(newline='', encoding='utf-8') as stream:
        counts = {}
        for row in csv.DictReader(stream):
            require(row['native_direction'] in ('buy', 'sell') and int(row['y']) == int(row['native_direction'] == 'buy'), 'Wrong class orientation.')
            pop = row['population']; counts.setdefault(pop, set())
            require(int(row['seed']) not in counts[pop], 'Duplicate historical classifier sample.')
            counts[pop].add(int(row['seed']))
    require(counts == {'development_oof': set(range(430000000, 430000256)),
        'secondary_historical_diagnostic': set(range(440000000, 440000512))}, 'Wrong classifier training/diagnostic roles.')
    run3 = ledger.json(PHASE3 / 'run_config.json', sealed=True); cfg3 = run3['config']
    done3 = ledger.json(PHASE3 / 'complete.json', sealed=True)
    require(run3['config_sha256'] == fingerprint(cfg3) == provenance['config_sha256']
        and done3['selected_trial'] == 71 and done3['final_test_run'] is False
        and cfg3['market'] == MARKET and cfg3['normalizer_refitted'] is False, 'Wrong frozen R2 benchmark contract.')
    require(done3['selected_checkpoint_sha256'] == PINS['R2'], 'Wrong R2 checkpoint identity.')
    ledger.add(PHASE3 / 'selected_router.pt', PINS['R2'])
    ledger.add(PHASE2 / 'selected_router.pt', PINS['R1'])
    done2 = ledger.json(PHASE2 / 'complete.json', sealed=True)
    require(done2['selected_trial'] == 64 and done2['selected_checkpoint_sha256'] == PINS['R1'] and done2['final_test_run'] is False, 'Wrong selected R1.')
    for name, digest in cfg3['source_sha256'].items():
        if not historical_dependency(name):
            ledger.add(inside(ROOT, name), digest)
    identities = cfg3['frozen_identity']
    for label, update in [('generalist', 280), ('favorable', 140), ('adverse', 260)]:
        pin = identities['experts'][label]
        require(pin['selected_update'] == update, 'Wrong frozen selected expert.')
        ledger.add(inside(ROOT, pin['path']), pin['file_sha256'])
    ledger.add(PHASE1 / 'r1_normalizer.pt', PINS['normalizer'])
    require(identities['normalizer_state_sha256'] == PINS['normalizer_state'], 'Wrong frozen normalizer state.')
    moments = cfg3['frozen_normalizer']
    require(moments == provenance['normalizer']['frozen_moments'] and moments['signs'] == [1., 1., 1.] and moments['count'] == 7167,
        'Normalizer population/buffers changed.')
    classifier = FrozenClassifier(tuple(model['coefficient']), float(model['intercept']), tuple(moments['mean']), tuple(moments['std']), PINS['classifier'])
    require(model['orientation'] == ['positive_buy' if x > 0 else 'negative_buy' if x < 0 else 'uninformative' for x in classifier.coefficient], 'Classifier orientation metadata mismatch.')
    names = (*SOURCES, 'evaluate_regime_moe_specialists_v2.py', 'evaluate_regime_moe_specialists.py',
             'regimemoe/common/paths.py')
    source_sha = {name: sha(ledger.add(source_path(name))) for name in names}
    identity = dict(classifier_sha256=PINS['classifier'], classifier_model=model, thresholds={'t_A': .2, 't_F': .6},
        feature_order=list(FEATURES), positive_class='BUY', phase4a_complete_sha256=PINS['phase4a_complete'],
        normalization=moments, normalizer_file_sha256=PINS['normalizer'], normalizer_state_sha256=PINS['normalizer_state'],
        frozen_experts=identities['experts'], R1_checkpoint_sha256=PINS['R1'], R2_checkpoint_sha256=PINS['R2'],
        phase4a_source_approval_preserved=True, new_authorization='Controlled Phase4B research benchmark only; no live deployment.')
    ledger.unchanged()
    return dict(ledger=ledger, classifier=classifier, identity=identity, source_sha256=source_sha)


def proposed_plan(confirmation_start=500000000, smoke_start=510000000, smoke_count=32, owner=OWNER):
    require(type(smoke_count) is int and 3 <= smoke_count <= 128, 'Smoke cap must be3..128 predeclared seeds.')
    blocks = dict(confirmation=dict(start=confirmation_start, capacity=10000), smoke=dict(start=smoke_start, capacity=10000))
    for role, b in blocks.items():
        require(type(b['start']) is int and 0 <= b['start'] < b['start'] + b['capacity'] <= 2 ** 32, 'Invalid seed block.')
        require(all(b['start'] + b['capacity'] - 1 < lo or hi < b['start'] for lo, hi in FORBIDDEN), 'Historical/final seed reservation collision: ' + role)
    a, b = blocks.values()
    require(a['start'] + a['capacity'] <= b['start'] or b['start'] + b['capacity'] <= a['start'], 'Smoke/confirmation capacities overlap.')
    return dict(schema=SCHEMA, status='proposal_requires_explicit_user_approval', owner=str(Path(owner).resolve()), seed_blocks=blocks,
        confirmation_seeds=list(range(confirmation_start, confirmation_start + 512)),
        smoke_seeds=list(range(smoke_start, smoke_start + smoke_count)),
        global_history='unverified', historical_final_reservations_untouched=[420000000, 450000000],
        smoke_stopping_rule='Fixed seed order; stop when all F/G/A native branch and legacy-wrapper parity checks pass; otherwise fail at cap.',
        shared_policy_population=list(NATIVE_POLICIES), selection_or_reward_filtering=False)


def audit_plan(plan, owner=None):
    """Call the existing conservative auditor only on user-requested preflight."""
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as history
    audit = history.audit_seed_history([ROOT], plan['seed_blocks'], exclude=[] if owner is None else [owner])
    history.require_clean_audit(audit)
    require(audit['global_history'] == 'unverified', 'Never certify global seed freshness.')
    return audit


def runtime():
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        versions={p: importlib.metadata.version(p) for p in ('numpy', 'torch', 'gymnasium', 'scipy', 'scikit-learn')},
        threads={n: os.environ.get(n) for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG')})


def config_for(inputs, plan, device, workers, approval_reference):
    require(device in ('cpu', 'cuda') and type(workers) is int and 1 <= workers <= 16, 'Invalid runtime options.')
    return dict(schema=SCHEMA, market=MARKET, plan=plan, identity=inputs['identity'], source_sha256=inputs['source_sha256'],
        input_sha256=inputs['ledger'].hashes, runtime=runtime(), device=device, workers=workers,
        approval_reference=approval_reference, deterministic=True, expert_batch_size=1,
        smoke_pool_workers=1, legacy_equivalence_workers=1,
        native_policies=list(NATIVE_POLICIES), composed_policies=['Selector', 'Oracle_FA'],
        selector_rule='A if p<=.2; F if p>=.6; G otherwise; choose once at reset and commit for complete native trajectory.',
        inference='Existing expert.sample(obs[None],True); no pre-rounding; no recurrent state; eval/frozen.',
        primary_endpoint='Natural-population paired Selector-G mean reward',
        secondary_endpoints=['Selector-R1', 'Selector-R2', 'Selector-Oracle_FA', 'Oracle_FA-G'],
        bootstrap_seed=20261106, bootstrap_replicates=20000, reward_tie_tolerance=1e-12,
        oracle_denominator_floor=1e-8, oracle_ratio_min_positive_bootstrap_fraction=.975,
        multiplicity='One primary endpoint; secondary/subgroup intervals descriptive, no familywise superiority claims.',
        final_test_run=False, classifier_refitted=False, thresholds_tuned=False, router_optimized=False)


def check_owner_path(owner, fresh=False):
    owner = Path(owner).resolve()
    require(owner.parent == (ROOT / 'regime_market_runs').resolve(), 'Owner must be a direct child of regime_market_runs.')
    if fresh:
        require(not owner.exists(), 'Owner already exists; cannot register over it.')
    return owner


class OwnerLock:
    """OS advisory lock, released on crash; lock file lives only in the new owner."""
    def __init__(self, owner):
        self.path = Path(owner) / '.phase4b.lock'; self.stream = None

    def __enter__(self):
        import fcntl
        self.stream = self.path.open('a+b')
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close(); raise ValueError('Another process owns this Phase4B run.')
        return self

    def __exit__(self, *args):
        import fcntl
        fcntl.flock(self.stream, fcntl.LOCK_UN); self.stream.close()


def register_owner(owner, inputs, plan, device, workers, approval_reference, acknowledge_gaps):
    owner = check_owner_path(owner, fresh=True)
    require(isinstance(approval_reference, str) and approval_reference.strip(), 'Explicit user approval reference required.')
    require(acknowledge_gaps is True, 'User must acknowledge incomplete global-history coverage.')
    # Serialize allocation across all potential new Phase4B owners; no old output is excluded.
    import fcntl
    lock = (ROOT / 'regime_market_runs/.phase4b_seed_allocation.lock').open('a+b')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = audit_plan(plan)
        config = config_for(inputs, plan, device, workers, approval_reference)
        inputs['ledger'].unchanged(); owner.mkdir(exist_ok=False)
        write_json(owner / 'run_config.json', dict(config=config, config_sha256=fingerprint(config)), sealed=True)
        manifest = dict(schema=SCHEMA, config_sha256=fingerprint(config), seed_blocks=plan['seed_blocks'],
            confirmation_seeds=plan['confirmation_seeds'], smoke_seeds=plan['smoke_seeds'],
            approval=dict(user_issued_command=True, reference=approval_reference, global_history_gaps_acknowledged=True),
            global_history='unverified', no_global_freshness_claim=True, main_confirmation_requires_separate_command=True)
        write_json(owner / 'seed_manifest.json', manifest, sealed=True)
        write_json(owner / 'seed_provenance.json', audit)
        write_json(owner / 'input_sha256.json', inputs['ledger'].hashes)
        write_json(owner / 'classifier_identity.json', inputs['identity'])
        write_json(owner / 'frozen_policy_identities.json', dict(experts=inputs['identity']['frozen_experts'],
            R1_sha256=PINS['R1'], R2_sha256=PINS['R2'], normalizer_sha256=PINS['normalizer']))
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()


def verify_owner(owner, inputs, device=None, workers=None, *, historical=False):
    owner = check_owner_path(owner)
    require(owner.is_dir(), 'Register a new approved seed owner first.')
    record = read_sealed(owner / 'run_config.json'); cfg = record['config']
    require(record['config_sha256'] == fingerprint(cfg) and cfg['schema'] == SCHEMA and cfg['market'] == MARKET, 'Wrong owner/configuration.')
    plan = cfg['plan']
    require(plan == proposed_plan(plan['seed_blocks']['confirmation']['start'], plan['seed_blocks']['smoke']['start'],
        len(plan['smoke_seeds']), owner), 'Seed plan or role semantics changed.')
    expected = config_for(inputs, cfg['plan'], cfg['device'], cfg['workers'], cfg['approval_reference'])
    input_hashes = inputs['ledger'].hashes
    if historical:
        complete = read_sealed(owner / 'complete.json')
        require(complete['config_sha256'] == record['config_sha256'], 'Historical completion/config mismatch.')
        input_hashes = read_json(owner / 'input_sha256.json')
        require(input_hashes == cfg['input_sha256'], 'Historical input ledger changed.')
        verify_recorded_files(input_hashes, sha)
        expected.update(source_sha256=cfg['source_sha256'], input_sha256=input_hashes, runtime=cfg['runtime'])
    require(cfg == expected, 'Source, input identities, runtime or scientific configuration changed.')
    if device is not None:
        require(cfg['device'] == device and cfg['workers'] == workers, 'Device/workers changed since approval; equivalence is runtime-specific.')
    manifest = read_sealed(owner / 'seed_manifest.json')
    require(manifest['config_sha256'] == fingerprint(cfg) and manifest['schema'] == SCHEMA
        and manifest['seed_blocks'] == cfg['plan']['seed_blocks']
        and manifest['confirmation_seeds'] == cfg['plan']['confirmation_seeds'] and len(set(manifest['confirmation_seeds'])) == 512
        and manifest['smoke_seeds'] == cfg['plan']['smoke_seeds'] and not set(manifest['smoke_seeds']) & set(manifest['confirmation_seeds'])
        and manifest['approval'] == dict(user_issued_command=True, reference=cfg['approval_reference'], global_history_gaps_acknowledged=True)
        and manifest['global_history'] == 'unverified', 'Approved manifest mismatch.')
    require(read_json(owner / 'input_sha256.json') == input_hashes
        and read_json(owner / 'classifier_identity.json') == inputs['identity'], 'Owner input receipts changed.')
    return cfg, manifest


def load_native_provider(config):
    """Only execution CLI modes call this. Original strict loaders remain intact."""
    import torch
    from regimemoe.routing.r2 import strategic_router_r2 as r2
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if config['device'] == 'cuda':
        require(torch.cuda.is_available(), 'CUDA unavailable; do not silently switch device.')
    policy, metadata = r2.load_selected(PHASE3, PHASE1, PHASE2, config['device'])
    require(metadata['selected_bo_trial'] == 71, 'Wrong optimized R2 selection.')
    frozen = policy.frozen
    require(frozen.bundle.identity['normalizer_state_sha256'] == PINS['normalizer_state'], 'Wrong native frozen normalizer.')
    for model in frozen.bundle.inputs.experts.values():
        require(not model.training and not any(p.requires_grad for p in model.parameters()), 'Expert not frozen/eval.')
        require(not any(any(x in type(m).__name__ for x in ('RNN', 'LSTM', 'GRU', 'Dropout', 'BatchNorm')) for m in model.modules()),
            'Stateful/stochastic architecture requires a separate equivalence protocol.')

    class Provider:
        def action(self, label, observation):
            x = torch.as_tensor(np.array(observation, copy=True), dtype=torch.float32, device=config['device'])[None, :]
            require(x.shape == (1, 67), 'Use batch1 identically for standalone and selected experts.')
            with torch.inference_mode():
                if label in EXPERT_KEYS:
                    action = frozen.bundle.inputs.experts[EXPERT_KEYS[label]].sample(x, True)[0]
                elif label == 'R1':
                    action = frozen.baseline(x)[0]
                elif label == 'R2':
                    action = policy(x)[0]
                else:
                    raise ValueError('Unknown native policy.')
            a = action.detach().cpu().numpy()[0].copy()
            require(a.shape == (7,) and np.isfinite(a).all() and (a >= 0).all() and abs(float(a.sum()) - 1) < 1e-6, 'Invalid native action.')
            return a

        def guard(self, files=False):
            policy.guard(files=files)
            return dict(expert_state_sha256={k: r2.r.state_hash(v) for k, v in frozen.bundle.inputs.experts.items()},
                normalizer_state_sha256=r2.r.state_hash(frozen.bundle.normalizer), R1_router_state_sha256=r2.r.state_hash(frozen.baseline.model.router),
                R2_router_state_sha256=r2.r.state_hash(policy.router),
                execution_runtime=dict(device=config['device'], torch_version=torch.__version__,
                    gpu_name=torch.cuda.get_device_name(0) if config['device'] == 'cuda' else None,
                    gpu_capability=list(torch.cuda.get_device_capability(0)) if config['device'] == 'cuda' else None,
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32))

    result = Provider(); result.guard(files=True)
    return result


def validate_episode(record, seed, policy, config):
    require(record['seed'] == seed and record['policy'] == policy and record['config_sha256'] == fingerprint(config), 'Episode identity mismatch.')
    require(record['native_direction'] in ('buy', 'sell') and math.isfinite(record['reward'])
        and record['remaining_inventory'] == 0 and 1 <= record['steps'] <= 10 and 0 < record['completion_time'] <= 150,
        'Invalid or incomplete native episode.')
    require(record['initial_raw'][2] == 0 and record['initial_time'] == 0, 'Episode is not reset-aligned.')
    return record


def verify_precommit(owner, seed, classifier, config):
    value = read_sealed(inside(owner, f'selection/seed_{seed}.json'))
    require(value['seed'] == seed and value['config_sha256'] == fingerprint(config)
        and value['classifier_sha256'] == PINS['classifier'] and value['committed_before_first_G_action'] is True,
        'Missing/tampered causal precommit.')
    z, p, expert = classifier.from_raw(value['choice']['raw'])
    require(value['choice']['expert'] == expert and value['choice']['probability_buy'] == p
        and np.array_equal(value['choice']['normalized'], z), 'Classifier/precommit mismatch.')
    return value


def compare_initial_episodes(rows):
    reference = rows[0]
    for row in rows[1:]:
        require(row['seed'] == reference['seed'] and row['native_direction'] == reference['native_direction'], 'Seed/direction mismatch across policies.')
        for key in ('initial_raw', 'initial_normalized', 'initial_observation_sha256', 'classifier_choice'):
            require(row[key] == reference[key], 'Initial signal/choice mismatch across policies: ' + key)


def equality_signature(trajectory):
    return {k: trajectory[k] for k in ('initial_observation', 'choice', 'transitions', 'terminal')}


def first_difference(a, b, label='$'):
    if type(a) is not type(b):
        return dict(path=label, reference=a, selector=b)
    if isinstance(a, dict):
        if set(a) != set(b):
            return dict(path=label, reference_keys=sorted(a), selector_keys=sorted(b))
        for k in a:
            diff = first_difference(a[k], b[k], label + '.' + k)
            if diff is not None:
                return diff
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return dict(path=label, reference_length=len(a), selector_length=len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            diff = first_difference(x, y, label + '[' + str(i) + ']')
            if diff is not None:
                return diff
        return None
    return None if a == b else dict(path=label, reference=a, selector=b)


def verify_equivalence(owner, config):
    require(not (Path(owner) / 'equivalence_failure.json').exists(), 'Saved equivalence failure blocks all stitched results.')
    proof = read_sealed(Path(owner) / 'equivalence_verification.json')
    require(proof['schema'] == SCHEMA and proof['config_sha256'] == fingerprint(config) and proof['passed'] is True
        and sorted(proof['covered_experts']) == ['A', 'F', 'G'] and proof['comparison_tolerance'] == 0., 'Native equivalence has not passed.')
    require(set(proof['smoke_seeds_used']) <= set(config['plan']['smoke_seeds'])
        and not set(proof['smoke_seeds_used']) & set(config['plan']['confirmation_seeds']), 'Smoke leakage.')
    for relative, digest in proof['artifact_sha256'].items():
        require(sha(inside(owner, relative)) == digest, 'Equivalence evidence changed: ' + relative)
    return proof


def seed_directory(role, policy, seed):
    require(role in ('smoke', 'confirmation'), 'No executable final-test role exists.')
    allowed = NATIVE_POLICIES if role == 'confirmation' else ('Reference', 'Selector', 'Legacy')
    require(policy in allowed and type(seed) is int, 'Invalid policy/seed role.')
    return f'{role}/{policy}/seed_{seed}'


def verify_seed_receipt(owner, role, policy, seed, config):
    directory = seed_directory(role, policy, seed)
    require(seed in config['plan'][role + '_seeds'], 'Seed is outside the approved role.')
    result = read_sealed(inside(owner, directory + '/result.json'))
    expected = dict(schema=SCHEMA, config_sha256=fingerprint(config), role=role, policy=policy, seed=seed,
        seed_manifest_sha256=sha(Path(owner) / 'seed_manifest.json'), identity_sha256=fingerprint(config['identity']))
    require(result['descriptor'] == expected and result['native_execution_errors'] == [], 'Native seed receipt mismatch.')
    require(result['frozen_before'] == result['frozen_after'], 'Expert/normalizer/Router state changed.')
    frozen = read_sealed(Path(owner) / 'runtime_frozen_state_identity.json')
    require(frozen['config_sha256'] == fingerprint(config) and frozen['identity_sha256'] == fingerprint(config['identity'])
        and result['frozen_before'] == frozen['state'], 'Native receipt uses a different frozen runtime state.')
    expected_experts = {name: pin['state_sha256'] for name, pin in config['identity']['frozen_experts'].items()}
    require(frozen['state']['expert_state_sha256'] == expected_experts
        and frozen['state']['normalizer_state_sha256'] == config['identity']['normalizer_state_sha256'], 'Wrong expert/normalizer tensors.')
    for key, filename in (('trajectory', 'trajectory.json'), ('attempt', 'attempt.json')):
        target = inside(owner, result[key])
        require(target.name == filename and target.parent.parent == inside(owner, directory), 'Cross-seed attempt reference.')
        require(sha(target) == result[key + '_sha256'], 'Native trajectory/attempt checksum mismatch.')
    require(inside(owner, result['trajectory']).parent == inside(owner, result['attempt']).parent, 'Mixed attempt references.')
    attempt = read_sealed(inside(owner, result['attempt']))
    require(attempt == expected, 'Attempt spec differs from committed descriptor.')
    trajectory = read_json(inside(owner, result['trajectory']))
    require(trajectory['seed'] == seed and trajectory['policy'] == policy
        and trajectory['config_sha256'] == fingerprint(config), 'Wrong trajectory identity.')
    row = validate_episode(result['summary'], seed, policy, config)
    require(trajectory['terminal']['volume'] == 0 and trajectory['terminal']['reward'] == row['reward']
        and len(trajectory['transitions']) == row['steps'], 'Incomplete trajectory evidence.')
    require(trajectory['choice'] == row['classifier_choice'] and trajectory['choice']['raw'] == row['initial_raw']
        and trajectory['choice']['normalized'] == row['initial_normalized'], 'Initial choice/episode mismatch.')
    require(row['trajectory_sha256'] == fingerprint(trajectory), 'Episode/trajectory fingerprint mismatch.')
    require(abs(sum(t['step_reward'] for t in trajectory['transitions']) - row['reward']) < 1e-8, 'Native reward sum mismatch.')
    return result, row, trajectory


def verify_policy_receipt(owner, policy, config):
    require(policy in NATIVE_POLICIES, 'Unknown native policy.')
    receipt = read_sealed(inside(owner, f'confirmation/{policy}/complete.json'))
    seeds = config['plan']['confirmation_seeds']
    require(receipt['config_sha256'] == fingerprint(config) and receipt['policy'] == policy
        and receipt['seeds'] == seeds and receipt['episodes'] == 512 and receipt['complete'] is True,
        'Incomplete native policy population.')
    rows = []; trajectories = {}; expected = {}
    for seed in seeds:
        result, row, trajectory = verify_seed_receipt(owner, 'confirmation', policy, seed, config)
        relative = seed_directory('confirmation', policy, seed) + '/result.json'
        expected[relative] = sha(inside(owner, relative)); rows.append(row); trajectories[seed] = trajectory
    require(receipt['result_sha256'] == expected and receipt['input_identity_sha256'] == fingerprint(config['identity']), 'Policy receipt evidence changed.')
    return receipt, rows, trajectories
