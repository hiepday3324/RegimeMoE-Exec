"""Phase 4A: offline t=0 direction-information feasibility, never a live router.

No project module is imported. The only fitted models are small sklearn logistic
classifiers when the user explicitly invokes --analyze. --preflight-only reads
and hashes committed records, plus CPU normalizer tensors; it fits nothing.
There is no environment, expert-inference, BO, calibration or final-test path.
"""
from __future__ import annotations

from regimemoe.common.paths import source_path

from regimemoe.common.paths import historical_dependency

from regimemoe.common.paths import ROOT as PROJECT_ROOT

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

sys.dont_write_bytecode = True
ROOT = PROJECT_ROOT
DEFAULT_PHASE3 = ROOT / 'regime_market_runs/strategic20_R2_total_BO96'
DEFAULT_PHASE1 = ROOT / 'regime_market_runs/strategic20_R1_total_phase1'
DEFAULT_OUTPUT = ROOT / 'regime_market_runs/strategic20_phase4a_causal_feasibility_v1'
FEATURES = ('total_mof', 'short_term_price_drift', 'cumulative_price_change')
FEATURE_CONTRACT = ((63, 1., 'native_signed_requested_market_volume_imbalance'),
                    (66, 10., 'native_price'), (3, 10., 'native_price'))
MODEL_FEATURES = {'majority_prior': (), 'mof_only': (0,), 'drift_only': (1,),
                  'cumulative_only': (2,), 'logistic_3': (0, 1, 2)}
EXPECTED_CONFIG = 'a69440fafc34cff82451e56bf5794215509ecd03e7bad5be762002a0772dc9df'
EXPECTED_SELECTED = 'e065336f9114f980a738eb9acf32436efece7ebc74790ed85b11ad148c6445dc'
EXPECTED_NORMALIZER = '410ca3044cba0d2a6290e15b41775b18988466b1ab2481c00c305501d35df8f5'
EXPECTED_NORMALIZER_STATE = '70398c4aad9c7577a4e13b91b78d890942d0d0e51f2b26e715fc4c3457fc7561'
EPISODE_FIELDS = ('seed', 'market', 'reward', 'native_direction', 'steps', 'completion_time',
    'remaining_inventory', 'passive_fill_share', 'action_market_mean', 'action_limit_mean',
    'action_inactive_mean', 'wF_mean', 'wG_mean', 'wA_mean')
DECISION_FIELDS = ('seed', 'time', 'native_direction', 'inventory_before', 'inventory_after', 'step_reward',
    'raw_signals', 'normalized_signals', 'weights', 'scores', 'logits', 'action', 'generalist_action',
    'target_lots', 'G_target_lots')
RESULT_FILES = {'episode_csv': 'episodes.csv', 'decisions_csv': 'decisions.csv',
    'routing_trace': 'routing_trace.json', 'routing_diagnostics': 'routing_diagnostics.json',
    'attempt_proposal': 'proposal.json'}
SOURCE_FILES = ('analyze_strategic_router_phase4a.py', 'tests/test_strategic_router_phase4a.py',
                'regimemoe/common/paths.py')
DEV = 'development_oof'
DIAGNOSTIC = 'secondary_historical_diagnostic'
TA_GRID = (0., .01, .025, .05, .10, .20, .30, .40)
TF_GRID = (.60, .70, .80, .90, .95, .975, .99, 1.)
METRIC_KEYS = ('accuracy', 'balanced_accuracy', 'buy_precision', 'buy_recall',
    'sell_precision', 'sell_recall', 'roc_auc', 'pr_auc_buy', 'pr_auc_sell',
    'brier', 'log_loss', 'ece', 'mean_predicted_buy', 'buy_to_sell_error')
CAUSAL_EVIDENCE = {
    'total_mof': 'simulation/agents.py:1173-1180,1231; native inclusive processed log [t-15,t], zero if empty; requested total volumes, not fills.',
    'short_drift': 'simulation/agents.py:1198-1203,1231; bisect_left(t-15), native log last mid; obs[66]*10.',
    'cumulative': 'simulation/agents.py:1063-1073,1209; fixed post-warm-up reset reference; obs[3]*10, raw C0=0.',
    'reset_timing': 'simulation/market_gym.py:192-209,217-263,279-282; reset transitions to first observation_agent event before first policy action.',
    'saved_timing': 'optimize_strategic_router_r2.py:145-167,180-185; pre-step features saved, private label attached after termination only.',
    'native_direction': 'simulation/agents.py:1334-1337; reset-time RNG choice, not an observation field; persistent market effects may reveal it indirectly.',
    'generator_shortcut_risk': 'simulation/market_gym.py:78,120,125; Noise and Strategic have distinct RNG instances initialized with the same seed. Generator-specific statistical dependence is possible; this is not proof of portable market forecasting.',
    'event_priority': 'config/config.py:89-103,118-120; first observation at0 has priority-1, before RL priority0 and Strategic priority2. Processed warm-up evidence is available before the first execution action.',
    'native_observation_side_effect': 'simulation/agents.py:1078-1079,1091-1097; volume-log views are normalized in place by the native observation call. This script never calls it again or mutates native logs; it uses only saved copies.',
    'live_feed_limitation': 'Causal within native RLTE observations. Public executed-trade feeds may not expose total requested market-order volume, and cold-start deployment may lack warm-up quotes. Equivalent live observability is not established; do not replace requested MOF with trade flow silently.',
    'normalizer': 'strategic_router_r1_common.py:228-299,302-365; 1024 independent training-side frozen-G episodes, all valid decisions; not original G400 training moments.',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verified_sealed_payload(value, label='Sealed record'):
    """Phase3 legacy.read_sealed contract: verify envelope, return full payload.

    ReadLedger.json intentionally keeps envelopes for commit-chain checks. Only
    the known root checksum field is unwrapped here; no payload field is dropped.
    """
    require(isinstance(value, dict), label + ' must be a mapping.')
    payload = {k: v for k, v in value.items() if k != 'payload_sha256'}
    require(value.get('payload_sha256') == fingerprint(payload), 'Payload checksum mismatch: ' + label)
    return payload


def verify_phase3_attempt(envelope, record, config, expected_descriptor, result_reference):
    """Compare unsealed spec, descriptor, proposal and frozen candidate identities.

    This is metadata verification only. It never replays GP/BO or model inference.
    Attempt numbers live in artifact paths, not a JSON attempt_id field.
    """
    payload = verified_sealed_payload(envelope, 'Phase3 attempt')
    fields = {'descriptor', 'config_sha256', 'frozen_identity', 'r1_reference', 'evaluation', 'proposal'}
    require(set(payload) == fields, 'Missing or unknown Phase3 attempt fields.')
    require(isinstance(record.get('attempt_spec'), dict) and set(record['attempt_spec']) == fields,
            'Missing or unknown embedded attempt_spec fields.')
    require(payload == record['attempt_spec'], 'Attempt payload differs from embedded attempt_spec.')
    for key in ('config_sha256', 'frozen_identity', 'r1_reference'):
        expected = fingerprint(config) if key == 'config_sha256' else config[key]
        require(payload[key] == record.get(key) == expected, 'Attempt provenance mismatch: ' + key)
    descriptor_fields = {
        'r2_bo_validation_result': {'kind', 'role', 'trial', 'manifest_sha256', 'previous_result_sha256'},
        'r2_confirmation_result': {'kind', 'role', 'trial', 'rank', 'manifest_sha256'},
        'r2_confirmation_control': {'kind', 'role', 'control', 'manifest_sha256'},
    }
    kind = expected_descriptor.get('kind')
    require(kind in descriptor_fields and set(expected_descriptor) == descriptor_fields[kind], 'Unknown Phase3 descriptor schema.')
    require(payload['descriptor'] == expected_descriptor, 'Attempt trial/role/seed descriptor mismatch.')
    require(all(key in record and record[key] == value for key, value in expected_descriptor.items()),
            'Attempt descriptor differs from committed result.')
    for key in ('trial', 'rank'):
        if key in expected_descriptor:
            require(type(expected_descriptor[key]) is int and expected_descriptor[key] >= 0, 'Invalid attempt ' + key)
    evaluation = payload['evaluation']
    require(isinstance(evaluation, dict)
            and set(evaluation) == {'policy', 'schema', 'requested_parameters', 'applied_parameters'},
            'Missing or unknown evaluation fields.')
    require(evaluation == record.get('evaluation'), 'Attempt evaluation differs from committed evaluation.')
    policy = evaluation['policy']
    if kind == 'r2_confirmation_control':
        require(policy == expected_descriptor['control'] and policy in ('G', 'R1_optimized', 'R2_neutral'), 'Control evaluation mismatch.')
    else:
        require(policy == 'R2_candidate', 'Candidate evaluation policy mismatch.')
    if policy in ('R2_candidate', 'R2_neutral'):
        require(evaluation['schema'] == config['schema'], 'R2 evaluation schema mismatch.')
        params = config['parameter_spec']; requested = np.asarray(evaluation['requested_parameters'], dtype=float)
        require(requested.shape == (9,) and np.isfinite(requested).all()
                and np.all(requested >= np.asarray(params['lower'])) and np.all(requested <= np.asarray(params['upper'])),
                'Invalid requested R2 evaluation parameters.')
        require(evaluation['applied_parameters'] == requested.astype(np.float32).astype(float).tolist(), 'Applied evaluation parameters mismatch.')
        if policy == 'R2_neutral' or (kind == 'r2_bo_validation_result' and expected_descriptor['trial'] == 0):
            require(evaluation['requested_parameters'] == params['neutral'], 'Neutral evaluation parameters mismatch.')
    elif policy == 'G':
        require(evaluation == dict(policy='G', schema='frozen_selected_generalist', requested_parameters=None, applied_parameters=None),
                'Generalist evaluation configuration mismatch.')
    else:
        require(evaluation == dict(policy='R1_optimized', schema='strategic_r1_total_v1', **config['r1_reference_parameters']),
                'Frozen R1 evaluation configuration mismatch.')
    if kind == 'r2_bo_validation_result':
        proposal = payload['proposal']
        require(isinstance(proposal, dict) and set(proposal) == {'evaluation', 'origin', 'bo_rng_before', 'bo_rng_after', 'fitted_gp', 'gp_warnings'},
                'Missing or unknown BO proposal fields.')
        require('proposal' in record and proposal == record['proposal'] and proposal['evaluation'] == evaluation,
                'Attempt proposal identity mismatch.')
        trial = expected_descriptor['trial']
        origin = 'neutral_reference' if trial == 0 else 'uniform_initial' if trial < config['n_initial'] else 'GP_expected_improvement'
        require(proposal['origin'] == origin, 'Attempt proposal origin mismatch.')
    else:
        require(payload['proposal'] is None and 'proposal' not in record, 'Unexpected confirmation/control proposal.')
    directory = PurePosixPath(result_reference).parent
    expected_directory = (f"trials/trial_{expected_descriptor['trial']:04d}" if kind == 'r2_bo_validation_result'
        else f"confirmation/rank_{expected_descriptor['rank']:02d}" if kind == 'r2_confirmation_result'
        else f"controls/{expected_descriptor['control']}")
    require(directory.as_posix() == expected_directory, 'Trial/control identifier differs from result path.')
    parents = set()
    for key, filename in RESULT_FILES.items():
        reference = record.get(key)
        require(isinstance(reference, str) and '\\' not in reference, 'Missing or invalid attempt artifact reference.')
        path = PurePosixPath(reference)
        require(not path.is_absolute() and '..' not in path.parts and path.name == filename, 'Invalid attempt artifact path.')
        parents.add(path.parent)
    require(len(parents) == 1, 'Artifact references mix different attempt identifiers.')
    attempt_directory = next(iter(parents)); suffix = attempt_directory.name.removeprefix('attempt_')
    require(attempt_directory.parent == directory and attempt_directory.name.startswith('attempt_')
            and suffix.isascii() and suffix.isdigit() and len(suffix) >= 4
            and attempt_directory.name == f'attempt_{int(suffix):04d}', 'Invalid attempt directory identifier.')
    return payload


class ReadLedger:
    """Inputs must remain byte-identical; no writes, project imports or repairs."""
    def __init__(self):
        self.hashes = {}

    def add(self, path, expected=None):
        path = Path(path).resolve()
        digest = file_hash(path)
        require(expected is None or digest == expected, 'SHA-256 mismatch: ' + str(path))
        require(str(path) not in self.hashes or self.hashes[str(path)] == digest,
                'Input changed while being read: ' + str(path))
        self.hashes[str(path)] = digest
        return path

    def json(self, path, sealed=False):
        path = self.add(path)
        value = json.loads(path.read_text(encoding='utf-8'))
        if sealed:
            verified_sealed_payload(value, str(path))
        return value

    def unchanged(self):
        for name, digest in self.hashes.items():
            require(file_hash(name) == digest, 'Protected input changed: ' + name)


def inside(owner, relative):
    require(isinstance(relative, str) and relative, 'Missing artifact reference.')
    owner = Path(owner).resolve()
    path = (owner / relative).resolve()
    require(path.is_relative_to(owner) and path != owner, 'Artifact reference escapes its owner.')
    require(not any(p.name.lower() in ('final_test', 'final_evaluation') for p in path.relative_to(owner).parents),
            'Final-test data access prohibited.')
    return path


def expected_seeds(population):
    require(population in (DEV, DIAGNOSTIC), 'Only development and historical diagnostic populations are allowed.')
    start, count = (430000000, 256) if population == DEV else (440000000, 512)
    return list(range(start, start + count))


def validate_seed_population(seeds, population):
    require(len(seeds) == len(set(seeds)), 'Duplicate episode seeds.')
    require(sorted(seeds) == expected_seeds(population), 'Wrong, missing or final-test population.')


def validate_schema(schema):
    require(schema.get('schema') == 'strategic_r1_total_v1' and schema.get('observation_dim') == 67
            and schema.get('drop_feature') is None, 'Wrong signal schema.')
    require(schema.get('ordered_signal_names') == list(FEATURES), 'Incorrect signal ordering.')
    fields = schema.get('features', [])
    require(len(fields) == 3 and [(f.get('observation_index'), f.get('multiplier'), f.get('units'))
            for f in fields] == list(FEATURE_CONTRACT), 'Incorrect signal indices, units or scaling.')
    require(schema.get('signs') == [1., 1., 1.] and schema.get('std_floor') == 1e-6
            and schema.get('privileged_inputs') == [] and schema.get('future_inputs') == [],
            'Wrong causal/normalization contract.')


@dataclass(frozen=True)
class FrozenMoments:
    mean: tuple
    std: tuple
    signs: tuple = (1., 1., 1.)

    def __post_init__(self):
        require(np.asarray(self.mean).shape == np.asarray(self.std).shape == (3,), 'Wrong moment dimensions.')
        require(np.isfinite([self.mean, self.std]).all() and np.all(np.asarray(self.std) >= 1e-6)
                and self.signs == (1., 1., 1.), 'Invalid frozen moments.')

    def normalize(self, raw):
        x = np.asarray(raw, dtype=np.float32)
        require(x.shape[-1:] == (3,) and np.isfinite(x).all(), 'Expected finite [M,D,C] inputs.')
        return ((x - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
                * np.array(self.signs, dtype=np.float32)).copy()


def extract_observation(observation):
    """Pure contract utility for synthetic tests; real analysis uses saved raw_signals."""
    x = np.asarray(observation)
    require(x.ndim in (1, 2) and x.shape[-1] == 67 and np.isfinite(x).all(), 'Expected finite native observations.')
    require(not np.any((x[..., 0] == 0) & (x[..., 3] != 0)), 'Raw cumulative change must be zero at reset.')
    return np.stack((x[..., 63], 10 * x[..., 66], 10 * x[..., 3]), axis=-1).astype(np.float32)


def verify_normalizer(phase1, cfg, ledger):
    """Inspect CPU tensor buffers only; never construct a model or refit moments."""
    identity = cfg['frozen_identity']
    require(identity['normalizer_file_sha256'] == EXPECTED_NORMALIZER
            and identity['normalizer_state_sha256'] == EXPECTED_NORMALIZER_STATE, 'Unapproved normalizer identity.')
    ledger.add(phase1 / 'calibration_complete.json', identity['calibration_complete_sha256'])
    ledger.add(phase1 / 'calibration_seed_manifest.json', identity['calibration_manifest_sha256'])
    ledger.add(phase1 / 'verification_results.json', identity['phase1_verification_sha256'])
    verification = ledger.json(phase1 / 'verification_results.json')
    require(verification.get('passed') is True and verification.get('schema') == 'strategic_r1_total_v1', 'Phase1 verification incomplete.')
    seal = ledger.json(phase1 / 'calibration_complete.json')
    require(seal.get('kind') == 'r1_total_calibration_complete', 'Missing calibration completion.')
    for relative, digest in seal['artifact_sha256'].items():
        ledger.add(inside(phase1, relative), digest)
    ledger.add(phase1 / 'r1_normalizer.pt', EXPECTED_NORMALIZER)
    # Safe artifact inspection; no import of MOE, worker, router or training code.
    import torch
    record = torch.load(phase1 / 'r1_normalizer.pt', map_location='cpu', weights_only=True)
    require(record['kind'] == 'r1_total_normalizer' and record['schema'] == 'strategic_r1_total_v1', 'R0 normalizer rejected.')
    require(record['market'] == cfg['market'] and record['architecture'] == cfg['architecture'], 'Wrong calibration environment/architecture.')
    validate_schema(record['signal_schema'])
    state = record['state_dict']
    tensor_digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        tensor_digest.update(key.encode()); tensor_digest.update(str(array.shape).encode())
        tensor_digest.update(str(array.dtype).encode()); tensor_digest.update(array.tobytes())
    require(tensor_digest.hexdigest() == EXPECTED_NORMALIZER_STATE, 'Normalizer tensor checksum mismatch.')
    moments = dict(mean=state['mean'].tolist(), std=state['std'].tolist(), signs=state['signs'].tolist(), count=int(state['count']))
    require(moments == cfg['frozen_normalizer'] and moments['count'] == 7167, 'Normalizer moments mismatch.')
    cal = ledger.json(phase1 / 'calibration_config.json')
    manifest = ledger.json(phase1 / 'calibration_seed_manifest.json')
    stats = ledger.json(phase1 / 'calibration_statistics.json')
    require(record['calibration_config'] == cal and fingerprint(cal) == identity['calibration_config_sha256']
            and record['config_sha256'] == fingerprint(cal), 'Calibration configuration changed.')
    require(cal['episodes'] == 1024 and cal['direction_filter'] is None and cal['reward_filter'] is None
            and cal['selection'] == 'all_predeclared_natural_episodes', 'Calibration filtering is not allowed.')
    require(record['seed_manifest'] == manifest and record['statistics'] == stats
            and stats['episodes'] == 1024 and stats['count'] == 7167, 'Calibration population mismatch.')
    require(manifest['role'] == 'training_side_calibration' and manifest['global_history'] == 'unverified'
            and manifest['seeds'] == list(range(manifest['seed_start'], manifest['seed_start'] + 1024)),
            'Invalid calibration seed provenance.')
    require(record['population']['policy_pin'] == identity['experts']['generalist']
            and record['population']['role'] == 'training_side_calibration'
            and record['population']['original_G400_moments_reconstructed'] is False, 'Wrong calibration policy/population.')
    require(not set(manifest['seeds']) & set(expected_seeds(DEV) + expected_seeds(DIAGNOSTIC)), 'Calibration/evaluation overlap.')
    return FrozenMoments(tuple(moments['mean']), tuple(moments['std'])), dict(
        frozen_moments=moments, calibration_episodes=1024, calibration_decisions=7167,
        calibration_seed_start=manifest['seed_start'], population=record['population'],
        policy='selected frozen Strategic G; all valid decisions', refitted=False,
        source_population_is_original_G400_training=False,
        note='Fitted before Phase3 on separate training-side episodes, including later calibration decisions; no same-episode future or 430M/440M labels used.')


def read_csv_checked(path, fields):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(fields), 'CSV schema mismatch: ' + str(path))
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), 'Malformed/truncated CSV row.')
            yield row


def initial_samples(decision_rows, episodes, moments, population, source):
    """Keep only native t=0. Later features/rewards/actions never enter the dataset."""
    expected = set(episodes)
    found = {}
    for row in decision_rows:
        seed = int(row['seed']); time = float(row['time'])
        require(seed in expected and math.isfinite(time) and time >= 0, 'Invalid decision seed/time.')
        # Do not deserialize later signals. Never substitute a later decision for missing t=0.
        if time != 0.:
            continue
        require(seed not in found, 'Duplicate t=0 seed: ' + str(seed))
        direction = row['native_direction']
        require(direction in ('buy', 'sell') and direction == episodes[seed]['native_direction'], 'Direction mismatch.')
        require(float(row['inventory_before']) == 20., 'Initial sample is not a pre-action full-inventory state.')
        raw = np.asarray(json.loads(row['raw_signals']), dtype=float)
        z = np.asarray(json.loads(row['normalized_signals']), dtype=float)
        require(raw.shape == z.shape == (3,) and np.isfinite([raw, z]).all(), 'Nonfinite/invalid feature vector.')
        require(-1.000001 <= raw[0] <= 1.000001 and raw[2] == 0., 'Incorrect t=0 MOF or cumulative scaling.')
        require(np.allclose(z, moments.normalize(raw), rtol=1e-5, atol=5e-6), 'Wrong feature order/scaling or frozen normalizer.')
        found[seed] = dict(seed=seed, population=population, source=source, native_direction=direction,
            y=int(direction == 'buy'), raw_signals=raw.tolist(), normalized_signals=z.tolist(),
            initial_time=time, provenance_reference=source)
    require(set(found) == expected, 'Missing t=0 observations: ' + str(sorted(expected - set(found))[:12]))
    validate_seed_population(list(found), population)
    return [found[s] for s in sorted(found)]


def compare_initial(reference, other):
    a = {r['seed']: r for r in reference}; b = {r['seed']: r for r in other}
    require(len(a) == len(reference) and len(b) == len(other) and set(a) == set(b), 'Seed pairing mismatch.')
    max_delta = 0.
    for seed in a:
        require(a[seed]['native_direction'] == b[seed]['native_direction'], 'Cross-policy direction mismatch: ' + str(seed))
        require(np.array_equal(a[seed]['raw_signals'], b[seed]['raw_signals']),
                'Policy-dependent t=0 raw signals: ' + str(seed))
        delta = float(np.max(np.abs(np.array(a[seed]['normalized_signals']) - b[seed]['normalized_signals'])) )
        require(delta <= 5e-6, 'Cross-policy normalized t=0 signals differ: ' + str(seed))
        max_delta = max(max_delta, delta)
    return max_delta


def dataset_arrays(rows):
    require(rows and len({r['seed'] for r in rows}) == len(rows), 'Empty dataset or duplicate seeds.')
    x = np.asarray([r['normalized_signals'] for r in rows], dtype=float)
    y = np.asarray([r['y'] for r in rows], dtype=int)
    require(x.shape == (len(rows), 3) and np.isfinite(x).all(), 'Only three finite normalized features are permitted.')
    require(set(y) == {0, 1} and all(r['native_direction'] == ('buy' if r['y'] else 'sell') for r in rows), 'Invalid direction labels.')
    require(all(r['initial_time'] == 0. for r in rows), 'Non-initial observations in classifier dataset.')
    for row in rows:
        require(row['population'] in (DEV, DIAGNOSTIC), 'Unknown classifier population.')
        start, count = (430000000, 256) if row['population'] == DEV else (440000000, 512)
        require(start <= row['seed'] < start + count, 'Out-of-role or final-test seed in classifier data.')
    return x, y, np.asarray([r['seed'] for r in rows], dtype=np.int64)


def verify_artifacts(owner, phase1):
    """Full t=0 consistency audit across all 96+5+3 saved populations; no fitting."""
    owner = Path(owner).resolve(); phase1 = Path(phase1).resolve(); ledger = ReadLedger()
    run = ledger.json(owner / 'run_config.json', sealed=True); cfg = run['config']
    require(run['config_sha256'] == fingerprint(cfg) == EXPECTED_CONFIG, 'Wrong official BO96 configuration.')
    require(cfg['schema'] == 'strategic_r2_independent_scoring_total_v1' and cfg['router_variant'] == 'gfa'
            and (cfg['n_trials'], cfg['n_initial'], cfg['episodes_per_trial'], cfg['top_k'], cfg['confirmation_episodes']) == (96, 16, 256, 5, 512),
            'Not the approved completed R2 experiment.')
    require(cfg['market'] == dict(market='strategic', execution_direction='sell', num_lots=20, terminal_time=150,
        time_delta=15, drop_feature=None, forced_direction=None, observation_dim=67, action_dim=7, hidden_dim=128), 'Wrong native environment.')
    require(cfg['final_test_run'] is False and cfg['normalizer_refitted'] is False and cfg['privileged_router_inputs'] == [], 'Wrong inference/data protocol.')
    validate_schema(cfg['signal_schema'])
    for name, digest in cfg['source_sha256'].items():
        if not historical_dependency(name):
            ledger.add(inside(ROOT, name), digest)
    for pin in cfg['frozen_identity']['experts'].values():
        ledger.add(inside(ROOT, pin['path']), pin['file_sha256'])  # hash only, no expert tensor loading
    moments, normalizer_info = verify_normalizer(phase1, cfg, ledger)
    complete = ledger.json(owner / 'complete.json', sealed=True)
    require(complete['kind'] == 'strategic_r2_phase3_complete' and complete['config_sha256'] == EXPECTED_CONFIG
            and complete['final_test_run'] is False and complete['frozen_identity'] == cfg['frozen_identity'], 'Invalid completion evidence.')
    require(complete['selected_checkpoint_sha256'] == EXPECTED_SELECTED, 'Unexpected selected Router.')
    ledger.add(owner / 'selected_router.pt', EXPECTED_SELECTED)  # never deserialize/execute a router
    ledger.add(owner / 'PHASE3_R2_RESULTS.json', complete['report_sha256'])
    ledger.add(owner / 'PHASE3_R2_RESULTS.md', complete['report_markdown_sha256'])
    roles = {}
    for filename, role, pop in [('validation_seed_manifest.json', 'bo_validation', DEV),
                               ('confirmation_seed_manifest.json', 'bo_confirmation', DIAGNOSTIC)]:
        manifest = ledger.json(owner / filename)
        require(manifest['role'] == role and manifest['config_sha256'] == EXPECTED_CONFIG
                and manifest['seeds'] == expected_seeds(pop) and manifest['candidate_block'] == cfg['seed_blocks'][role], 'Seed manifest mismatch.')
        roles[role] = manifest
    final = ledger.json(owner / 'final_test_reservation.json')  # reservation metadata only
    require(final['role'] == 'final_test_reserved' and final['executable'] is False and 'seeds' not in final
            and final['candidate_block'] == cfg['seed_blocks']['final_test_reserved'], 'Final-test role must remain non-executable.')
    spans = list(cfg['seed_blocks'].values())
    require(all(a['start'] + a['capacity'] <= b['start'] or b['start'] + b['capacity'] <= a['start']
                for i, a in enumerate(spans) for b in spans[i + 1:]), 'Seed-role capacities overlap.')
    plan = ledger.json(owner / 'confirmation_plan.json', sealed=True)
    require(plan['config_sha256'] == EXPECTED_CONFIG and len(plan['trials']) == 5
            and plan['confirmation_manifest_sha256'] == file_hash(owner / 'confirmation_seed_manifest.json'), 'Confirmation plan mismatch.')
    sources = []; datasets = {}; trial_records = []; confirmation_records = []; max_delta = 0.

    def load_result(relative, expected_commit, pop, expected_fields):
        record = ledger.json(inside(owner, relative), sealed=True)
        require(record['payload_sha256'] == expected_commit and record['config_sha256'] == EXPECTED_CONFIG
                and record['frozen_identity'] == cfg['frozen_identity'], 'Committed result identity mismatch.')
        require(all(record.get(k) == v for k, v in expected_fields.items()), 'Result role/trial mismatch.')
        require(record['native_execution_errors'] == [], 'Recorded native evaluation errors.')
        manifest_name = 'validation_seed_manifest.json' if pop == DEV else 'confirmation_seed_manifest.json'
        require(record['manifest_sha256'] == file_hash(owner / manifest_name), 'Result/manifest hash mismatch.')
        for key, filename in RESULT_FILES.items():
            target = inside(owner, record[key]); require(target.name == filename, 'Wrong referenced artifact type.')
            require(target.parent.parent == inside(owner, relative).parent
                    and target.parent.name.startswith('attempt_'), 'Cross-run or final-test artifact reference rejected.')
            ledger.add(target, record[key + '_sha256'])
        attempt = ledger.json(inside(owner, record['attempt_proposal']), sealed=True)
        verify_phase3_attempt(attempt, record, cfg,
            dict(expected_fields, manifest_sha256=file_hash(owner / manifest_name)), relative)
        episode_path = inside(owner, record['episode_csv']); episodes = {}
        for row in read_csv_checked(episode_path, EPISODE_FIELDS):
            seed = int(row['seed']); require(seed not in episodes, 'Duplicate episode seed in result.')
            require(row['native_direction'] in ('buy', 'sell') and row['market'] == 'strategic', 'Wrong direction or market.')
            require(math.isfinite(float(row['reward'])) and float(row['remaining_inventory']) == 0
                    and 1 <= int(row['steps']) <= 10, 'Invalid/incomplete native episode.')
            # Rewards validate completion only and are intentionally excluded from samples.
            episodes[seed] = {'native_direction': row['native_direction']}
        validate_seed_population(list(episodes), pop)
        samples = initial_samples(read_csv_checked(inside(owner, record['decisions_csv']), DECISION_FIELDS),
                                  episodes, moments, pop, relative)
        sources.append(dict(result=relative, payload_sha256=record['payload_sha256'], population=pop,
            episode_csv=record['episode_csv'], decisions_csv=record['decisions_csv'], unique_seeds=len(samples)))
        return record, samples

    require(len(complete['validation_results']) == 96 and len(complete['confirmation_results']) == 5, 'Incomplete BO/confirmation population.')
    for i, digest in enumerate(complete['validation_results']):
        rec, rows = load_result(f'trials/trial_{i:04d}/result.json', digest, DEV,
            dict(kind='r2_bo_validation_result', role='bo_validation', trial=i,
                 previous_result_sha256=EXPECTED_CONFIG if i == 0 else complete['validation_results'][i - 1]))
        trial_records.append(rec)
        if i == 0:
            datasets[DEV] = rows  # predeclared source, never selected by rewards or classifier metrics
        else:
            max_delta = max(max_delta, compare_initial(datasets[DEV], rows))
    top = sorted(range(96), key=lambda i: (-trial_records[i]['summary']['mean_reward'], i))[:5]
    require(plan['trials'] == top, 'Official top-five selection mismatch.')
    require(plan['validation_result_sha256'] == [trial_records[i]['payload_sha256'] for i in top], 'Plan validation evidence mismatch.')
    diagnostic_reference = None
    for rank, (trial, digest) in enumerate(zip(plan['trials'], complete['confirmation_results'])):
        rec, rows = load_result(f'confirmation/rank_{rank:02d}/result.json', digest, DIAGNOSTIC,
            dict(kind='r2_confirmation_result', role='bo_confirmation', trial=trial, rank=rank))
        confirmation_records.append(rec)
        if diagnostic_reference is None:
            diagnostic_reference = rows
        max_delta = max(max_delta, compare_initial(diagnostic_reference, rows))
        if trial == complete['selected_trial']:
            datasets[DIAGNOSTIC] = rows
    winner = min(confirmation_records, key=lambda v: (-v['summary']['mean_reward'], v['trial']))
    require(winner['trial'] == complete['selected_trial'] and DIAGNOSTIC in datasets, 'Selected confirmation evidence mismatch.')
    require(set(complete['control_results']) == {'G', 'R1_optimized', 'R2_neutral'}, 'Missing controls.')
    for label, digest in complete['control_results'].items():
        _, rows = load_result(f'controls/{label}/result.json', digest, DIAGNOSTIC,
            dict(kind='r2_confirmation_control', role='bo_confirmation', control=label))
        max_delta = max(max_delta, compare_initial(datasets[DIAGNOSTIC], rows))
    require(not {r['seed'] for r in datasets[DEV]} & {r['seed'] for r in datasets[DIAGNOSTIC]}, 'Development/diagnostic seed leakage.')
    for rows in datasets.values():
        dataset_arrays(rows)
    ledger.unchanged()
    checks = dict(status='PASS', trials=96, confirmation_candidates=5, controls=3,
        development_unique_samples=256, secondary_unique_samples=512,
        repeated_t0_records_checked=96 * 256 + 8 * 512,
        cross_policy_t0_raw_exact=True, cross_policy_direction_exact=True,
        max_cross_policy_normalized_absolute_difference=max_delta,
        authoritative_development_source='trials/trial_0000/result.json',
        authoritative_secondary_source=datasets[DIAGNOSTIC][0]['source'],
        secondary_is_previously_inspected=True, secondary_used_for_fitting_or_thresholds=False,
        final_test_data_opened=False, final_test_run=False, simulator_run=False, expert_inference_run=False,
        normalizer_refitted=False, global_seed_history='unverified',
        limitations=['Full 67D observations are not archived for every episode; scale/index checks rely on hash-verified extractor/collector and saved raw-normalized pairs.',
                     'Seals are consistency evidence, not authenticated proof against an adversary rewriting every historical file.',
                     'No simulator replay; no GP/proposal refit; no global external history claim.'])
    provenance = dict(schema='phase4a_t0_offline_dataset_v1', features=list(FEATURES), contract=list(FEATURE_CONTRACT),
        phase3_owner=str(owner), phase1_owner=str(phase1), config_sha256=EXPECTED_CONFIG,
        selected_trial=complete['selected_trial'], selected_router_sha256=EXPECTED_SELECTED,
        source_references=sources, normalizer=normalizer_info, causal_evidence=CAUSAL_EVIDENCE,
        dataset_sha256={k: fingerprint(v) for k, v in datasets.items()},
        reward_or_action_features=False, direction_is_target_only=True,
        development_source_rule='Trial0 selected before classifier analysis; no pooling of repeated seed records.',
        secondary_role='Already inspected confirmation; descriptive only, never pristine test.',
        cumulative_initial_raw_value=0., cumulative_initial_normalized_value=float(moments.normalize([0., 0., 0.])[2]))
    return dict(datasets=datasets, ledger=ledger, checks=checks, provenance=provenance, cfg=cfg)


def matrix_inputs(x, y=None):
    x = np.asarray(x, dtype=float)
    require(x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(), 'Classifier accepts exactly three finite causal features.')
    if y is not None:
        require(np.isin(np.asarray(y), [0, 1]).all(), 'Invalid binary training labels.')
        y = np.asarray(y, dtype=int)
        require(y.shape == (len(x),) and set(y) == {0, 1}, 'Training labels require both BUY and SELL.')
    return x, y


def fit_classifier(x, y, model_name, random_seed):
    """No rewards/actions/directions beyond y, no evaluation population argument."""
    x, y = matrix_inputs(x, y)
    require(model_name in MODEL_FEATURES, 'Unknown predeclared model.')
    indices = MODEL_FEATURES[model_name]
    prior = float(y.mean()); coefficient = np.zeros(3); intercept = math.log(prior / (1 - prior))
    used_prior = bool(not indices or np.all(np.ptp(x[:, indices], axis=0) < 1e-12))
    if not used_prior:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(penalty='l2', C=1., solver='lbfgs', max_iter=2000,
                                 tol=1e-10, fit_intercept=True, class_weight=None, random_state=int(random_seed))
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            clf.fit(x[:, indices], y)
        coefficient[list(indices)] = clf.coef_[0]; intercept = float(clf.intercept_[0])
        require(np.isfinite(coefficient).all() and math.isfinite(intercept), 'Nonfinite fitted classifier.')
    return dict(model=model_name, coefficient=coefficient.tolist(), intercept=intercept,
        feature_order=list(FEATURES), selected_features=[FEATURES[i] for i in indices],
        orientation=['positive_buy' if v > 0 else 'negative_buy' if v < 0 else 'uninformative' for v in coefficient],
        constant_prior_fallback=used_prior, training_buy_prior=prior, random_seed=int(random_seed),
        fit_population=DEV, C=1., penalty='l2', solver='lbfgs', max_iter=2000, tol=1e-10,
        additional_preprocessing='none; frozen Phase1 moments only',
        approval='OFFLINE RESEARCH ONLY - NOT APPROVED FOR DEPLOYMENT')


def predict_probability(model, x):
    x, _ = matrix_inputs(x)
    require(model['feature_order'] == list(FEATURES), 'Classifier feature order mismatch.')
    coefficient = np.asarray(model['coefficient'], dtype=float)
    require(coefficient.shape == (3,) and np.isfinite(coefficient).all(), 'Invalid classifier coefficients.')
    score = x @ coefficient + float(model['intercept'])
    probability = np.exp(-np.logaddexp(0., -score))
    require(np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)), 'Invalid predicted probability.')
    return probability


def make_folds(seeds, y, random_seed=20261104):
    from sklearn.model_selection import StratifiedKFold
    seeds = np.asarray(seeds, dtype=np.int64); y = np.asarray(y, dtype=int)
    require(len(seeds) == len(y) and len(set(map(int, seeds))) == len(seeds), 'Cross-validation requires unique episode seeds.')
    require(set(y) == {0, 1} and min(np.bincount(y)) >= 5, 'Five folds require at least five episodes per class.')
    require(np.all(seeds[:-1] < seeds[1:]), 'Sort unique seeds before reproducible CV.')
    folds = np.full(len(y), -1, dtype=int); indices = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(random_seed))
    for fold, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y)):
        require(not set(seeds[train]) & set(seeds[test]) and np.all(folds[test] == -1), 'Fold seed leakage or duplicate OOF predictions.')
        folds[test] = fold; indices.append((train, test))
    require(np.all(folds >= 0), 'Missing out-of-fold predictions.')
    return folds, indices


def fit_development(rows, random_seed=20261104):
    require(all(r['population'] == DEV for r in rows), 'Only development records may enter fitting.')
    x, y, seeds = dataset_arrays(rows)
    folds, split = make_folds(seeds, y, random_seed)
    oof = {}; finals = {}; fold_models = []; fold_metrics = []
    for name in MODEL_FEATURES:
        prediction = np.full(len(y), np.nan)
        for fold, (train, heldout) in enumerate(split):
            model = fit_classifier(x[train], y[train], name, random_seed + fold)
            prediction[heldout] = predict_probability(model, x[heldout])
            fold_models.append(dict(fold=fold, model=model, train_seeds=seeds[train].tolist(), heldout_seeds=seeds[heldout].tolist()))
            fold_metrics.append(dict(model=name, fold=fold, train_count=len(train), heldout_count=len(heldout),
                **binary_metrics(y[heldout], prediction[heldout])))
        require(np.isfinite(prediction).all(), 'Incomplete OOF predictions.')
        oof[name] = prediction
        finals[name] = fit_classifier(x, y, name, random_seed)
    return dict(oof=oof, models=finals, fold_models=fold_models, folds=folds,
        split_membership=[dict(seed=int(s), fold=int(f)) for s, f in zip(seeds, folds)], fold_metrics=fold_metrics,
        development_dataset_sha256=fingerprint(rows), classifier_seed=int(random_seed))


def predict_secondary(fitted, rows):
    require(all(r['population'] == DIAGNOSTIC for r in rows), 'Wrong secondary population.')
    x, _, _ = dataset_arrays(rows)
    return {name: predict_probability(model, x) for name, model in fitted['models'].items()}


def divide(a, b):
    return None if b == 0 else float(a / b)


def binomial_interval(successes, count, confidence=.95):
    """Two-sided Clopper-Pearson; zero observed errors still have positive upper bound."""
    from scipy.stats import beta
    require(0 <= successes <= count and count >= 0, 'Invalid binomial counts.')
    if count == 0:
        return None
    alpha = 1 - confidence
    return [0. if successes == 0 else float(beta.ppf(alpha / 2, successes, count - successes + 1)),
            1. if successes == count else float(beta.ppf(1 - alpha / 2, successes + 1, count - successes))]


def validate_probabilities(y, probability):
    require(np.isin(np.asarray(y), [0, 1]).all(), 'Invalid binary metric labels.')
    y = np.asarray(y, dtype=int); p = np.asarray(probability, dtype=float)
    require(y.ndim == 1 and p.shape == y.shape and len(y) > 0 and set(y) <= {0, 1}, 'Invalid label/probability shapes.')
    require(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), 'Probabilities outside [0,1].')
    return y, p


def auc(y, score):
    from scipy.stats import rankdata
    positive = int(y.sum()); negative = len(y) - positive
    if not positive or not negative:
        return None
    ranks = rankdata(score, method='average')
    return float((ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def average_precision(y, probability):
    positive = int(y.sum())
    if not positive:
        return None
    order = np.argsort(-probability, kind='mergesort'); sorted_p = probability[order]
    endpoint = np.r_[np.flatnonzero(np.diff(sorted_p)), len(y) - 1]
    true_positive = np.cumsum(y[order])[endpoint]
    recall = true_positive / positive; precision = true_positive / (endpoint + 1)
    return float(np.sum(np.diff(np.r_[0., recall]) * precision))


def calibration_bins(y, probability, n_bins=10, intervals=False):
    bins = np.minimum((probability * n_bins).astype(int), n_bins - 1)
    rows = []
    for index in range(n_bins):
        mask = bins == index; count = int(mask.sum()); buy = int(y[mask].sum())
        rows.append(dict(bin=index, lower=index / n_bins, upper=(index + 1) / n_bins, count=count,
            mean_probability=float(probability[mask].mean()) if count else None,
            observed_buy_rate=divide(buy, count),
            observed_buy_CI95=binomial_interval(buy, count) if intervals and count else None))
    return rows


def binary_metrics(y, probability):
    y, p = validate_probabilities(y, probability); buy = y == 1; pred = p >= .5
    tp = int(np.sum(buy & pred)); fn = int(np.sum(buy & ~pred)); fp = int(np.sum(~buy & pred)); tn = int(np.sum(~buy & ~pred))
    buy_recall = divide(tp, tp + fn); sell_recall = divide(tn, tn + fp)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    bins = calibration_bins(y, p)
    ece = sum(v['count'] * abs(v['mean_probability'] - v['observed_buy_rate']) for v in bins if v['count']) / len(y)
    return dict(episodes=len(y), buy_episodes=int(buy.sum()), sell_episodes=int((~buy).sum()),
        accuracy=float((tp + tn) / len(y)), balanced_accuracy=None if buy_recall is None or sell_recall is None else (buy_recall + sell_recall) / 2,
        buy_precision=divide(tp, tp + fp), buy_recall=buy_recall, sell_precision=divide(tn, tn + fn), sell_recall=sell_recall,
        roc_auc=auc(y, p), pr_auc_buy=average_precision(y, p), pr_auc_sell=average_precision(1 - y, 1 - p),
        brier=float(np.mean((p - y) ** 2)), log_loss=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        ece=float(ece), mean_predicted_buy=float(p.mean()), buy_to_sell_error=divide(fn, tp + fn),
        confusion_matrix_BUY_SELL=[[tp, fn], [fp, tn]],
        confusion_order=dict(rows=['BUY', 'SELL'], columns=['pred_BUY', 'pred_SELL']))


def derived_seed(base, *labels):
    return int.from_bytes(hashlib.sha256((str(base) + '|' + '|'.join(map(str, labels))).encode()).digest()[:8], 'little')


def bootstrap_metrics(y, p, replicates=10000, seed=0):
    y, p = validate_probabilities(y, p)
    require(replicates >= 100, 'Use at least100 bootstrap replicates; research default10000.')
    rng = np.random.default_rng(seed); collected = {k: [] for k in METRIC_KEYS}
    for _ in range(replicates):
        index = rng.integers(0, len(y), len(y)); value = binary_metrics(y[index], p[index])
        for key in METRIC_KEYS:
            if value[key] is not None:
                collected[key].append(value[key])
    return {k: dict(lower=float(np.quantile(v, .025)), upper=float(np.quantile(v, .975)), valid_resamples=len(v))
            if v else dict(lower=None, upper=None, valid_resamples=0) for k, v in collected.items()}


def probability_summary(y, p):
    out = {}
    for label, value in [('BUY', 1), ('SELL', 0)]:
        x = p[y == value]
        out[label] = dict(count=len(x), mean=float(x.mean()) if len(x) else None,
            quantiles=np.quantile(x, [0., .01, .05, .25, .5, .75, .95, .99, 1.]).tolist() if len(x) else None)
    return out


def select_assignments(probability, t_a=None, t_f=None, always_g=False):
    p = np.asarray(probability, dtype=float)
    require(p.ndim == 1 and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), 'Invalid selective probabilities.')
    if always_g:
        return np.full(len(p), 'G', dtype='<U1')
    require(t_a is not None and t_f is not None and 0 <= t_a < t_f <= 1, 'Require0<=t_A<t_F<=1.')
    return np.where(p <= t_a, 'A', np.where(p >= t_f, 'F', 'G'))


def selective_metrics(y, assignments, intervals=True):
    y = np.asarray(y, dtype=int); a = np.asarray(assignments)
    require(len(y) > 0 and y.shape == a.shape and set(y) <= {0, 1} and set(a) <= {'F', 'G', 'A'}, 'Invalid selective labels.')
    buy = y == 1; sell = ~buy; f = a == 'F'; g = a == 'G'; adverse = a == 'A'
    nb = int(buy.sum()); ns = int(sell.sum()); na = int(adverse.sum()); nf = int(f.sum()); covered = int((~g).sum())
    false_a = int((buy & adverse).sum()); false_f = int((sell & f).sum()); correct = int((buy & f).sum() + (sell & adverse).sum())
    return dict(episodes=len(y), buy_episodes=nb, sell_episodes=ns, F_count=nf, G_count=int(g.sum()), A_count=na,
        F_fraction=float(f.mean()), G_fraction=float(g.mean()), A_fraction=float(adverse.mean()),
        coverage=float((~g).mean()), abstention_rate=float(g.mean()), correct_target_coverage=correct / len(y),
        buy_target_coverage=divide(int((buy & f).sum()), nb), sell_target_coverage=divide(int((sell & adverse).sum()), ns),
        buy_nonabstained_coverage=divide(int((buy & ~g).sum()), nb), sell_nonabstained_coverage=divide(int((sell & ~g).sum()), ns),
        a_false_activation_on_buy=divide(false_a, nb), f_false_activation_on_sell=divide(false_f, ns),
        a_false_buy_count=false_a, f_false_sell_count=false_f,
        a_conditional_wrong_regime=divide(false_a, na), f_conditional_wrong_regime=divide(false_f, nf),
        selected_error_rate=divide(false_a + false_f, covered),
        A_on_BUY_CI95=binomial_interval(false_a, nb) if intervals else None,
        F_on_SELL_CI95=binomial_interval(false_f, ns) if intervals else None,
        A_conditional_wrong_CI95=binomial_interval(false_a, na) if intervals else None,
        F_conditional_wrong_CI95=binomial_interval(false_f, nf) if intervals else None,
        A_zero_coverage=na == 0, F_zero_coverage=nf == 0,
        confusion_BUY_SELL_by_F_G_A=[[int((buy & m).sum()) for m in (f, g, adverse)],
                                    [int((sell & m).sum()) for m in (f, g, adverse)]])


def select_thresholds(y, oof_p, *, max_a_upper=.05, max_f_upper=.10, max_a_wrong_upper=.10, min_a=5, min_f=5):
    """Development OOF only. Fixed diagnostic tolerances, never economic optimization."""
    y, p = validate_probabilities(y, oof_p)
    require(set(y) == {0, 1} and 0 < max_a_upper <= 1 and 0 < max_f_upper <= 1
            and 0 < max_a_wrong_upper <= 1 and min_a >= 1 and min_f >= 1,
            'Invalid predeclared selective feasibility settings.')
    grid = []
    for ta in TA_GRID:
        for tf in TF_GRID:
            stats = selective_metrics(y, select_assignments(p, ta, tf))
            eligible = (stats['A_count'] >= min_a and stats['F_count'] >= min_f
                and stats['A_on_BUY_CI95'][1] <= max_a_upper and stats['F_on_SELL_CI95'][1] <= max_f_upper)
            eligible = eligible and stats['A_conditional_wrong_CI95'] is not None and stats['A_conditional_wrong_CI95'][1] <= max_a_wrong_upper
            grid.append(dict(population=DEV, t_A=ta, t_F=tf, eligible=eligible, **stats))
    candidates = [v for v in grid if v['eligible']]
    chosen = min(candidates, key=lambda v: (-v['correct_target_coverage'], v['A_on_BUY_CI95'][1],
        v['F_on_SELL_CI95'][1], v['t_A'], -v['t_F'])) if candidates else None
    setting = dict(mode='selective' if chosen else 'always_G_no_feasible_pair',
        t_A=chosen['t_A'] if chosen else None, t_F=chosen['t_F'] if chosen else None,
        selected_on=DEV, grid_A=list(TA_GRID), grid_F=list(TF_GRID), max_A_false_BUY_upper=max_a_upper,
        max_F_false_SELL_upper=max_f_upper, min_A_selected=min_a, min_F_selected=min_f,
        max_A_conditional_wrong_upper=max_a_wrong_upper,
        objective='Max correct target coverage subject to fixed descriptive binomial upper-bound constraints; tie A-risk,F-risk,tA,-tF.',
        economic_optimality_claim=False, coverage_is_deployment_approved=False,
        warning='OOF threshold selection is adaptive; post-selection bounds are descriptive, not guaranteed risk control.')
    return setting, grid


def selector_for(setting, p):
    require(setting['selected_on'] == DEV, 'Thresholds not development-selected.')
    return select_assignments(p, setting['t_A'], setting['t_F'], always_g=setting['mode'] != 'selective')


def bootstrap_selective(y, assignments, replicates, seed):
    rng = np.random.default_rng(seed); y = np.asarray(y); assignments = np.asarray(assignments)
    keys = ('coverage', 'buy_target_coverage', 'sell_target_coverage', 'a_false_activation_on_buy',
            'f_false_activation_on_sell', 'selected_error_rate', 'A_fraction', 'F_fraction')
    collected = {k: [] for k in keys}
    for _ in range(replicates):
        i = rng.integers(0, len(y), len(y)); row = selective_metrics(y[i], assignments[i], intervals=False)
        for key in keys:
            if row[key] is not None:
                collected[key].append(row[key])
    return {k: dict(lower=float(np.quantile(v, .025)), upper=float(np.quantile(v, .975)), valid_resamples=len(v))
            if v else dict(lower=None, upper=None, valid_resamples=0) for k, v in collected.items()}


def classifier_config(args):
    return dict(schema='phase4a_offline_classifier_study_v1', features=list(FEATURES),
        models=list(MODEL_FEATURES), C=1., penalty='l2', solver='lbfgs', max_iter=2000, tol=1e-10,
        new_preprocessing='none', frozen_normalizer_sha256=EXPECTED_NORMALIZER, five_fold_stratified=True,
        classifier_seed=args.classifier_seed, bootstrap_seed=args.bootstrap_seed,
        bootstrap_replicates=args.bootstrap_replicates, bootstrap_unit='unique episode seed',
        bootstrap_scope='Conditional on persisted fitted/OOF predictions; no repeated model refitting. OOF training-dependence and fitting uncertainty not fully captured.',
        max_A_false_BUY_upper=args.max_a_false_buy_upper, max_F_false_SELL_upper=args.max_f_false_sell_upper,
        max_A_conditional_wrong_upper=args.max_a_conditional_wrong_upper,
        min_A_selected=args.min_a_selected, min_F_selected=args.min_f_selected,
        threshold_grid_A=list(TA_GRID), threshold_grid_F=list(TF_GRID),
        probability_BUY_threshold=.5, probability_tie_rule='BUY at p>=.5', calibration_bins=10,
        outcome_triage=dict(weak_AUC=.75, weak_AUC_bootstrap_lower=.65, strong_AUC=.90,
            strong_Brier_max=.15, strong_ECE_max=.10, strong_coverage_min=.25,
            qualification='Predeclared descriptive diagnostics only; not deployment acceptance or execution-success criteria.'),
        no_test_feedback=True, final_test_run=False, simulator_run=False, expert_inference_run=False)


def analyze(context, args):
    dev = context['datasets'][DEV]; secondary = context['datasets'][DIAGNOSTIC]
    fitted = fit_development(dev, args.classifier_seed)
    # Freeze operating points BEFORE any secondary label-dependent statistics.
    _, yd, _ = dataset_arrays(dev)
    setting, grid = select_thresholds(yd, fitted['oof']['logistic_3'], max_a_upper=args.max_a_false_buy_upper,
        max_f_upper=args.max_f_false_sell_upper, max_a_wrong_upper=args.max_a_conditional_wrong_upper,
        min_a=args.min_a_selected, min_f=args.min_f_selected)
    model_digest_before = fingerprint(fitted['models']); threshold_digest_before = fingerprint(setting)
    diagnostic_predictions = predict_secondary(fitted, secondary)
    populations = {DEV: fitted['oof'], DIAGNOSTIC: diagnostic_predictions}
    metrics = {}; selections = {}; prediction_rows = []
    for pop, predictions in populations.items():
        rows = context['datasets'][pop]; _, y, _ = dataset_arrays(rows); metrics[pop] = {}; selections[pop] = {}
        p3 = predictions['logistic_3']; assigned = selector_for(setting, p3)
        for name, probability in predictions.items():
            print(f'[offline classification] {pop}/{name}: {len(y)} unique seeds; bootstrap {args.bootstrap_replicates}', flush=True)
            m = binary_metrics(y, probability)
            error_count = m['confusion_matrix_BUY_SELL'][0][1]
            metrics[pop][name] = dict(point=m, bootstrap_CI95=bootstrap_metrics(y, probability,
                args.bootstrap_replicates, derived_seed(args.bootstrap_seed, pop, name)),
                BUY_to_SELL_exact_CI95=binomial_interval(error_count, m['buy_episodes']),
                calibration_bins=calibration_bins(y, probability, intervals=True), probability_summary=probability_summary(y, probability))
        for label, choice in [('always_G', np.full(len(y), 'G')), ('binary_FA', np.where(p3 >= .5, 'F', 'A')),
                              ('development_selected_FGA', assigned)]:
            selections[pop][label] = dict(point=selective_metrics(y, choice),
                bootstrap_CI95=bootstrap_selective(y, choice, args.bootstrap_replicates,
                                                 derived_seed(args.bootstrap_seed, pop, label)))
        for i, row in enumerate(rows):
            prediction_rows.append(dict(seed=row['seed'], population=pop, source=row['source'], native_direction=row['native_direction'],
                y=row['y'], initial_time=row['initial_time'], raw_MOF=row['raw_signals'][0], raw_short_drift=row['raw_signals'][1],
                raw_cumulative_change=row['raw_signals'][2], z_MOF=row['normalized_signals'][0], z_short_drift=row['normalized_signals'][1],
                z_cumulative_change=row['normalized_signals'][2], fold=int(fitted['folds'][i]) if pop == DEV else None,
                selective_assignment=str(assigned[i]), binary_assignment='F' if p3[i] >= .5 else 'A',
                provenance_reference=row['provenance_reference'],
                **{name + '_p_BUY': float(v[i]) for name, v in predictions.items()}))
    require(fingerprint(fitted['models']) == model_digest_before and fingerprint(setting) == threshold_digest_before,
            'Secondary data modified fitted models or thresholds.')
    return dict(config=classifier_config(args), fitted=fitted, metrics=metrics, setting=setting, threshold_grid=grid,
        selections=selections, predictions=prediction_rows, no_secondary_feedback_guard_passed=True,
        historical_proxy_costs=dict(source='Previously inspected Phase2A confirmation aggregate deltas; not transported counterfactual outcomes.',
            F_minus_G_BUY=.139768, F_minus_G_SELL=-.736561, A_minus_G_BUY=-2.753668, A_minus_G_SELL=.298024,
            A_selected_BUY_fraction_break_even=.298024 / (.298024 + 2.753668),
            used_for_fitting=False, used_for_threshold_selection=False, realized_selector_reward_computed=False,
            warning='Break-even selected-class mixture is a historical proxy, not P(BUY) threshold or statewise execution cost.'))


def validate_output_path(output, protected_roots, expected_parent=None):
    output = Path(output).resolve()
    if expected_parent is not None:
        require(output.parent == Path(expected_parent).resolve(), 'Output must be a new direct child of regime_market_runs.')
    require(output.parent.is_dir(), 'Output parent must already exist; use a new child of regime_market_runs.')
    require(not output.exists(), 'Output already exists; refusing overwrite or resume.')
    for root in protected_roots:
        root = Path(root).resolve()
        require(not output.is_relative_to(root) and not root.is_relative_to(output), 'Output overlaps protected research assets.')
    return output


def write_new(path, value):
    with Path(path).open('xb') as stream:
        stream.write(value); stream.flush(); os.fsync(stream.fileno())


def write_json(path, value):
    write_new(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_csv(path, rows):
    require(bool(rows), 'Refusing empty CSV output.')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(jsonable(v), allow_nan=False) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})
    write_new(path, stream.getvalue().encode())


def fmt(value):
    return 'N/A' if value is None else f'{value:.6f}'


def md_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def report(context, result):
    tables = []
    for pop, models in result['metrics'].items():
        table = md_table(['Model', 'BUY/SELL', 'Accuracy', 'Balanced accuracy', 'ROC-AUC', 'AP BUY/SELL', 'Brier', 'Log loss', 'BUY→SELL', 'CI95 exact'],
            [[name, f"{v['point']['buy_episodes']}/{v['point']['sell_episodes']}",
              *[fmt(v['point'][k]) for k in ('accuracy', 'balanced_accuracy', 'roc_auc')],
              fmt(v['point']['pr_auc_buy']) + '/' + fmt(v['point']['pr_auc_sell']),
              fmt(v['point']['brier']), fmt(v['point']['log_loss']), fmt(v['point']['buy_to_sell_error']),
              str(v['BUY_to_SELL_exact_CI95'])] for name, v in models.items()])
        tables.append('### ' + pop + '\n\n' + table)
    selected_tables = []
    for pop, modes in result['selections'].items():
        selected_tables.append('### ' + pop + '\n\n' + md_table(
            ['Mode', 'F/G/A counts', 'BUY target coverage', 'SELL target coverage', 'A false on BUY', 'F false on SELL', 'Abstain', 'A false CI95'],
            [[name, '/'.join(str(m['point'][k]) for k in ('F_count', 'G_count', 'A_count')),
              *[fmt(m['point'][k]) for k in ('buy_target_coverage', 'sell_target_coverage', 'a_false_activation_on_buy',
                'f_false_activation_on_sell', 'abstention_rate')], str(m['point']['A_on_BUY_CI95'])] for name, m in modes.items()]))
    metrics = result['metrics'][DEV]['logistic_3']; point = metrics['point']; interval = metrics['bootstrap_CI95']['roc_auc']
    selective = result['selections'][DEV]['development_selected_FGA']['point']; setting = result['setting']
    # These are predeclared descriptive triage rules, not publication or deployment standards.
    if point['roc_auc'] is None or point['roc_auc'] < .75 or interval['lower'] is None or interval['lower'] < .65:
        outcome = 'Outcome3 — thông tin phân biệt yếu hoặc chưa chắc chắn theo tiêu chí mô tả định trước.'
        next_step = 'Rà soát signal semantics và information availability trước khi đổi kiến trúc Router.'
    elif setting['mode'] != 'selective' or selective['A_count'] == 0 or selective['A_on_BUY_CI95'][1] > setting['max_A_false_BUY_upper']:
        outcome = 'Outcome2 — discrimination khá nhưng chưa chứng minh được A activation đủ an toàn với coverage hữu ích.'
        next_step = 'Nghiên cứu cost-sensitive abstention/coverage của A trên development mới trước execution benchmark.'
    else:
        outcome = 'Outcome4 — direction có thể dự đoán; economic usefulness vẫn chưa được xác minh.'
        next_step = 'Đề xuất một native episode-level frozen-selector experiment nhỏ, giữ classifier/thresholds cố định và matched G/F/A controls; chưa triển khai trong Phase4A.'
    frozen = result['fitted']['models']['logistic_3']
    strong_support = (point['roc_auc'] >= .90 and point['brier'] <= .15 and point['ece'] <= .10
                      and selective['coverage'] >= .25 and setting['mode'] == 'selective')
    return f'''# PHASE 4A — CAUSAL ORACLE FEASIBILITY

## 1. Kết luận và phạm vi

**{outcome}** Đây là information-feasibility study, không đo execution performance của selector. Strong-information flag theo tiêu chí định trước: {strong_support}. Flag này chỉ mô tả: OOF AUC≥.90, Brier≤.15, ECE≤.10, selective coverage≥.25 và có operating point hợp lệ. Các cutoffs là thiết kế chẩn đoán, không phải chuẩn chấp thuận triển khai. Secondary không được dùng quyết định outcome, chọn feature, fit hoặc threshold. F4 luôn là **Not established by offline classification alone**.

## 2. Integrity và population

96 trial sources và5confirmation+3controls được hash/seal verify. Development256unique seeds430000000–430000255 lấy từtrial0; secondary512unique seeds440000000–440000511 lấy từselected R2 trial{context['provenance']['selected_trial']}. Không nhân sample size từ repeated policies. Raw t0/direction phải khớp theo exact seed trên mọi source; nếu mismatch script dừng. Cả hai populations đã được nghiên cứu trước; 440M không phải pristine blind test. Final-test data không được mở hoặc chạy.

## 3. Causal information audit

Input order cố định [obs63,10obs66,10obs3]. Total MOF là signed requested-volume imbalance của processed log inclusive[t−15,t], không phải filled/external flow. Short drift dùng native bisect_left(logtimes,t−15) và có warm-up; không thay bằng snapshot difference. Cumulative dùng reset reference sau warm-up; raw C0=0 và zC0={context['provenance']['cumulative_initial_normalized_value']:.9f}, không phải0. Feature C vì thế là hằng tại t0, không có discrimination riêng; vẫn giữ đúng ba chiều đã duyệt.

First observation đi trước policy action. Execution inventory20 và cross-policy t0 parity kiểm tra điều này trên saved records; own orders của episode hiện tại chưa làm nhiễm t0. Native MOF ở các bước sau có own-order contamination nhưng không dùng trong study. Direction không là input trực tiếp; các market effects trong warm-up là evidence hợp lệ trong simulator. Strategic direction cố định, cường độ tạo lệnh và same-seed RNG instances tạo nguy cơ generator-specific shortcut; chưa chứng minh forecast này portable sang thị trường thật hay simulator khác. Không có future/terminal price hoặc reward input.

Giới hạn live deployment: price signals cần quote history causal và reset reference nhất quán; cold start không có warm-up history thì chưa tái tạo được cùng inputs. Native requested market volume không mặc nhiên có trên public executed-trade feed. Chưa xác minh được live requested-flow observability; không được thay bằng filled/trade MOF rồi giữ nguyên claim hoặc classifier. Causality trong native RLTE được phân biệt với deployability trên một exchange feed cụ thể.

Normalizer là Phase1 frozen-G training-side calibration1024episodes/7167valid decisions, gồm cả late decisions của các episode calibration độc lập. Đó là preprocessing offline cố định trước430M/440M, không phải đọc future của episode được dự đoán; không reconstructed original G400 moments, không refit. Index/scaling được truy qua source hashes và raw-normalized pairs; full67D observation không được lưu cho mọi seed nên chưa có independent native replay trong Phase4A. Source locations và exact hashes nằm ở dataset_provenance.json/input_sha256.json.

## 4. Classifier và validation

LogisticRegression L2,C=1,lbfgs,max_iter2000,tol1e−10, không hyperparameter search hay preprocessing mới. Five stratified folds trên unique sorted seeds; mọi sample có đúng một OOF prediction; train/test seeds không giao. Univariate baselines học orientation trong từng training fold; final orientation chỉ fit trên256development. Constant-only/majority dùng training prior, không chọn sign trên440M. Final model fit development-only rồi frozen; convergence warning làm fail closed.

Coefficients theo [M,D,C]: {frozen['coefficient']}; intercept={frozen['intercept']:.12g}. Đây là offline research artifact, không được duyệt deployment. Không có native direction/reward/actions trong X.

## 5. Classification metrics

{chr(10).join(tables)}

Các precision/recall, confusion matrices, probability quantiles, AP (non-interpolated PR-AUC) và bootstrap intervals đầy đủ trong classifier_metrics.json. Undefined precision lànull, không ép thành accuracy tốt. Phân tích BUY→SELL có denominatorBUY, exact Clopper–Pearson95% và bootstrap. Zero observed error vẫn có upper bound dương.

## 6. Calibration và uncertainty

10fixed equal-width probability bins, Brier/log loss/ECE, bin count và observed BUY confidence intervals; không Platt/isotonic refit. Bootstrap{result['config']['bootstrap_replicates']} lần ở unique episode level, resample(y,p) cùng nhau. Đây là conditional-on-predictions uncertainty, không bao trọn fitting variance hoặc dependence do CV train folds chồng nhau. OOF/secondary đều historical development evidence. Chưa có formal deployment probability/risk guarantee. Bin-level small counts được giữ, không pad hoặc chọn bins hậu nghiệm.

## 7. Selective F/G/A audit

Grid tA={list(TA_GRID)}, tF={list(TF_GRID)}, chỉ evaluate/tune trên OOF development. Chọn max correct-target coverage với CP upper(A onBUY)≤{setting['max_A_false_BUY_upper']}, CP upper(F onSELL)≤{setting['max_F_false_SELL_upper']}, CP upper(BUY trong A-selected)≤{setting['max_A_conditional_wrong_upper']}, tối thiểu{setting['min_A_selected']}A/{setting['min_F_selected']}F selected. Tie rule giữ trong config. Đây là risk tolerances mô tả định trước, không economic optimum; selected-grid OOF bounds chịu adaptive-selection optimism. Secondary chỉ áp dụng một frozen pair, không scan lại grid.

Setting: {json.dumps(setting, ensure_ascii=False)}

{chr(10).join(selected_tables)}

BUY target coverage=P(assignF|BUY), SELL target coverage=P(assignA|SELL); non-abstention coverage và conditional wrong-regime=P(BUY|assignA) lưu riêng. Không đánh đồng false-positive denominator với contamination của A selections. Nếu không có pair hợp lệ, fallback alwaysG được ghi là feasibility limitation; không nhận zero A errors như bằng chứng thành công.

## 8. Economic interpretation

Historical Phase2A aggregate deltas: F−G BUY+.139768, SELL−.736561; A−G BUY−2.753668, SELL+.298024. Nếu áp dụng cứng các aggregate proxy này, tỷ lệBUY trong tậpA-selected phải dưới≈{100 * result['historical_proxy_costs']['A_selected_BUY_fraction_break_even']:.2f}% mới hòa vốn proxy. Đây không là thresholdp tối ưu hay counterfactual statewise cost và không được dùng fit/chọn thresholds. **Không tính realized selector reward.** P(direction|z0) khác P(expert beatsG|z0); correct regime vẫn có thể là expert thuaG trên episode đó. Oracle lịch sử không là universal upper bound.

## 9. Decision framework và bước sau

{next_step} Strong-information flag, nếu có, hỗ trợ Outcome1 về information, đồng thời economic conclusion vẫn thuộc Outcome4. AUC cao nhưng A coverage0/không đạt risk tolerance phải ghi Outcome2. Không tự động đề xuất thêm BO, experts hoặc retraining. Secondary plots/tables chỉ mô tả transfer của frozen classifier; không được dùng sửa winner/threshold rồi gọi lại là independent.

## 10. Reproducibility và giới hạn

Config, source/dataset hashes, all fold membership, full coefficients/intercepts, fold models và predictions được xuất. Chỉ các artifacts trong input ledger được kiểm tra trước/sau lần phân tích này. complete.json chỉ được ghi cuối khi input hashes vẫn khớp; failure không tạo success receipt. Không có source/normalizer/checkpoint writes, simulator, expert inference, BO hoặc final-test execution.

![ROC](plots/roc.png)
![Precision-recall](plots/precision_recall.png)
![Calibration](plots/calibration.png)
![Confusion matrix](plots/confusion.png)
![Development coverage/error](plots/coverage_error.png)
'''


def make_plots(output, context, result):
    plots = output / 'plots'; plots.mkdir()
    os.environ['MPLCONFIGDIR'] = str(plots / '.mplcache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    figpr, axespr = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    figcal, axescal = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    figcm, axescm = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for j, pop in enumerate((DEV, DIAGNOSTIC)):
        _, y, _ = dataset_arrays(context['datasets'][pop])
        predictions = {name: np.array([r[name + '_p_BUY'] for r in result['predictions'] if r['population'] == pop]) for name in MODEL_FEATURES}
        for name, p in predictions.items():
            fpr, tpr, _ = roc_curve(y, p); precision, recall, _ = precision_recall_curve(y, p)
            axes[j].plot(fpr, tpr, label=name); axespr[j].plot(recall, precision, label=name)
        axes[j].plot([0, 1], [0, 1], 'k--', alpha=.4); axes[j].set(xlabel='False positive rate', ylabel='BUY recall', title=pop)
        axespr[j].axhline(y.mean(), color='k', linestyle='--', alpha=.4); axespr[j].set(xlabel='BUY recall', ylabel='BUY precision', title=pop)
        bins = result['metrics'][pop]['logistic_3']['calibration_bins']; nonempty = [v for v in bins if v['count']]
        axescal[j].plot([0, 1], [0, 1], 'k--'); axescal[j].plot([v['mean_probability'] for v in nonempty], [v['observed_buy_rate'] for v in nonempty], 'o-')
        for b in nonempty:
            axescal[j].annotate(str(b['count']), (b['mean_probability'], b['observed_buy_rate']), xytext=(3, 5), textcoords='offset points', fontsize=8)
        axescal[j].set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted P(BUY)', ylabel='Observed BUY fraction', title=pop)
        cm = np.array(result['metrics'][pop]['logistic_3']['point']['confusion_matrix_BUY_SELL']); axescm[j].imshow(cm, cmap='Blues')
        for (r, c), v in np.ndenumerate(cm):
            axescm[j].text(c, r, str(v), ha='center', va='center')
        axescm[j].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['BUY', 'SELL'], yticklabels=['BUY', 'SELL'], xlabel='Predicted', ylabel='True', title=pop)
    for ax in [*axes, *axespr]:
        ax.legend(fontsize=7)
    for fig, filename in [(fig, 'roc.png'), (figpr, 'precision_recall.png'), (figcal, 'calibration.png'), (figcm, 'confusion.png')]:
        fig.savefig(plots / filename, dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    grid = result['threshold_grid']
    dots = ax.scatter([r['a_false_activation_on_buy'] for r in grid], [r['coverage'] for r in grid],
                      c=[r['t_F'] for r in grid], cmap='viridis', alpha=.7)
    ax.set(xlabel='A false activation on BUY (development OOF)', ylabel='Non-abstention coverage', title='Predeclared threshold grid; not economic reward')
    fig.colorbar(dots, ax=ax, label='t_F'); fig.savefig(plots / 'coverage_error.png', dpi=160); plt.close(fig)


def save_analysis(output, context, result, plots=True):
    output = validate_output_path(output, [Path(context['provenance']['phase3_owner']), Path(context['provenance']['phase1_owner'])], ROOT / 'regime_market_runs')
    context['ledger'].unchanged()
    output.mkdir(exist_ok=False)  # exclusive ownership; incomplete outputs are never silently resumed
    ledger = context['ledger']
    try:
        write_json(output / 'analysis_config.json', result['config'])
        write_json(output / 'integrity_verification.json', context['checks'])
        write_json(output / 'dataset_provenance.json', context['provenance'])
        write_json(output / 'classifier_metrics.json', result['metrics'])
        write_json(output / 'selective_routing_diagnostics.json', dict(thresholds=result['setting'], populations=result['selections'],
            secondary_feedback_guard=result['no_secondary_feedback_guard_passed'], economic_usefulness='Not established by offline classification alone.'))
        write_json(output / 'classifier_development_only.json', dict(approval='OFFLINE RESEARCH ONLY - NOT APPROVED FOR DEPLOYMENT',
            models=result['fitted']['models'], feature_order=list(FEATURES), frozen_normalizer_sha256=EXPECTED_NORMALIZER,
            development_dataset_sha256=result['fitted']['development_dataset_sha256'], config=result['config']))
        write_json(output / 'cross_validation_membership.json', dict(membership=result['fitted']['split_membership'], fold_models=result['fitted']['fold_models']))
        write_json(output / 'historical_proxy_costs.json', result['historical_proxy_costs'])
        write_csv(output / 'classification_predictions.csv', result['predictions'])
        write_csv(output / 'cross_validation_metrics.csv', result['fitted']['fold_metrics'])
        write_csv(output / 'threshold_analysis.csv', result['threshold_grid'])
        if plots:
            make_plots(output, context, result)
        markdown = report(context, result)
        if not plots:
            markdown = '\n'.join(line for line in markdown.splitlines() if not line.startswith('!['))
            markdown += '\nPlots disabled explicitly with --no-plots; linked image files are unavailable.\n'
        write_new(output / 'PHASE4A_FEASIBILITY_REPORT.md', markdown.encode())
        ledger.unchanged()
        write_json(output / 'input_sha256.json', ledger.hashes)
        output_hashes = {p.relative_to(output).as_posix(): file_hash(p) for p in sorted(output.rglob('*')) if p.is_file()}
        write_json(output / 'complete.json', dict(kind='phase4a_offline_analysis_complete', inputs_unchanged=True,
            config_sha256=fingerprint(result['config']), artifact_sha256=output_hashes,
            new_market_episodes=0, expert_inference_run=False, final_test_run=False,
            economic_usefulness_established=False, approved_for_deployment=False))
    except BaseException as error:
        if not (output / 'failure.json').exists():
            write_json(output / 'failure.json', dict(kind='incomplete_offline_analysis', error_type=type(error).__name__,
                message=str(error), completed=False, do_not_reuse_directory=True))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true', help='Read-only hashes, seals and t=0 dataset checks; no model fits or output directory.')
    mode.add_argument('--analyze', action='store_true', help='Fit offline classifiers and write a fresh analysis directory; never simulate.')
    parser.add_argument('--phase3-dir', type=Path, default=DEFAULT_PHASE3)
    parser.add_argument('--phase1-dir', type=Path, default=DEFAULT_PHASE1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--classifier-seed', type=int, default=20261104)
    parser.add_argument('--bootstrap-seed', type=int, default=20261105)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    parser.add_argument('--max-a-false-buy-upper', type=float, default=.05)
    parser.add_argument('--max-f-false-sell-upper', type=float, default=.10)
    parser.add_argument('--max-a-conditional-wrong-upper', type=float, default=.10)
    parser.add_argument('--min-a-selected', type=int, default=5)
    parser.add_argument('--min-f-selected', type=int, default=5)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args(argv)
    require(args.bootstrap_replicates >= 100 and args.classifier_seed >= 0 and args.bootstrap_seed >= 0, 'Invalid bootstrap/random settings.')
    return args


def main(argv=None):
    args = parse_args(argv)
    context = verify_artifacts(args.phase3_dir, args.phase1_dir)
    for relative in SOURCE_FILES:
        context['ledger'].add(source_path(relative))
    context['provenance']['implementation_sha256'] = {name: file_hash(source_path(name)) for name in SOURCE_FILES}
    context['provenance']['runtime'] = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'torch')})
    if args.preflight_only:
        context['ledger'].unchanged()
        print(json.dumps(dict(integrity=context['checks'], dataset_provenance=context['provenance'],
            input_sha256=context['ledger'].hashes), ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return
    validate_output_path(args.output_dir, [args.phase3_dir, args.phase1_dir], ROOT / 'regime_market_runs')
    result = analyze(context, args)
    save_analysis(args.output_dir, context, result, plots=not args.no_plots)
    print('Offline analysis complete; report: ' + str(args.output_dir / 'PHASE4A_FEASIBILITY_REPORT.md'), flush=True)


if __name__ == '__main__':
    main()
