"""Read-only preflight and generation-time provenance, without simulator imports.

Scripts load this module directly by file path so invalid inputs fail before
Gym, Ray, Torch, or market initialization. Hashes describe local source files;
they do not establish equivalence to Xu's published simulator or metrics.
"""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import numbers
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys


SCHEMA_VERSION = 1
ROUTER_FORMULA = 'RegimeMoE(1):weighted-evidence-v1'
PARTITION_KEYS = ('training_seeds', 'validation_seeds', 'test_seeds')
CHECKPOINT_FILES = ('manifest.json', 'F.pt', 'G.pt', 'A.pt')
FILL_COLUMNS = (
    'seed', 'fill_id', 'order_id', 'side', 'execution_time_ns', 'receipt_time_ns',
    'quantity', 'price_cents', 'entry_price_cents', 'pnl_cents',
    'decision_step',
)
ROOT = Path(__file__).resolve().parents[3]
_cost = runpy.run_path(str(Path(__file__).with_name('execution_cost.py')))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_seeds(values, name):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError('missing/nonempty seed partition required: ' + name)
    if any(isinstance(seed, bool) or not isinstance(seed, numbers.Integral)
           or seed < 0 or seed > 2 ** 32 - 1 for seed in values):
        raise ValueError(name + ' seeds must be nonnegative uint32 integers')
    result = [int(seed) for seed in values]
    if len(result) != len(set(result)):
        raise ValueError('duplicate seeds in ' + name)
    return result


def seed_partitions(metadata, evaluation=None):
    parts, used = {}, set()
    for key in PARTITION_KEYS:
        part = validate_seeds(metadata.get(key), key)
        if used.intersection(part):
            raise ValueError('checkpoint train/validation/test partitions overlap')
        used.update(part)
        parts[key] = part
    if evaluation is not None:
        seeds = validate_seeds(evaluation, 'evaluation')
        if used.intersection(seeds):
            raise ValueError('benchmark seeds overlap checkpoint train/validation/test seeds')
        parts['evaluation_seeds'] = seeds
    return parts


def inference_metadata(metadata):
    """Describe the actual frozen, stochastic inference contract in learning.py."""
    return dict(parameters_frozen=True, module_mode='eval', gradients=False,
                policy='SELL Logistic-Normal allocation',
                action_sampling='fixed diagonal Gaussian latent; logistic transform',
                gaussian_std=float(metadata['gaussian_std']),
                moe_rng='NumPy SeedSequence(market_seed).spawn(3)',
                generalist_rng='NumPy default_rng(market_seed)',
                router_formula=ROUTER_FORMULA, training_at_evaluation=False)


def validate_checkpoint(checkpoint, profile='xu2025'):
    checkpoint = Path(checkpoint)
    missing = [name for name in CHECKPOINT_FILES if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError('checkpoint is incomplete at {}: missing {}'.format(checkpoint, ', '.join(missing)))
    metadata = json.loads((checkpoint / 'manifest.json').read_text(encoding='utf-8'))
    if metadata.get('trained') is not True or metadata.get('market_profile') != profile:
        raise ValueError('checkpoint must be a trained {} bundle'.format(profile))
    if metadata.get('format_version') != 2 or metadata.get('router_formula') != ROUTER_FORMULA:
        raise ValueError('unsupported checkpoint format/router formula; require trained format-v2 bundle')
    seed_partitions(metadata)
    if metadata.get('action_dim') != 4 or isinstance(metadata.get('hidden_size'), bool) or not isinstance(metadata.get('hidden_size'), int) or metadata['hidden_size'] < 1:
        raise ValueError('invalid checkpoint model dimensions for SELL allocation')
    for key in ('observation_mean', 'observation_scale'):
        values = metadata.get(key)
        if not isinstance(values, list) or len(values) != 11 or any(
                isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or (key == 'observation_scale' and value <= 0)
                for value in values):
            raise ValueError('invalid checkpoint observation preprocessing: ' + key)
    std = metadata.get('gaussian_std')
    if isinstance(std, bool) or not isinstance(std, numbers.Real) or not math.isfinite(std) or std <= 0:
        raise ValueError('invalid checkpoint Gaussian scale')
    router = metadata.get('router', {})
    normalizer = router.get('normalizer', {}) if isinstance(router, dict) else {}
    if (normalizer.get('source') != 'training_only'
            or not isinstance(normalizer.get('sample_count'), int)
            or normalizer['sample_count'] < 2):
        raise ValueError('checkpoint lacks training-fitted router normalization')
    inferred = inference_metadata(metadata)
    if metadata.get('inference') is not None and metadata['inference'] != inferred:
        raise ValueError('checkpoint inference metadata differs from supported policy inference')
    return metadata


def effective_environment(profile, root=ROOT):
    """Capture profile arguments and source identities without importing ABIDES."""
    root = Path(root)
    config_path = root / 'abides-gym/abides_gym/execution/config.py'
    kwargs = runpy.run_path(str(config_path))['market_environment_kwargs'](profile)
    files = [config_path,
             root / 'abides-gym/abides_gym/envs/markets_execution_allocation.py',
             root / 'abides-gym/abides_gym/envs/markets_execution_environment_v0.py',
             root / 'abides-markets/abides_markets/configs/rmsc04.py']
    population = None
    if profile == 'xu2025':
        profile_path = root / 'abides-markets/abides_markets/configs/xu2025.py'
        files.append(profile_path)
        tree = ast.parse(profile_path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'parameters' for target in node.targets):
                population = ast.literal_eval(node.value)
                break
    config = dict(market_profile=profile, environment_kwargs=kwargs,
                  declared_background_population=population,
                  timing_contract=(dict(required_decisions=78, required_period_seconds=300,
                                        required_open='09:30:00', required_close='16:00:00',
                                        runtime_verification='required',
                                        full_period_compliance_established=False)
                                   if profile == 'xu2025' else None),
                  allocation_rounding='sequential_rint_last_share_active_majority_v1',
                  population_note='Declared profile defaults; runtime population requires separate verification.',
                  source_sha256={path.relative_to(root).as_posix(): digest(path) for path in files})
    config['sha256'] = value_digest(config)
    return config


def runtime_fingerprint(root=ROOT):
    root = Path(root)
    sources = {}
    for package in ('abides-core', 'abides-markets', 'abides-gym'):
        sources.update({path.relative_to(root).as_posix(): digest(path)
                        for path in sorted((root / package).rglob('*.py'))})
    sources.update({path.name: digest(path) for path in sorted(root.glob('*.py'))})
    versions = {'python': platform.python_version()}
    for name in ('numpy', 'scipy', 'pandas', 'torch', 'gym', 'ray', 'scikit-optimize', 'pomegranate'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    git = dict(revision=None, dirty=None, status=None)
    try:
        git['revision'] = subprocess.check_output(
            ['git', '-C', str(root), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL,
            timeout=5).decode().strip()
        git['status'] = subprocess.check_output(
            ['git', '-C', str(root), '--no-optional-locks', 'status', '--porcelain'],
            stderr=subprocess.DEVNULL, timeout=5).decode().splitlines()
        git['dirty'] = bool(git['status'])
    except (OSError, subprocess.SubprocessError):
        pass
    return dict(source_sha256=sources, source_tree_sha256=value_digest(sources),
                versions=versions, python_executable=sys.executable,
                platform=platform.platform(), git=git)


def generation_provenance(metadata, arguments, checkpoint=None, profile='xu2025',
                          runtime=None):
    return dict(schema_version=SCHEMA_VERSION, captured_at_utc=utc_now(),
                arguments=arguments, command_argv=list(sys.argv),
                environment=effective_environment(profile),
                seed_partitions=seed_partitions(metadata),
                inference=inference_metadata(metadata),
                runtime=runtime or runtime_fingerprint(),
                checkpoint_sha256=({name: digest(Path(checkpoint) / name) for name in CHECKPOINT_FILES}
                                   if checkpoint is not None else None),
                checkpoint_training_provenance=('recorded' if metadata.get('training_provenance') else 'legacy_missing'),
                research_readiness=dict(convergence_verified=False,
                                        stopping_criterion='not established',
                                        checkpoint_status=metadata.get('status', 'unspecified')))


def output_identity(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=digest(path), bytes=path.stat().st_size)


def validate_fill_records(records, row):
    """Check exported ledger independently of the evaluator and simulator."""
    quantity, pnl, reference = 0, 0.0, None
    for index, fill in enumerate(records, 1):
        def integer(key):
            # Do not round-trip nanosecond timestamps through float: ABIDES
            # timestamps exceed 2**53, where floats lose integer precision.
            raw = fill[key]
            if isinstance(raw, bool):
                raise ValueError('fill ledger noninteger ' + key)
            if isinstance(raw, numbers.Integral):
                return int(raw)
            # Permit lossless CSV-decoded integer strings, never decimal floats.
            if isinstance(raw, str) and re.fullmatch(r'[+-]?[0-9]+', raw):
                return int(raw)
            raise ValueError('fill ledger noninteger ' + key)

        if integer('seed') != int(row['seed']) or fill['side'] != 'SELL':
            raise ValueError('fill ledger seed/side mismatch')
        size = integer('quantity')
        if integer('fill_id') != index or integer('order_id') < 0 or size <= 0:
            raise ValueError('fill ledger identifiers/quantity invalid')
        execution, receipt = integer('execution_time_ns'), integer('receipt_time_ns')
        if execution < 0 or receipt < execution:
            raise ValueError('fill ledger receipt precedes exchange execution/invalid time')
        price, entry = float(fill['price_cents']), float(fill['entry_price_cents'])
        if not math.isfinite(price) or not math.isfinite(entry) or min(price, entry) <= 0:
            raise ValueError('fill ledger requires positive finite prices')
        if reference is not None and entry != reference:
            raise ValueError('fill ledger entry reference changed within episode')
        reference = entry
        value = size * (price - entry)
        if not math.isfinite(value) or not math.isclose(value, float(fill['pnl_cents']), abs_tol=1e-6):
            raise ValueError('fill ledger PnL arithmetic differs')
        quantity += size
        pnl += value
    if (len(records) != int(row['fill_count']) or quantity != int(row['fill_quantity'])
            or quantity != int(row['executed']) or quantity + int(row['remaining']) != 1000
            or not math.isclose(pnl, float(row['realized_fill_pnl']), rel_tol=1e-9, abs_tol=1e-6)
            or not math.isclose(pnl / 1000, float(row['slippage_reward']), rel_tol=1e-9, abs_tol=1e-6)
            or not math.isclose(float(row['reward']), float(row['slippage_reward']) + float(row['terminal_penalty']), rel_tol=1e-9, abs_tol=1e-6)):
        raise ValueError('fill ledger totals differ from aggregate row')
    cost = _cost['validated_cost'](row)
    if cost is not None:
        audited = _cost['cost_from_ledger'](records, 1000, row['steps'])
        if not math.isclose(cost, audited, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError('fill ledger execution_cost differs from aggregate row')
