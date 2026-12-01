"""Fit an isolated Temporal20 classifier and run the native five-policy 10K benchmark."""
from __future__ import annotations

from regimemoe.common.paths import new_run_owner

from regimemoe.common.paths import historical_python_source, project_path, recorded_location, source_path, verify_recorded_files

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('CUDA_CACHE_DISABLE', '1')

import numpy as np

from diagnostics import analyze_strategic_router_phase4b as statistics
from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history
from experiments.stationary import evaluate_strategic60_hybrid_vs_static_10k as filesystem
from regimemoe.routing.static import strategic_router_phase4b as c
from regimemoe.routing.temporal import temporal_router20 as t


RUNS = c.ROOT / 'regime_market_runs'
TRAIN = RUNS / 'strategic20_temporal_router_isolated_v1'
EVALUATION = RUNS / 'strategic20_five_policy_10k_v1'
HISTORICAL = RUNS / 'strategic20_phase4b_frozen_selector_v2'
BEFORE, AUDIT = 'workspace_inventory_before.json', 'seed_provenance.json'
NEW_SOURCES = tuple(source_path(name).relative_to(c.ROOT).as_posix() for name in
                    ('temporal_router20.py', 'run_temporal_router20.py', 'tests/test_temporal_router20.py'))
DEPENDENCIES = (*NEW_SOURCES, 'temporal_router60.py', 'strategic_router_phase4b.py',
    'evaluate_strategic_router_phase4b.py', 'analyze_strategic_router_phase4b.py', 'strategic_router_r1_common.py',
    'strategic_router_r1_signals.py', 'train_regime_moe_market_v6.py', 'rl_files/MOE.py',
    'simulation/agents.py', 'simulation/market_gym.py', 'config/config.py', 'regimemoe/common/paths.py')
COUNTS = dict(train=512, development=128, evaluation=10_000, smoke=12)
EVALUATION_ROLES = ('evaluation', 'smoke')
STARTS = dict(train=(3_310_000_000, 3_350_000_000), development=(3_320_000_000, 3_360_000_000),
              evaluation=(3_330_000_000, 3_370_000_000), smoke=(3_340_000_000, 3_380_000_000))


def candidate_blocks(starts):
    return {f'{role}_{start}': dict(start=start, capacity=10_000)
            for role, values in starts.items() for start in values}


CANDIDATES = candidate_blocks(STARTS)
WORKERS = 8
BATCH_SEEDS = 32
BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES, TIE_TOLERANCE = 20261106, 20_000, 1e-12
CONTRASTS = ((t.HYBRID, t.STATIC), (t.HYBRID, 'G20'), (t.STATIC, 'G20'), (t.HYBRID, 'F20'), (t.HYBRID, 'A20'))
PHASE4B_SHA = {'complete.json': 'b7557d5c6472c610f62808ff67e275130c8d6466e0607ba0ad3b8c2a5d0c6b23',
    'run_config.json': '9496d4c81d626df8cebe4f72b12504f62f9dba5421fb63d6b5fff9da0c93f153',
    'classifier_identity.json': '1d36a3145f0bfbe56c47ccc2aec299b556a4aa07a5e449f355e87176c1e718b0',
    'input_sha256.json': '54577b6ca18f9067745bc070752c72ddac89689c8788576f98abc06c8cd9ae1d'}
HISTORICAL_BLOBS = {'optimize_regime_moe_router.py': '2ffdc3df5e704b14db3a004b0c50bd83ea809ecd',
                    'evaluate_regime_moe_router.py': '4ee9fd1ed594b64788a7a6c4c4436e474a30f57d'}
HISTORICAL_DOCS = ('PHASE3_R2_IMPLEMENTATION_HANDOFF.md', 'PHASE4A_CAUSAL_ORACLE_FEASIBILITY_HANDOFF.md',
                   'PHASE4B_FROZEN_SELECTOR_IMPLEMENTATION_HANDOFF.md')


def load_static_reference():
    """Verify the sealed inference artifact and report unavailable historical prose."""
    ledger = c.InputLedger()
    done = ledger.json(HISTORICAL / 'complete.json', PHASE4B_SHA['complete.json'], sealed=True)
    record = ledger.json(HISTORICAL / 'run_config.json', PHASE4B_SHA['run_config.json'], sealed=True)
    identity = ledger.json(HISTORICAL / 'classifier_identity.json', PHASE4B_SHA['classifier_identity.json'])
    historical = ledger.json(HISTORICAL / 'input_sha256.json', PHASE4B_SHA['input_sha256.json'])
    config = record['config']
    c.require(done['schema'] == config['schema'] == c.SCHEMA and done['native_confirmation_episodes'] == 2560
              and c.fingerprint(config) == record['config_sha256'] == done['config_sha256']
              and config['input_sha256'] == historical and config['identity'] == identity
              and config['market'] == t.MARKET and config['deterministic'] is True and config['expert_batch_size'] == 1,
              'Historical Phase4B frozen inference reference changed.')
    archived, unavailable = {}, {}
    for name, digest in historical.items():
        path = c.recorded_path(name)
        relative = path.relative_to(c.ROOT).as_posix()
        if relative in HISTORICAL_BLOBS and not os.path.lexists(path):
            blob = HISTORICAL_BLOBS[relative]
            data = subprocess.check_output(['git', '--no-optional-locks', '-C', str(c.ROOT.parent), 'cat-file', 'blob', blob],
                                           env=dict(os.environ, GIT_NO_LAZY_FETCH='1'))
            c.require(hashlib.sha256(data).hexdigest() == digest, 'Historical Git blob checksum differs: ' + relative)
            archived[relative] = dict(git_blob=blob, sha256=digest)
        elif historical_python_source(path):
            continue  # recorded producer source, verified by the pinned historical input ledger
        elif path.is_file():
            ledger.add(path, digest)
        else:
            c.require(relative in HISTORICAL_DOCS and not os.path.lexists(path), 'Missing historical input: ' + relative)
            unavailable[relative] = digest
    recorded_hashes = {c.recorded_path(name): digest for name, digest in historical.items()}
    c.require(len(recorded_hashes) == len(historical) and all(
        recorded_hashes.get(c.recorded_path(name)) == digest for name, digest in config['source_sha256'].items()),
              'Historical executable provenance is not bound to the frozen classifier.')

    phase4a = ledger.json(c.PHASE4A / 'complete.json', c.PINS['phase4a_complete'])
    c.require(phase4a['kind'] == 'phase4a_offline_analysis_complete' and phase4a['inputs_unchanged'] is True
              and phase4a['new_market_episodes'] == 0 and phase4a['expert_inference_run'] is False and phase4a['final_test_run'] is False,
              'Phase4A completion evidence is invalid.')
    for name, digest in phase4a['artifact_sha256'].items():
        ledger.add(c.inside(c.PHASE4A, name), digest)
    cfg4 = ledger.json(c.PHASE4A / 'analysis_config.json')
    artifact = ledger.json(c.PHASE4A / 'classifier_development_only.json', c.PINS['classifier'])
    selection = ledger.json(c.PHASE4A / 'selective_routing_diagnostics.json', c.PINS['selection'])
    provenance = ledger.json(c.PHASE4A / 'dataset_provenance.json')
    source_integrity = ledger.json(c.PHASE4A / 'integrity_verification.json')
    normalizer = ledger.json(c.PHASE3 / 'run_config.json', sealed=True)['config']['frozen_normalizer']
    ledger.add(c.PHASE1 / 'r1_normalizer.pt', c.PINS['normalizer'])
    model = artifact['models']['logistic_3']
    thresholds = selection['thresholds']
    c.require(c.fingerprint(cfg4) == phase4a['config_sha256'] == c.PINS['phase4a_config']
              and source_integrity['status'] == 'PASS' and source_integrity['cross_policy_t0_raw_exact'] is True
              and source_integrity['cross_policy_direction_exact'] is True and source_integrity['secondary_used_for_fitting_or_thresholds'] is False
              and artifact['config'] == cfg4 and artifact['feature_order'] == list(c.FEATURES)
              and artifact['approval'] == 'OFFLINE RESEARCH ONLY - NOT APPROVED FOR DEPLOYMENT'
              and artifact['development_dataset_sha256'] == provenance['dataset_sha256']['development_oof']
              and artifact['frozen_normalizer_sha256'] == identity['normalizer_file_sha256'] == c.PINS['normalizer']
              and identity['normalizer_state_sha256'] == c.PINS['normalizer_state']
              and identity['classifier_sha256'] == c.PINS['classifier'] and identity['phase4a_complete_sha256'] == c.PINS['phase4a_complete']
              and identity['classifier_model'] == model and model['feature_order'] == model['selected_features'] == list(c.FEATURES)
              and model['fit_population'] == 'development_oof' and identity['positive_class'] == 'BUY'
              and model['additional_preprocessing'] == 'none; frozen Phase1 moments only'
              and identity['normalization'] == normalizer == provenance['normalizer']['frozen_moments']
              and normalizer['signs'] == [1., 1., 1.] and identity['frozen_experts'] == t.native.PINS
              and identity['thresholds'] == {key: thresholds[key] for key in ('t_A', 't_F')} == {'t_A': .2, 't_F': .6}
              and thresholds['selected_on'] == 'development_oof' and selection['secondary_feedback_guard'] is True,
              'Frozen Static-Old20 classifier, data lineage, orientation or normalization mismatch.')
    classifier = c.FrozenClassifier(tuple(model['coefficient']), float(model['intercept']), tuple(normalizer['mean']),
                                    tuple(normalizer['std']), c.PINS['classifier'])
    evidence = dict(identity=identity, phase4b_artifact_sha256=PHASE4B_SHA, verified_checkout_files=len(ledger.hashes),
        historical_code_verified_from_git=archived, historical_handoff_documents_unavailable=unavailable,
        verification_scope='Sealed frozen inference inputs. Full historical handoff document reconstruction is unavailable.')
    return classifier, ledger, evidence


@contextmanager
def allocation_lock():
    import fcntl
    with ExitStack() as stack:
        for name in ('.phase4b_seed_allocation.lock', '.strategic60_selector_allocation.lock'):
            stream = stack.enter_context((RUNS / name).open('rb'))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def exclusions(train=TRAIN, evaluation=EVALUATION):
    return [train, evaluation, *(c.ROOT / name for name in NEW_SOURCES)]


def choose_plan(audit, *, starts=STARTS, roles=tuple(COUNTS)):
    candidates = candidate_blocks(starts)
    c.require(audit['candidates'].keys() == candidates.keys(), 'Unexpected seed audit candidates.')
    chosen = {}
    for role, values in starts.items():
        for start in values:
            candidate = audit['candidates'][f'{role}_{start}']
            capacity = candidates[f'{role}_{start}']['capacity']
            end = start + capacity - 1
            c.require((candidate['seed_start'], candidate['capacity'], candidate['seed_end']) == (start, capacity, end)
                      and candidate['local_status'] == ('collision' if candidate['overlaps'] else 'no_local_collision_found')
                      and 0 <= start <= end < 2**32, 'Invalid audited seed extent.')
            if not candidate['overlaps']:
                chosen.setdefault(role, dict(start=start, capacity=capacity, count=COUNTS[role], seed_end=end))
    c.require(chosen.keys() == set(roles), 'No clean candidate block for one or more seed roles.')
    protected = [*c.FORBIDDEN, (3_260_000_000, 3_260_009_999)]
    for block in chosen.values():
        start, end = block['start'], block['seed_end']
        c.require(all(end < a or b < start for a, b in protected), 'Overlapping allocated seed blocks.')
        protected.append((start, end))
    return chosen


def seeds_for(plan, role):
    block = plan[role]
    return list(range(block['start'], block['start'] + block['count']))


def check_audit(before, audit, train=TRAIN, evaluation=EVALUATION):
    c.require(before['algorithm'] == 'sha256' and not before['links'] and audit['audit_schema'] == 'specialist_seed_preflight_v2'
              and audit['roots'] == [str(c.ROOT)] and set(audit['excluded']) == {str(p) for p in exclusions(train, evaluation)}
              and audit['global_history'] == 'unverified' and audit['machine_certifies_globally_unseen'] is False,
              'Workspace inventory or seed-audit scope changed.')
    audited = {}
    for row in audit['inventory']:
        name = Path(row['path']).relative_to(c.ROOT).as_posix()
        c.require(name not in audited and before['files'].get(name) == row['sha256'], 'Audit and baseline hashes differ: ' + name)
        audited[name] = row['sha256']
    skipped = {'.git', '__pycache__', '.venv', 'node_modules'}
    expected = {name for name in before['files'] if name not in NEW_SOURCES and not skipped.intersection(Path(name).parts)}
    c.require(audited.keys() == expected, 'Seed audit missed a pre-existing workspace file.')


def workspace_guard(before, sources, *, hash_files=False, train=TRAIN, evaluation=EVALUATION):
    expected = dict(before['files'])
    for name, digest in sources.items():
        c.require(expected.setdefault(name, digest) == digest, 'Input source changed since the baseline: ' + name)
    files, directories = filesystem.workspace_paths(train)
    excluded = evaluation.relative_to(c.ROOT).as_posix()
    files = {name for name in files if not name.startswith(excluded + '/')}
    directories = {name for name in directories if name != excluded and not name.startswith(excluded + '/')}
    different = sorted(files.symmetric_difference(expected) | directories.symmetric_difference(before['directories']))
    c.require(not different, 'Unexpected workspace paths outside the two new owners: ' + ', '.join(different[:10]))
    if hash_files:
        actual = filesystem.hashed_files(sorted(expected))
        changed = [name for name, sha in expected.items() if actual[name] != sha]
        c.require(not changed, 'Protected workspace file changed: ' + ', '.join(changed[:10]))
    return len(expected)


def artifact_hashes(owner):
    paths = sorted(owner.iterdir())
    c.require(all(path.is_file() and not path.is_symlink() and path.name != 'complete.json' for path in paths),
              'Unexpected artifact before sealing: ' + str(owner))
    return {path.name: c.sha(path) for path in paths}


def verify_seal(owner):
    done = c.read_sealed(owner / 'complete.json')
    names = done['artifact_sha256']
    c.require(done['schema'] == owner.name and {p.name for p in owner.iterdir()} == set(names) | {'complete.json'},
              'Sealed owner changed: ' + str(owner))
    for name, digest in names.items():
        c.require(Path(name).name == name and c.sha(owner / name) == digest, 'Sealed artifact changed: ' + name)
    return done


def read_or_audit(use_preflight, train=TRAIN, evaluation=EVALUATION, starts=STARTS):
    if use_preflight:
        c.require(train.is_dir() and {p.name for p in train.iterdir()} == {BEFORE, AUDIT},
                  'Expected a fresh audit-only Temporal20 owner.')
        return c.read_json(train / BEFORE), c.read_json(train / AUDIT)
    filesystem.fresh(train)
    before = filesystem.snapshot(train)
    print('[preflight] auditing local seed reservations and histories', flush=True)
    return before, audit_seed_history([c.ROOT], candidate_blocks(starts), exclude=exclusions(train, evaluation))


def manifest(owner, config, plan, roles):
    c.write_json(filesystem.fresh(owner / 'seed_manifest.json'), dict(schema=owner.name, config_sha256=c.fingerprint(config),
        seed_blocks={role: plan[role] for role in roles}, seeds={role: seeds_for(plan, role) for role in roles},
        audit_sha256=config['seed_audit_sha256'], global_history='unverified'), sealed=True)


def run_native(pool, provider, seeds, policies, static, model=None, *, capture=False, label=None):
    groups = {}
    c.require(len(seeds) == len(set(seeds)), 'Repeated native cohort seed.')
    for start in range(0, len(seeds), BATCH_SEEDS):
        batch = seeds[start:start + BATCH_SEEDS]
        episodes = [e for policy in policies for e in t.rollout_batch(pool, provider, batch, policy, static, model, capture=capture)]
        groups.update(t.matched_episodes(episodes, batch, policies))
        done = start + len(batch)
        if label and (done % 512 == 0 or done == len(seeds)):
            print(f'[{label}] {done:,}/{len(seeds):,} matched seeds, {done * len(policies):,} native episodes', flush=True)
    c.require(list(groups) == seeds, 'Incomplete native cohort.')
    return groups


def export_episodes(episodes):
    return [dict({key: value for key, value in e.items() if key != 'steps'},
                 initial_expert=e['steps'][0]['selected_expert'], initial_probability_buy=e['steps'][0]['probability_buy']) for e in episodes]


def fit_temporal(pool, provider, static, plan, config, train_owner=TRAIN):
    data = {}
    for role in ('train', 'development'):
        seeds = seeds_for(plan, role)
        groups = run_native(pool, provider, seeds, t.SOURCES, static, capture=True, label=f'collect/{role}')
        episodes = [group[policy] for group in groups.values() for policy in t.SOURCES]
        raw = t.pack_observations(episodes)
        c.require(len(raw['seed']) == sum(e['decisions'] for e in episodes), 'Missing captured pre-action observations.')
        data[role] = t.prepare_dataset(raw, seeds)
        stream = io.BytesIO()
        np.savez_compressed(stream, **raw)
        c.write_new(filesystem.fresh(train_owner / f'{role}_observations.npz'), stream.getvalue())
        c.write_csv(filesystem.fresh(train_owner / f'{role}_episodes.csv'), export_episodes(episodes))
    train, dev = data['train'], data['development']
    c.require(not set(train.seed) & set(dev.seed) and set(dev.y) == {0, 1}, 'Training/development separation or natural regime coverage failed.')
    mask = np.ones(len(train.y), dtype=bool)
    model = t.fit_classifier(train, mask)
    oof, folds = t.cross_validate(train, config['n_folds'])
    weights = t.training_weights(train, mask)
    metrics = dict(training_oof=t.classifier_metrics(train, oof),
        development=t.classifier_metrics(dev, model.probability(dev.x)),
        fitting_seed_count=len(set(train.seed)), development_seed_count=len(set(dev.seed)),
        cell_weight_mass={f'{direction}/{source}': float(weights[(train.y == y) & (train.source == source)].sum())
                          for y, direction in ((0, 'sell'), (1, 'buy')) for source in t.SOURCES})
    train_sha = c.sha(train_owner / 'train_observations.npz')
    c.write_json(filesystem.fresh(train_owner / 'normalizer.json'), dict(mean=model.mean, scale=model.scale, std_floor=t.FLOOR,
        feature_names=t.FEATURE_NAMES, fit_split='train', data_sha256=train_sha, weighting=config['training_weights']), sealed=True)
    c.write_json(filesystem.fresh(train_owner / 'model.json'), dict(coefficient=model.coefficient, intercept=model.intercept,
        feature_names=t.FEATURE_NAMES, classifier=t.MODEL_SETTINGS, fit_split='train', data_sha256=train_sha,
        normalizer_sha256=c.sha(train_owner / 'normalizer.json'), frozen=True), sealed=True)
    c.write_json(filesystem.fresh(train_owner / 'fold_manifest.json'), dict(folds=folds, cv_seed=t.CV_SEED), sealed=True)
    c.write_json(filesystem.fresh(train_owner / 'classifier_metrics.json'), metrics, sealed=True)
    print(f'[fit] frozen Temporal20, OOF AUC {metrics["training_oof"]["all"]["roc_auc"]:.6f}, '
          f'development AUC {metrics["development"]["all"]["roc_auc"]:.6f}', flush=True)


def load_temporal(config, plan, train=TRAIN):
    done = verify_seal(train)
    registered = c.read_sealed(train / 'seed_manifest.json')
    c.require(done['status'] == 'frozen' and done['config_sha256'] == registered['config_sha256'] == c.fingerprint(config)
              and registered['schema'] == train.name and registered['audit_sha256'] == config['seed_audit_sha256']
              and registered['seed_blocks'] == {role: plan[role] for role in ('train', 'development')}
              and registered['seeds'] == {role: seeds_for(plan, role) for role in ('train', 'development')},
              'Temporal20 completion or fit seed manifest mismatch.')
    model = c.read_sealed(train / 'model.json')
    normalizer = c.read_sealed(train / 'normalizer.json')
    c.require(model['frozen'] is True and model['normalizer_sha256'] == c.sha(train / 'normalizer.json')
              and model['feature_names'] == normalizer['feature_names'] == list(t.FEATURE_NAMES)
              and model['fit_split'] == normalizer['fit_split'] == 'train' and normalizer['std_floor'] == t.FLOOR
              and model['data_sha256'] == normalizer['data_sha256'] == c.sha(train / 'train_observations.npz')
              and model['classifier'] == t.MODEL_SETTINGS, 'Wrong frozen Temporal20 parameters or normalization provenance.')
    frozen = t.TemporalClassifier(tuple(normalizer['mean']), tuple(normalizer['scale']), tuple(model['coefficient']), model['intercept'])
    return frozen, dict(complete_sha256=c.sha(train / 'complete.json'), model_sha256=c.sha(train / 'model.json'),
                        normalizer_sha256=model['normalizer_sha256'], classifier_origin='new native Strategic20 fit')


def load_frozen_training(train, static_identity, expert_identity):
    config = c.read_sealed(train / 'config.json')
    c.require(config['schema'] == train.name and config['market'] == t.MARKET
              and config['feature_schema'] == c.plain(t.feature_schema()) and config['model_settings'] == t.MODEL_SETTINGS
              and config['collection_policies'] == list(t.SOURCES) and config['confirmations'] == t.CONFIRMATIONS
              and config['thresholds'] == {'t_A': .2, 't_F': .6} and config['expert_identity'] == expert_identity
              and config['global_history'] == 'unverified', 'Incompatible frozen Temporal20 scientific configuration.')
    for key in ('identity', 'phase4b_artifact_sha256'):
        c.require(config['static_reference'][key] == static_identity[key], 'Frozen Temporal20 Static-Old lineage changed.')
    recorded_sources = {source_path(name).relative_to(c.ROOT).as_posix() for name in config['source_sha256']}
    expected_sources = {source_path(name).relative_to(c.ROOT).as_posix() for name in DEPENDENCIES}
    c.require(expected_sources - {'regimemoe/common/paths.py'} <= recorded_sources <= expected_sources
              and len(recorded_sources) == len(config['source_sha256']), 'Frozen Temporal20 source provenance is incomplete.')
    verify_recorded_files(config['source_sha256'], c.sha)
    c.require(config['inventory_before_sha256'] == c.sha(train / BEFORE)
              and config['seed_audit_sha256'] == c.sha(train / AUDIT), 'Frozen Temporal20 seed evidence changed.')
    plan = config['seed_blocks']
    before = c.read_json(train / BEFORE)
    audit = c.read_json(train / AUDIT)
    c.require(set(plan) == {'train', 'development'} and before['algorithm'] == 'sha256' and not before['links']
              and audit['audit_schema'] == 'specialist_seed_preflight_v2' and audit['global_history'] == 'unverified'
              and [recorded_location(path) for path in audit['roots']] == [c.ROOT]
              and audit['machine_certifies_globally_unseen'] is False,
              'Invalid frozen Temporal20 training roles.')
    # Verify historical inventory closure using the producer's archived exclusions.
    # The active checkout and the new output owner have a separate audit below.
    archived_exclusions = {project_path(name).relative_to(c.ROOT).as_posix() for name in audit['excluded']}
    producer_sources = {name for name in archived_exclusions if name.endswith('.py')}
    archived_owners = archived_exclusions - producer_sources
    c.require(len(archived_owners) == 2 and all(Path(name).parent == Path('regime_market_runs') for name in archived_owners)
              and f'regime_market_runs/{train.name}' in archived_owners
              and any(Path(name).name.startswith('strategic20_five_policy_') for name in archived_owners)
              and {source_path(name).relative_to(c.ROOT).as_posix() for name in producer_sources} == set(NEW_SOURCES),
              'Invalid historical Temporal20 audit exclusions.')
    skipped = {'.git', '__pycache__', '.venv', 'node_modules'}
    expected = {name: digest for name, digest in before['files'].items()
                if name not in producer_sources and not skipped.intersection(Path(name).parts)}
    historical_root, = audit['roots']
    audited = {Path(row['path']).relative_to(historical_root).as_posix(): row['sha256'] for row in audit['inventory']}
    c.require(len(audited) == len(audit['inventory']) and audited == expected,
              'Frozen Temporal20 seed audit disagrees with the producer inventory.')
    for role, block in plan.items():
        start = block['start']
        entry = audit['candidates'][f'{role}_{start}']
        c.require(type(start) is int and 0 <= start <= 2**32 - 10_000
                  and block == dict(start=start, capacity=10_000, count=COUNTS[role], seed_end=start + 9_999)
                  and (entry['seed_start'], entry['seed_end'], entry['capacity']) == (start, start + 9_999, 10_000)
                  and entry['local_status'] == 'no_local_collision_found' and not entry['overlaps'],
                  'Frozen Temporal20 training allocation does not match its audit.')
    c.require(abs(plan['train']['start'] - plan['development']['start']) >= 10_000,
              'Frozen Temporal20 training and development allocations overlap.')
    model, identity = load_temporal(config, plan, train)
    lineage = dict(owner=str(train), config_sha256=c.fingerprint(config), seed_blocks=plan,
                   seed_manifest_sha256=c.sha(train / 'seed_manifest.json'), **identity)
    return config, model, identity, lineage


def without_snapshot(episode):
    return dict({key: value for key, value in episode.items() if key not in ('native_reset_sha256', 'steps')},
                steps=[{key: value for key, value in row.items() if key not in ('native_snapshot_sha256', 'native_rng_sha256')}
                       for row in episode['steps']])


def smoke_test(pool, provider, seeds, static, model):
    regular = run_native(pool, provider, seeds, t.POLICIES, static, model)
    directions = Counter(group[t.STATIC]['native_direction'] for group in regular.values())
    c.require(directions['buy'] and directions['sell'], 'Native smoke requires BUY and SELL coverage.')
    replay_seeds = [next(seed for seed, g in regular.items() if g[t.STATIC]['native_direction'] == label) for label in ('buy', 'sell')]
    traced = t.NativePool20(2, traced=True)
    try:
        first = run_native(traced, provider, replay_seeds, t.POLICIES, static, model)
        second = run_native(traced, provider, replay_seeds, t.POLICIES, static, model)
    finally:
        traced.close()
    snapshots = 0
    for seed in replay_seeds:
        difference = c.first_difference(first[seed], second[seed])
        c.require(difference is None, f'Native state/RNG replay mismatch at {seed}: {difference}')
        for policy in t.POLICIES:
            episode = first[seed][policy]
            difference = c.first_difference(regular[seed][policy], without_snapshot(episode))
            c.require(difference is None, f'V6/Phase4B native trajectory parity failed at {seed}/{policy}: {difference}')
            snapshots += 2 * (1 + len(episode['steps']))
    for group in regular.values():
        t.native_prefix(group[t.STATIC], group[t.HYBRID])
    return dict(status='passed', seeds=seeds, directions=directions, exact_initial_matches=len(seeds),
        native_smoke_episodes=len(seeds) * len(t.POLICIES), traced_seed_pairs=replay_seeds,
        exact_trace_worker_parity_episodes=len(replay_seeds) * len(t.POLICIES),
        exact_replay_episodes=len(replay_seeds) * len(t.POLICIES), native_state_rng_snapshots=snapshots,
        parent_rng_unchanged_per_decision=True)


def pair_rows(groups):
    pairs = []
    for seed, group in groups.items():
        static, hybrid = group[t.STATIC], group[t.HYBRID]
        prefix = t.native_prefix(static, hybrid)
        delta = hybrid['reward'] - static['reward']
        c.require(static['expert_switches'] == 0 and (hybrid['expert_switches'] > 0 or prefix['first_action_divergence'] is None),
                  'Hybrid action diverged without an expert change.')
        if prefix['first_action_divergence'] is None:
            c.require(delta == 0 and static['passive_fill_share'] == hybrid['passive_fill_share'], 'Identical actions gave different native outcomes.')
        pairs.append(dict(seed=seed, native_direction=static['native_direction'], hybrid_minus_static=delta,
            initial_expert=static['steps'][0]['selected_expert'], hybrid_switches=hybrid['expert_switches'],
            **prefix, **{p: group[p]['reward'] for p in t.POLICIES}))
    return pairs


def policy_metrics(episodes):
    distribution = statistics.distribution
    return dict(reward=distribution([e['reward'] for e in episodes]),
        completion_time=distribution([e['completion_time'] for e in episodes]),
        passive_fill_share=distribution([e['passive_fill_share'] for e in episodes]),
        completed_episodes=sum(e['remaining_inventory'] == 0 for e in episodes),
        completed_before_horizon=sum(e['completed_before_horizon'] for e in episodes))


def route_metrics(episodes):
    initial = Counter(e['steps'][0]['selected_expert'] for e in episodes)
    transitions = Counter((a['selected_expert'], b['selected_expert']) for e in episodes for a, b in zip(e['steps'], e['steps'][1:]))
    errors = Counter(e['native_direction'] for e in episodes for row in e['steps'] if row['specialist_error'])
    return dict(initial_expert_counts={k: initial[k] for k in 'GFA'}, initial_expert_frequencies={k: initial[k]/len(episodes) for k in 'GFA'},
        total_switches=sum(e['expert_switches'] for e in episodes), episodes_with_switch=sum(e['expert_switches'] > 0 for e in episodes),
        switch_count_distribution=Counter(e['expert_switches'] for e in episodes),
        expert_transitions={a: {b: transitions[a, b] for b in 'GFA'} for a in 'GFA'},
        A_on_BUY_decisions=errors['buy'], F_on_SELL_decisions=errors['sell'])


def summarize(groups, pairs):
    populations, diagnostics = {}, {}
    for label in ('ALL', 'BUY', 'SELL'):
        subset = [r for r in pairs if label == 'ALL' or r['native_direction'].upper() == label]
        c.require(len(subset) >= 2, 'Too few matched seeds in population: ' + label)
        delta = np.array([[row[a] - row[b] for a, b in CONTRASTS] for row in subset])
        rng = statistics.derived_seed(BOOTSTRAP_SEED, EVALUATION.name + '|' + label)
        draws = statistics.bootstrap_means(delta, BOOTSTRAP_REPLICATES, rng)
        cohorts = {policy: [groups[r['seed']][policy] for r in subset] for policy in t.POLICIES}
        populations[label] = dict(matched_seeds=len(subset), bootstrap_seed=rng,
            policies={p: policy_metrics(e) for p, e in cohorts.items()}, paired={
                f'{a} minus {b}': statistics.paired_statistics(delta[:, i], draws[:, i], TIE_TOLERANCE)
                for i, (a, b) in enumerate(CONTRASTS)})
        negative = sorted((r for r in subset if r['hybrid_switches'] and r['hybrid_minus_static'] < -TIE_TOLERANCE),
                          key=lambda r: r['hybrid_minus_static'])
        diagnostics[label] = dict(policies={p: route_metrics(e) for p, e in cohorts.items()},
            first_expert_divergence=Counter(r['first_expert_divergence'] if r['first_expert_divergence'] is not None else 'none' for r in subset),
            first_action_divergence=Counter(r['first_action_divergence'] if r['first_action_divergence'] is not None else 'none' for r in subset),
            switched_negative_count=len(negative), switched_negative_examples=negative[:20],
            largest_observed_degradation=min(0., float(delta[:, 0].min())),
            by_switching={key: statistics.distribution([r['hybrid_minus_static'] for r in subset if bool(r['hybrid_switches']) == yes])
                          for key, yes in (('switched', True), ('no_switch', False))})
    return dict(sample_std_ddof=1, bootstrap_base_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_unit='whole matched episode seed', tie_tolerance=TIE_TOLERANCE, populations=populations), diagnostics


def render_report(config, summary, diagnostics, smoke, integrity):
    groups = summary['populations']
    start = config['seed_blocks']['evaluation']['start']
    end = config['seed_blocks']['evaluation']['seed_end']
    lines = ['# Strategic20 · Five-policy native 10K evaluation', '',
        f'{summary["native_episodes"]:,} native SELL20 episodes on {start:,}–{end:,}. '
        f'CUDA with {config["runtime"]["workers"]} CPU simulator workers. '
        'G280, F140 and A260 are frozen. Static-Old20 uses the sealed Phase4A/4B classifier. Hybrid starts with the same '
        'decision and uses the frozen seven-feature Temporal20 classifier with two confirmations thereafter.', '',
        f'Temporal20 was fitted on {COUNTS["train"]} independent seeds and checked on {COUNTS["development"]} development seeds. '
        'The separate evaluation block had no observed local collision. Global history remains unverified.', '',
        '## A. Native performance', '',
        '| Policy | N | Mean | Sample std | BUY | SELL | Median | Worst 5% mean | Completion (s) | Passive fill |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for policy, row in groups['ALL']['policies'].items():
        r = row['reward']
        buy, sell = (groups[label]['policies'][policy]['reward']['mean'] for label in ('BUY', 'SELL'))
        lines.append(f'| {policy} | {r["n"]:,} | {r["mean"]:.6f} | {r["std"]:.6f} | {buy:.6f} | {sell:.6f} | '
                     f'{r["median"]:.6f} | {r["worst5pct_mean"]:.6f} | {row["completion_time"]["mean"]:.3f} | {row["passive_fill_share"]["mean"]:.2%} |')
    lines += ['', '## B. Paired reward differences', '',
        'Percentile CI95% from 20,000 whole-seed bootstrap replicates. Base seed 20261106 and tie tolerance 1e-12. '
        'Subgroup and secondary intervals are descriptive.', '',
        '| Group | N | Contrast | Mean Δ | CI95% | Win / loss / tie |', '|---|---:|---|---:|---|---|']
    for label, group in groups.items():
        for key, row in group['paired'].items():
            rates = ' / '.join(f'{row[k]:.2%}' for k in ('win_rate', 'loss_rate', 'tie_rate'))
            lines.append(f'| {label} | {row["n"]:,} | {key} | {row["mean"]:+.6f} | '
                         f'[{row["CI95"][0]:+.6f}, {row["CI95"][1]:+.6f}] | {rates} |')
    all_d = diagnostics['ALL']
    hybrid = all_d['policies'][t.HYBRID]
    lines += ['', '## C. Routing diagnostics', '',
        '| Group | Policy | Initial G / F / A | Total switches | Switched episodes | A-on-BUY | F-on-SELL |',
        '|---|---|---|---:|---:|---:|---:|']
    for label, diagnostic in diagnostics.items():
        for policy in (t.STATIC, t.HYBRID):
            row = diagnostic['policies'][policy]
            initial = ' / '.join(f'{row["initial_expert_frequencies"][key]:.2%}' for key in 'GFA')
            lines.append(f'| {label} | {policy} | {initial} | {row["total_switches"]:,} | {row["episodes_with_switch"]:,} | '
                         f'{row["A_on_BUY_decisions"]:,} | {row["F_on_SELL_decisions"]:,} |')
    lines += ['', 'Adjacent Hybrid decisions, including continued use of the same expert.', '',
              '| From / to | G | F | A |', '|---|---:|---:|---:|']
    for expert, transitions in hybrid['expert_transitions'].items():
        lines.append(f'| {expert} | ' + ' | '.join(f'{transitions[key]:,}' for key in 'GFA') + ' |')
    for name in ('first_expert_divergence', 'first_action_divergence'):
        counts = ', '.join(f'{count:,} at {step}' for step, count in all_d[name].items())
        lines += ['', f'{name.replace("_", " ").capitalize()} from Static by decision index has {counts}.']
    lines += ['',
        f'{all_d["switched_negative_count"]:,} switched episodes had a negative paired reward beyond tie tolerance. '
        f'The largest observed degradation was {all_d["largest_observed_degradation"]:+.6f}. '
        'Switch-conditioned outcomes describe observed paths. Causal effects require a controlled intervention.', '',
        '## D. Integrity', '',
        f'Exact t=0 selector matches across all {summary["matched_seeds"]:,} seeds. Smoke confirmed '
        f'{smoke["exact_trace_worker_parity_episodes"]} V6/Phase4B trajectory matches and {smoke["exact_replay_episodes"]} trace replays.', '',
        f'All {integrity["preexisting_files_verified"]:,} inventoried pre-existing files retained their SHA-256. '
        'The frozen inference identity is bound to the Phase4A/4B seals. The input receipt lists unavailable historical '
        'handoff documents and any historical Python bytes verified directly from Git.', '',
        'This benchmark measures stationary natural Strategic20 episodes. Dynamic changes in StrategicAgent direction require a separate study.', '']
    return '\n'.join(lines).encode('utf-8')


def run(mode, *, train=TRAIN, evaluation=EVALUATION, starts=STARTS, smoke_only=False, workers=WORKERS):
    filesystem.fresh(evaluation)
    if mode == 'fresh':
        filesystem.fresh(train)
    static, ledger, old_identity = load_static_reference()
    provider = t.FrozenExperts20('cuda')
    initial_states = provider.guard()
    sources = {path.relative_to(c.ROOT).as_posix(): c.sha(path)
               for path in map(source_path, DEPENDENCIES)}
    runtime = c.runtime()
    runtime.update(device='cuda', workers=workers, rollout_batch_seeds=BATCH_SEEDS, gpu_name=t.torch.cuda.get_device_name(0), expert_batch_size=1,
                   deterministic_algorithms=t.torch.are_deterministic_algorithms_enabled(), tf32_matmul=t.torch.backends.cuda.matmul.allow_tf32)
    print('[verified] Phase4A/4B frozen classifier, G280/F140/A260 and CUDA runtime', flush=True)

    with allocation_lock():
        filesystem.fresh(evaluation)
        if mode == 'evaluate':
            config, model, temporal_identity, lineage = load_frozen_training(train, old_identity, provider.identity)
            candidates = {role: starts[role] for role in (('smoke',) if smoke_only else EVALUATION_ROLES)}
            print('[preflight] auditing new Temporal20 evaluation seed capacities', flush=True)
            before, audit = filesystem.audited_snapshot(candidate_blocks(candidates))
            plan = choose_plan(audit, starts=candidates, roles=candidates)
            roles = tuple(candidates)
            workspace_guard(before, sources, train=None, evaluation=evaluation)
            c.require(all(block['seed_end'] < reserved['start'] or reserved['seed_end'] < block['start']
                          for block in plan.values() for reserved in config['seed_blocks'].values()),
                      'Evaluation allocation overlaps frozen Temporal20 training or development.')
            evaluation.mkdir()
            c.write_json(filesystem.fresh(evaluation / BEFORE), before)
            c.write_json(filesystem.fresh(evaluation / AUDIT), audit)
            audit_owner = evaluation
            protected_train = None
        else:
            before, audit = read_or_audit(mode == 'prepared', train, evaluation, starts)
            check_audit(before, audit, train, evaluation)
            plan = choose_plan(audit, starts=starts)
            workspace_guard(before, sources, train=train, evaluation=evaluation)
            if mode == 'fresh':
                train.mkdir()
                c.write_json(filesystem.fresh(train / BEFORE), before)
                c.write_json(filesystem.fresh(train / AUDIT), audit)
            audit_owner = protected_train = train
            roles = EVALUATION_ROLES
        common = dict(market=t.MARKET, feature_schema=t.feature_schema(), source_sha256=sources,
            static_reference=old_identity, expert_identity=provider.identity, runtime=runtime,
            thresholds={'t_A': .2, 't_F': .6}, confirmations=t.CONFIRMATIONS, global_history='unverified',
            seed_audit_sha256=c.sha(audit_owner / AUDIT), inventory_before_sha256=c.sha(audit_owner / BEFORE))
        if mode != 'evaluate':
            config = dict(common, schema=train.name, collection_policies=list(t.SOURCES),
                seed_blocks={role: plan[role] for role in ('train', 'development')}, model_settings=t.MODEL_SETTINGS,
                n_folds=5, training_weights='Equal regime/source mass, equal episodes within cell, equal valid decisions within episode.',
                temporal_origin='new native Strategic20 classifier', hysteresis_selection='fixed at two before evaluation')
            c.write_json(filesystem.fresh(train / 'config.json'), config, sealed=True)
            manifest(train, config, plan, ('train', 'development'))
        print(f'[seed plan] {plan}; {len(audit["coverage_gaps"])} local history gaps', flush=True)

        pool = t.NativePool20(workers)
        try:
            if mode != 'evaluate':
                fit_temporal(pool, provider, static, plan, config, train)
                ledger.unchanged()
                c.require(provider.guard() == initial_states, 'Expert identity changed while fitting Temporal20.')
                c.write_json(filesystem.fresh(train / 'complete.json'), dict(schema=train.name, status='frozen',
                    config_sha256=c.fingerprint(config), artifact_sha256=artifact_hashes(train)), sealed=True)
                model, temporal_identity = load_temporal(config, plan, train)
                workspace_guard(before, sources, hash_files=True, train=train, evaluation=evaluation)
                filesystem.fresh(evaluation).mkdir()
            final_config = dict(common, schema=evaluation.name, policies=list(t.POLICIES), temporal=temporal_identity,
                seed_blocks={role: plan[role] for role in roles}, bootstrap_replicates=BOOTSTRAP_REPLICATES,
                bootstrap_seed=BOOTSTRAP_SEED, tie_tolerance=TIE_TOLERANCE)
            if mode == 'evaluate':
                final_config.update(training_lineage=lineage, mode='smoke' if smoke_only else 'evaluation')
            c.write_json(filesystem.fresh(evaluation / 'config.json'), final_config, sealed=True)
            c.write_json(filesystem.fresh(evaluation / 'input_identity.json'), dict(static=old_identity, temporal=temporal_identity,
                experts=provider.identity, expert_tensor_sha256=initial_states, local_seed_audit=dict(path=str(audit_owner / AUDIT),
                    sha256=common['seed_audit_sha256'], files=len(audit['inventory']), coverage_gaps=len(audit['coverage_gaps']))), sealed=True)
            manifest(evaluation, final_config, plan, roles)
        except BaseException:
            pool.close()
            raise

    try:
        smoke = smoke_test(pool, provider, seeds_for(plan, 'smoke'), static, model)
        c.require(provider.guard() == initial_states, 'Expert integrity failed after smoke.')
        c.write_json(filesystem.fresh(evaluation / 'smoke_verification.json'), smoke, sealed=True)
        print(f'[smoke passed] {smoke}', flush=True)
        if not smoke_only:
            started = monotonic()
            groups = run_native(pool, provider, seeds_for(plan, 'evaluation'), t.POLICIES, static, model, label='evaluation/cuda')
            duration = monotonic() - started
    finally:
        pool.close()

    def verify_inputs():
        ledger.unchanged()
        after = provider.guard()
        c.require(after == initial_states and load_temporal(config, config['seed_blocks'], train)[1] == temporal_identity,
                  'Frozen model identity changed.')
        c.require(common['seed_audit_sha256'] == c.sha(audit_owner / AUDIT)
                  and common['inventory_before_sha256'] == c.sha(audit_owner / BEFORE), 'Evaluation seed evidence changed.')
        verified = workspace_guard(before, sources, hash_files=True, train=protected_train, evaluation=evaluation)
        return dict(status='passed', baseline_scope=before['scope'], preexisting_files_verified=len(before['files']),
            protected_files_verified=verified, preexisting_directories_verified=len(before['directories']), changed_files=[],
            before_inventory_sha256=common['inventory_before_sha256'], frozen_expert_state_before=initial_states,
            frozen_expert_state_after=after, static_classifier_sha256=static.identity, temporal=temporal_identity)

    if smoke_only:
        c.write_json(filesystem.fresh(evaluation / 'integrity_verification.json'), verify_inputs(), sealed=True)
        c.write_json(filesystem.fresh(evaluation / 'complete.json'), dict(schema=evaluation.name, status='smoke_complete',
            config_sha256=c.fingerprint(final_config), artifact_sha256=artifact_hashes(evaluation)), sealed=True)
        print(f'[smoke complete] {evaluation}', flush=True)
        return

    episodes = [g[p] for g in groups.values() for p in t.POLICIES]
    c.require(len(groups) == 10_000 and len(episodes) == 50_000, 'Incomplete five-policy native experiment.')
    pairs = pair_rows(groups)
    summary, diagnostics = summarize(groups, pairs)
    summary.update(matched_seeds=len(groups), native_episodes=len(episodes), native_seconds=duration, exact_initial_matches=len(groups))
    steps = [row for e in episodes for row in e['steps']]
    c.write_csv(filesystem.fresh(evaluation / 'episodes.csv'), export_episodes(episodes))
    c.write_csv(filesystem.fresh(evaluation / 'steps.csv'), steps)
    c.write_csv(filesystem.fresh(evaluation / 'paired_rewards.csv'), pairs)
    c.write_json(filesystem.fresh(evaluation / 'summary_metrics.json'), summary, sealed=True)
    c.write_json(filesystem.fresh(evaluation / 'routing_diagnostics.json'), diagnostics, sealed=True)
    print('[integrity] rehashing every pre-existing workspace file before publication', flush=True)
    integrity = verify_inputs()
    c.write_json(filesystem.fresh(evaluation / 'integrity_verification.json'), integrity, sealed=True)
    c.write_new(filesystem.fresh(evaluation / 'REPORT.md'), render_report(final_config, summary, diagnostics, smoke, integrity))
    c.write_json(filesystem.fresh(evaluation / 'complete.json'), dict(schema=evaluation.name, status='complete',
        config_sha256=c.fingerprint(final_config), matched_seeds=len(groups), native_episodes=len(episodes), decision_rows=len(steps),
        artifact_sha256=artifact_hashes(evaluation), finished_at_utc=filesystem.utc_now()), sealed=True)
    print(f'[complete] {evaluation}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--use-preflight', action='store_true', help='Use the new audit-only Temporal20 owner.')
    stages.add_argument('--evaluate-only', action='store_true', help='Load this pipeline’s frozen model with a fresh evaluation owner.')
    parser.add_argument('--training-dir', type=Path, default=TRAIN)
    parser.add_argument('--output-dir', type=Path, default=EVALUATION)
    parser.add_argument('--smoke-only', action='store_true', help='With --evaluate-only, register and run only the 12-seed native smoke.')
    parser.add_argument('--workers', type=int, default=WORKERS)
    for role in COUNTS:
        parser.add_argument(f'--{role}-seed-start', type=int, action='append')
    args = parser.parse_args()
    c.require((not args.smoke_only or args.evaluate_only) and 1 <= args.workers <= 16,
              'Smoke-only requires --evaluate-only and workers must be in 1..16.')
    if args.evaluate_only:
        c.require(args.train_seed_start is None and args.development_seed_start is None,
                  'Frozen evaluation cannot change training or development seeds.')
    c.require(not args.smoke_only or args.evaluation_seed_start is None,
              'Smoke-only allocates only a smoke seed block.')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    train = new_run_owner(args.training_dir, prefix='strategic20_temporal_router_')
    evaluation = new_run_owner(args.output_dir, prefix='strategic20_five_policy_')
    starts = {role: tuple(getattr(args, role + '_seed_start') or values) for role, values in STARTS.items()}
    c.require(all(len(values) == len(set(values)) and all(0 <= s <= 2**32 - 10_000 for s in values)
                  for values in starts.values()), 'Invalid Temporal20 candidate seed block.')
    run('evaluate' if args.evaluate_only else 'prepared' if args.use_preflight else 'fresh',
        train=train, evaluation=evaluation, starts=starts, smoke_only=args.smoke_only, workers=args.workers)


if __name__ == '__main__':
    main()
