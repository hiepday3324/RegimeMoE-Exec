"""Regression checks for sealed-model evaluation across the package move."""
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.classification import run_temporal_router20 as t20
from experiments.classification import run_temporal_router60 as t60
from experiments.stationary import evaluate_hybrid_temporal60 as hybrid
from experiments.stationary import evaluate_strategic60_gfa_10k as gfa
from experiments.stationary.evaluate_regime_moe_specialists_v2 import SeedCollisionError, audit_seed_history
from regimemoe.routing.static import strategic60_selector_common as c


def test_temporal20_frozen_parent_keeps_old_source_layout(tmp_path):
    train = tmp_path / 'strategic20_temporal_router_parent'
    train.mkdir()
    plan = {role: dict(start=start, capacity=10_000, count=t20.COUNTS[role], seed_end=start + 9_999)
            for role, start in (('train', 20_000), ('development', 40_000))}
    native_source = 'simulation/market_gym.py'
    native_sha = t20.c.sha(t20.c.ROOT / native_source)
    t20.c.write_json(train / t20.BEFORE, dict(algorithm='sha256', links={}, files={native_source: native_sha}))
    t20.c.write_json(train / t20.AUDIT, dict(audit_schema='specialist_seed_preflight_v2', global_history='unverified',
        roots=[str(t20.c.ROOT)],
        machine_certifies_globally_unseen=False, inventory=[dict(path=str(t20.c.ROOT / native_source), sha256=native_sha)],
        excluded=['temporal_router20.py', 'run_temporal_router20.py', 'tests/test_temporal_router20.py',
                  f'regime_market_runs/{train.name}', 'regime_market_runs/strategic20_five_policy_paper'], candidates={
        f'{role}_{b["start"]}': dict(seed_start=b['start'], capacity=b['capacity'], seed_end=b['seed_end'],
                                    overlaps=[], local_status='no_local_collision_found') for role, b in plan.items()}))
    sources = {name: t20.c.sha(t20.source_path(name)) for name in t20.DEPENDENCIES if name != 'regimemoe/common/paths.py'}
    sources.pop('experiments/classification/run_temporal_router20.py')
    sources['run_temporal_router20.py'] = 'original-layout'
    static_identity = dict(identity={'classifier': 'static'}, phase4b_artifact_sha256={'complete': 'sealed'},
                           verified_checkout_files=100)
    experts = {'G': 'frozen'}
    config = dict(schema=train.name, market=t20.t.MARKET, feature_schema=t20.t.feature_schema(), model_settings=t20.t.MODEL_SETTINGS,
        collection_policies=list(t20.t.SOURCES), confirmations=t20.t.CONFIRMATIONS, thresholds={'t_A': .2, 't_F': .6},
        expert_identity=experts, global_history='unverified', static_reference=dict(static_identity, verified_checkout_files=200),
        source_sha256=sources,
        seed_blocks=plan, seed_audit_sha256=t20.c.sha(train / t20.AUDIT), inventory_before_sha256=t20.c.sha(train / t20.BEFORE))
    t20.c.write_json(train / 'config.json', config, sealed=True)
    t20.manifest(train, config, plan, ('train', 'development'))
    (train / 'train_observations.npz').write_bytes(b'sealed fitting data')
    common = dict(feature_names=t20.t.FEATURE_NAMES, fit_split='train', data_sha256=t20.c.sha(train / 'train_observations.npz'))
    t20.c.write_json(train / 'normalizer.json', dict(common, mean=[0.] * 7, scale=[1.] * 7, std_floor=t20.t.FLOOR), sealed=True)
    t20.c.write_json(train / 'model.json', dict(common, coefficient=[0.] * 7, intercept=0., classifier=t20.t.MODEL_SETTINGS,
        normalizer_sha256=t20.c.sha(train / 'normalizer.json'), frozen=True), sealed=True)
    t20.c.write_json(train / 'complete.json', dict(schema=train.name, status='frozen', config_sha256=t20.c.fingerprint(config),
        artifact_sha256=t20.artifact_hashes(train)), sealed=True)
    _, _, identity, lineage = t20.load_frozen_training(train, static_identity, experts)
    assert lineage['seed_blocks'] == plan and lineage['model_sha256'] == identity['model_sha256']
    assert lineage['owner'] == str(train)
    with pytest.raises(ValueError, match='Static-Old lineage'):
        t20.load_frozen_training(train, dict(static_identity, identity={'classifier': 'wrong'}), experts)
    (train / 'model.json').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Sealed artifact changed'):
        t20.load_frozen_training(train, static_identity, experts)


def test_temporal20_new_smoke_allocation_audits_full_capacities(tmp_path):
    (tmp_path / 'old-owner.json').write_text('{"start": 10020, "capacity": 20}')
    starts = {'smoke': (10_000, 40_000)}
    audit = audit_seed_history([tmp_path], t20.candidate_blocks(starts))
    plan = t20.choose_plan(audit, starts=starts, roles=('smoke',))
    assert list(plan) == ['smoke'] and plan['smoke']['start'] == 40_000
    assert len(t20.seeds_for(plan, 'smoke')) == 12


def test_static60_audits_fresh_evaluation_roles_without_excluding_classifier(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    parent_dir = tmp_path / 'classifier'
    parent_dir.mkdir()
    parent = dict(owner=parent_dir, config={'plan': {
        'calibration': dict(start=20_000, capacity=10_000),
        'equivalence': dict(start=40_000, capacity=10_000),
        'confirmation': dict(start=60_000, capacity=10_000)}})
    args = SimpleNamespace(equivalence_seed_start=48_000, confirmation_seed_start=100_000, check_pipeline=False)
    with pytest.raises(ValueError, match='overlaps the frozen classifier'):
        c.evaluation_plan(args, parent)
    args.equivalence_seed_start = 80_000
    plan = c.evaluation_plan(args, parent)
    assert set(plan) == {'equivalence', 'confirmation'}
    assert set(c.seed_manifest(tmp_path/'new', {'plan': plan})['seeds']) == set(plan)
    (parent_dir / 'additional_exposure.json').write_text('{"seed": 89999, "reward": 1.0}')
    with pytest.raises(SeedCollisionError):
        c.seed_audit(tmp_path / 'new', {'plan': plan}, parent=parent)


def test_temporal60_cli_uses_frozen_producer_and_independent_output(monkeypatch):
    evaluate = Mock()
    monkeypatch.setattr(t60, 'evaluate_frozen', evaluate)
    monkeypatch.setattr(t60, 'new_run_owner', lambda value, **kw: value)
    args = ['router', '--evaluate', '--model-dir', 'sealed-parent', '--output-dir', 'separate-output',
            '--evaluation-seed-start', '70000', '--smoke-only', '--workers', '2']
    monkeypatch.setattr('sys.argv', args)
    t60.main()
    owner, output, device, workers, start = evaluate.call_args.args
    assert (owner.name, output.name, device, workers, start) == ('sealed-parent', 'separate-output', 'cuda', 2, 70_000)
    assert evaluate.call_args.kwargs == {'smoke': True}
    config = {'seed_plan': t60.seed_plan()}
    with pytest.raises(ValueError, match='overlaps a reserved'):
        t60.frozen_evaluation_block(config, t60.RESEARCH_STARTS[1] + 9999, smoke=True)


def test_temporal60_frozen_hash_contract_does_not_relax_resume(monkeypatch):
    key = 'run_temporal_router60.py'
    monkeypatch.setattr(t60, 'source_hashes', lambda: {key: 'current'})
    monkeypatch.setattr(c, 'EXPERT_SHA', {})
    monkeypatch.setattr(c, 'sha', lambda path: 'frozen-input')
    config = dict(classifier_runtime=t60.classifier_runtime(), source_sha256={key: 'producer'},
                  old_classifier=dict.fromkeys(('classifier_sha256', 'normalizer_sha256', 'complete_sha256', 'seed_manifest_sha256'),
                                               'frozen-input'))
    t60.input_guard(config, frozen=True)
    with pytest.raises(ValueError, match='Active source changed'):
        t60.input_guard(config)
    config['old_classifier']['normalizer_sha256'] = 'tampered'
    with pytest.raises(ValueError, match='Frozen old selector input changed'):
        t60.input_guard(config, frozen=True)


def test_hybrid_new_smoke_receipt_binds_current_code_and_fresh_seed_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid, 'identity', lambda config: {'evaluator_sha256': 'migrated'})
    monkeypatch.setattr(hybrid, 'runtime_sources', lambda: {'evaluator': 'migrated'})
    start = 90_000
    block = dict(start=start, capacity=8, count=8)
    config = dict(schema=hybrid.SCHEMA, mode='smoke', inputs=hybrid.identity({}), market=c.MARKET, policies=hybrid.POLICIES,
                  confirmations=2, runtime_source_sha256=hybrid.runtime_sources(), seed_block=block)
    c.write_json(tmp_path / 'seed_provenance.json', dict(audit_schema='specialist_seed_preflight_v2', roots=[str(c.ROOT)],
        excluded=[], global_history='unverified', machine_certifies_globally_unseen=False, candidates={'smoke': dict(
            seed_start=start, seed_end=start+7, capacity=8, local_status='no_local_collision_found', overlaps=[])}), sealed=False)
    config['seed_audit_sha256'] = c.sha(tmp_path / 'seed_provenance.json')
    c.write_json(tmp_path / 'config.json', config)
    c.write_json(tmp_path / 'seed_manifest.json', dict(kind='isolated_native_smoke', seeds=list(range(start, start+8)),
        seed_blocks={'smoke': block}, config_sha256=c.fingerprint(config), global_history='unverified'))
    c.write_json(tmp_path / 'validation.json', {'cuda': dict(exact_initial_matches=8, native_episodes=32, exact_replay_episodes=8,
        repeat_seeds=[start, start+1], directions={'buy': 4, 'sell': 4}, native_state_rng_probes=32)})
    for name in ('cuda_episodes.csv', 'cuda_steps.csv'):
        c.write_new(tmp_path / name, b'sealed native trace')
    hybrid.seal_completion(tmp_path, config)
    assert hybrid.verify_smoke({}, 'cuda', tmp_path) == c.sha(tmp_path / 'complete.json')
    with pytest.raises(ValueError, match='Smoke artifact changed'):
        (tmp_path / 'cuda_steps.csv').write_bytes(b'tampered')
        hybrid.verify_smoke({}, 'cuda', tmp_path)
    monkeypatch.setattr(hybrid, 'identity', lambda config: {'evaluator_sha256': 'paper'})
    with pytest.raises(ValueError, match='different code'):
        hybrid.verify_smoke({}, 'cuda', tmp_path)


def test_gfa_producer_validation_uses_original_blob_and_original_audit(tmp_path, monkeypatch):
    data = b'paper producer'
    digest = sha256(data).hexdigest()
    inventory = {'algorithm': 'sha256', 'files': {'input.csv': 'hash'}, 'links': {}}
    c.write_json(tmp_path / gfa.prior.BEFORE, inventory, sealed=False)
    checksum = c.sha(tmp_path / gfa.prior.BEFORE)
    original = Mock(return_value=data)
    monkeypatch.setattr(gfa, 'PUBLISHED', tmp_path)
    monkeypatch.setattr(gfa.subprocess, 'check_output', original)
    audit = Mock()
    monkeypatch.setattr(gfa.prior, 'verify_audit', audit)
    config = dict(source_sha256=dict.fromkeys(gfa.PRODUCER_SOURCES, digest), workspace_inventory_before_sha256=checksum)
    identity = dict(artifact_sha256={gfa.prior.BEFORE: checksum})
    before, evidence = gfa.verify_producer(config, identity, 'historical-audit')
    assert before == inventory and evidence['git_commit'] == gfa.PRODUCER_REVISION
    assert [call.args[0][-1] for call in original.call_args_list] == [
        f'{gfa.PRODUCER_REVISION}:RLTE/{name}' for name in gfa.PRODUCER_SOURCES]
    audit.assert_called_once_with('historical-audit', inventory, tmp_path, sources=gfa.PRODUCER_SOURCES)
    original.return_value = b'migrated bytes'
    with pytest.raises(ValueError, match='Git blob checksum differs'):
        gfa.verify_producer(config, identity, 'historical-audit')


def test_gfa_reuse_keeps_checks_for_new_collisions_and_historical_artifacts():
    source = 'regime_market_runs/hybrid_10k'
    archived = f'{source}/seed_manifest.json'
    consumer = 'regime_market_runs/frozen_gfa/episodes.csv'
    historical = 'regime_market_runs/model/classifier.json'
    files = {archived: 'cohort', f'{source}/complete.json': 'seal', consumer: 'controls', historical: 'frozen'}
    identity = dict(directory=source, artifact_sha256={'seed_manifest.json': 'cohort'}, complete_sha256='seal')
    producer = {'files': {historical: 'frozen', 'evaluate_hybrid_temporal60.py': 'old-path'}}
    start = 3_260_000_000
    candidate = dict(seed_start=start, seed_end=start + 9999, capacity=10_000, local_status='collision',
        overlaps=[dict(source=str(c.ROOT / p), evidence_type='reserved_configured', seed_start=start, seed_end=start + 9999, context='fixture')
                  for p in (archived, consumer)])
    audit = {'candidates': {'cohort_reuse': candidate}}
    gfa.verify_reuse_history({'files': files}, producer, identity, audit, {consumer: 'controls'})
    with pytest.raises(SeedCollisionError):
        gfa.verify_reuse_history({'files': files}, producer, identity, audit, {})
    with pytest.raises(ValueError, match='Historical input missing or changed'):
        gfa.verify_reuse_history({'files': dict(files, **{historical: 'tampered'})}, producer, identity, audit, {consumer: 'controls'})
