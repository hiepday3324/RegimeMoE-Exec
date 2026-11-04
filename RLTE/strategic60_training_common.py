"""Faithful inventory/dimension adapter for the completed Strategic20 method.

Only the three Strategic60 source files are new. No Strategic20 entrypoint is
imported or invoked. Reused immutable helpers in strategic_training_common are
the native-direction selector, safe resume codec, validation summary and G AST
adapter; the actual gradient kernel remains V6's unchanged nested learn().
The specialist stage is compiled from the same pinned source using the same
Strategic adapter, with only its export callback replaced (147 rather than 67).

Research: G 400 x 1280, LR 5e-4, legacy variance 1 -> .1 (400 updates);
F/A 300 x 1280 each, LR 1e-4, fixed std sqrt(.1); independent Adam eps 1e-5;
G validation 100/20 updates, F/A 300/20; inherited/untrained update 0 included.
All other scientific settings are copied from completed Strategic20 configs.

Verification is embedded here to keep exactly three new Python files. Run
train_strategic60_generalist.py --self-test for synthetic/numerical checks;
--check-pipeline --then-specialists exercises the real simulator and checkpoints
on separately reserved verification seeds, without research training.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import strategic_training_common as method

old = method.old
v6 = old.v6
audit_tools = method.audit_tools
require = old.require
ROOT = Path(__file__).resolve().parent
LOTS = 60
OBSERVATIONS = 27 + 2 * LOTS
ARCHITECTURE = dict(observation_dim=OBSERVATIONS, action_dim=7, hidden_dim=128)
SCHEMA = 'strategic60_training_v1'
REF_G = ROOT / 'regime_market_runs/strategic20_G400_seed0/run_config.json'
REF_FA = ROOT / 'regime_market_runs/strategic20_FA300_from_G400_seed0/run_config.json'
G_OUTPUT = ROOT / 'regime_market_runs/strategic60_G400_seed0'
FA_OUTPUT = ROOT / 'regime_market_runs/strategic60_FA300_from_G400_seed0'
SMOKE_G_OUTPUT = ROOT / 'regime_market_runs/strategic60_pipeline_check_G_seed0'
SMOKE_FA_OUTPUT = ROOT / 'regime_market_runs/strategic60_pipeline_check_FA_seed0'
CASE = 'strategic_lots_60'
safe_save = method.safe_save
safe_load = method.safe_load
guard_sources = method.guard_sources
guard_parent = method.guard_parent


def seed_plan(smoke=False):
    """Full candidate capacities; separate experiment owner for verification.

    Starts are proposals until the mandatory local audit passes. External and
    deleted history stays unverified. No held-out/final-test role is consumed.
    """
    # Unregistered verification proposals at 1.300B/1.310B and 1.400B were
    # rejected by the full auditor (old Flow evaluator CUDA/fixture artifacts).
    # A quick inspection also found a prior 1.600B router-test reservation.
    # +600M is a distinct proposal, audited before any ownership or execution;
    # no prior reservation, fixture, manifest or exposed seed is exempted.
    offset = 600000000 if smoke else 0
    values = {
        'train_generalist': (1200000000, 900000),
        'validation_generalist': (1210000000, 100000),
        'train_favorable': (1220000000, 9000000),
        'train_adverse': (1240000000, 9000000),
        'validation_favorable': (1260000000, 100000),
        'validation_adverse': (1270000000, 100000),
    }
    return {name: dict(start=start + offset, capacity=count)
            for name, (start, count) in values.items()}


def check_plan(plan):
    require(set(plan) == set(seed_plan()), 'Unexpected Strategic60 seed roles.')
    spans = method.check_plan(plan)
    for name, block in plan.items():
        require(type(block['start']) is int and type(block['capacity']) is int
                and block['capacity'] > 0, 'Invalid seed types/capacity: ' + name)
    return spans


def _historical_path(name):
    """Resolve pinned historical WSL paths without guessing their basename."""
    prefix = '/mnt/d/RegimeMoE-Exec/RLTE/'
    require(name.startswith(prefix), 'Unknown reference source root: ' + name)
    relative = Path(name[len(prefix):])
    require(not relative.is_absolute() and '..' not in relative.parts,
            'Unsafe reference source path.')
    return ROOT / relative


def reference_configuration():
    g, fa = old.read_json(REF_G), old.read_json(REF_FA)
    for metadata, path in ((g, REF_G), (fa, REF_FA)):
        require(metadata['config_sha256'] == v6.configuration_fingerprint(metadata['config']),
                'Reference configuration checksum mismatch: ' + str(path))
        cfg = metadata['config']
        old.original.check_unchanged({str(_historical_path(k)): h for k, h in cfg['bundle_sha256'].items()})
        old.original.check_unchanged({str(_historical_path(k)): h
                                     for k, h in cfg['reference_metadata_sha256'].items()})
        old.original.check_unchanged({str(ROOT / k): h for k, h in cfg['source_sha256'].items()})
    gc, fc = g['config'], fa['config']
    require((gc['target_market'], gc['lots'], gc['generalist_updates'], gc['num_envs'],
             gc['trajectories_per_env'], gc['batch_trajectories'], gc['learning_rate'],
             gc['validate_every'], gc['validation_episodes'], gc['generalist_network_init'],
             gc['actor_initialization'], gc['generalist_std_schedule']) ==
            ('strategic', [20], 400, 128, 10, 1280, 5e-4, 20, 100,
             'rlte-gains', 'paper', 'legacy-variance'), 'Unexpected completed G20 method.')
    require((fc['market'], fc['lots'], fc['updates_per_expert'], fc['accepted_per_update'],
             fc['learning_rate'], fc['validation_every'], fc['validation_episodes'], fc['action_std']) ==
            ('strategic', 20, 300, 1280, 1e-4, 20, 300, old.STD), 'Unexpected completed F/A20 method.')
    require(gc['initialization_parent_checkpoint'] is None and gc['forced_direction'] is None
            and fc['forced_direction'] is None, 'Reference natural/scratch protocol changed.')
    gdone, fadone = old.read_json(REF_G.parent / 'complete.json'), old.read_json(REF_FA.parent / 'complete.json')
    require(gdone['training_complete'] is True and gdone['updates'] == 400
            and gdone['config_sha256'] == g['config_sha256']
            and fadone['training_complete'] is True and fadone['config_sha256'] == fa['config_sha256']
            and all(fadone['stages'][s]['updates'] == 300 for s in old.REGIMES),
            'Reference Strategic20 run is incomplete.')
    require(fadone['stages']['favorable']['provenance']['parent_generalist_sha256'] == fc['generalist_state_sha256']
            == fadone['stages']['adverse']['provenance']['parent_generalist_sha256'],
            'Reference specialist parents disagree.')
    references = {str(p): old.hash_file(p) for p in
                  (REF_G, REF_FA, REF_G.parent / 'complete.json', REF_FA.parent / 'complete.json')}
    for cfg in (gc, fc):
        references.update({str(_historical_path(k)): h for k, h in cfg['reference_metadata_sha256'].items()})
    sources = {str(_historical_path(k)): h for k, h in gc['bundle_sha256'].items()}
    sources.update({str(ROOT / n): old.hash_file(ROOT / n) for n in
                    ('strategic60_training_common.py', 'train_strategic60_generalist.py',
                     'train_strategic60_specialists.py')})
    return copy.deepcopy(gc), copy.deepcopy(fc), references, sources


def configuration(args, stage, g_info=None):
    require(stage in ('generalist', 'specialists'), 'Unknown training stage.')
    g20, fa20, references, sources = reference_configuration()
    runtime = v6.load_backend(ROOT).runtime_metadata()
    plan = seed_plan(args.check_pipeline)
    check_plan(plan)
    config = copy.deepcopy(g20 if stage == 'generalist' else fa20)
    config.update(device=args.device, workers=args.workers, seed=args.seed,
                  seed_plan=plan, source_sha256=runtime['source_sha256'],
                  runner_sha256=old.hash_file(__file__), bundle_sha256=sources,
                  reference_metadata_sha256=references, versions=runtime['versions'],
                  pipeline_schema=SCHEMA, mode='pipeline_check' if args.check_pipeline else 'research',
                  forced_direction=None, final_test_used_for_selection=False, no_router_or_bo=True)
    config['architecture'].update(ARCHITECTURE)
    config['training_gradient_kernel_ast_sha256'] = old.learning_kernels(SimpleNamespace(
        device=args.device, training_diagnostics=True, max_grad_norm=config['max_grad_norm'])).ast_sha256
    require(config['training_gradient_kernel_ast_sha256'] == g20['training_gradient_kernel_ast_sha256']
            == fa20['training_gradient_kernel_ast_sha256'], 'Native learning kernel changed.')
    config['reference_method'] = dict(market='Strategic20', generalist_config_sha256=v6.configuration_fingerprint(g20),
                                    specialists_config_sha256=v6.configuration_fingerprint(fa20),
                                    intentional_changes=['inventory 20 -> 60', 'observation/model input 67 -> 147',
                                                         'independent seed ownership and checkpoint provenance'])
    if stage == 'generalist':
        config.update(lots=[LOTS], effective_workers=args.workers,
                      run_kind='strategic60_generalist_from_scratch', initialization_parent_checkpoint=None,
                      seed_offsets=dict(train_G=plan['train_generalist']['start'] - args.seed,
                                        expert_G_selection=plan['validation_generalist']['start'] - args.seed))
        if args.check_pipeline:
            config.update(num_envs=4, trajectories_per_env=1, batch_trajectories=4,
                          generalist_updates=2, validation_episodes=4, validate_every=1)
        config['generalist_exploration']['horizon'] = config['generalist_updates']
    else:
        require(g_info is not None, 'A completed G60 parent is required.')
        require(g_info['training_config']['seed_plan'] == plan
                and g_info['training_config']['mode'] == config['mode'],
                'G60/F60/A60 must share the registered pipeline seed plan and mode.')
        config.update(experiment='Strategic60_FA300_from_StrategicG400', lots=LOTS,
                      generalist_file_sha256=g_info['checkpoint_sha256'],
                      generalist_state_sha256=g_info['expert_sha256'],
                      generalist_config_sha256=g_info['config_sha256'],
                      native_source_sha256=runtime['source_sha256'])
        if args.check_pipeline:
            config.update(updates_per_expert=2, num_envs=4, trajectories_per_env=1,
                          accepted_per_update=4, validation_episodes=4, validation_every=1)
    return config


def check_registration(previous, reservations, config):
    require(previous['config'] == config
            and previous['config_sha256'] == v6.configuration_fingerprint(config),
            'Resume source/config/checkpoint mismatch.')
    require(reservations['seed_plan'] == config['seed_plan'], 'Seed reservations changed.')


def audit_plan(config, output, resume=False, parent=None):
    """Audit before output ownership. Only verified same-owner/ancestor exclusions."""
    output = Path(output).resolve()
    require(output.is_relative_to(ROOT / 'regime_market_runs'), 'Output must be under regime_market_runs.')
    require(output.name.startswith('strategic60_'), 'Use an explicitly Strategic60 output name.')
    fingerprint = v6.configuration_fingerprint(config)
    exclusions, owners = [], []
    if output.exists():
        require(resume, 'Output exists; explicit identical-config --resume required.')
        previous = old.read_json(output / 'run_config.json')
        check_registration(previous, old.read_json(output / 'seed_reservations.json'), config)
        exclusions.append(output)
        owners.append(dict(path=str(output), reason='Verified identical same-run resume', config_sha256=fingerprint))
    if parent is not None:
        parent = Path(parent).resolve()
        require(not output.is_relative_to(parent) and not parent.is_relative_to(output),
                'G and F/A outputs must be separate, non-nested owners.')
        pc = old.read_json(parent / 'run_config.json')
        require(pc['config_sha256'] == config['generalist_config_sha256']
                and pc['config']['seed_plan'] == config['seed_plan'], 'Parent reservation identity mismatch.')
        exclusions.append(parent)
        owners.append(dict(path=str(parent), reason='Strictly loaded completed G60; same-pipeline reservations'))
    guard_sources(config)
    print('[preflight] complete Strategic60 candidate capacities; global history remains unverified', flush=True)
    report = audit_tools.audit_seed_history([ROOT], config['seed_plan'], exclude=exclusions)
    report['verified_owner_exclusions'] = owners
    audit_tools.require_clean_audit(report)
    return report


def prepare(args, config, parent=None):
    output = Path(args.output_dir).resolve()
    report = audit_plan(config, output, args.resume, parent)
    if not output.exists():
        output.mkdir(parents=True, exist_ok=False)
        old.atomic_json(output / 'run_config.json', dict(config=config,
            config_sha256=v6.configuration_fingerprint(config), runtime=v6.load_backend(ROOT).runtime_metadata()))
        old.atomic_json(output / 'seed_reservations.json', dict(seed_plan=config['seed_plan'],
            owner=str(output), protocol=SCHEMA, global_history='unverified', final_test_reserved=False))
        old.atomic_json(output / 'seed_provenance.json', report)
    return output


def preflight(args, stage):
    info = None
    if stage == 'specialists':
        _, _, info = load_strategic60_g(args.generalist_checkpoint, args.device, args.check_pipeline)
    cfg = configuration(args, stage, info)
    report = audit_plan(cfg, args.output_dir, args.resume, info['owner'] if info else None)
    print(json.dumps(dict(config_sha256=v6.configuration_fingerprint(cfg), seed_plan=cfg['seed_plan'],
                         overlaps={k: len(v['overlaps']) for k, v in report['candidates'].items()},
                         files_audited=len(report['inventory']), coverage_gaps=report['coverage_gaps'],
                         global_history=report['global_history'], output_created=False), indent=2), flush=True)
    return report


class VerifiedPool:
    """Read-only shape/reset assertions around the unchanged V6 CPU worker."""
    def __init__(self, workers):
        self.pool = v6.CpuMarketPool(ROOT, LOTS, workers, allowed_market='strategic')
        self.reset_count = 0

    def exchange(self, command, entries):
        if command == 'start':
            require(all(market == 'strategic' and direction is None
                        for slot, market, seed, direction in entries), 'Only natural Strategic60 resets are allowed.')
        rows = self.pool.exchange(command, entries)
        if command in ('start', 'step'):
            for row in rows:
                observation = row[1]
                require(observation.shape == (OBSERVATIONS,) and np.isfinite(observation).all(),
                        'Native Strategic60 observation must be finite and 147-dimensional.')
                if command == 'start':
                    info = row[3]
                    require(info['time'] == 0 and info['volume'] == LOTS
                            and info['strategic_direction'] in ('buy', 'sell'), 'Invalid natural Strategic60 reset.')
                    self.reset_count += 1
        return rows

    def close(self):
        self.pool.close()


def generalist_kernel(args, base, config):
    # The Strategic20 helper compiles original V6 train_stage/learn without a
    # dimension constant; caller supplies lots=60 and the new registered seeds.
    return method.generalist_kernel(args, base, config)


def specialist_kernel():
    """Same Strategic adapter/kernel, with a dimension-correct export callback."""
    tree = ast.parse(Path(old.__file__).read_text(encoding='utf-8'))
    node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stage_training'))
    node = method.SpecialistAdapter().visit(node)
    proxy = SimpleNamespace(**vars(v6))
    proxy.regime_training_rollout = method.direction_rollout
    summary_proxy = SimpleNamespace(**vars(old.original))
    summary_proxy.reward_summary = method.validation_summary
    scope = dict(vars(old), v6=proxy, assert_sources=guard_parent,
                 selected_jobs=method.selected_jobs, verify_rows=method.verify_rows,
                 original=summary_proxy, save_export=save_export)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(old.__file__), 'exec'), scope)
    return scope['stage_training']


def _state_spec(state):
    require(isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()), 'Invalid state dictionary.')
    require(state['actor_mean.0.weight'].shape == (128, OBSERVATIONS)
            and state['critic.0.weight'].shape == (128, OBSERVATIONS),
            'Checkpoint is not a 147-input Strategic60 network; Strategic20 is incompatible.')
    require(all(torch.isfinite(v).all() for v in state.values()), 'Nonfinite checkpoint tensors.')


def _immutable_export(path, payload, state_key):
    path = Path(path)
    if path.exists():
        existing = torch.load(str(path), map_location='cpu', weights_only=True)
        require(old.tree_hash(existing) == old.tree_hash(payload), 'Existing export differs; never overwrite it.')
    else:
        _state_spec(payload[state_key])
        old.atomic_save(path, payload)


def save_export(path, model_state, stage, selection, update, score, config, identity):
    require(config['pipeline_schema'] == SCHEMA and config['architecture'] == ARCHITECTURE
            and config['lots'] == LOTS, 'Invalid Strategic60 specialist export configuration.')
    _state_spec(model_state)
    payload = dict(checkpoint_kind='strategic60_specialist', format_version=1, num_lots=LOTS,
                   architecture=copy.deepcopy(ARCHITECTURE), stage=stage, selection=selection,
                   selected_update=update, validation_score=score, model_state_dict=model_state,
                   model_state_sha256=old.tensor_hash(model_state), training_config=config,
                   provenance=identity, training_complete=True)
    _immutable_export(path, payload, 'model_state_dict')


def load_specialist(path, config, stage, selection, base=None, device='cpu'):
    """Strict Strategic60-only loader; never delegate to the legacy 67-input loader."""
    guard_sources(config)
    require(config['pipeline_schema'] == SCHEMA and config['lots'] == LOTS
            and config['market'] == 'strategic' and config['architecture'] == ARCHITECTURE
            and config['forced_direction'] is None, 'Wrong specialist training protocol.')
    require(stage in old.REGIMES and selection in ('validation_best', 'final_update'), 'Wrong specialist stage/selection.')
    path = Path(path).resolve()
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    identity = dict(schema=1, config_sha256=v6.configuration_fingerprint(config), stage=stage,
                    parent_generalist_sha256=config['generalist_state_sha256'])
    require(payload.get('checkpoint_kind') == 'strategic60_specialist' and payload.get('format_version') == 1
            and payload.get('training_complete') is True and payload.get('num_lots') == LOTS
            and payload.get('architecture') == ARCHITECTURE and payload.get('training_config') == config
            and payload.get('provenance') == identity and payload.get('stage') == stage
            and payload.get('selection') == selection, 'Specialist architecture/config/stage/selection/parent mismatch.')
    _state_spec(payload['model_state_dict'])
    require(old.tensor_hash(payload['model_state_dict']) == payload['model_state_sha256'], 'Specialist tensor checksum mismatch.')
    require(0 <= payload['selected_update'] <= config['updates_per_expert']
            and (selection != 'final_update' or payload['selected_update'] == config['updates_per_expert']),
            'Wrong specialist selected update.')
    base = v6.load_backend(ROOT) if base is None else base
    with old.isolated_rng():
        model = base.LogisticNormalExpert(OBSERVATIONS, 7)
        model.load_state_dict(payload['model_state_dict'], strict=True)
    require(torch.equal(model.action_std, torch.full_like(model.action_std, old.STD)), 'Invalid specialist action std.')
    model.to(device).eval().requires_grad_(False)
    return model, payload


def _verify_complete(owner, config):
    record = old.read_json(owner / 'complete.json')
    require(record.get('training_complete') is True
            and record['config_sha256'] == v6.configuration_fingerprint(config), 'Incomplete/config-mismatched run.')
    files = record['artifact_sha256']
    checked = {}
    for name, digest in files.items():
        path = (owner / name).resolve()
        require(path.is_relative_to(owner) and path.is_file(), 'Unsafe/missing completed artifact: ' + name)
        require(old.hash_file(path) == digest, 'Completed artifact changed: ' + name)
        checked[str(path)] = digest
    return record, checked


def load_strategic60_g(checkpoint, device='cpu', allow_smoke=False):
    path = Path(checkpoint).resolve()
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    require(payload.get('checkpoint_kind') == 'strategic60_generalist'
            and payload.get('format_version') == 1 and payload.get('num_lots') == LOTS
            and payload.get('architecture') == ARCHITECTURE, 'Only validation-selected Strategic60 G checkpoints are accepted.')
    config = payload['training_config']
    guard_sources(config)
    require(config['pipeline_schema'] == SCHEMA and config['target_market'] == 'strategic'
            and config['lots'] == [LOTS] and config['initialization_parent_checkpoint'] is None
            and config['forced_direction'] is None and payload['training_complete'] is True
            and payload['config_sha256'] == v6.configuration_fingerprint(config)
            and payload['selection'] == 'validation_best'
            and payload['selected_update'] == payload['training_stats']['selected_update']
            and payload['training_stats']['optimizer_updates'] == config['generalist_updates'],
            'Not a completed validation-selected scratch Strategic60 G.')
    require(config['mode'] == 'research' or (allow_smoke and config['mode'] == 'pipeline_check'),
            'Verification G60 cannot seed research specialists.')
    _state_spec(payload['model_state_dict'])
    require(old.tensor_hash(payload['model_state_dict']) == payload['expert_sha256'], 'G60 state checksum mismatch.')
    owner = path.parent.parent
    require(path == owner / CASE / 'generalist_checkpoint.pt', 'Use the canonical selected G60 export, not final weights.')
    registered = old.read_json(owner / 'run_config.json')
    require(registered['config'] == config and registered['config_sha256'] == payload['config_sha256'], 'G60 registration mismatch.')
    record, checked = _verify_complete(owner, config)
    require(str(path) in checked and record['updates'] == config['generalist_updates']
            and record['selected_update'] == payload['selected_update'], 'G60 completion/selected-export mismatch.')
    for p in (owner / 'run_config.json', owner / 'seed_reservations.json', owner / 'initialization.json', owner / 'complete.json'):
        checked[str(p)] = old.hash_file(p)
    base = v6.load_backend(ROOT)
    with old.isolated_rng():
        g = base.LogisticNormalExpert(OBSERVATIONS, 7)
        g.load_state_dict(payload['model_state_dict'], strict=True)
    require(torch.equal(g.action_std, torch.full_like(g.action_std, old.STD)), 'Invalid selected G60 std.')
    g.to(device).eval().requires_grad_(False)
    return base, g, dict(checkpoint=str(path), checkpoint_sha256=old.hash_file(path),
        expert_sha256=old.state_hash(g), config_sha256=payload['config_sha256'], checked_artifacts=checked,
        owner=str(owner), training_config=config, router_normalizer_state=payload['normalizer_state_dict'])


def _namespace(args, config):
    ns = SimpleNamespace(**config)
    ns.market = 'strategic'
    ns.stop_at_generalist_update = args.stop_after_updates
    ns.specialist_updates = 300
    ns.regime_threshold = 0.
    ns.regime_max_batches = 100
    return ns


def _commit_json(path, payload):
    if path.exists():
        require(old.read_json(path) == payload, 'Immutable metadata changed: ' + str(path))
    else:
        old.atomic_json(path, payload)


def generalist(args):
    torch.set_num_threads(1)
    config = configuration(args, 'generalist')
    output = Path(args.output_dir).resolve()
    selected_path = output / CASE / 'generalist_checkpoint.pt'
    if (output / 'complete.json').exists():
        require(args.resume, 'Completed output requires --resume.')
        check_registration(old.read_json(output / 'run_config.json'),
                           old.read_json(output / 'seed_reservations.json'), config)
        load_strategic60_g(selected_path, args.device, args.check_pipeline)
        # Same read-only completed-G fast path as Strategic20. Its registered
        # child F/A owner may already exist; the child performs its own audit
        # with both verified ancestor/same-run exclusions. No G seed is drawn.
        return selected_path
    output = prepare(args, config)
    base = v6.load_backend(ROOT)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = v6.initialize_generalist(base, torch, LOTS, args.device,
                                    config['generalist_network_init'], config['actor_initialization'])
    _state_spec(model.state_dict())
    evidence = dict(initialization='fresh native constructor and unchanged V6 gains/bias adapter',
                    parent_checkpoint=None, initial_model_sha256=old.state_hash(model),
                    actor_final_bias=model.actor_mean[-1].bias.detach().cpu().tolist(),
                    model_rng_seed=args.seed, historical_weights_loaded=False,
                    architecture=ARCHITECTURE, num_lots=LOTS)
    _commit_json(output / 'initialization.json', evidence)
    kernel = generalist_kernel(_namespace(args, config), base, config)
    pool = VerifiedPool(min(args.workers, config['num_envs']))
    directory = output / CASE
    directory.mkdir(exist_ok=True)
    try:
        with old.output_lock(output):
            try:
                selected, stats, normalizer = kernel.train(pool, LOTS, 'generalist', model, directory)
            except v6.GeneralistTrainingStopped as stopped:
                old.atomic_json(output / 'run_status.json', stopped.progress)
                return None
            state = safe_load(directory / 'generalist/training_resume.pt')
            for filename, weights, update, selection in (
                ('generalist_checkpoint.pt', old.cpu_state(selected), stats['selected_update'], 'validation_best'),
                ('generalist_final_checkpoint.pt', state['expert'], config['generalist_updates'], 'final_update'),
            ):
                payload = dict(checkpoint_kind='strategic60_generalist', format_version=1, num_lots=LOTS,
                    training_complete=True, architecture=ARCHITECTURE, model_state_dict=weights,
                    expert_sha256=old.tensor_hash(weights), normalizer_state_dict=normalizer,
                    training_config=config, config_sha256=v6.configuration_fingerprint(config),
                    training_stats=stats, selected_update=update, selection=selection, initialization=evidence)
                _immutable_export(directory / filename, payload, 'model_state_dict')
            guard_sources(config)
            files = sorted(p for p in directory.rglob('*') if p.is_file())
            record = dict(training_complete=True, config_sha256=v6.configuration_fingerprint(config),
                selected_update=stats['selected_update'], updates=stats['optimizer_updates'], episodes=stats['episodes'],
                artifact_sha256={p.relative_to(output).as_posix(): old.hash_file(p) for p in files},
                bo=False, final_test=False, native_reset_checks_current_session=pool.reset_count)
            _commit_json(output / 'complete.json', record)
            print('[Strategic60 G complete]', stats, flush=True)
            return selected_path
    finally:
        pool.close()


def specialists(args):
    torch.set_num_threads(1)
    base, g, info = load_strategic60_g(args.generalist_checkpoint, args.device, args.check_pipeline)
    config = configuration(args, 'specialists', info)
    output = prepare(args, config, parent=info['owner'])
    experts = {stage: copy.deepcopy(g).train().requires_grad_(True) for stage in old.REGIMES}
    require(all(old.state_hash(e) == info['expert_sha256'] for e in experts.values()), 'F60/A60 parent mismatch.')
    require(all(f.data_ptr() != a.data_ptr() and f.data_ptr() != gp.data_ptr() and a.data_ptr() != gp.data_ptr()
                for f, a, gp in zip(experts['favorable'].parameters(), experts['adverse'].parameters(), g.parameters())),
            'Specialist clones share parameter storage.')
    evidence = dict(parent_generalist_checkpoint=info['checkpoint'], parent_generalist_file_sha256=info['checkpoint_sha256'],
        parent_generalist_sha256=info['expert_sha256'], initial_clone_sha256={k: old.state_hash(e) for k, e in experts.items()},
        optimizer_state='fresh independent actor/critic Adam', direction_protocol='natural reset-time selection',
        forced_direction=None, architecture=ARCHITECTURE)
    _commit_json(output / 'initialization.json', evidence)
    kernel = specialist_kernel()
    pool = VerifiedPool(min(args.workers, config['num_envs']))
    records = {}
    try:
        with old.output_lock(output):
            try:
                for index, stage in enumerate(old.REGIMES):
                    if args.stop_after_updates is not None and index * config['updates_per_expert'] >= args.stop_after_updates:
                        raise old.Stopped(stage)
                    records[stage] = kernel(pool, experts[stage], g, info, config, stage, output / stage,
                        stop_total=args.stop_after_updates, completed_before=index * config['updates_per_expert'])
                    for name, selection in (('best', 'validation_best'), ('final', 'final_update')):
                        load_specialist(output / stage / (name + '_checkpoint.pt'), config, stage, selection, base, args.device)
                guard_parent(config, g, info)
                files = sorted(p for stage in old.REGIMES for p in (output / stage).rglob('*') if p.is_file())
                _commit_json(output / 'complete.json', dict(training_complete=True,
                    config_sha256=v6.configuration_fingerprint(config), generalist_unchanged=True,
                    stages=records, artifact_sha256={p.relative_to(output).as_posix(): old.hash_file(p) for p in files},
                    bo=False, final_test=False))
            except old.Stopped as stopped:
                old.atomic_json(output / 'run_status.json', dict(status='stopped_at_committed_update', stage=str(stopped)))
        guard_parent(config, g, info)
        return records
    finally:
        pool.close()


def arguments(kind):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--specialists-output-dir', type=Path)
    parser.add_argument('--generalist-checkpoint', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-pipeline', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true', help='Embedded synthetic/numerical tests; no simulator.')
    mode.add_argument('--preflight-only', action='store_true', help='Read-only configuration/seed audit; no ownership or training.')
    parser.add_argument('--stop-after-updates', type=int,
                        help='G absolute stop index; F/A cumulative stop count across both experts. Does not change budget.')
    parser.add_argument('--then-specialists', action='store_true')
    args = parser.parse_args()
    require(args.seed == 0 and args.workers > 0, 'Registered seed0 only; workers must be positive.')
    require(kind == 'generalist' or not args.then_specialists, '--then-specialists is a G60 option.')
    require(args.stop_after_updates is None or args.stop_after_updates >= 1, 'Invalid operational stop.')
    require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; no silent fallback.')
    gdir, fadir = (SMOKE_G_OUTPUT, SMOKE_FA_OUTPUT) if args.check_pipeline else (G_OUTPUT, FA_OUTPUT)
    args.output_dir = (args.output_dir or (gdir if kind == 'generalist' else fadir)).resolve()
    args.specialists_output_dir = (args.specialists_output_dir or
        (args.output_dir.parent / args.output_dir.name.replace('_G400_', '_FA300_from_G400_')
         if kind == 'generalist' and '_G400_' in args.output_dir.name else fadir)).resolve()
    args.generalist_checkpoint = (args.generalist_checkpoint or gdir / CASE / 'generalist_checkpoint.pt').resolve()
    return args


def self_tests():
    """Focused tests, embedded to respect the three-new-files-only requirement."""
    import tempfile
    import unittest
    from unittest.mock import patch

    class Checks(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            torch.set_num_threads(1)
            cls.base = v6.load_backend(ROOT)
            cls.args = SimpleNamespace(device='cpu', workers=1, seed=0, check_pipeline=False)
            cls.cfg = configuration(cls.args, 'generalist')

        def test_01_completed_reference_and_exact_configuration(self):
            g20, f20, _, _ = reference_configuration()
            c = self.cfg
            for key in ('generalist_updates', 'learning_rate', 'adam_epsilon', 'max_grad_norm', 'gamma',
                        'actor_loss', 'critic_loss', 'critic_loss_coefficient', 'entropy_loss_coefficient',
                        'generalist_std_schedule', 'generalist_network_init', 'actor_initialization',
                        'validate_every', 'validation_episodes', 'num_envs', 'trajectories_per_env'):
                self.assertEqual(c[key], g20[key], key)
            info = dict(checkpoint_sha256='file', expert_sha256='state', config_sha256='config', training_config=c)
            f = configuration(self.args, 'specialists', info)
            for key in ('updates_per_expert', 'learning_rate', 'adam_epsilon', 'adam_betas', 'action_std',
                        'max_grad_norm', 'validation_every', 'validation_episodes', 'num_envs', 'trajectories_per_env'):
                self.assertEqual(f[key], f20[key], key)
            self.assertEqual((c['lots'], c['architecture']['observation_dim'], f['architecture']), ([60], 147, ARCHITECTURE))

        def test_02_seed_capacity_separation(self):
            research, smoke = seed_plan(), seed_plan(True)
            method.check_plan(dict(**research, **{'smoke_' + k: v for k, v in smoke.items()}))
            check_plan(research)
            bad = copy.deepcopy(research)
            bad['train_adverse'] = bad['train_favorable']
            with self.assertRaises(ValueError):
                check_plan(bad)

        def test_03_fresh_native_initialization_gains_bias_and_rng(self):
            torch.manual_seed(0)
            model = v6.initialize_generalist(self.base, torch, LOTS, 'cpu', 'rlte-gains', 'paper')
            state = torch.get_rng_state().clone()
            torch.manual_seed(0)
            other = self.base.LogisticNormalExpert(147, 7)
            with torch.no_grad():
                other.actor_mean[-1].bias.fill_(-1.)
            other.set_std(1.)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(old.state_hash(model), old.state_hash(other))
            _state_spec(model.state_dict())
            self.assertTrue(torch.equal(model.actor_mean[-1].bias, torch.full((6,), -1.)))

        def test_04_clones_and_optimizers_are_independent(self):
            g = self.base.LogisticNormalExpert(147, 7).eval().requires_grad_(False)
            f, a = copy.deepcopy(g).requires_grad_(True), copy.deepcopy(g).requires_grad_(True)
            self.assertEqual(old.state_hash(f), old.state_hash(a))
            fo = torch.optim.Adam(f.actor_mean.parameters(), lr=1e-4, eps=1e-5)
            ao = torch.optim.Adam(a.actor_mean.parameters(), lr=1e-4, eps=1e-5)
            self.assertIsNot(fo.state, ao.state)
            self.assertTrue(all(x.data_ptr() != y.data_ptr() and x.data_ptr() != z.data_ptr()
                                and y.data_ptr() != z.data_ptr() for x, y, z in zip(f.parameters(), a.parameters(), g.parameters())))

        def test_05_exact_gradient_kernel_147_and_optimizer_updates(self):
            k = generalist_kernel(_namespace(SimpleNamespace(stop_after_updates=None), self.cfg), self.base, self.cfg)
            ref = old.learning_kernels(SimpleNamespace(device='cpu', training_diagnostics=True, max_grad_norm=1.))
            torch.manual_seed(4)
            a = v6.initialize_generalist(self.base, torch, 60, 'cpu', 'rlte-gains', 'paper')
            b = copy.deepcopy(a)
            x = np.random.default_rng(5).normal(size=(16, 147)).astype(np.float32)
            with torch.no_grad():
                actions = a.sample(torch.tensor(x), True)[0].numpy()
            targets = np.linspace(-1, 1, len(x), dtype=np.float32)
            def optim(m):
                return (torch.optim.Adam(m.actor_mean.parameters(), lr=5e-4, eps=1e-5),
                        torch.optim.Adam(m.critic.parameters(), lr=5e-4, eps=1e-5))
            ao, co = optim(a)
            bo, do = optim(b)
            self.assertEqual(k.learn(a, ao, co, (x, actions, targets)), ref.learn(b, bo, do, (x, actions, targets)))
            self.assertEqual(old.state_hash(a), old.state_hash(b))
            self.assertEqual(old.tree_hash(ao.state_dict()), old.tree_hash(bo.state_dict()))
            self.assertEqual(old.tree_hash(co.state_dict()), old.tree_hash(do.state_dict()))

        def test_06_direction_filter_rejects_before_rollout(self):
            class Pool:
                def exchange(self, command, entries):
                    assert command == 'start' and all(e[-1] is None for e in entries)
                    return [(slot, np.zeros(147), np.zeros(3), dict(strategic_direction='buy' if seed % 2 == 0 else 'sell'))
                            for slot, market, seed, direction in entries]
            def rollout(pool, infer, jobs, device, collect_states, initial_rows):
                self.assertEqual(set(jobs), {r[0] for r in initial_rows})
                n = len(jobs)
                rows = [dict(seed=j[1], market='strategic', remaining_volume=0, reward=1., discounted_return=1.,
                             strategic_direction='buy' if j[1] % 2 == 0 else 'sell') for j in jobs.values()]
                return np.zeros((n, 147)), np.ones((n, 7)) / 7, np.ones(n), np.zeros((n, 3)), rows
            with patch.object(v6, 'rollout_jobs', side_effect=rollout):
                for stage, parity in (('favorable', 0), ('adverse', 1)):
                    data, cursor = method.direction_rollout(Pool(), None, 'strategic', stage, 3,
                        seed_plan(True)['train_' + stage]['start'], 0, None, 0., 'cpu', chunk_size=4)
                    self.assertEqual(cursor, 8)
                    self.assertTrue(all(r['seed'] % 2 == parity for r in data[-1]))

        def test_07_legacy_exploration_horizon_and_std(self):
            actual = [math.sqrt(v6.variance_at(k, 400)) for k in range(400)]
            self.assertEqual(actual[0], 1.)
            self.assertAlmostEqual(actual[-1], math.sqrt(.1))
            self.assertEqual(self.cfg['generalist_exploration']['horizon'], 400)
            self.assertEqual(old.STD, math.sqrt(.1))

        def test_08_resume_codec_rng_optimizer_and_tamper_rejection(self):
            with tempfile.TemporaryDirectory(prefix='strategic60_verify_') as directory:
                path = Path(directory) / 'resume.pt'
                torch.manual_seed(8)
                np.random.seed(9)
                random.seed(10)
                state = method.encode(dict(rng=old.capture_rng(), cursor=128, array=np.arange(3),
                                           expert=self.base.LogisticNormalExpert(147, 7).state_dict()))
                safe_save(path, state)
                self.assertEqual(old.tree_hash(state), old.tree_hash(method.encode(safe_load(path))))
                cp = torch.load(path, weights_only=True)
                cp['payload']['cursor'] += 1
                torch.save(cp, path)
                with self.assertRaises(ValueError):
                    safe_load(path)

        def test_09_strategic20_shapes_and_kind_are_rejected(self):
            with self.assertRaises(ValueError):
                _state_spec(self.base.LogisticNormalExpert(67, 7).state_dict())
            with patch.object(torch, 'load', return_value=dict(checkpoint_kind='strategic_generalist')):
                with self.assertRaises(ValueError):
                    load_strategic60_g(ROOT / 'unused.pt')

        def test_10_specialist_export_loader_and_metadata_tamper(self):
            info = dict(checkpoint_sha256='file', expert_sha256='parent', config_sha256='config', training_config=self.cfg)
            cfg = configuration(self.args, 'specialists', info)
            identity = dict(schema=1, config_sha256=v6.configuration_fingerprint(cfg), stage='favorable',
                            parent_generalist_sha256='parent')
            model = self.base.LogisticNormalExpert(147, 7)
            model.set_std(old.STD)
            with tempfile.TemporaryDirectory(prefix='strategic60_verify_') as directory:
                path = Path(directory) / 'best_checkpoint.pt'
                save_export(path, old.cpu_state(model), 'favorable', 'validation_best', 0, 0., cfg, identity)
                frozen_rng = old.tree_hash(old.capture_rng())
                loaded, payload = load_specialist(path, cfg, 'favorable', 'validation_best', self.base)
                self.assertEqual(old.tree_hash(old.capture_rng()), frozen_rng)
                self.assertEqual(old.state_hash(loaded), old.state_hash(model))
                self.assertFalse(loaded.training or any(p.requires_grad for p in loaded.parameters()))
                for key, value in (('architecture', dict(observation_dim=67, action_dim=7, hidden_dim=128)),
                                   ('selected_update', 301), ('provenance', dict(identity, parent_generalist_sha256='wrong'))):
                    bad = dict(payload, **{key: value})
                    torch.save(bad, path)
                    with self.assertRaises(ValueError):
                        load_specialist(path, cfg, 'favorable', 'validation_best', self.base)

        def test_11_specialist_stage_matches_authoritative_strategic_adapter(self):
            a, b = specialist_kernel(), method.specialist_kernel()
            self.assertEqual(a.__code__.co_code, b.__code__.co_code)
            self.assertEqual(a.__code__.co_consts, b.__code__.co_consts)
            self.assertIs(a.__globals__['save_export'], save_export)
            self.assertIs(b.__globals__['save_export'], old.save_export)

        def test_12_observation_guard_does_not_force_or_mutate(self):
            obs = np.zeros(147)
            row = (0, obs, np.zeros(3), dict(time=0., volume=60., strategic_direction=np.str_('buy')))
            pool = VerifiedPool.__new__(VerifiedPool)
            pool.pool = SimpleNamespace(exchange=lambda command, entries: [row])
            pool.reset_count = 0
            self.assertIs(pool.exchange('start', [(0, 'strategic', 1, None)])[0][1], obs)
            with self.assertRaises(ValueError):
                pool.exchange('start', [(0, 'strategic', 1, 'buy')])
            self.assertEqual(pool.reset_count, 1)

        def test_13_exact_interrupted_resume_g_and_both_specialists(self):
            """Real training kernels/optimizers/IO, synthetic complete trajectories.

            No simulator or seed exposure: the same mathematical data generator
            supplies all uninterrupted/interrupted comparisons in a temp dir.
            """
            a = SimpleNamespace(device='cpu', workers=1, seed=0, check_pipeline=True, stop_after_updates=None)
            cfg = configuration(a, 'generalist')

            class Pool:
                def exchange(self, command, entries):
                    assert command == 'start' and all(e[-1] is None for e in entries)
                    return [(slot, np.zeros(147), np.zeros(3), dict(strategic_direction='buy' if seed % 2 == 0 else 'sell'))
                            for slot, market, seed, direction in entries]

            def rollout(pool, infer, jobs, device, collect_states=False, initial_rows=None):
                jobs = jobs if isinstance(jobs, dict) else dict(enumerate(jobs))
                seeds = [jobs[k][1] for k in sorted(jobs)]
                x = np.stack([np.random.default_rng(s).normal(size=147) for s in seeds]).astype(np.float32)
                z = np.array([[.1, .2, -.1] for _ in seeds], dtype=np.float64)
                with torch.no_grad():
                    actions = infer(torch.tensor(x), torch.tensor(z, dtype=torch.float32))[0].numpy()
                y = np.array([float(s % 7) / 7 for s in seeds], dtype=np.float32)
                rows = [dict(seed=s, market='strategic', strategic_direction='buy' if s % 2 == 0 else 'sell',
                    reward=float(v), discounted_return=float(v), remaining_volume=0., steps=1,
                    inventory_path=[[0., 60.], [15., 0.]], passive_fill_rate=.2, initial_signals=signal.tolist())
                    for s, v, signal in zip(seeds, y, z)]
                return (x, actions, y, z, rows) if collect_states else rows

            def train_g(directory, stop=None):
                torch.manual_seed(0)
                np.random.seed(0)
                random.seed(0)
                expert = v6.initialize_generalist(self.base, torch, LOTS, 'cpu', 'rlte-gains', 'paper')
                ns = _namespace(SimpleNamespace(stop_after_updates=stop), cfg)
                kernel = generalist_kernel(ns, self.base, cfg)
                directory.mkdir(exist_ok=True)
                try:
                    kernel.train(Pool(), LOTS, 'generalist', expert, directory)
                except v6.GeneralistTrainingStopped:
                    pass
                return safe_load(directory / 'generalist/training_resume.pt')

            with tempfile.TemporaryDirectory(prefix='strategic60_resume_') as directory, \
                    patch.object(v6, 'rollout_jobs', side_effect=rollout):
                root = Path(directory)
                direct = train_g(root / 'g_direct')
                stopped = train_g(root / 'g_split', 1)
                self.assertEqual(stopped['updates'], 1)
                split = train_g(root / 'g_split')
                for key in ('expert', 'actor_optimizer', 'critic_optimizer', 'rng', 'updates', 'episodes',
                            'steps', 'signal_count', 'signal_mean', 'signal_m2', 'initial_count',
                            'initial_mean', 'initial_m2', 'regime_cursor', 'best_state', 'best_score',
                            'best_update', 'last_validation'):
                    self.assertEqual(old.tree_hash(method.encode(direct[key])),
                                     old.tree_hash(method.encode(split[key])), 'G ' + key)
                g = self.base.LogisticNormalExpert(147, 7)
                g.load_state_dict(direct['best_state'], strict=True)
                g.eval().requires_grad_(False)
                info = dict(checkpoint_sha256='synthetic_parent', expert_sha256=old.state_hash(g),
                            config_sha256=v6.configuration_fingerprint(cfg), training_config=cfg, checked_artifacts={})
                fc = configuration(a, 'specialists', info)
                kernel = specialist_kernel()
                for stage in old.REGIMES:
                    def train_fa(path, stop=None):
                        try:
                            kernel(Pool(), copy.deepcopy(g), g, info, fc, stage, path, stop_total=stop)
                        except old.Stopped:
                            pass
                        return torch.load(path / 'training_resume.pt', map_location='cpu', weights_only=True)
                    full = train_fa(root / (stage + '_direct'))
                    part = train_fa(root / (stage + '_split'), 1)
                    self.assertEqual(part['state']['updates'], 1)
                    resumed = train_fa(root / (stage + '_split'))
                    for key in ('expert', 'actor_optimizer', 'critic_optimizer', 'rng'):
                        self.assertEqual(old.tree_hash(full[key]), old.tree_hash(resumed[key]), stage + ' ' + key)
                    for key in ('candidate_cursor', 'updates', 'episodes', 'steps', 'best_state', 'best_score',
                                'best_update', 'last_validation', 'validation_seed_manifest'):
                        self.assertEqual(old.tree_hash(full['state'][key]), old.tree_hash(resumed['state'][key]), stage + ' ' + key)

        def test_14_existing_output_config_and_seed_tamper_rejected_before_audit(self):
            registered = dict(config=copy.deepcopy(self.cfg), config_sha256=v6.configuration_fingerprint(self.cfg))
            reservations = dict(seed_plan=copy.deepcopy(self.cfg['seed_plan']))
            check_registration(registered, reservations, self.cfg)
            for key, value in (('workers', 2), ('lots', [20]), ('generalist_network_init', 'legacy'),
                               ('runner_sha256', 'changed'), ('generalist_std_schedule', 'rlte-linear-std')):
                bad = copy.deepcopy(self.cfg)
                bad[key] = value
                with self.assertRaises(ValueError):
                    check_registration(registered, reservations, bad)
            reservations['seed_plan']['train_generalist']['start'] += 1
            with self.assertRaises(ValueError):
                check_registration(registered, reservations, self.cfg)
            with tempfile.TemporaryDirectory(prefix='strategic60_verify_') as directory:
                owner = Path(directory) / 'strategic60_existing'
                owner.mkdir()
                with patch.object(audit_tools, 'audit_seed_history', side_effect=AssertionError('Audit must not start')):
                    with self.assertRaises(ValueError):
                        audit_plan(self.cfg, owner, resume=False)
                # Path guard refuses unrelated artifact directories even for resume.
                with self.assertRaises(ValueError):
                    audit_plan(self.cfg, ROOT / 'regime_market_runs/strategic20_G400_seed0', resume=True)

        def test_15_completed_g_resume_is_read_only_before_child_fa_resume(self):
            with tempfile.TemporaryDirectory(prefix='strategic60_completed_') as directory:
                owner = Path(directory) / 'strategic60_completed'
                owner.mkdir()
                old.atomic_json(owner / 'complete.json', {})
                old.atomic_json(owner / 'run_config.json', dict(config=self.cfg,
                    config_sha256=v6.configuration_fingerprint(self.cfg)))
                old.atomic_json(owner / 'seed_reservations.json', dict(seed_plan=self.cfg['seed_plan']))
                args = SimpleNamespace(output_dir=owner, device='cpu', check_pipeline=False, resume=True)
                with patch(__name__ + '.configuration', return_value=self.cfg), \
                        patch(__name__ + '.prepare', side_effect=AssertionError('No new G seed ownership')), \
                        patch(__name__ + '.VerifiedPool', side_effect=AssertionError('No G worker')), \
                        patch(__name__ + '.load_strategic60_g') as loader:
                    checkpoint = generalist(args)
                    self.assertEqual(checkpoint, owner / CASE / 'generalist_checkpoint.pt')
                    loader.assert_called_once_with(checkpoint, 'cpu', False)
                    args.resume = False
                    with self.assertRaises(ValueError):
                        generalist(args)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    return result
