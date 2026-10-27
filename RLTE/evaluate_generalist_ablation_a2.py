"""Independent A1-I versus A2 evaluator; never alters the immutable A1 evaluator.

Shared rollout, RNG isolation, statistics and local seed audit are imported from
the frozen A1 evaluator. A2 checkpoint loading verifies its own runner, selected
weights and provenance. --audit-only works before any A2 training is complete.
No final evaluation runs without --run-evaluation and an explicit protocol note.
"""
from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

import evaluate_generalist_ablation_v6 as a1
import train_regime_moe_market_a2 as a2

ROOT = Path(__file__).resolve().parent
PROPOSED_SEED_START = 70000000
SMOKE_SEEDS = tuple(range(92000001, 92000005))
SCHEDULE_DIFFERENCES = {'generalist_std_schedule', 'generalist_exploration', 'generalist_variance'}
PROVENANCE_DIFFERENCES = {'runner_sha256', 'training_experiment', 'a1_reference_sha256'}


def check_references():
    for name, digest in a2.A1_REFERENCE_SHA256.items():
        a1.require(a1.v6.file_hash(ROOT/name) == digest, 'Immutable A1 reference differs: '+name)


def load_a2_generalist(path, base, device, *, allow_pipeline_check=False):
    """Strict selected-state loader; the CLI never enables the test-only override."""
    path = Path(path).resolve();directory = path.parent
    paths = dict(checkpoint=path, run_config=directory.parent/'run_config.json', complete=directory/'complete.json',
                 selected=directory/'generalist/selected.pt', stage=directory/'generalist/stage_complete.json',
                 normalizer=directory/'generalist/normalizer.pt')
    a1.require(all(p.is_file() for p in paths.values()), 'Missing A2 provenance artifacts.')
    hashes = {str(p): a2.file_hash(p) for p in paths.values()}
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    a1.require(isinstance(payload, dict) and payload.get('checkpoint_kind') == 'generalist'
               and payload.get('format_version') == 1, 'Expected an exported Generalist checkpoint.')
    a1.require(payload.get('architecture') == dict(observation_dim=67, action_dim=7, hidden_dim=128), 'Invalid A2 architecture.')
    config = payload['training_config'];run = a1.read_json(paths['run_config'])
    sha = a2.configuration_fingerprint(config)
    a1.require(run.get('config') == config and sha == payload.get('config_sha256') == run.get('config_sha256'),
               'A2 scientific configuration fingerprint mismatch.')
    smoke = config.get('run_kind') == 'pipeline_check_not_research'
    a1.require(not smoke or allow_pipeline_check, 'A smoke checkpoint is not a research policy.')
    expected = dict(version=6, target_market='flow', lots=[20], training_scope='generalist',
        training_experiment='A2_exploration_ablation', generalist_network_init='rlte-gains', actor_initialization='paper',
        actor_latent_bias=[-1.]*6, terminal_time=150, time_delta=15, drop_feature=None,
        forced_liquidation=True, gamma=1., generalist_std_schedule='rlte-linear-std',
        a1_reference_sha256=a2.A1_REFERENCE_SHA256,
        run_kind='pipeline_check_not_research' if smoke else 'generalist_training',
        evaluation_mode='both' if smoke else 'deterministic')
    if not smoke:
        expected.update(generalist_updates=400, batch_trajectories=1280)
    for key, value in expected.items():
        a1.require(key in config and config[key] == value, 'Incompatible A2 setting: '+key)
    a1.require(config['generalist_exploration'] == a2.generalist_exploration_metadata('rlte-linear-std', config['generalist_updates'])
               and config['generalist_variance'] == 'square_of_linear_std_1_to_0.32_per_update', 'A2 exploration metadata mismatch.')
    check_references()
    for name, digest in config['a1_reference_sha256'].items():hashes[str(ROOT/name)] = digest
    a1.require(payload.get('runner_sha256') == config.get('runner_sha256') == a2.file_hash(a2.__file__), 'A2 runner source mismatch.')
    hashes[str(Path(a2.__file__).resolve())] = config['runner_sha256']
    sources = config['source_sha256']
    a1.require(sources == payload.get('source_sha256') and set(sources) == set(base.runtime_metadata()['source_sha256']),
               'A2 native source hash coverage mismatch.')
    for relative, digest in sources.items():
        native = (ROOT/relative).resolve()
        a1.require(native.is_relative_to(ROOT) and native.is_file() and a2.file_hash(native) == digest,
                   'A2 native source mismatch: '+relative)
        hashes[str(native)] = digest
    stats, complete = payload['training_stats'], a1.read_json(paths['complete'])
    updates = config['generalist_updates'];episodes = updates*config['batch_trajectories']
    a1.require(stats == a1.read_json(paths['stage']) and stats.get('training_complete') is True
               and stats.get('stage') == 'generalist' and stats.get('num_lots') == 20
               and stats.get('optimizer_updates') == updates and stats.get('episodes') == episodes
               and 0 <= stats.get('selected_update', -1) <= updates
               and stats.get('validation_evaluation_mode') == 'deterministic'
               and math.isfinite(stats.get('best_validation_mean', float('nan'))), 'Invalid/incomplete A2 selected stage.')
    a1.require(stats.get('provenance') == dict(schema=1, config_sha256=sha, stage='generalist', num_lots=20,
                                              parent_generalist_sha256=None), 'A2 stage provenance mismatch.')
    a1.require(complete.get('status') == 'complete' and complete.get('training_scope') == 'generalist'
               and complete.get('config_sha256') == sha and complete.get('checkpoint_sha256') == hashes[str(path)]
               and complete.get('selected_update') == stats['selected_update']
               and complete.get('optimizer_updates') == updates and complete.get('episodes') == episodes,
               'A2 completion checksum/settings mismatch.')
    state = payload['model_state_dict']
    a1.require(isinstance(state, dict) and all(isinstance(t, torch.Tensor) and torch.isfinite(t).all()
                                              for t in state.values()), 'Invalid A2 tensors.')
    a1.require(a2.tensor_state_fingerprint(state) == payload['expert_sha256'], 'A2 expert fingerprint mismatch.')
    a1.require(a2.file_hash(paths['selected']) == stats['selected_sha256'], 'A2 selected file checksum mismatch.')
    selected = torch.load(str(paths['selected']), map_location='cpu', weights_only=True)
    a1.require(a2.tensor_state_fingerprint(selected) == payload['expert_sha256'], 'A2 export differs from selected weights.')
    a1.require(a2.file_hash(paths['normalizer']) == stats['normalizer_sha256'], 'A2 normalizer file checksum mismatch.')
    normalizer = torch.load(str(paths['normalizer']), map_location='cpu', weights_only=True)
    a1.require(a2.tensor_state_fingerprint(normalizer) == a2.tensor_state_fingerprint(payload['normalizer_state_dict']),
               'A2 normalizer export mismatch.')
    model = base.LogisticNormalExpert(**payload['architecture']);model.load_state_dict(state, strict=True)
    a1.require((model.action_std > 0).all().item(), 'Invalid A2 Normal scale.')
    model.to(device).eval().requires_grad_(False);a1.freeze_check(model, payload['expert_sha256'])
    a1.check_unchanged(hashes)
    return model, dict(checkpoint=str(path), checkpoint_sha256=hashes[str(path)], expert_sha256=payload['expert_sha256'],
        config_sha256=sha, training_config=config, training_stats=stats, training_runtime=payload['runtime'],
        checkpoint_selection=payload['checkpoint_selection'], checked_artifacts=hashes, functional_check_only=smoke)


def check_schedule_ablation(left, right, *, allow_pipeline_check=False):
    a1.require(left.get('generalist_std_schedule') == 'legacy-variance'
               and right.get('generalist_std_schedule') == 'rlte-linear-std', 'Expected A1-I legacy exploration versus A2 linear std.')
    for config in (left, right):
        a1.require(config.get('generalist_network_init') == 'rlte-gains' and config.get('actor_initialization') == 'paper',
                   'Both policies must use the same gains and paper bias.')
        a1.require(allow_pipeline_check or config.get('run_kind') == 'generalist_training', 'Research checkpoint required.')
    changes = {k for k in set(left) | set(right) if left.get(k) != right.get(k)}
    a1.require(changes == SCHEDULE_DIFFERENCES | PROVENANCE_DIFFERENCES,
               'Non-schedule scientific configuration differs: '+str(sorted(changes)))
    return sorted(changes)


def comparison_statistics(left, right, bootstrap_seed, replicates=10000):
    stats, rows = a1.paired_statistics(left, right, bootstrap_seed, replicates)
    stats['difference_definition'] = 'A2 minus A1-I'
    stats['a2_win_rate'] = stats.pop('i_win_rate');stats['a1_i_win_rate'] = stats.pop('l_win_rate')
    rows = [dict(seed=r['seed'], reward_A1_I=r['reward_L'], reward_A2=r['reward_I'],
                 difference_A2_minus_A1_I=r['difference_I_minus_L']) for r in rows]
    return stats, rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('audit-only', 'smoke-test', 'run-evaluation'):modes.add_argument('--'+mode, action='store_true')
    parser.add_argument('--checkpoint-i', type=Path, default=ROOT/'regime_market_runs/flow20_I_seed0/flow_lots_20/generalist_checkpoint.pt')
    parser.add_argument('--checkpoint-a2', type=Path, default=ROOT/'regime_market_runs/flow20_A2_linear_seed0/flow_lots_20/generalist_checkpoint.pt')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed-start', type=int, default=PROPOSED_SEED_START)
    parser.add_argument('--seed-usage', choices=('unverified', 'historical', 'confirmatory'), default='unverified')
    parser.add_argument('--seed-history-note', default='')
    parser.add_argument('--protocol-note', default='')
    parser.add_argument('--audit-root', type=Path, action='append', default=[])
    parser.add_argument('--bootstrap-seed', type=int, default=20261027)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    return parser.parse_args()


def main():
    args = parse_args();output = args.output_dir.resolve()
    a1.require(not output.exists(), 'Output directory already exists; choose a new path.')
    a1.require(args.workers > 0 and args.bootstrap_seed >= 0 and args.bootstrap_replicates >= 100, 'Invalid execution settings.')
    a1.require(args.device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; no silent fallback.')
    a1.require(not args.run_evaluation or bool(args.protocol_note.strip()), 'Agree and record --protocol-note before final evaluation.')
    for path in (args.checkpoint_i, args.checkpoint_a2):
        a1.require(not output.is_relative_to(path.resolve().parent.parent), 'Keep outputs outside training directories.')
    check_references();torch.set_num_threads(1);base = a2.load_backend(ROOT)
    baseline, left = a1.load_generalist(args.checkpoint_i, base, args.device, 'rlte-gains')
    models, infos, differences = [baseline], [left], None
    if not args.audit_only:
        treatment, right = load_a2_generalist(args.checkpoint_a2, base, args.device)
        differences = check_schedule_ablation(left['training_config'], right['training_config'])
        models.append(treatment);infos.append(right)
    hashes = {k:v for info in infos for k,v in info['checked_artifacts'].items()}
    hashes[str(Path(__file__).resolve())] = a2.file_hash(__file__)
    hashes[str(ROOT/'evaluate_generalist_ablation_v6.py')] = a2.A1_REFERENCE_SHA256['evaluate_generalist_ablation_v6.py']
    hashes[str(Path(a2.__file__).resolve())] = a2.file_hash(a2.__file__)
    output.mkdir(parents=True, exist_ok=False)
    a1.write_json(output/'evaluation_config.json', dict(evaluator_version='A2-1',
        arguments={k:str(v) if isinstance(v,Path) else [str(p) for p in v] if k=='audit_root' else v for k,v in vars(args).items()},
        policies=dict(zip(('A1_I','A2'), infos)), permitted_config_differences=differences,
        market='flow', lots=20, episodes_per_policy=10000, deterministic=True, training=False,
        test_batch=a1.TEST_BATCH, inference_batch=a1.INFERENCE_BATCH,
        evaluator_performs_no_tuning=True, runtime=base.runtime_metadata(), input_sha256=hashes))
    if args.smoke_test:
        a1.require(all(not start <= seed < start+10000 for start in (args.seed_start, 60000000) for seed in SMOKE_SEEDS),
                   'Smoke seeds overlap a final block.')
        seeds = list(SMOKE_SEEDS)
        protocol = dict(functional_check_only=True, seed_start=seeds[0], seed_end=seeds[-1])
    else:
        audit = a1.audit_seed_history([ROOT]+args.audit_root, starts=(60000000, args.seed_start), exclude=[output])
        a1.write_json(output/'seed_provenance.json', audit)
        if args.audit_only:
            a1.check_unchanged(hashes)
            a1.write_json(output/'complete.json', dict(mode='audit_only', inventory_files=len(audit['inventory']),
                candidates=audit['candidates'], coverage_gaps=audit['coverage_gaps'], episodes_run=0,
                global_seed_history='unverified', all_inputs_unchanged=True))
            print('A2 seed audit complete; no policy episodes run:', output, flush=True)
            return
        protocol = a1.validate_seed_protocol(args.seed_start, 10000, infos, audit, args.seed_usage, args.seed_history_note)
        seeds = list(range(args.seed_start,args.seed_start+10000))
    a1.write_json(output/'seed_manifest.json', dict(protocol=protocol, seeds=seeds))
    pool = a1.v6.CpuMarketPool(ROOT,20,args.workers,allowed_market='flow');results = {}
    try:
        for label,model,info in zip(('A1_I','A2'),models,infos):
            directory = output/label;directory.mkdir()
            rows,allocations = a1.evaluate_policy(pool,model,seeds,args.device,directory,hashes)
            results[label] = rows
            a1.write_csv(directory/'episodes.csv',rows)
            a1.write_json(directory/'summary.json',a1.reward_summary(rows))
            a1.write_json(directory/'action_allocations.json',allocations)
            a1.freeze_check(model,info['expert_sha256'])
    finally:pool.close()
    stats,paired = comparison_statistics(results['A1_I'],results['A2'],args.bootstrap_seed,args.bootstrap_replicates)
    a1.write_csv(output/'paired_rewards.csv',paired);a1.write_json(output/'comparison.json',stats)
    a1.check_unchanged(hashes)
    a1.write_json(output/'complete.json',dict(mode='smoke_test' if args.smoke_test else 'evaluation',
        episodes_per_policy=len(seeds), protocol=protocol, all_inputs_and_weights_unchanged=True,
        input_sha256=hashes,finished_at_utc=datetime.now(timezone.utc).isoformat()))
    print('A2 evaluation complete:',output,flush=True)


if __name__=='__main__':
    main()
