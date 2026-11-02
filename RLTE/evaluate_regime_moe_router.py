"""Frozen selected-router final evaluation, independent of BO validation.

Five policies use the same fresh independent Flow20 episode seeds. MoE rewards
come from simulator executions of native fused actions, never expert reward sums.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import optimize_regime_moe_router as opt

t, ROOT, require = opt.t, opt.ROOT, opt.require


def load_selected(directory, device='cpu'):
    directory = Path(directory).resolve()
    run = opt.read_json(directory / 'run_config.json')
    config = run['config']
    require(run['config_sha256'] == opt.fingerprint(config), 'BO config fingerprint mismatch.')
    inputs = opt.load_frozen(Path(config['specialist_train_dir']), device)
    require(inputs.identity == config['frozen_identity'] and inputs.provenance == config['checkpoints'], 'Different experts/normalizer.')
    require(inputs.hashes == config['source_sha256'], 'BO sources/artifact paths changed.')
    records = opt.read_records(directory, config)
    require(len(records) == config['trials'], 'BO has not completed the requested budget.')
    complete = opt.unseal(opt.read_json(directory / 'complete.json'))
    require(complete['config_sha256'] == opt.fingerprint(config)
            and complete['completed_result_sha256'] == [t.tree_hash(r) for r in records]
            and complete['frozen_identity'] == inputs.identity, 'BO completion provenance mismatch.')
    checkpoint = directory / 'selected_router.pt'
    require(t.hash_file(checkpoint) == complete['selected_checkpoint_sha256'], 'Selected router checkpoint changed.')
    payload = opt.unseal(torch.load(checkpoint, map_location='cpu', weights_only=True))
    best = max(records, key=lambda r: r['summary']['mean_reward'])
    require(payload['kind'] == 'frozen_flow20_router' and payload['config'] == config
            and payload['config_sha256'] == opt.fingerprint(config) and payload['frozen_identity'] == inputs.identity
            and payload['selected_trial'] == best['trial'] == complete['selected_trial']
            and payload['selected_result_sha256'] == t.tree_hash(best)
            and payload['validation_summary'] == best['summary'] and payload['selection_uses_validation_only'] is True,
            'Router selection must use completed validation scores only.')
    inputs.model.router.load_state_dict(payload['router_state_dict'], strict=True)
    applied = torch.as_tensor(best['applied_parameters'], dtype=torch.float32)
    require(torch.equal(torch.as_tensor(inputs.model.router.parameter_vector()), applied), 'Selected native router parameters mismatch.')
    inputs.model.eval().requires_grad_(False)
    opt.guard(inputs.model, inputs.identity, inputs.hashes)
    hashes = dict(inputs.hashes)
    for path in (directory / 'run_config.json', directory / 'complete.json', checkpoint, Path(__file__).resolve()):
        hashes[str(path)] = t.hash_file(path)
    for path in sorted((directory / 'trials').glob('trial_*/result.json')):
        hashes[str(path)] = t.hash_file(path)
        record = opt.unseal(opt.read_json(path))
        csv_path = directory / record['episode_csv']
        hashes[str(csv_path)] = record['episode_csv_sha256']
    return inputs, config, payload, hashes


def weight_distribution(weights):
    values = np.asarray(weights, dtype=float).reshape(-1, 3)
    if not len(values):
        return dict(decisions=0)
    return dict(decisions=len(values), expert_order=list(opt.ORDER), mean=values.mean(0).tolist(),
        std_population=values.std(0).tolist(), quantile_levels=[0., .05, .25, .5, .75, .95, 1.],
        quantiles=np.quantile(values, [0., .05, .25, .5, .75, .95, 1.], axis=0).tolist(),
        collapse={str(threshold): dict(any_expert_fraction=float((values.max(1) >= threshold).mean()),
            per_expert_fraction=(values >= threshold).mean(0).tolist()) for threshold in (.9, .95, .99)})


def router_summary(rows):
    decisions = [d for row in rows for d in row['router_decisions']]
    weights = np.asarray([d['weights'] for d in decisions])
    z = np.asarray([d['normalized_signals'] for d in decisions])
    require(weights.shape == (sum(r['steps'] for r in rows), 3) and np.isfinite(weights).all()
            and (weights >= 0).all() and np.allclose(weights.sum(1), 1., atol=1e-6), 'Invalid router decision traces.')
    by_signal = {}
    for index, name in enumerate(('OBI', 'MOF', 'price_drift')):
        bins = [z[:, index] < -1, (z[:, index] >= -1) & (z[:, index] < 0),
                (z[:, index] >= 0) & (z[:, index] < 1), z[:, index] >= 1]
        by_signal[name] = {label: weight_distribution(weights[mask]) for label, mask in zip(('<-1', '[-1,0)', '[0,1)', '>=1'), bins)}
    by_t0 = {regime: weight_distribution([d['weights'] for row in rows if row['t0_regime'] == regime
                                        for d in row['router_decisions']]) for regime in ('favorable', 'adverse', 'neutral')}
    return dict(overall=weight_distribution(weights), by_instantaneous_G_standardized_signal=by_signal,
        by_t0_regime=by_t0, signal_bins='Fixed in advance: -1, 0, +1 using frozen G all-step normalizer; no test fitting.',
        t0_definition='Frozen G-training-start pressure >0/<0; reporting strata only, never policy input labels.',
        collapse_definition='Decision weight >=0.90 primary; 0.95/0.99 sensitivity. Not a fitted threshold.')


def run_evaluation(bo_dir, output, device='cpu', workers=8, *, check_pipeline=False, bootstrap_seed=20261101,
                   bootstrap_replicates=10000, protocol_note=''):
    bo_dir, output = Path(bo_dir).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(bo_dir)
            and not output.is_relative_to(opt.DEFAULT_TRAIN) and not output.is_relative_to(t.GENERALIST.parent.parent), 'Use a NEW evaluation directory outside expert/BO experiments.')
    require(device != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable.')
    require(workers > 0 and bootstrap_replicates >= 100 and bootstrap_seed >= 0, 'Invalid evaluation settings.')
    require(check_pipeline or bool(protocol_note.strip()), 'Record the test protocol before full final evaluation.')
    torch.set_num_threads(1)
    inputs, config, selected, hashes = load_selected(bo_dir, device)
    require((config['mode'] == 'pipeline_check') == check_pipeline, 'Research/smoke mode mismatch.')
    block = config['seed_blocks']['final_test']
    print('[preflight] final Flow20 test, no validation-based seed filtering; global history unverified', flush=True)
    report_audit = opt.audit(inputs, dict(final_test=block), owner=bo_dir, owner_config=config, phase='final')
    t.original.check_unchanged(hashes)
    output.mkdir(parents=True, exist_ok=False)
    opt.write_json(output / 'seed_provenance.json', report_audit)
    episodes = config['final_episodes']
    seeds = list(range(block['start'], block['start'] + episodes))
    jobs = [('flow', seed, None) for seed in seeds]
    opt.write_json(output / 'test_seed_manifest.json', dict(seeds=seeds, evidence_type='selected_manifest',
        population='unconditioned Flow20', candidate_block=block, selection='contiguous independent episode seeds; no reward/regime filtering'))
    opt.write_json(output / 'evaluation_config.json', dict(version=1, bo_config_sha256=opt.fingerprint(config),
        selected_trial=selected['selected_trial'], selected_router_sha256=t.hash_file(bo_dir/'selected_router.pt'),
        frozen_identity=inputs.identity, checkpoints=inputs.provenance, deterministic=True, device=device, workers=workers,
        episodes=episodes, bootstrap_seed=bootstrap_seed, bootstrap_replicates=bootstrap_replicates,
        seed_status='functional_check_only' if check_pipeline else 'unverified', global_history='unverified',
        protocol_note=protocol_note, selection_uses_validation_only=True, source_sha256=hashes))
    pool = opt.v6.CpuMarketPool(ROOT, 20, min(workers, 128), allowed_market='flow')
    results, summaries, weights = {}, {}, {}
    default = type(inputs.model.router)().parameter_vector().tolist()
    selected_state = {k: v.clone() for k, v in inputs.model.router.state_dict().items()}
    try:
        for label in ('G', 'F_best', 'A_best', 'MoE_default', 'MoE_BO'):
            t.original.check_unchanged(hashes)
            if label == 'MoE_default':
                inputs.model.router.set_parameters(default)
            elif label == 'MoE_BO':
                inputs.model.router.load_state_dict(selected_state, strict=True)
            router_before = t.state_hash(inputs.model.router)
            with opt.seed_tools.EpisodeJournal(output / (label + '_episodes.csv')) as journal:
                rows, summary = opt.evaluate_policy(pool, inputs, label, jobs, device,
                    collect_router=label.startswith('MoE_'), journal=journal)
            require(t.state_hash(inputs.model.router) == router_before, 'Router changed during frozen inference.')
            summaries[label] = summary
            if label.startswith('MoE_'):
                weights[label] = router_summary(rows)
            # Only paired rewards must stay resident after distribution summaries.
            results[label] = [dict(seed=r['seed'], reward=r['reward']) for r in rows]
            print(f'[final] {label}: mean={summary["mean_reward"]:.6f} std={summary["std_reward"]:.6f}', flush=True)
        comparisons = {}
        for index, reference in enumerate(('G', 'F_best', 'A_best', 'MoE_default')):
            stats, paired = opt.seed_tools.legacy.compare(results[reference], results['MoE_BO'], reference, 'MoE_BO',
                bootstrap_seed + index, bootstrap_replicates)
            comparisons['MoE_BO_minus_' + reference] = stats
            opt.write_csv(output / ('MoE_BO_minus_' + reference + '_paired.csv'), paired)
        opt.guard(inputs.model, inputs.identity, inputs.hashes)
        t.original.check_unchanged(hashes)
        report = dict(policies=summaries, comparisons=comparisons, router_weights=weights, frozen_identity=inputs.identity,
            checkpoint_provenance=inputs.provenance, selected_trial=selected['selected_trial'], global_history='unverified',
            reward_semantics='Actual simulator reward of native fused actions; never weighted expert rewards.',
            inference_scope='Paired episode-seed uncertainty conditional on frozen checkpoints; not training-seed uncertainty.',
            test_used_for_selection=False)
        opt.write_json(output / 'router_evaluation_report.json', report)
        opt.write_json(output / 'complete.json', dict(passed=True, all_input_files_unchanged=True, experts_and_normalizer_unchanged=True,
            policy_episode_count=5 * episodes, check_pipeline=check_pipeline, test_used_for_selection=False))
        return report
    except BaseException as error:
        opt.write_json(output / 'incomplete.json', dict(error_type=type(error).__name__, error=str(error),
            note='Flushed CSV rows are reward evidence; unsaved execution remains unknown.'))
        raise
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run-evaluation', action='store_true')
    mode.add_argument('--check-pipeline', action='store_true')
    parser.add_argument('--bo-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--bootstrap-seed', type=int, default=20261101)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    parser.add_argument('--protocol-note', default='')
    args = parser.parse_args()
    run_evaluation(args.bo_dir, args.output_dir, args.device, args.workers, check_pipeline=args.check_pipeline,
        bootstrap_seed=args.bootstrap_seed, bootstrap_replicates=200 if args.check_pipeline else args.bootstrap_replicates,
        protocol_note=args.protocol_note)


if __name__ == '__main__':
    main()
