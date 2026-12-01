"""Frozen Strategic60 episode selector: exact native proof, then matched G/F/A.

No RL training, classifier fitting, router or BO. Research confirmation uses
512 new matched seeds and 20000 paired bootstrap draws. Selector outcomes are
composed from the committed chosen pure-expert episode ONLY after native
equivalence passes. The diagnostic direction label never selects an expert.

WSL examples (after the separately fitted classifier is complete):
  python -B -m experiments.stationary.evaluate_strategic60_causal_selector --preflight-only --device cuda --workers 8
  python -u -B -m experiments.stationary.evaluate_strategic60_causal_selector --verify-equivalence --device cuda --workers 8
  python -u -B -m experiments.stationary.evaluate_strategic60_causal_selector --run-confirmation --resume --device cuda --workers 8

--check-pipeline uses a private smoke classifier/owner and FOUR confirmation
seeds, explicitly functional only. Never execute a research command to fix a
smoke failure. Preserve equivalence_failure.json; changed source/config or a
failed proof requires a new versioned owner and newly audited seed roles.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from regimemoe.routing.static import strategic60_selector_common as c


def equality_signature(trajectory):
    return {key: trajectory[key] for key in ('initial_observation', 'initial_info', 'initial_snapshot',
                                            'choice', 'transitions', 'terminal', 'decision_probe_passed')}


def pure_native_reference(seed, expert, provider):
    """Unmodified V6 worker/factory at 60 lots; no R1 backend or signal adapter."""
    from regimemoe.training.legacy import train_regime_moe_market_v6 as v6
    pool = v6.CpuMarketPool(c.ROOT, 60, 1, allowed_market='strategic')
    rows = []
    try:
        slot, obs, signals, info = pool.exchange('start', [(0, 'strategic', seed, None)])[0]
        initial = obs.tolist()
        for _ in range(10):
            action = provider.action(expert, obs)
            row = dict(action=action.tolist(), observation_before_sha256=c.array_hash(obs),
                       time_before=info['time'], inventory_before=info['volume'])
            slot, after, reward, done, signals, final = pool.exchange('step', [(0, action)])[0]
            row.update(observation_after_sha256=c.array_hash(after), time_after=final['time'],
                       inventory_after=final['volume'], step_reward=reward, done=done)
            rows.append(row)
            if done:
                return dict(seed=seed, expert=expert, initial_observation=initial, transitions=rows,
                            terminal=c.helpers().canonical_native_info(final, final['strategic_direction']))
            obs, info = after, final
        raise ValueError('Unmodified native worker did not finish.')
    finally:
        pool.close()


def compare_existing_worker(reference, existing):
    keys = ('action', 'observation_before_sha256', 'time_before', 'inventory_before',
            'observation_after_sha256', 'time_after', 'inventory_after', 'step_reward', 'done')
    projected = dict(seed=reference['descriptor']['seed'], expert=reference['choice']['expert'],
        initial_observation=reference['initial_observation'],
        transitions=[{key: row[key] for key in keys} for row in reference['transitions']], terminal=reference['terminal'])
    return c.first_difference(projected, existing)


def verify_equivalence(owner, config):
    c.require(not (owner / 'equivalence_failure.json').exists(), 'Immutable equivalence failure blocks this owner; no bypass or seed reuse.')
    proof = c.read_json(owner / 'equivalence_verification.json', sealed=True)
    c.require(proof['schema'] == c.SCHEMA and proof['config_sha256'] == c.fingerprint(config)
              and proof['classifier_identity'] == config['classifier_parent'] and proof['passed'] is True
              and proof['comparison_tolerance'] == 0. and proof['covered_experts'] == ['A', 'F', 'G']
              and set(proof['seeds_used']) <= set(c.role_seeds(config, 'equivalence')), 'Invalid native equivalence proof.')
    for name, digest in proof['artifact_sha256'].items():
        c.require(c.sha(c.inside(owner, name)) == digest, 'Equivalence evidence changed: ' + name)
    return proof


def seed_evidence(owner, config, role, policy, seed):
    directory = c.trajectory_directory(owner, role, policy, seed)
    receipt = c.read_json(directory / 'result.json', sealed=True)
    paths = (directory / 'result.json', c.inside(owner, receipt['attempt']), c.inside(owner, receipt['trajectory']))
    return {path.relative_to(owner).as_posix(): c.sha(path) for path in paths}


def obtain_episode(pool, provider, parent, owner, config, role, policy, seed, resume, budget):
    result = c.trajectory_directory(owner, role, policy, seed) / 'result.json'
    if result.exists():
        c.require(resume, 'Existing episode requires --resume.')
        return c.read_episode(owner, config, role, policy, seed), False
    if budget[0] is not None and budget[0] <= 0:
        raise c.CollectionStopped('Stopped at committed episode boundary.')
    fresh = c.collect_batch(pool, provider, owner, config, role, policy, [seed], classifier=parent['classifier'], resume=resume)[0]
    if budget[0] is not None:
        budget[0] -= 1
    return fresh, True  # compare fresh typed values BEFORE any JSON reload


def inference_device_diagnostics(provider, observations):
    """Same-state numeric check only, never extra simulator trajectories.

    This descriptive cross-device check does NOT change the exact within-device
    equivalence requirement. Target-lot mismatches are disclosed, never hidden.
    """
    torch = provider.torch
    if not torch.cuda.is_available():
        return dict(cuda_available=False, tested=False)
    import copy
    device_models = {name: {key: copy.deepcopy(model).to(name).eval().requires_grad_(False)
                            for key, model in provider.models.items()} for name in ('cpu', 'cuda')}
    maximum = 0.
    target_mismatches = 0
    comparisons = 0
    for observation in observations:
        x = np.asarray(observation, dtype=np.float32)
        for key in ('G', 'F', 'A'):
            actions = {}
            for device in ('cpu', 'cuda'):
                with torch.inference_mode():
                    actions[device] = device_models[device][key].sample(torch.as_tensor(x[None], device=device), True)[0][0].cpu().numpy()
            c.require(np.isfinite(actions['cpu']).all() and np.isfinite(actions['cuda']).all(), 'Nonfinite cross-device inference.')
            maximum = max(maximum, float(np.max(np.abs(actions['cpu'] - actions['cuda']))))
            target_mismatches += int(c.helpers().target_replica(actions['cpu'], 60) != c.helpers().target_replica(actions['cuda'], 60))
            comparisons += 1
    provider.guard()
    return dict(cuda_available=True, tested=True, comparisons=comparisons, max_absolute_action_difference=maximum,
                rounded_target_disagreements=target_mismatches, same_state_only=True, native_cross_device_trajectory_parity_claim=False,
                within_device_equivalence_tolerance=0.)


def run_equivalence(owner, config, parent, provider, resume, budget):
    c.require(not (owner / 'equivalence_failure.json').exists(), 'Preserve prior failure; a versioned fresh-seed retry is required.')
    if (owner / 'equivalence_verification.json').exists():
        c.require(resume, 'Proof already exists; use --resume to verify it.')
        return verify_equivalence(owner, config)
    c.require(not (owner / 'episodes/confirmation').exists(), 'Cannot expose new smoke seeds after confirmation starts.')
    pool = c.NativePool(1, traced=True)
    evidence, used, covered, observations = {}, [], set(), []
    try:
        for seed in c.role_seeds(config, 'equivalence'):
            reference, _ = obtain_episode(pool, provider, parent, owner, config, 'equivalence', 'Reference', seed, resume, budget)
            selector, _ = obtain_episode(pool, provider, parent, owner, config, 'equivalence', 'Selector', seed, resume, budget)
            for key, trajectory in (('Reference', reference), ('Selector', selector)):
                c.require(trajectory['decision_probe_passed'] is True, 'Missing read-only initial decision probe.')
                evidence.update(seed_evidence(owner, config, 'equivalence', key, seed))
            difference = c.first_difference(equality_signature(reference), equality_signature(selector))
            if difference is not None:
                raise EquivalenceMismatch(dict(seed=seed, kind='selector_vs_pure_expert', first_difference=difference))
            expert = reference['choice']['expert']
            if expert not in covered:
                path = owner / 'legacy_worker' / f'seed_{seed}.json'
                if path.exists():
                    c.require(resume, 'Existing legacy evidence requires --resume.')
                    existing = c.read_json(path, sealed=True)
                else:
                    if budget[0] is not None and budget[0] <= 0:
                        raise c.CollectionStopped('Stopped before uncommitted legacy-worker episode.')
                    existing = pure_native_reference(seed, expert, provider)
                    if budget[0] is not None:
                        budget[0] -= 1
                    c.write_json(path, existing)
                difference = compare_existing_worker(reference, existing)
                if difference is not None:
                    raise EquivalenceMismatch(dict(seed=seed, kind='trace_worker_vs_existing_worker', first_difference=difference))
                evidence[path.relative_to(owner).as_posix()] = c.sha(path)
                covered.add(expert)
            used.append(seed)
            observations.append(reference['initial_observation'])
            print(f'[equivalence] seed={seed} expert={expert} covered={sorted(covered)}', flush=True)
            if covered == {'G', 'F', 'A'}:
                break
        c.require(covered == {'G', 'F', 'A'}, 'Insufficient branch coverage within the predeclared 32-seed cap; no automatic seed extension.')
        device_diagnostic = inference_device_diagnostics(provider, observations)
        c.write_json(owner / 'cpu_cuda_inference.json', device_diagnostic, same=True)
        evidence['cpu_cuda_inference.json'] = c.sha(owner / 'cpu_cuda_inference.json')
        provider.guard(files=True)
        c.guard_classifier_parent(parent)
        proof = dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), passed=True,
            classifier_identity=config['classifier_parent'], comparison_tolerance=0., covered_experts=sorted(covered),
            seeds_used=used, artifact_sha256=evidence, native_episodes=2 * len(used) + len(covered),
            verified=['actions', 'all_observation_hashes', 'inventory', 'rewards', 'native_logs', 'book', 'queue',
                      'noise_and_strategic_RNG', 'read_only_decision_probe', 'unchanged_V6_worker_public_trajectory'],
            scope='Empirical smoke plus frozen deterministic stateless expert identity; confirmation initial-state pairing still mandatory.')
        c.write_json(owner / 'equivalence_verification.json', proof)
        return verify_equivalence(owner, config)
    except c.CollectionStopped:
        raise
    except Exception as error:
        failure = dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), passed=False,
            mismatch=error.detail if isinstance(error, EquivalenceMismatch) else dict(type=type(error).__name__, message=str(error)),
            exposed_seed_receipts=[p.relative_to(owner).as_posix() for p in (owner / 'episodes/equivalence').rglob('result.json')])
        if not (owner / 'equivalence_failure.json').exists():
            c.write_json(owner / 'equivalence_failure.json', failure)
        raise
    finally:
        pool.close()


class EquivalenceMismatch(ValueError):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(json.dumps(c.plain(detail), allow_nan=False))


def episode_metrics(trajectory, policy):
    terminal = trajectory['terminal']
    actions = np.asarray([row['action'] for row in trajectory['transitions']], dtype=float)
    return dict(seed=trajectory['descriptor']['seed'], policy=policy, native_direction=terminal['native_direction'],
        reward=terminal['reward'], completion_time=terminal['time'], remaining_inventory=terminal['volume'],
        passive_fill_share=terminal['passive_fill_rate'], steps=len(actions),
        action_market_mean=float(actions[:, 0].mean()), action_limit_mean=float(actions[:, 1:-1].sum(1).mean()),
        action_inactive_mean=float(actions[:, -1].mean()))


def align_population(populations, seeds):
    c.require(set(populations) == {'G', 'F', 'A'} and len(seeds) == len(set(seeds)), 'Invalid matched policy/seed population.')
    result = {}
    for policy, rows in populations.items():
        mapping = {row['seed']: row for row in rows}
        c.require(len(mapping) == len(rows) == len(seeds) and set(mapping) == set(seeds), 'Missing/duplicate/mismatched episode seeds.')
        result[policy] = [mapping[seed] for seed in seeds]
    for index, seed in enumerate(seeds):
        labels = {result[policy][index]['native_direction'] for policy in result}
        c.require(len(labels) == 1 and labels <= {'buy', 'sell'}
                  and all(np.isfinite(result[policy][index]['reward']) for policy in result), 'Matched direction/reward mismatch.')
    return result


def analyze(owner, config, parent, provider):
    verify_equivalence(owner, config)
    seeds = c.role_seeds(config, 'confirmation')
    populations, all_trajectories, decisions, evidence = {}, {}, [], []
    for policy in ('G', 'F', 'A'):
        trajectories = [c.read_episode(owner, config, 'confirmation', policy, seed) for seed in seeds]
        all_trajectories[policy] = trajectories
        populations[policy] = [episode_metrics(t, policy) for t in trajectories]
    aligned = align_population(populations, seeds)
    classifier = parent['classifier']
    for index, seed in enumerate(seeds):
        initial_hashes = {c.array_hash(np.asarray(all_trajectories[p][index]['initial_observation'], dtype=np.float32)) for p in populations}
        c.require(len(initial_hashes) == 1, 'Cross-policy t0 observation mismatch.')
        choice = classifier.decide(np.asarray(all_trajectories['G'][index]['initial_observation'], dtype=np.float32))
        saved = c.read_json(owner / 'choices' / f'seed_{seed}.json', sealed=True)
        c.require(saved == dict(seed=seed, config_sha256=c.fingerprint(config), choice=choice.record()), 'Causal pre-action commitment mismatch.')
        c.require(all(t[index]['choice'] == choice.record() and t[index]['decision_probe_passed'] is True for t in all_trajectories.values()),
                  'Missing native initial-state/choice evidence.')
        decisions.append(dict(seed=seed, native_direction=aligned['G'][index]['native_direction'], **choice.record()))
    # Primary rule uses only already frozen p(z0). Native direction is NOT used.
    aligned['Selector'] = [dict(aligned[row['expert']][index], policy='Selector') for index, row in enumerate(decisions)]
    matrix = np.asarray([[aligned[p][i]['reward'] for p in ('G', 'F', 'A', 'Selector')] for i in range(len(seeds))])
    direction = np.asarray([r['native_direction'] for r in decisions])
    result = dict(schema=c.SCHEMA, mode=config['mode'], rule=c.RULE, matched_seeds=seeds,
        primary_endpoint='Selector-G', native_confirmation_episodes=3 * len(seeds), composed_selector_episodes=len(seeds),
        bootstrap_replicates=config['execution_bootstrap_replicates'], bootstrap_seed=c.BOOTSTRAP_SEED,
        policy_order=['G', 'F', 'A', 'Selector'], populations={}, final_test_run=False, global_history='unverified')
    for label, mask in (('ALL', np.ones(len(seeds), dtype=bool)), ('BUY', direction == 'buy'), ('SELL', direction == 'sell')):
        n = int(mask.sum())
        if not n:
            result['populations'][label] = dict(episodes=0, policies=None, paired=None)
            continue
        boot = c.helpers().bootstrap_means(matrix[mask], config['execution_bootstrap_replicates'],
            c.metrics20.derived_seed(c.BOOTSTRAP_SEED, 'execution', label))
        policies = {}
        for column, policy in enumerate(result['policy_order']):
            rows = [aligned[policy][i] for i in np.flatnonzero(mask)]
            policies[policy] = dict(reward=c.helpers().distribution(matrix[mask, column]), reward_CI95=c.helpers().interval(boot[:, column]),
                completion_time=c.helpers().distribution([r['completion_time'] for r in rows]),
                passive_fill_share=c.helpers().distribution([r['passive_fill_share'] for r in rows]),
                action_allocation_episode_weighted={key: float(np.mean([r[key] for r in rows]))
                    for key in ('action_market_mean', 'action_limit_mean', 'action_inactive_mean')})
        paired = {f'Selector-{p}': c.helpers().paired_statistics(matrix[mask, 3] - matrix[mask, column], boot[:, 3] - boot[:, column])
                  for column, p in enumerate(('G', 'F', 'A'))}
        result['populations'][label] = dict(episodes=n, policies=policies, paired=paired)
    y = (direction == 'buy').astype(int)
    assignments = np.asarray([r['expert'] for r in decisions])
    result['selection'] = c.metrics20.selective_metrics(y, assignments)
    result['classifier_normalizer_identity'] = parent['identity']
    c.write_json(owner / 'summary_metrics.json', result, same=True)
    c.write_csv(owner / 'selection_decisions.csv', decisions)
    c.write_csv(owner / 'matched_episode_results.csv', [row for p in result['policy_order'] for row in aligned[p]])
    write_report(owner, config, result)
    provider.guard(files=True)
    c.guard_classifier_parent(parent)
    proof = verify_equivalence(owner, config)
    extra = ('equivalence_verification.json', 'cpu_cuda_inference.json', 'summary_metrics.json',
             'selection_decisions.csv', 'matched_episode_results.csv', 'SELECTOR60_RESULTS.md') + tuple(proof['artifact_sha256'])
    extra += tuple(p.relative_to(owner).as_posix() for p in (owner / 'choices').glob('*.json'))
    c.finish_owner(owner, config, extra)
    return result


def write_report(owner, config, result):
    lines = ['# STRATEGIC60 — FROZEN CAUSAL SELECTOR', '',
        '**Functional smoke only — not research performance evidence.**' if config['mode'] == 'pipeline_check' else '**Frozen confirmation evaluation.**', '',
        f"{len(result['matched_seeds'])} matched seeds; three native policies G/F/A; Selector composed only after exact native equivalence PASS.",
        'Native SELL60, T150/dt15, natural direction, obs147/action7. Primary endpoint Selector-G.',
        'Rule fixed before60 development: p<=.20 -> A, p>=.60 -> F, otherwise G; one expert for the whole episode.', '',
        '| Population | Policy | Mean reward | Std | Completion mean | Passive share mean |',
        '|---|---|---:|---:|---:|---:|']
    for label, population in result['populations'].items():
        if not population['episodes']:
            lines.append(f'|{label}|No episodes|||||')
            continue
        for policy, metric in population['policies'].items():
            lines.append(f"|{label}|{policy}|{metric['reward']['mean']}|{metric['reward']['std']}|"
                         f"{metric['completion_time']['mean']}|{metric['passive_fill_share']['mean']}|")
    lines += ['', '| Population | Comparison | Mean delta | CI95 | Win/loss/tie |', '|---|---|---:|---|---|']
    for label, population in result['populations'].items():
        for comparison, delta in (population['paired'] or {}).items():
            lines.append(f"|{label}|{comparison}|{delta['mean']}|{delta['CI95']}|{delta['win_rate']}/{delta['loss_rate']}/{delta['tie_rate']}|")
    lines += ['', '## Selection and limitations', '', '```json', json.dumps(result['selection'], ensure_ascii=False, indent=2), '```', '',
        '20000 percentile bootstrap draws resample exact seed-aligned policy vectors; episode is the sampling unit.',
        'Natural-population Selector-G is primary. Subgroups/other comparisons are descriptive; no significance-driven retuning.',
        'Initial seeds/direction agree across policies; subsequent market paths may depend on their actions.',
        'Classifier accuracy is not evidence of expert advantage. Economic claims require the measured native reward comparison.',
        'Native label is offline diagnostic only; Total MOF requested-volume observability on a real exchange is not established.',
        'One frozen expert set/training seed; no inference of generalization to other generators, hardware or training seeds.',
        'Global seed history remains unverified; final-test reservation was not executed.',
        'See cpu_cuda_inference.json for measured cross-device differences; within-device native equivalence remains exact.', '']
    data = '\n'.join(lines).encode()
    target = owner / 'SELECTOR60_RESULTS.md'
    if target.exists():
        c.require(target.read_bytes() == data, 'Immutable report changed.')
    else:
        c.write_new(target, data)


def run(args):
    provider = c.FrozenExperts(args.device)
    parent = c.load_classifier(args.classifier_dir, provider)
    if args.resume and (args.output_dir / 'complete.json').is_file():
        owner = c.check_owner_path(args.output_dir)
        config = c.read_json(owner / 'run_config.json', sealed=True)['config']
        c.require(config['kind'] == 'evaluation' and config['market'] == c.MARKET and config['rule'] == c.RULE
                  and config['classifier_parent'] == parent['identity'] and config['experts'] == provider.identity
                  and config['mode'] == ('pipeline_check' if args.check_pipeline else 'research')
                  and all(getattr(args, role + '_seed_start') in (None, config['plan'][role]['start'])
                          for role in c.EVALUATION_ROLES),
                  'Completed evaluation does not match the requested frozen inputs.')
        c.check_config(owner, config)
        c.verify_complete(owner, config)
        verify_equivalence(owner, config)
        print('[resume] completed evaluation and equivalence verified read-only', flush=True)
        return
    if not args.resume:
        c.require(not args.output_dir.exists(), 'Output exists; explicit identical --resume required.')
    config = c.make_config(args, provider, 'evaluation', parent)
    owner = c.prepare_owner(args.output_dir, config, provider, resume=args.resume, parent=parent, preflight=args.preflight_only)
    if args.preflight_only:
        return
    with c.OwnerLock(owner):
        c.require(not (owner / 'equivalence_failure.json').exists(), 'Preserve failed owner; no confirmation allowed.')
        if (owner / 'complete.json').exists():
            c.require(args.resume, 'Completed output requires --resume.')
            c.verify_complete(owner, config)
            print('[resume] completed evaluation verified; no native reruns', flush=True)
            return
        budget = [args.stop_after_episodes]
        try:
            if args.verify_equivalence:
                run_equivalence(owner, config, parent, provider, args.resume, budget)
                return
            verify_equivalence(owner, config)
            pool = c.NativePool(args.workers, traced=True)
            try:
                for policy in ('G', 'F', 'A'):
                    c.collect_role(pool, provider, owner, config, 'confirmation', policy, parent['classifier'],
                                   resume=args.resume, budget=budget)
            finally:
                pool.close()
            analyze(owner, config, parent, provider)
            print('[confirmation complete] matched native rewards; no final-test execution', flush=True)
        except c.CollectionStopped as stopped:
            print(str(stopped), flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--verify-equivalence', action='store_true')
    mode.add_argument('--run-confirmation', action='store_true')
    c.add_common_arguments(parser, training=False)
    args = c.validate_arguments(parser.parse_args(argv))
    args.output_dir = c.check_owner_path(args.output_dir or (c.CHECK_EVALUATION_OWNER if args.check_pipeline else c.EVALUATION_OWNER))
    args.classifier_dir = c.check_owner_path(args.classifier_dir or (c.CHECK_CLASSIFIER_OWNER if args.check_pipeline else c.CLASSIFIER_OWNER))
    return args


def main(argv=None):
    return run(arguments(argv))


if __name__ == '__main__':
    main()
