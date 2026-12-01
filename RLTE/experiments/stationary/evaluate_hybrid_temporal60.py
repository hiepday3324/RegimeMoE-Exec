"""Frozen Hybrid-Temporal evaluation in the native stationary Strategic60 market."""
from __future__ import annotations

from regimemoe.common.paths import new_run_owner, recorded_location

import argparse
from collections import Counter
from pathlib import Path
from types import FunctionType

import numpy as np

from experiments.ablations import evaluate_strategic60_selector_ablation as old
from experiments.classification import run_temporal_router60 as phase1
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as t


SCHEMA = 'strategic60_hybrid_temporal_static_v1'
RUNS = phase1.RUNS
PHASE1 = RUNS / 'strategic60_temporal_router_phase1_v1'
SMOKE = RUNS / 'strategic60_hybrid_temporal_static_smoke_v1'
OUTPUT = RUNS / SCHEMA
HYBRID = 'Hybrid-Temporal'
STATIC = 'Static-Old'
HYSTERESIS = 'Dynamic-Temporal-Hysteresis'
POLICIES = ('Always-G', STATIC, HYSTERESIS, HYBRID)
CONFIRMATIONS = 2
SEED_CANDIDATES = (3_210_000_000, 3_240_000_000, 3_260_000_000)
EPISODES = 512
MARGIN = -.05
INITIAL_CLASSES = ('correct_specialist', 'wrong_specialist', 'generalist')
PHASE1_PINS = {
    'config.json': '33fd3b084dff3f54bb9a0e82ea139a7593dc77dd0fbf28ccd2d6b442a57485c9',
    'split_manifest.json': '500014ad0a60be57e56ffa5b32ab9b42990a4a7fbd7914abd8b152630d0613d4',
    'training/complete.json': '79f17599cafeacc1760ef6e23c34f4755e773e38c40e67ea5deae442b4a08220',
    'training/model.json': '1bf3a6d7ceba245400691d863f493af7ff52874a622623a2b22600e99bcc28da',
    'training/normalizer.json': '290810ef8c579061443d70e6370c422eb38d5e2da4cb67ec0aee8d4cb512db3f',
    'hysteresis/complete.json': 'a4be8f034c5078cd9fff4f77210c838eec8b02d1a086f4411f05151a2d58206c',
    'hysteresis/hysteresis.json': 'bf5678d2b9bbd3ecd5c27fccde2a18c098302880e93c1170024a1b150ab869b5',
}
SMOKE_COUNT = 8


class HybridEpisodeRouter(t.EpisodeRouter):
    def __init__(self, frozen_old, temporal):
        super().__init__(HYSTERESIS, temporal=temporal, confirmations=CONFIRMATIONS)
        self.initial_router = t.EpisodeRouter(STATIC, frozen_old=frozen_old)

    def decide(self, observation):
        if self.selected is None:
            route = self.initial_router.decide(observation)
            self.history.observe(observation)
            self.selected = route['selected_expert']
            self.initial_probability = route['probability_buy']
            classifier = STATIC
        else:
            route = super().decide(observation)
            classifier = 'Temporal'
        return dict(route, classifier_source=classifier, pending_expert=self.challenger, pending_count=self.streak)


def make_hybrid_router(policy, frozen_old, temporal, confirmations):
    c.require(policy == HYBRID and confirmations == CONFIRMATIONS, 'Invalid Hybrid policy or hysteresis configuration.')
    return HybridEpisodeRouter(frozen_old, temporal)


# Phase 1 receipts pin its source byte-for-byte. Give the existing native loop
# a private router binding for Hybrid while leaving the Phase 1 module intact.
hybrid_rollout = FunctionType(t.rollout_batch.__code__, dict(t.rollout_batch.__globals__, EpisodeRouter=make_hybrid_router),
                              t.rollout_batch.__name__, t.rollout_batch.__defaults__, t.rollout_batch.__closure__)
hybrid_rollout.__kwdefaults__ = dict(t.rollout_batch.__kwdefaults__)


def verify_phase1_pins():
    for name, digest in PHASE1_PINS.items():
        path = PHASE1 / name
        c.require(path.is_file() and c.sha(path) == digest, f'Missing or incompatible frozen Phase 1 artifact: {path}')


def load_phase1():
    verify_phase1_pins()
    config = phase1.load_registration(PHASE1, smoke=False, frozen=True)
    temporal, training = phase1.load_temporal(PHASE1, config)
    phase1.completed_stage(PHASE1, config, 'hysteresis', ('hysteresis.json', 'development_candidate_episodes.csv'),
                           dict(training_sha256=training))
    choice = c.read_json(PHASE1 / 'hysteresis/hysteresis.json', sealed=True)
    c.require(choice['confirmations'] == CONFIRMATIONS and choice['split'] == 'development'
              and choice['seeds'] == phase1.seeds_for(config['seed_plan'], 'development')
              and choice['training_sha256'] == training, 'Expected the frozen Phase 1 development choice k=2.')
    return config, temporal


def load_provider(device, config):
    provider = c.FrozenExperts(device)
    parent = phase1.load_old_classifier(provider)
    old_identity = dict(config['old_classifier'], owner=str(recorded_location(config['old_classifier']['owner'])))
    c.require(parent['identity'] == old_identity and provider.identity == config['experts'],
              'Frozen Static-Old classifier or experts differ from Phase 1.')
    return provider, parent['classifier']


def identity(config):
    return dict(phase1_owner=str(PHASE1), phase1_sha256=PHASE1_PINS, old_classifier=config['old_classifier'],
                experts=config['experts'], phase1_sources=config['source_sha256'],
                evaluator_sha256=c.sha(Path(__file__)))


def runtime_sources():
    return dict(phase1.source_hashes(), hybrid_evaluator=c.sha(Path(__file__)))


def initial_equivalence(group):
    first = group[STATIC]['steps'][0]
    hybrid = group[HYBRID]['steps'][0]
    fields = ('observation_before_sha256', 'features', 'probability_buy', 'routing_probability_buy',
              'classifier_expert', 'selected_expert', 'action')
    c.require(all(hybrid[key] == first[key] for key in fields)
              and hybrid['classifier_source'] == STATIC and hybrid['pending_count'] == 0
              and hybrid['pending_expert'] is None, f'Hybrid t=0 differs from Static-Old at seed {first["seed"]}.')


def native_run(provider, frozen_old, temporal, seeds, workers, *, probe=False):
    pool = c.NativePool(workers)
    episodes = []
    try:
        for start in range(0, len(seeds), 8):
            batch = seeds[start:start + 8]
            for policy in POLICIES:
                rollout = hybrid_rollout if policy == HYBRID else t.rollout_batch
                episodes.extend(rollout(pool, provider, batch, policy, frozen_old=frozen_old, temporal=temporal,
                                        confirmations=CONFIRMATIONS, probe_native=probe))
            done = start + len(batch)
            if done % 64 == 0 or done == len(seeds):
                print(f'[native/{provider.device}] {done}/{len(seeds)} matched seeds', flush=True)
    finally:
        pool.close()
    groups = t.matched_episodes(episodes, seeds, POLICIES)
    for group in groups:
        initial_equivalence(group)
    return episodes, groups


def write_traces(directory, episodes, prefix=''):
    c.write_csv(directory / f'{prefix}episodes.csv', [
        dict(e, initial_expert=source['steps'][0]['selected_expert'],
             initial_probability_buy=source['steps'][0]['probability_buy'])
        for e, source in zip(phase1.episode_rows(episodes), episodes)])
    c.write_csv(directory / f'{prefix}steps.csv', [step for e in episodes for step in e['steps']])


def seal_completion(directory, config):
    hashes = {p.name: c.sha(p) for p in sorted(directory.iterdir()) if p.is_file()}
    c.write_json(directory / 'complete.json', dict(schema=SCHEMA, mode=config['mode'],
        config_sha256=c.fingerprint(config), artifact_sha256=hashes))


def smoke_test(config, temporal, workers, owner=SMOKE, *, seed_start):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor

    c.require(type(seed_start) is int and 0 <= seed_start <= 2**32 - SMOKE_COUNT, 'Invalid smoke seed start.')
    block = dict(start=seed_start, capacity=SMOKE_COUNT, count=SMOKE_COUNT)
    seeds = list(range(seed_start, seed_start + SMOKE_COUNT))
    run_config = dict(schema=SCHEMA, mode='smoke', inputs=identity(config), policies=POLICIES,
                      confirmations=CONFIRMATIONS, market=c.MARKET, workers=workers,
                      runtime_source_sha256=runtime_sources(), seed_block=block)
    results = {}
    with c.OwnerLock(RUNS, '.strategic60_selector_allocation.lock'):
        c.require(not owner.exists(), 'Smoke owner already published.')
        print('[preflight] auditing the new Hybrid60 smoke seeds', flush=True)
        audit = auditor.audit_seed_history([c.ROOT], {'smoke': block})
        auditor.require_clean_audit(audit)
        owner.mkdir(exist_ok=False)
        c.write_json(owner / 'seed_provenance.json', audit, sealed=False)
        run_config['seed_audit_sha256'] = c.sha(owner / 'seed_provenance.json')
        c.write_json(owner / 'config.json', run_config)
        c.write_json(owner / 'seed_manifest.json', dict(kind='isolated_native_smoke', seeds=seeds,
            seed_blocks={'smoke': block}, config_sha256=c.fingerprint(run_config), global_history='unverified'))
    provider, frozen_old = load_provider('cpu', config)
    devices = ['cpu', 'cuda'] if provider.torch.cuda.is_available() else ['cpu']
    for device in devices:
        if device != 'cpu':
            provider, frozen_old = load_provider(device, config)
        episodes, groups = native_run(provider, frozen_old, temporal, seeds, workers, probe=True)
        directions = Counter(g[STATIC]['native_direction'] for g in groups)
        c.require(min(directions['buy'], directions['sell']) >= 2, 'Smoke must cover multiple BUY and SELL seeds.')
        for group in groups:
            t.native_prefix(group[STATIC], group[HYBRID])
        replay_seeds = [next(g[STATIC]['seed'] for g in groups if g[STATIC]['native_direction'] == direction)
                        for direction in ('buy', 'sell')]
        _, replay = native_run(provider, frozen_old, temporal, replay_seeds, workers, probe=True)
        originals = {g[STATIC]['seed']: g for g in groups}
        for group in replay:
            seed = group[STATIC]['seed']
            mismatch = c.first_difference(originals[seed], group)
            c.require(mismatch is None, f'Native repeat or legacy regression at {device}/{seed}: {mismatch}')
        results[device] = dict(native_episodes=len(episodes), exact_initial_matches=len(groups), directions=directions,
            repeat_seeds=replay_seeds, exact_replay_episodes=len(replay) * len(POLICIES),
            native_state_rng_probes=sum('native_rng_probe_sha256' in row for e in episodes for row in e['steps']),
            hybrid_switches=sum(e['expert_switches'] for e in episodes if e['policy'] == HYBRID))
        phase1.input_guard(config, provider, frozen=True)
        write_traces(owner, episodes, prefix=device + '_')
    verify_phase1_pins()
    c.require(run_config['inputs'] == identity(config) and run_config['runtime_source_sha256'] == runtime_sources()
              and run_config['seed_audit_sha256'] == c.sha(owner / 'seed_provenance.json'),
              'Smoke sources, inputs or audit changed during execution.')
    c.write_json(owner / 'validation.json', results)
    seal_completion(owner, run_config)
    for device in devices:
        verify_smoke(config, device, owner)
    print(f'[smoke complete] {owner}', flush=True)


def verify_smoke(config, device, owner=SMOKE):
    receipt = c.read_json(owner / 'complete.json', sealed=True)
    run_config = c.read_json(owner / 'config.json', sealed=True)
    c.require(receipt['schema'] == SCHEMA and receipt['mode'] == 'smoke'
              and receipt['config_sha256'] == c.fingerprint(run_config) and run_config['inputs'] == identity(config)
              and run_config.get('runtime_source_sha256') == runtime_sources(),
              'Smoke evidence belongs to different code or frozen inputs.')
    c.require(run_config['schema'] == SCHEMA and run_config['mode'] == 'smoke' and run_config['market'] == c.MARKET
              and run_config['policies'] == list(POLICIES) and run_config['confirmations'] == CONFIRMATIONS,
              'Smoke scientific configuration mismatch.')
    files = receipt['artifact_sha256']
    c.require({'config.json', 'seed_manifest.json', 'seed_provenance.json', 'validation.json',
               f'{device}_episodes.csv', f'{device}_steps.csv'} <= files.keys(),
              'Missing smoke evidence for requested device.')
    for name, sha in files.items():
        c.require(Path(name).name == name and c.sha(c.inside(owner, name)) == sha, 'Smoke artifact changed.')
    block = run_config['seed_block']
    manifest = c.read_json(owner / 'seed_manifest.json', sealed=True)
    audit = c.read_json(owner / 'seed_provenance.json')
    candidate = audit['candidates']['smoke']
    start = block['start']
    c.require(block == dict(start=start, capacity=SMOKE_COUNT, count=SMOKE_COUNT)
              and type(start) is int and 0 <= start <= 2**32 - SMOKE_COUNT
              and manifest == dict(kind='isolated_native_smoke', seeds=list(range(start, start + SMOKE_COUNT)),
                   seed_blocks={'smoke': block}, config_sha256=receipt['config_sha256'], global_history='unverified')
              and run_config['seed_audit_sha256'] == files['seed_provenance.json']
              and audit['audit_schema'] == 'specialist_seed_preflight_v2' and audit['roots'] == [str(c.ROOT)]
              and not audit['excluded'] and audit['global_history'] == 'unverified'
              and audit['machine_certifies_globally_unseen'] is False
              and (candidate['seed_start'], candidate['seed_end'], candidate['capacity']) == (start, start + SMOKE_COUNT - 1, SMOKE_COUNT)
              and candidate['local_status'] == 'no_local_collision_found' and not candidate['overlaps'],
              'Smoke seed manifest or audit mismatch.')
    result = c.read_json(owner / 'validation.json', sealed=True)[device]
    c.require(result['exact_initial_matches'] == SMOKE_COUNT and result['native_episodes'] == SMOKE_COUNT * len(POLICIES)
              and result['exact_replay_episodes'] == 2 * len(POLICIES)
              and len(set(result['repeat_seeds'])) == 2 and set(result['repeat_seeds']) <= set(manifest['seeds'])
              and set(result['directions']) == {'buy', 'sell'} and sum(result['directions'].values()) == SMOKE_COUNT
              and min(result['directions'].values()) >= 2 and result['native_state_rng_probes'] > 0,
              'Smoke validation did not meet the protocol.')
    return c.sha(owner / 'complete.json')


def select_clean_seed_block(audit, starts=SEED_CANDIDATES):
    for start in starts:
        block = audit['candidates'][str(start)]
        c.require(block['seed_start'] == start and block['capacity'] == old.CAPACITY
                  and block['seed_end'] == start + old.CAPACITY - 1, 'Invalid audited seed capacity.')
        if block['local_status'] == 'no_local_collision_found' and not block['overlaps']:
            return dict(start=start, capacity=old.CAPACITY, count=EPISODES)
    raise ValueError('All proposed evaluation blocks collide with local history.')


def paired_row(group):
    static, hybrid = group[STATIC], group[HYBRID]
    direction = hybrid['native_direction']
    correct = 'F' if direction == 'buy' else 'A'
    wrong = 'A' if direction == 'buy' else 'F'
    selected = [row['selected_expert'] for row in hybrid['steps']]
    initial = selected[0]
    status = 'generalist' if initial == 'G' else 'correct_specialist' if initial == correct else 'wrong_specialist'
    prefix = t.native_prefix(static, hybrid)
    delta = hybrid['reward'] - static['reward']
    c.require(hybrid['expert_switches'] or (prefix['first_action_divergence'] is None and delta == 0),
              'Hybrid changed native execution without a switch.')
    return dict(seed=hybrid['seed'], native_direction=direction, initial_expert=initial,
        initial_probability_buy=hybrid['steps'][0]['probability_buy'], initial_classification=status,
        hybrid_switches=hybrid['expert_switches'], hybrid_minus_static_old=delta,
        recovered_to_correct_specialist=initial == wrong and correct in selected[1:],
        left_initially_correct_specialist=initial == correct and any(expert != correct for expert in selected[1:]),
        introduced_wrong_specialist=initial != wrong and wrong in selected[1:],
        wrong_decisions_change=hybrid['specialist_errors'] - static['specialist_errors'],
        **prefix, **{f'reward_{policy}': group[policy]['reward'] for policy in POLICIES})


def describe_pairs(rows):
    distribution = c.helpers().distribution
    deltas = [r['hybrid_minus_static_old'] for r in rows]
    return dict(seeds=len(rows), static_reward=distribution([r[f'reward_{STATIC}'] for r in rows]),
        hybrid_reward=distribution([r[f'reward_{HYBRID}'] for r in rows]), delta=distribution(deltas),
        negative_delta_mass=float(-sum(min(0., d) for d in deltas)), net_delta_sum=float(sum(deltas)))


def policy_metrics(episodes):
    result = old.policy_metrics(episodes)
    counts = Counter((a['selected_expert'], b['selected_expert']) for e in episodes
                     for a, b in zip(e['steps'], e['steps'][1:]))
    result['expert_transition_matrix'] = {a: {b: counts[a, b] for b in 'GFA'} for a in 'GFA'}
    for key, direction in (('A_on_BUY', 'buy'), ('F_on_SELL', 'sell')):
        relevant = [e for e in episodes if e['native_direction'] == direction]
        result[key].update(affected_episodes=sum(e['specialist_errors'] > 0 for e in relevant), eligible_episodes=len(relevant))
    return dict(result, reward_by_switching=t.switching_reward(episodes))


def summarize(groups):
    helper = c.helpers()
    rows = [paired_row(group) for group in groups]
    populations = {}
    for label in ('ALL', 'BUY', 'SELL'):
        subset = [(g, r) for g, r in zip(groups, rows) if label == 'ALL' or r['native_direction'].upper() == label]
        population = dict(matched_seeds=len(subset), policies={})
        populations[label] = population
        if not subset:
            continue
        matched_rows = [r for _, r in subset]
        reward = np.array([[r[f'reward_{policy}'] for policy in (STATIC, HYBRID)] for r in matched_rows])
        draws = helper.bootstrap_means(reward, old.BOOTSTRAP_REPLICATES,
                                      c.metrics20.derived_seed(c.BOOTSTRAP_SEED, 'hybrid_temporal_static', label))
        paired = helper.paired_statistics(reward[:, 1] - reward[:, 0], draws[:, 1] - draws[:, 0])
        population.update(paired=paired, ci_lower_exceeds_diagnostic_margin=None if paired['CI95'] is None else paired['CI95'][0] > MARGIN,
            policies={policy: policy_metrics([g[policy] for g, _ in subset]) for policy in POLICIES},
            by_switching={name: describe_pairs([r for r in matched_rows if bool(r['hybrid_switches']) == switched])
                          for name, switched in (('with_switches', True), ('without_switches', False))},
            by_initial_classification={status: describe_pairs([r for r in matched_rows if r['initial_classification'] == status])
                                       for status in INITIAL_CLASSES},
            switching_by_initial_classification={
                status: describe_pairs([r for r in matched_rows if r['initial_classification'] == status and r['hybrid_switches']])
                for status in INITIAL_CLASSES},
            recovered=describe_pairs([r for r in matched_rows if r['recovered_to_correct_specialist']]),
            left_correct=describe_pairs([r for r in matched_rows if r['left_initially_correct_specialist']]),
            correct_to_wrong=describe_pairs([r for r in matched_rows if r['initial_classification'] == 'correct_specialist'
                                             and r['introduced_wrong_specialist']]))
        population['first_divergence'] = {}
        for field in ('first_expert_divergence', 'first_action_divergence'):
            observed = [r[field] for r in matched_rows if r[field] is not None]
            population['first_divergence'][field] = dict(timestep=helper.distribution(observed),
                                                         no_divergence=len(matched_rows) - len(observed))
    return dict(primary=f'{HYBRID} minus {STATIC}', populations=populations, exact_t0_matches=len(groups),
        bootstrap_replicates=old.BOOTSTRAP_REPLICATES, bootstrap_unit='whole matched episode seed',
        bootstrap_seed=c.BOOTSTRAP_SEED, diagnostic_margin=MARGIN,
        diagnostic_margin_note='Exploratory reference. No prespecified scientific margin for a formal non-inferiority claim.',
        subgroup_note='Initial correctness refers to the simulator direction label. Switching strata condition on realized trajectories.'), rows


def render_report(summary, seed_block):
    def fmt(value):
        return 'n/a' if value is None else f'{value:+.6f}'

    lines = ['# Strategic60 Hybrid-Temporal stationary validation', '',
        'Hybrid starts with the frozen Static-Old decision. The frozen Phase 1 Temporal Classifier scores subsequent '
        'pre-action observations, with the previously selected two-confirmation hysteresis.',
        f'{seed_block["count"]} matched seeds starting at {seed_block["start"]}. Each policy ran a separate native episode.',
        'Native StrategicAgent direction stays fixed within each episode. Local seed history was audited. Global history is unverified.',
        f'The paired bootstrap resamples complete seed groups in {summary["bootstrap_replicates"]:,} replicates.', '',
        '| Group | Seeds | Hybrid − Static-Old | Paired CI95 | Win / loss / tie | CI lower > −0.05 |',
        '|---|---:|---:|---|---|---|']
    for label, group in summary['populations'].items():
        p = group.get('paired')
        if p:
            ci = p['CI95']
            interval = 'n/a' if ci is None else f'[{fmt(ci[0])}, {fmt(ci[1])}]'
            rates = ' / '.join(f'{p[k]:.1%}' for k in ('win_rate', 'loss_rate', 'tie_rate'))
            lines.append(f'| {label} | {group["matched_seeds"]} | {fmt(p["mean"])} | {interval} | {rates} | '
                         f'{group["ci_lower_exceeds_diagnostic_margin"]} |')
    lines += ['', 'The −0.05 comparison is exploratory. A formal non-inferiority claim requires a justified prespecified margin.', '',
              '| Group | Policy | Mean reward | Worst 5% mean | Passive share | Mean time | Completed / early | Switches / switched episodes | A-on-BUY decisions / episodes | F-on-SELL decisions / episodes |',
              '|---|---|---:|---:|---:|---:|---|---|---|---|']
    for label, group in summary['populations'].items():
        for name, m in group['policies'].items():
            lines.append(f'| {label} | {name} | {fmt(m["reward"]["mean"])} | {fmt(m["reward"]["worst5pct_mean"])} | '
                         f'{m["passive_fill_share"]["mean"]:.3f} | {m["completion_time"]["mean"]:.2f} | '
                         f'{m["completed_episodes"]} / {m["completed_before_horizon"]} | '
                         f'{m["total_expert_switches"]} / {m["episodes_with_switch"]} | '
                         f'{m["A_on_BUY"]["count"]} / {m["A_on_BUY"]["affected_episodes"]} | '
                         f'{m["F_on_SELL"]["count"]} / {m["F_on_SELL"]["affected_episodes"]} |')
    lines += ['', '| Group | Realized stratum | Seeds | Static mean | Hybrid mean | Paired mean | Sum of losses on losing seeds |',
              '|---|---|---:|---:|---:|---:|---:|']
    for label, group in summary['populations'].items():
        if not group['matched_seeds']:
            continue
        strata = dict(group['by_switching'], **{f'initial/{k}': v for k, v in group['by_initial_classification'].items()},
                      **{f'switched/{k}': v for k, v in group['switching_by_initial_classification'].items()},
                      wrong_to_correct=group['recovered'], left_correct=group['left_correct'], correct_to_wrong=group['correct_to_wrong'])
        for name, m in strata.items():
            lines.append(f'| {label} | {name} | {m["seeds"]} | {fmt(m["static_reward"]["mean"])} | '
                         f'{fmt(m["hybrid_reward"]["mean"])} | {fmt(m["delta"]["mean"])} | {m["negative_delta_mass"]:.6f} |')
    overall = summary['populations']['ALL']
    diagnostic = 'clears' if overall['ci_lower_exceeds_diagnostic_margin'] else 'does not clear'
    no_switch = overall['by_switching']['without_switches']
    lines += ['', '## Interpretation', '',
        f'The overall paired estimate is {fmt(overall["paired"]["mean"])}. Its CI lower bound {diagnostic} the '
        'exploratory −0.05 reference.',
        f'Exact first-decision probability, expert and action matched on all {summary["exact_t0_matches"]} seeds. '
        f'Hybrid matched native reward on all {no_switch["seeds"]} seeds with zero switches.',
        'First expert and action divergence are recorded per seed. The metrics artifact includes transition matrices and divergence distributions.',
        'Paired changes occur after an execution action diverges. Initial classification errors are shared across the two policies.',
        'Recovery and correct-departure strata describe realized routes. The fixed direction label is a specialist-matching proxy.',
        'The stationary evaluation validates a technical baseline for a future regime-change experiment. That experiment needs its own protocol.', '']
    return '\n'.join(lines).encode()


def evaluate(config, temporal, device, workers, *, owner=OUTPUT, smoke_owner=SMOKE, seed_starts=SEED_CANDIDATES,
             preflight_only=False):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor

    smoke_sha = verify_smoke(config, device, smoke_owner)
    provider, frozen_old = load_provider(device, config)
    sources = runtime_sources()
    with c.OwnerLock(RUNS, '.strategic60_selector_allocation.lock'):
        c.require(not owner.exists(), 'Evaluation owner already exists.')
        candidates = {str(start): dict(start=start, capacity=old.CAPACITY) for start in seed_starts}
        print('[preflight] auditing entire candidate capacities after smoke validation', flush=True)
        audit = auditor.audit_seed_history([c.ROOT], candidates)
        block = select_clean_seed_block(audit, seed_starts)
        seeds = list(range(block['start'], block['start'] + block['count']))
        run_config = dict(schema=SCHEMA, mode='research', inputs=identity(config), smoke_complete_sha256=smoke_sha,
            market=c.MARKET, policies=POLICIES, confirmations=CONFIRMATIONS, thresholds=config['thresholds'],
            device=device, workers=workers, versions=provider.base.runtime_metadata()['versions'],
            seed_block=block, bootstrap_replicates=old.BOOTSTRAP_REPLICATES, diagnostic_margin=MARGIN,
            runtime_source_sha256=sources)
        c.require(verify_smoke(config, device, smoke_owner) == smoke_sha and runtime_sources() == sources,
                  'Code or smoke evidence changed during seed audit.')
        if preflight_only:
            print(f'[preflight passed] verified current smoke {smoke_sha}; clean evaluation capacity {block}; '
                  f'{len(audit["coverage_gaps"])} coverage gaps; no owner created or native evaluation started', flush=True)
            return
        owner.mkdir(exist_ok=False)
        c.write_json(owner / 'seed_manifest.json', dict(seed_blocks={'evaluation': block}, seeds=seeds,
            global_history='unverified', rejected_candidates={name: entry['overlaps'] for name, entry in audit['candidates'].items()
                                                             if entry['overlaps']}))
        c.write_json(owner / 'seed_provenance.json', audit, sealed=False)
        c.write_json(owner / 'config.json', run_config)
        print(f'[preflight] selected {block["start"]}, {len(audit["inventory"])} files, '
              f'{len(audit["coverage_gaps"])} coverage gaps', flush=True)
    episodes, groups = native_run(provider, frozen_old, temporal, seeds, workers)
    summary, rows = summarize(groups)
    summary.update(mode='research', native_episodes=len(episodes), device=device, global_history='unverified')
    phase1.input_guard(config, provider, frozen=True)
    verify_phase1_pins()
    c.require(run_config['inputs'] == identity(config) and runtime_sources() == sources
              and verify_smoke(config, device, smoke_owner) == smoke_sha,
              'Code or smoke evidence changed during evaluation.')
    write_traces(owner, episodes)
    c.write_csv(owner / 'paired_rewards.csv', rows)
    c.write_json(owner / 'summary_metrics.json', summary)
    c.write_new(owner / 'REPORT.md', render_report(summary, block))
    seal_completion(owner, run_config)
    print(f'[evaluation complete] {owner}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true', help='Run deterministic CPU and available CUDA verification.')
    mode.add_argument('--evaluate', action='store_true', help='Audit and run the independent 512-seed benchmark.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--smoke-dir', type=Path, default=SMOKE)
    parser.add_argument('--smoke-seed-start', type=int, help='Fresh contiguous eight-seed block for --smoke.')
    parser.add_argument('--seed-start', type=int, action='append', help='Fresh candidate capacity, checked before allocation.')
    parser.add_argument('--preflight-only', action='store_true', help='With --evaluate, verify the smoke and audit seeds without running the benchmark.')
    args = parser.parse_args()
    owner = new_run_owner(args.output_dir, prefix='strategic60_hybrid_temporal_static_')
    smoke_owner = new_run_owner(args.smoke_dir, prefix='strategic60_hybrid_temporal_static_smoke_')
    c.require(args.workers > 0 and owner != smoke_owner and not (smoke_owner if args.smoke else owner).exists(),
              'Use positive workers and a fresh output owner.')
    c.require((args.smoke_seed_start is not None) == args.smoke and (not args.preflight_only or args.evaluate),
              'Use --smoke-seed-start with --smoke, or --preflight-only with --evaluate.')
    seed_starts = tuple(args.seed_start or SEED_CANDIDATES)
    c.require(len(seed_starts) == len(set(seed_starts)) and all(0 <= s <= 2**32 - old.CAPACITY for s in seed_starts),
              'Invalid candidate seed starts.')
    config, temporal = load_phase1()
    if args.smoke:
        smoke_test(config, temporal, args.workers, smoke_owner, seed_start=args.smoke_seed_start)
    else:
        evaluate(config, temporal, args.device, args.workers, owner=owner, smoke_owner=smoke_owner,
                 seed_starts=seed_starts, preflight_only=args.preflight_only)


if __name__ == '__main__':
    main()
