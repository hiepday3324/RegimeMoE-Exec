"""Add frozen Strategic60 expert controls to the sealed Static/Hybrid 10K cohort."""
from __future__ import annotations


import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

sys.dont_write_bytecode = True

import numpy as np

from experiments.stationary import evaluate_strategic60_hybrid_vs_static_10k as prior
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as temporal


SCHEMA = 'strategic60_gfa_10k_v1'
OUTPUT = prior.RUNS / SCHEMA
PUBLISHED = prior.OUTPUT
PUBLISHED_COMPLETE_SHA = 'b0a2318b8f1d79bdee9524a9c3b39f4f2931ed8a3409d3e9c93f64d81ab429a3'
EXPERTS = ('G60', 'F60', 'A60')
STATIC, HYBRID = tuple(prior.NAMES.values())
ARCHIVED = (STATIC, HYBRID)
POLICIES = EXPERTS + ARCHIVED
CONTRASTS = ((HYBRID, 'G60'), (STATIC, 'G60'), (HYBRID, 'F60'), (HYBRID, 'A60'))
SOURCE = Path(__file__).resolve().relative_to(c.ROOT).as_posix()
TEST = 'tests/test_strategic60_gfa_10k.py'
DEVICE, WORKERS = 'cuda', 8


def verify_source_receipt():
    complete_path = PUBLISHED / 'complete.json'
    c.require(PUBLISHED.is_dir() and not PUBLISHED.is_symlink() and c.sha(complete_path) == PUBLISHED_COMPLETE_SHA,
              'Original published benchmark receipt is missing or changed.')
    receipt = c.read_json(complete_path, sealed=True)
    hashes = receipt['artifact_sha256']
    c.require(receipt['schema'] == prior.SCHEMA and receipt['status'] == 'complete'
              and receipt['policies'] == list(ARCHIVED) and receipt['matched_seeds'] == prior.COUNT
              and receipt['native_episodes'] == 2 * prior.COUNT
              and {p.name for p in PUBLISHED.iterdir()} == set(hashes) | {'complete.json'},
              'Original benchmark is incomplete or has unexpected artifacts.')
    for name, digest in hashes.items():
        path = PUBLISHED / name
        c.require(Path(name).name == name and path.is_file() and not path.is_symlink() and c.sha(path) == digest,
                  'Published artifact checksum mismatch: ' + name)
    return receipt, dict(directory=PUBLISHED.relative_to(c.ROOT).as_posix(), complete_sha256=PUBLISHED_COMPLETE_SHA,
                         config_sha256=receipt['config_sha256'], artifact_sha256=hashes,
                         original_policies=list(ARCHIVED), original_native_episodes=receipt['native_episodes'])


def csv_rows(name):
    with (PUBLISHED / name).open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def terminal_check(episode):
    c.require(episode['episode_id'] == f'{episode["policy"]}:{episode["seed"]}'
              and episode['native_direction'] in ('buy', 'sell')
              and math.isfinite(episode['reward']) and episode['remaining_inventory'] == 0
              and 0 < episode['completion_time'] <= c.MARKET['terminal_time']
              and 0 <= episode['passive_fill_share'] <= 1
              and episode['completed_before_horizon'] == (episode['completion_time'] < c.MARKET['terminal_time'])
              and 0 < episode['decisions'] <= temporal.N_DECISIONS, 'Invalid terminal episode: ' + episode['episode_id'])


def read_published_episodes(seeds, decision_rows):
    groups = {seed: {} for seed in seeds}
    for row in csv_rows('episodes.csv'):
        seed, policy = int(row['seed']), row['policy']
        c.require(seed in groups and policy in ARCHIVED and policy not in groups[seed], 'Unexpected or duplicate archived episode.')
        c.require(row['completed_before_horizon'] in ('True', 'False') and row['initial_expert'] in c.EXPERT_PATHS,
                  'Invalid archived execution fields.')
        episode = dict(row, seed=seed, decisions=int(row['decisions']), expert_switches=int(row['expert_switches']),
                       completed_before_horizon=row['completed_before_horizon'] == 'True')
        for key in ('reward', 'remaining_inventory', 'completion_time', 'passive_fill_share'):
            episode[key] = float(row[key])
        terminal_check(episode)
        groups[seed][policy] = episode
    c.require(all(set(group) == set(ARCHIVED) for group in groups.values()), 'Archived seed coverage is incomplete.')

    cursors = Counter()
    for row in csv_rows('steps.csv'):
        seed, policy, step = int(row['seed']), row['policy'], int(row['timestep'])
        episode = groups[seed][policy]
        key = (seed, policy)
        last = step == episode['decisions'] - 1
        c.require(step == cursors[key] and step < episode['decisions'] and row['episode_id'] == episode['episode_id']
                  and row['native_direction'] == episode['native_direction'] and row['done'] == str(last),
                  'Invalid archived step sequence: ' + episode['episode_id'])
        if step == 0:
            c.require(float(row['time_before']) == 0 and float(row['inventory_before']) == c.MARKET['num_lots']
                      and row['selected_expert'] == episode['initial_expert'] and len(row['observation_before_sha256']) == 64,
                      'Invalid archived reset: ' + episode['episode_id'])
            episode['reset_sha256'] = row['observation_before_sha256']
            episode['initial_action'] = json.loads(row['action'])
        if last:
            c.require(float(row['inventory_after']) == 0 and float(row['time_after']) == episode['completion_time']
                      and float(row['cumulative_reward']) == episode['reward'], 'Archived terminal trace mismatch.')
        cursors[key] += 1
    c.require(sum(cursors.values()) == decision_rows, 'Archived step count differs from completion receipt.')
    for seed, group in groups.items():
        a, b = (group[p] for p in ARCHIVED)
        c.require(all(cursors[seed, p] == e['decisions'] for p, e in group.items())
                  and a['native_direction'] == b['native_direction'] and a['reset_sha256'] == b['reset_sha256']
                  and a['expert_switches'] == 0, f'Archived pair coverage or seeded reset differs at {seed}.')
    return groups


def metrics(episodes, distribution):
    return dict(episodes=len(episodes), reward=distribution([e['reward'] for e in episodes]),
                completion_time=distribution([e['completion_time'] for e in episodes]),
                passive_fill_share=distribution([e['passive_fill_share'] for e in episodes]),
                completed_episodes=sum(e['remaining_inventory'] == 0 for e in episodes),
                completed_before_horizon=sum(e['completed_before_horizon'] for e in episodes))


def cohorts(groups):
    return {label: [group for group in groups.values() if label == 'ALL'
                   or group[STATIC]['native_direction'].upper() == label] for label in ('ALL', 'BUY', 'SELL')}


def policy_metrics(groups, policies):
    distribution = c.helpers().distribution
    return {label: dict(matched_seeds=len(rows), policies={p: metrics([g[p] for g in rows], distribution) for p in policies})
            for label, rows in cohorts(groups).items()}


def verify_published_metrics(groups, published):
    c.require(published['sample_std_ddof'] == 1 and published['native_episodes'] == 2 * len(groups), 'Wrong source metric convention.')
    for label, group in policy_metrics(groups, ARCHIVED).items():
        expected = published['populations'][label]
        c.require(group['matched_seeds'] == expected['matched_seeds'], 'Archived subgroup size changed.')
        for policy, actual in group['policies'].items():
            c.require(all(value == expected['policies'][policy][key] for key, value in actual.items()),
                      f'Re-read {policy} metrics differ from the published {label} values.')


def load_source():
    receipt, identity = verify_source_receipt()
    config = c.read_json(PUBLISHED / 'config.json', sealed=True)
    manifest = c.read_json(PUBLISHED / 'seed_manifest.json', sealed=True)
    audit = c.read_json(PUBLISHED / prior.AUDIT)
    c.require(c.fingerprint(config) == receipt['config_sha256'] == manifest['config_sha256']
              and config['schema'] == manifest['schema'] == prior.SCHEMA and config['market'] == c.MARKET
              and config['policies'] == list(ARCHIVED) and config['deterministic'] is True
              and config['device'] == DEVICE and config['workers'] == WORKERS
              and manifest['audit_sha256'] == config['seed_audit_sha256'] == receipt['artifact_sha256'][prior.AUDIT]
              and config['seed_blocks'] == manifest['seed_blocks'] == prior.choose_blocks(audit)
              and manifest['global_history'] == 'unverified', 'Published configuration, audit or manifest disagree.')
    seeds = manifest['seeds']['evaluation']
    c.require(all(type(s) is int for s in seeds) and seeds == list(range(3_260_000_000, 3_260_010_000)),
              'Published manifest does not contain the required exact 10K seed cohort.')
    smoke = c.read_json(PUBLISHED / 'smoke_verification.json', sealed=True)
    smoke_seeds = smoke['replay_seeds']
    c.require(smoke['status'] == 'passed' and smoke['seeds'] == manifest['seeds']['smoke']
              and len(set(smoke_seeds)) == 2 and set(smoke_seeds) <= set(smoke['seeds'])
              and not set(seeds).intersection(smoke_seeds), 'Separate registered BUY/SELL replay seeds are unavailable.')
    archived = read_published_episodes(seeds, receipt['decision_rows'])
    verify_published_metrics(archived, c.read_json(PUBLISHED / 'summary_metrics.json', sealed=True))
    return config, identity, audit, seeds, smoke_seeds, archived


def verify_reuse_history(before, source_config, identity, audit):
    # Reuse is authorized for this cohort. Require the original audited history
    # plus the sealed publication to account for every current audit input.
    prefix = identity['directory'] + '/'
    recorded = dict(identity['artifact_sha256'], **{'complete.json': identity['complete_sha256']})
    files = before['files']
    c.require({name.removeprefix(prefix): sha for name, sha in files.items() if name.startswith(prefix)} == recorded,
              'Source benchmark changed between its receipt verification and workspace inventory.')
    c.require(all(files.get(name) == digest for name, digest in source_config['source_sha256'].items()),
              'Published evaluator source identity changed.')
    historical = {name: sha for name, sha in files.items() if not name.startswith(prefix) and name not in (SOURCE, TEST)}
    prior.verify_audit(audit, dict(files=historical), PUBLISHED)


def validate_native(episode):
    terminal_check(episode)
    steps = episode['steps']
    expert = temporal.PURE_EXPERTS[episode['policy']]
    c.require(len(steps) == episode['decisions'] and episode['expert_switches'] == 0
              and steps[-1]['done'] is True and steps[-1]['inventory_after'] == 0
              and steps[-1]['time_after'] == episode['completion_time'] and steps[-1]['cumulative_reward'] == episode['reward']
              and all(r['seed'] == episode['seed'] and r['policy'] == episode['policy'] and r['episode_id'] == episode['episode_id']
                      and r['native_direction'] == episode['native_direction'] and r['selected_expert'] == expert
                      and not r['switched'] and r['probability_buy'] is None and r['classifier_expert'] is None
                      and r['timestep'] == i and r['done'] == (i == len(steps) - 1) and math.isfinite(r['step_reward'])
                      for i, r in enumerate(steps)), 'Invalid frozen pure-expert trajectory: ' + episode['episode_id'])


def verify_archived_alignment(seed, native, archived):
    for policy in ARCHIVED:
        old = archived[policy]
        expert = native[old['initial_expert'] + '60']
        initial = expert['steps'][0]
        c.require(old['native_direction'] == expert['native_direction'] and old['reset_sha256'] == initial['observation_before_sha256'],
                  f'{policy} and pure experts disagree on the seeded reset at {seed}.')
        c.require(old['initial_action'] == initial['action'], f'{policy} and its initial pure expert disagree on action at {seed}.')
        if old['expert_switches'] == 0:
            fields = ('reward', 'completion_time', 'passive_fill_share', 'decisions')
            c.require(all(old[key] == expert[key] for key in fields), f'{policy} and its unchanged expert differ at {seed}.')


def native_batch(pool, provider, seeds, *, probe=False):
    episodes = [episode for policy in EXPERTS
                for episode in temporal.rollout_batch(pool, provider, seeds, policy, probe_native=probe)]
    groups = temporal.matched_episodes(episodes, seeds, EXPERTS)
    for episode in episodes:
        validate_native(episode)
    return groups


def verify_smoke(pool, provider, seeds):
    first = native_batch(pool, provider, seeds, probe=True)
    second = native_batch(pool, provider, seeds, probe=True)
    directions = [g['G60']['native_direction'] for g in first]
    c.require(set(directions) == {'buy', 'sell'}, 'Smoke must cover natural BUY and SELL resets.')
    probes = 0
    for seed, a, b in zip(seeds, first, second):
        mismatch = c.first_difference(a, b)
        c.require(mismatch is None, f'Deterministic expert replay differs at seed {seed}: {mismatch}')
        for group in (a, b):
            for episode in group.values():
                c.require(all('native_rng_probe_sha256' in r for r in episode['steps']), 'Missing native RNG probe.')
                probes += len(episode['steps'])
    return dict(status='passed', source='published smoke replay seeds', seeds=seeds, directions=directions,
                smoke_episodes=len(seeds) * len(EXPERTS), exact_replay_episodes=len(seeds) * len(EXPERTS), native_rng_probes=probes)


def run_native(pool, provider, seeds, archived):
    matched = {}
    for first in range(0, len(seeds), WORKERS):
        batch = seeds[first:first + WORKERS]
        for seed, group in zip(batch, native_batch(pool, provider, batch)):
            verify_archived_alignment(seed, group, archived[seed])
            matched[seed] = {**group, **archived[seed]}
        done = first + len(batch)
        if done % 512 == 0 or done == len(seeds):
            print(f'[native/cuda] {done:,}/{len(seeds):,} matched seeds, {len(EXPERTS) * done:,} new episodes', flush=True)
    c.require(list(matched) == seeds and all(set(g) == set(POLICIES) for g in matched.values()), 'Incomplete five-policy cohort.')
    return matched


def paired_comparisons(matched):
    helper = c.helpers()
    populations = {}
    for label, groups in cohorts(matched).items():
        c.require(len(groups) >= 2, 'Too few seeds for paired bootstrap: ' + label)
        differences = np.array([[g[a]['reward'] - g[b]['reward'] for a, b in CONTRASTS] for g in groups])
        seed = c.metrics20.derived_seed(c.BOOTSTRAP_SEED, SCHEMA, label)
        boot = helper.bootstrap_means(differences, prior.BOOTSTRAP_REPLICATES, seed)
        populations[label] = dict(matched_seeds=len(groups), bootstrap_seed=seed, contrasts={
            f'{a} minus {b}': helper.paired_statistics(differences[:, i], boot[:, i], tolerance=prior.TIE_TOLERANCE)
            for i, (a, b) in enumerate(CONTRASTS)})
    return dict(analysis='post_hoc_on_previously_inspected_cohort', bootstrap_unit='whole matched episode seed',
                replicates=prior.BOOTSTRAP_REPLICATES, base_seed=c.BOOTSTRAP_SEED, tie_tolerance=prior.TIE_TOLERANCE,
                populations=populations)


def render_report(config, summary, paired, integrity):
    groups = summary['populations']
    overall = groups['ALL']['policies']
    lines = ['# Strategic60 · Frozen expert controls on the published 10K cohort', '',
        'Thirty thousand new deterministic rollouts of G60, F60 and A60 used native Strategic60 SELL execution on '
        'CUDA with eight CPU simulator workers. The two selector rows come from the sealed publication.', '',
        'All five policies share seeds 3,260,000,000–3,260,009,999 and agree on the natural BUY/SELL reset and initial '
        'observation for every seed. The copied manifest is byte-identical to the original reservation.', '',
        f'Published completion receipt SHA-256 `{config["source_complete_sha256"]}`.', '',
        '## A. Pure-expert performance', '',
        '| Policy | N | Mean | Sample std | Median | BUY | SELL | Worst 5% mean | Mean completion (s) | Passive fill |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for policy in EXPERTS:
        row = overall[policy]
        r = row['reward']
        buy, sell = (groups[label]['policies'][policy]['reward']['mean'] for label in ('BUY', 'SELL'))
        lines.append(f'| {policy} | {r["n"]:,} | {r["mean"]:.6f} | {r["std"]:.6f} | {r["median"]:.6f} | {buy:.6f} | '
                     f'{sell:.6f} | {r["worst5pct_mean"]:.6f} | {row["completion_time"]["mean"]:.3f} | {row["passive_fill_share"]["mean"]:.2%} |')
    lines += ['', '## B. Combined five-policy results', '', '| Policy | N | Mean | Sample std | BUY | SELL |',
              '|---|---:|---:|---:|---:|---:|']
    for policy in POLICIES:
        r = overall[policy]['reward']
        buy, sell = (groups[label]['policies'][policy]['reward']['mean'] for label in ('BUY', 'SELL'))
        lines.append(f'| {policy} | {r["n"]:,} | {r["mean"]:.6f} | {r["std"]:.6f} | {buy:.6f} | {sell:.6f} |')
    lines += ['', '## C. Post-hoc paired comparisons', '',
        f'These descriptive intervals use {paired["replicates"]:,} whole-seed bootstrap replicates with base RNG seed '
        f'{paired["base_seed"]}. Tie tolerance is {paired["tie_tolerance"]:g}. The cohort has already been inspected.', '',
        '| Population | N | Contrast | Mean Δ | CI95% | Win / loss / tie |', '|---|---:|---|---:|---|---|']
    for label, group in paired['populations'].items():
        for contrast, row in group['contrasts'].items():
            rates = ' / '.join(f'{row[key]:.2%}' for key in ('win_rate', 'loss_rate', 'tie_rate'))
            lines.append(f'| {label} | {row["n"]:,} | {contrast} | {row["mean"]:+.6f} | '
                         f'[{row["CI95"][0]:+.6f}, {row["CI95"][1]:+.6f}] | {rates} |')
    lines += ['', '## D. Verification', '',
        f'{integrity["preexisting_files_verified"]:,} workspace files retained their SHA-256. '
        'The original receipt, artifact hashes, expert tensors and terminal reward records were verified.', '',
        f'The smoke completed {summary["smoke"]["smoke_episodes"]} separate native episodes and '
        f'{summary["smoke"]["exact_replay_episodes"]} exact replays on registered verification seeds.', '']
    return '\n'.join(lines).encode('utf-8')


def run():
    prior.fresh(OUTPUT)
    source_config, identity, audit, seeds, smoke_seeds, archived = load_source()
    provider = c.FrozenExperts(DEVICE)
    versions = dict(python=sys.version.split()[0], torch=str(provider.torch.__version__), numpy=np.__version__,
                    gymnasium=version('gymnasium'), scikit_learn=version('scikit-learn'))
    c.require(provider.identity == source_config['frozen_inputs']['experts'] and versions == source_config['versions'],
              'Frozen expert or runtime identity differs from the published benchmark.')
    initial_states = provider.guard(files=True)
    print('[verified] original receipt, 11 artifact hashes, exact cohort and published metrics', flush=True)
    with prior.allocation_lock():
        prior.fresh(OUTPUT)
        print('[integrity] inventorying the workspace and checking for new seed ownership', flush=True)
        before = prior.snapshot(OUTPUT)
        verify_reuse_history(before, source_config, identity, audit)
        OUTPUT.mkdir()
        c.write_json(prior.fresh(OUTPUT / prior.BEFORE), before, sealed=False)
        c.write_json(prior.fresh(OUTPUT / 'source_benchmark_identity.json'), identity)
        manifest_bytes = (PUBLISHED / 'seed_manifest.json').read_bytes()
        c.write_new(prior.fresh(OUTPUT / 'seed_manifest.json'), manifest_bytes)
        c.require(c.sha(OUTPUT / 'seed_manifest.json') == identity['artifact_sha256']['seed_manifest.json'], 'Copied manifest checksum mismatch.')
        config = dict(schema=SCHEMA, market=c.MARKET, experts=provider.identity, device=DEVICE, workers=WORKERS,
            versions=versions, deterministic=True, native_policies=list(EXPERTS), archived_policies=list(ARCHIVED),
            source_complete_sha256=PUBLISHED_COMPLETE_SHA, seed_manifest_sha256=identity['artifact_sha256']['seed_manifest.json'],
            seed_reuse='byte-identical copy of existing reservation for post-hoc paired controls', global_history='unverified',
            source_sha256={name: before['files'][name] for name in (SOURCE, TEST) if name in before['files']},
            workspace_inventory_sha256=c.sha(OUTPUT / prior.BEFORE), bootstrap_replicates=prior.BOOTSTRAP_REPLICATES)
        c.write_json(prior.fresh(OUTPUT / 'config.json'), config)
    print(f'[registered] reused {len(seeds):,} seeds, no additional seed ownership', flush=True)

    pool = c.NativePool(WORKERS)
    try:
        smoke = verify_smoke(pool, provider, smoke_seeds)
        c.require(provider.guard(files=True) == initial_states, 'Expert integrity failed after smoke.')
        print(f'[smoke passed] {smoke}', flush=True)
        started = monotonic()
        matched = run_native(pool, provider, seeds, archived)
        native_seconds = monotonic() - started
    finally:
        pool.close()
    episodes = [g[p] for g in matched.values() for p in EXPERTS]
    c.require(len(episodes) == 3 * prior.COUNT, 'Expected exactly 30,000 new native episodes.')
    summary = dict(schema=SCHEMA, sample_std_ddof=1, native_episodes=len(episodes), matched_seeds=len(seeds),
                   source_episode_metrics_verified=True, five_policy_reset_matches=len(matched),
                   native_seconds=native_seconds, smoke=smoke, populations=policy_metrics(matched, POLICIES))
    paired = paired_comparisons(matched)
    episode_rows = [dict({k: v for k, v in e.items() if k != 'steps'}, initial_expert=e['steps'][0]['selected_expert'])
                    for e in episodes]
    steps = [row for episode in episodes for row in episode['steps']]
    c.write_csv(prior.fresh(OUTPUT / 'episodes.csv'), episode_rows)
    c.write_csv(prior.fresh(OUTPUT / 'steps.csv'), steps)
    c.write_json(prior.fresh(OUTPUT / 'summary_metrics.json'), summary)
    c.write_json(prior.fresh(OUTPUT / 'paired_comparisons.json'), paired)

    states = provider.guard(files=True)
    _, final_identity = verify_source_receipt()
    c.require(final_identity == identity and states == initial_states, 'Published benchmark or expert state changed.')
    c.require(c.sha(OUTPUT / prior.BEFORE) == config['workspace_inventory_sha256'], 'Initial workspace inventory changed.')
    prior.require_same_paths(OUTPUT, before['files'], before['directories'])
    print(f'[integrity] rehashing {len(before["files"]):,} protected files before sealing', flush=True)
    after = prior.hashed_files(sorted(before['files']))
    changed = [name for name, digest in before['files'].items() if after[name] != digest]
    c.require(not changed, f'Existing files changed: {changed[:10]}')
    prior.require_same_paths(OUTPUT, before['files'], before['directories'])
    integrity = dict(status='passed', preexisting_files_verified=len(before['files']) - len(config['source_sha256']),
        protected_files_verified=len(before['files']), directories_verified=len(before['directories']),
        workspace_inventory_sha256=config['workspace_inventory_sha256'], source_complete_sha256=PUBLISHED_COMPLETE_SHA,
        source_artifacts_verified=len(identity['artifact_sha256']), source_reward_rows_unchanged=2 * len(seeds),
        frozen_states_before=initial_states, frozen_states_after=states, changed_files=changed)
    c.write_json(prior.fresh(OUTPUT / 'integrity_verification.json'), integrity)
    c.write_new(prior.fresh(OUTPUT / 'REPORT.md'), render_report(config, summary, paired, integrity))
    expected = (prior.BEFORE, 'source_benchmark_identity.json', 'seed_manifest.json', 'config.json', 'episodes.csv',
                'steps.csv', 'summary_metrics.json', 'paired_comparisons.json', 'integrity_verification.json', 'REPORT.md')
    c.require({p.name for p in OUTPUT.iterdir()} == set(expected), 'Unexpected outputs before sealing.')
    c.write_json(prior.fresh(OUTPUT / 'complete.json'), dict(schema=SCHEMA, status='complete', config_sha256=c.fingerprint(config),
        source_complete_sha256=PUBLISHED_COMPLETE_SHA, native_policies=list(EXPERTS), matched_seeds=len(seeds),
        native_episodes=len(episodes), decision_rows=len(steps), artifact_sha256={name: c.sha(OUTPUT / name) for name in expected},
        finished_at_utc=prior.utc_now()))
    print(f'[complete] {OUTPUT}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--device', choices=(DEVICE,), default=DEVICE)
    parser.add_argument('--workers', type=int, choices=(WORKERS,), default=WORKERS)
    parser.add_argument('--verify-only', action='store_true', help='Verify the published input benchmark without native execution.')
    args = parser.parse_args()
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.verify_only:
        _, identity, _, seeds, _, _ = load_source()
        print(f'Verified {len(seeds)} published seeds and source receipt {identity["complete_sha256"]}.')
        return
    run()


if __name__ == '__main__':
    main()
