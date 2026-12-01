"""Replay only the sealed Strategic20 and Strategic60 stationary 10K cohorts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.classification import run_temporal_router20 as run20
from experiments.stationary import evaluate_hybrid_temporal60 as hybrid
from experiments.stationary import evaluate_strategic60_gfa_10k as gfa
from experiments.stationary import evaluate_strategic60_hybrid_vs_static_10k as run60
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router20 as t20
from regimemoe.routing.temporal import temporal_router60 as t60


SCHEMA = 'strategic_stationary_100k_reproduction_v1'
RECEIPT20 = 'd50f414f628d34d42870194f193ccc90cfe928c7392b505444aba26ef7f75543'
ARCHIVES = {20: ((run20.EVALUATION, RECEIPT20, t20.POLICIES),),
            60: ((gfa.PUBLISHED, gfa.PUBLISHED_COMPLETE_SHA, tuple(run60.NAMES.values())),
                 (gfa.OUTPUT, gfa.PUBLISHED_GFA_COMPLETE_SHA, gfa.EXPERTS))}
OWNERS = {lots: run60.RUNS / f'strategic{lots}_10k_reproduction_postmigration_v1' for lots in ARCHIVES}
STARTS = {20: 3_330_000_000, 60: 3_260_000_000}
POLICIES = {20: t20.POLICIES, 60: gfa.POLICIES}
WORKERS = 8
COUNT = 10_000
CHUNK = 128
NUMERIC_LIMIT = 1e-12


def seeds_for(lots):
    return list(range(STARTS[lots], STARTS[lots] + COUNT))


def historical_inputs():
    configs, allowed = {}, {}
    for lots, archives in ARCHIVES.items():
        allowed[lots] = {}
        for owner, pin, policies in archives:
            receipt = c.read_json(owner / 'complete.json', sealed=True)
            config = c.read_json(owner / 'config.json', sealed=True)
            manifest = c.read_json(owner / 'seed_manifest.json', sealed=True)
            hashes = receipt['artifact_sha256']
            c.require(not owner.is_symlink() and c.sha(owner / 'complete.json') == pin
                      and receipt['status'] == 'complete' and receipt['matched_seeds'] == COUNT
                      and receipt['native_episodes'] == COUNT * len(policies)
                      and set(p.name for p in owner.iterdir()) == set(hashes) | {'complete.json'}
                      and c.fingerprint(config) == receipt['config_sha256']
                      and tuple(config.get('native_policies', config.get('policies', ()))) == policies
                      and config['market'] == (t20.MARKET if lots == 20 else c.MARKET),
                      'Historical benchmark receipt or protocol changed: ' + owner.name)
            c.require(manifest['seeds']['evaluation'] == seeds_for(lots)
                      and manifest['seed_blocks']['evaluation'] == dict(start=STARTS[lots], capacity=COUNT,
                                                                      count=COUNT, seed_end=STARTS[lots]+COUNT-1),
                      'Historical manifest is not the exact required cohort.')
            for name, digest in dict(hashes, **{'complete.json': pin}).items():
                path = owner / name
                c.require(Path(name).name == name and not path.is_symlink() and c.sha(path) == digest,
                          'Historical artifact SHA-256 mismatch: ' + str(path))
                allowed[lots][path.relative_to(c.ROOT).as_posix()] = digest
            configs[owner] = config
    c.require((gfa.OUTPUT / 'seed_manifest.json').read_bytes() == (gfa.PUBLISHED / 'seed_manifest.json').read_bytes()
              and configs[gfa.OUTPUT]['source_complete_sha256'] == gfa.PUBLISHED_COMPLETE_SHA
              and configs[gfa.OUTPUT]['experts'] == configs[gfa.PUBLISHED]['frozen_inputs']['experts'],
              'GFA60 cohort or expert ancestry changed.')
    for name, expected in configs[run20.EVALUATION]['source_sha256'].items():
        blob = subprocess.check_output(['git', '--no-optional-locks', '-C', str(c.ROOT), 'cat-file', 'blob',
                                        f'{gfa.PRODUCER_REVISION}:RLTE/{name}'],
                                       env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0'))
        # Several historical native sources were checked out with CRLF. The
        # frozen loader separately verifies their exact working-file hashes.
        c.require(any(hashlib.sha256(data).hexdigest() == expected for data in
                      (blob, blob.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))),
                  'Historical Paper source cannot be verified: ' + name)
    run60_receipt, producer_identity = gfa.verify_source_receipt()
    gfa.verify_producer(configs[gfa.PUBLISHED], producer_identity, c.read_json(gfa.PUBLISHED / run60.AUDIT))
    c.require(run60_receipt['matched_seeds'] == COUNT, 'Invalid Strategic60 producer cohort.')
    return configs, allowed


def verify_reuse(audit, before, allowed):
    c.require(set(audit['candidates']) == {str(lots) for lots in STARTS}, 'Unexpected reproduction seed roles.')
    for lots, start in STARTS.items():
        entry = audit['candidates'][str(lots)]
        end = start + COUNT - 1
        c.require((entry['seed_start'], entry['seed_end'], entry['capacity']) == (start, end, COUNT)
                  and entry['local_status'] == 'collision' and entry['overlaps'], 'Expected sealed historical reservation.')
        for name, digest in allowed[lots].items():
            c.require(before['files'].get(name) == digest, 'Audited historical hash mismatch: ' + name)
        for overlap in entry['overlaps']:
            path = Path(overlap['source'])
            c.require(path.is_relative_to(c.ROOT) and path.relative_to(c.ROOT).as_posix() in allowed[lots]
                      and start <= overlap['seed_start'] <= overlap['seed_end'] <= end,
                      'Unauthorized reuse of a historical seed: ' + str(overlap))


def load_policies(configs):
    provider20 = t20.FrozenExperts20('cuda')
    static20, ledger, identity20 = run20.load_static_reference()
    _, model20, temporal20, _ = run20.load_frozen_training(run20.TRAIN, identity20, provider20.identity)
    original20 = configs[run20.EVALUATION]
    c.require(provider20.identity == original20['expert_identity'] and temporal20 == original20['temporal']
              and identity20['identity'] == original20['static_reference']['identity'], 'Historical Strategic20 models differ.')
    cfg60, model60 = hybrid.load_phase1()
    provider60, static60 = hybrid.load_provider('cuda', cfg60)
    reference60 = configs[gfa.PUBLISHED]['frozen_inputs']
    current60 = hybrid.identity(cfg60)
    c.require(all(current60[key] == reference60[key] for key in ('phase1_sha256', 'experts', 'phase1_sources'))
              and {k: v for k, v in current60['old_classifier'].items() if k != 'owner'} ==
                  {k: v for k, v in reference60['old_classifier'].items() if k != 'owner'}
              and cfg60['thresholds'] == reference60['thresholds'] and reference60['confirmations'] == 2
              and provider20.identity != provider60.identity, 'Historical Strategic60 models differ.')
    states = {20: provider20.guard(), 60: provider60.guard(files=True)}

    def guard():
        ledger.unchanged()
        hybrid.verify_phase1_pins()
        hybrid.phase1.input_guard(cfg60, provider60, frozen=True)
        c.require(provider20.guard() == states[20] and provider60.guard(files=True) == states[60],
                  'Frozen model state changed during reproduction.')

    return {20: (provider20, static20, model20), 60: (provider60, static60, model60)}, states, guard


def rollout(lots, pool, inputs, seeds, probe=False):
    provider, static, model = inputs
    if lots == 20:
        return run20.run_native(pool, provider, seeds, POLICIES[20], static, model)
    groups = {}
    for offset in range(0, len(seeds), WORKERS):
        batch = seeds[offset:offset + WORKERS]
        native = gfa.native_batch(pool, provider, batch, probe=probe)
        _, routed, _ = run60.native_run(pool, provider, static, model, batch, WORKERS, probe=probe)
        for seed, expert_group, routed_group in zip(batch, native, routed, strict=True):
            group = dict(expert_group)
            for key, policy in run60.NAMES.items():
                episode = routed_group[key]
                identity = dict(policy=policy, episode_id=f'{policy}:{seed}')
                group[policy] = dict(episode, **identity, steps=[dict(row, **identity) for row in episode['steps']])
                first = episode['steps'][0]
                pure = expert_group[first['selected_expert'] + '60']
                c.require(first['action'] == pure['steps'][0]['action'] and (episode['expert_switches'] or
                          all(episode[k] == pure[k] for k in ('reward', 'completion_time', 'decisions', 'passive_fill_share'))),
                          f'Strategic60 initial or unchanged expert mismatch at {seed}/{policy}.')
            c.require(len({(row['native_direction'], row['steps'][0]['observation_before_sha256'])
                           for row in group.values()}) == 1, f'Strategic60 policies disagree on the reset at {seed}.')
            groups[seed] = group
    return groups


def smoke(lots, pool, inputs):
    seeds = seeds_for(lots)[:WORKERS]
    first = rollout(lots, pool, inputs, seeds, probe=True)
    second = rollout(lots, pool, inputs, seeds, probe=True)
    directions = {group[POLICIES[lots][0]]['native_direction'] for group in first.values()}
    c.require(directions == {'buy', 'sell'}, 'First eight historical seeds lack BUY or SELL smoke coverage.')
    for seed in seeds:
        difference = c.first_difference(first[seed], second[seed])
        c.require(difference is None, f'Strategic{lots} deterministic replay mismatch {seed}: {difference}')
    return dict(seeds=seeds, native_smoke_episodes=len(seeds)*5, exact_replay_episodes=len(seeds)*5,
                included_in_reproduction_count=False)


def encode(episode):
    return json.dumps(c.plain(episode), separators=(',', ':'), allow_nan=False)


def sha_text(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def open_journal(owner, config):
    db = sqlite3.connect(owner / 'rollouts.sqlite3')
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS identity (config_sha256 TEXT NOT NULL PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS rollouts (seed INTEGER, policy TEXT, payload TEXT NOT NULL, '
                   'sha256 TEXT NOT NULL, PRIMARY KEY(seed, policy)) WITHOUT ROWID')
        identity = db.execute('SELECT config_sha256 FROM identity').fetchall()
        digest = c.fingerprint(config)
        if not identity:
            c.require(not db.execute('SELECT 1 FROM rollouts LIMIT 1').fetchone(), 'Unregistered journal rows.')
            db.execute('INSERT INTO identity VALUES (?)', (digest,))
        else:
            c.require(identity == [(digest,)], 'Resume journal belongs to a different configuration.')
    return db


def journal_progress(db, lots):
    rows = db.execute('SELECT seed, policy FROM rollouts ORDER BY seed, policy')
    policies = sorted(POLICIES[lots])
    count = 0
    for seed, entries in itertools.groupby(rows, key=lambda row: row[0]):
        c.require(seed == STARTS[lots] + count and [row[1] for row in entries] == policies,
                  f'Strategic{lots} journal has partial or unexpected seed {seed}.')
        count += 1
    c.require(count <= COUNT and (count == COUNT or count % CHUNK == 0), 'Invalid journal chunk boundary.')
    return count


def save_batch(db, groups, lots, seeds):
    c.require(list(groups) == seeds and all(set(group) == set(POLICIES[lots]) for group in groups.values()),
              'Simulator returned incomplete matched seed coverage.')
    rows = []
    for seed, group in groups.items():
        for policy, episode in group.items():
            payload = encode(episode)
            rows.append((seed, policy, payload, sha_text(payload)))
    with db:
        db.executemany('INSERT INTO rollouts VALUES (?, ?, ?, ?)', rows)


def read_episode(db, seed, policy):
    row = db.execute('SELECT payload, sha256 FROM rollouts WHERE seed=? AND policy=?', (seed, policy)).fetchone()
    c.require(row is not None and sha_text(row[0]) == row[1], f'Incomplete or altered episode journal: {seed}/{policy}')
    episode = json.loads(row[0])
    c.require((episode['seed'], episode['policy']) == (seed, policy), 'Episode journal identity mismatch.')
    return episode


def difference(expected, actual, field):
    if type(expected) is type(actual) and expected == actual:
        return None
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        results = [result for i, (a, b) in enumerate(zip(expected, actual))
                   if (result := difference(a, b, f'{field}[{i}]')) is not None]
        if not results:
            return None
        if all(result['absolute_difference'] is not None for result in results):
            return dict(results[0], max_absolute_difference=max(r['max_absolute_difference'] for r in results))
        return dict(results[0], max_absolute_difference=None)
    delta = abs(float(actual) - float(expected)) if type(expected) in (float, int) and type(actual) in (float, int) else None
    if delta == 0 and type(expected) in (float, int) and type(actual) in (float, int):
        return None  # CSV does not always preserve the numeric scalar's original type.
    return dict(field=field, historical=expected, reproduced=actual, absolute_difference=delta, max_absolute_difference=delta)


def csv_value(value, actual):
    if value == '':
        return None
    if isinstance(actual, str) or (actual is None and not value.startswith(('[', '{'))):
        return value
    return json.loads(value) if value not in ('True', 'False') else value == 'True'


def note_differences(state, old, new, key, timestep):
    seed, policy = key
    for field, cell in old.items():
        actual = new.get(field)
        found = difference(csv_value(cell, actual), actual, field)
        if found is None:
            continue
        delta = found['max_absolute_difference']
        state['mismatched_fields'] += 1
        if delta is None:
            state['non_numeric_mismatches'] += 1
        else:
            state['max_absolute_difference'] = max(state['max_absolute_difference'], delta)
        first = state.get('first_difference')
        if first is None or (seed, timestep) < (first['seed'], first['timestep']):
            state['first_difference'] = dict(seed=seed, policy=policy, timestep=timestep, **found)


def csv_output(owner, name):
    return (owner / (name + '.partial')).open('w', newline='', encoding='utf-8')


def episode_key(row):
    return int(row['seed']), row['policy']


def export_csv(db, lots, owner, discrepancies, *, steps=False):
    name = 'steps.csv' if steps else 'episodes.csv'
    groups, archived_keys = {}, set()
    with csv_output(owner, name) as stream:
        writer = None
        for source, _, policies in ARCHIVES[lots]:
            with (source / name).open(newline='', encoding='utf-8') as archived:
                reader = csv.DictReader(archived)
                if writer is None:
                    writer = csv.DictWriter(stream, reader.fieldnames)
                    writer.writeheader()
                for key, history in itertools.groupby(reader, key=episode_key):
                    seed, policy = key
                    c.require(seed in range(STARTS[lots], STARTS[lots]+COUNT) and policy in policies
                              and key not in archived_keys, f'Invalid archived trajectory order or identity: {key}')
                    archived_keys.add(key)
                    episode = read_episode(db, seed, policy)
                    if steps:
                        fresh = episode['steps']
                    else:
                        row = {name: value for name, value in episode.items() if name != 'steps'}
                        first = episode['steps'][0]
                        row.update(initial_expert=first['selected_expert'], initial_probability_buy=first['probability_buy'])
                        groups.setdefault(seed, {})[policy] = row
                        fresh = [row]
                    state = discrepancies[policy]
                    for i, (old, new) in enumerate(itertools.zip_longest(history, fresh)):
                        timestep = i if steps else -1
                        if old is None or new is None:
                            note_differences(state, {'row_present': str(old is not None)}, {'row_present': str(new is not None)}, key, timestep)
                        else:
                            note_differences(state, old, new, key, timestep)
                        if new is not None:
                            writer.writerow({field: json.dumps(new[field], allow_nan=False)
                                             if isinstance(new.get(field), (list, dict)) else new.get(field)
                                             for field in writer.fieldnames})
    c.require(len(archived_keys) == COUNT * 5, f'Incomplete number of historical trajectories in {name}.')
    (owner / (name + '.partial')).replace(owner / name)
    return groups


def compare_metrics(lots, groups):
    helper = c.helpers()
    populations = {}
    summaries = [c.read_json(owner / 'summary_metrics.json', sealed=True) for owner, _, _ in ARCHIVES[lots]]
    historical_gfa = c.read_json(gfa.OUTPUT / 'paired_comparisons.json', sealed=True) if lots == 60 else None
    for label in ('ALL', 'BUY', 'SELL'):
        cohort = [g for _, g in sorted(groups.items()) if label == 'ALL' or next(iter(g.values()))['native_direction'].upper() == label]
        originals = [item['populations'][label] for item in summaries]
        original_metrics = {p: row['reward'] for source in originals for p, row in source['policies'].items()}
        policy_metrics = {p: dict(historical=original_metrics[p], reproduced=helper.distribution([g[p]['reward'] for g in cohort]))
                          for p in POLICIES[lots]}
        runs = ((run20.CONTRASTS, originals[0]['bootstrap_seed'], originals[0]['paired']),) if lots == 20 else (
            (((gfa.HYBRID, gfa.STATIC),), summaries[0]['bootstrap_seeds'][label],
             {f'{gfa.HYBRID} minus {gfa.STATIC}': originals[0]['paired']}),
            (gfa.CONTRASTS, historical_gfa['populations'][label]['bootstrap_seed'], historical_gfa['populations'][label]['contrasts']))
        paired = {}
        for contrasts, seed, expected in runs:
            deltas = np.array([[g[a]['reward'] - g[b]['reward'] for a, b in contrasts] for g in cohort])
            draws = helper.bootstrap_means(deltas, 20_000, seed)
            for i, (a, b) in enumerate(contrasts):
                key = f'{a} minus {b}'
                actual = helper.paired_statistics(deltas[:, i], draws[:, i], tolerance=run20.TIE_TOLERANCE)
                paired[key] = dict(historical={k: expected[key][k] for k in actual}, reproduced=actual)
        populations[label] = dict(matched_seeds=len(cohort), policies=policy_metrics, paired=paired)
    return populations


def verdict(state):
    if not state['mismatched_fields']:
        return 'EXACT PASS'
    return ('NUMERICAL PASS' if not state['non_numeric_mismatches'] and state['max_absolute_difference'] <= NUMERIC_LIMIT
            else 'FAIL')


def write_report(owner, lots, db):
    states = {p: dict(mismatched_fields=0, max_absolute_difference=0., non_numeric_mismatches=0) for p in POLICIES[lots]}
    groups = export_csv(db, lots, owner, states)
    export_csv(db, lots, owner, states, steps=True)
    metrics = compare_metrics(lots, groups)
    aggregate = dict(mismatched_fields=0, max_absolute_difference=0., non_numeric_mismatches=0)
    for label, population in metrics.items():
        for category in ('policies', 'paired'):
            for name, values in population[category].items():
                for field, expected in values['historical'].items():
                    found = difference(expected, values['reproduced'][field], f'{label}/{name}/{field}')
                    if found is not None:
                        state = states[name] if category == 'policies' else aggregate
                        state['mismatched_fields'] += 1
                        delta = found['max_absolute_difference']
                        state['non_numeric_mismatches'] += delta is None
                        state['max_absolute_difference'] = max(state['max_absolute_difference'], delta or 0.)
                        state.setdefault('first_aggregate_difference', found)
    for state in (*states.values(), aggregate):
        state['verdict'] = verdict(state)
    status = max((state['verdict'] for state in (*states.values(), aggregate)), key=('EXACT PASS', 'NUMERICAL PASS', 'FAIL').index)
    result = dict(inventory=lots, native_episodes=len(groups)*5, matched_seeds=len(groups), verdict=status,
                  numeric_absolute_limit=NUMERIC_LIMIT, policies=states, paired_aggregates=aggregate, populations=metrics)
    write_local(owner, 'comparison.json', result)
    rows = [f'# Strategic{lots} stationary 10K reproduction', '', f'{len(groups)*5:,} new native episodes. **{status}**.', '',
            '| Policy | Paper mean ± SD | Reproduction mean ± SD | Verdict |', '|---|---:|---:|---|']
    for p, values in metrics['ALL']['policies'].items():
        a, b = values['historical'], values['reproduced']
        rows.append(f'| {p} | {a["mean"]:.9f} ± {a["std"]:.9f} | {b["mean"]:.9f} ± {b["std"]:.9f} | {states[p]["verdict"]} |')
    rows += ['', 'See `comparison.json` for first discrepancies, paired CI95, win/loss/tie and the BUY/SELL breakdown.',
             'Observation comparisons use the native byte digests stored in the Paper traces.']
    temporary = owner / 'REPORT.md.partial'
    temporary.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    temporary.replace(owner / 'REPORT.md')
    return result


def write_local(owner, name, payload):
    path = owner / (name + '.partial')
    value = c.plain(payload)
    path.write_text(json.dumps(dict(value, payload_sha256=c.fingerprint(value)), allow_nan=False, indent=2) + '\n', encoding='utf-8')
    path.replace(owner / name)


def verify_workspace(before):
    files = run60.hashed_files(sorted(before['files']))
    changed = [name for name, digest in files.items() if digest != before['files'][name]]
    c.require(not changed, f'Protected files changed: {changed[:10]}')
    names, _ = run60.workspace_paths(None)
    unexpected = set(names) - before['files'].keys()
    unexpected = {name for name in unexpected if not any((c.ROOT / name).is_relative_to(p) for p in OWNERS.values())}
    c.require(not unexpected, f'Unexpected files outside the isolated owners: {sorted(unexpected)[:10]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    c.require(all(not p.is_symlink() and not (p / 'complete.json').exists() for p in OWNERS.values()),
              'A reproduction owner is sealed or is a symbolic link.')
    reference, allowed = historical_inputs()
    inputs, states, guard = load_policies(reference)
    audit_owner = OWNERS[20]
    blocks = {str(lots): dict(start=start, capacity=COUNT) for lots, start in STARTS.items()}
    # Hold both normal seed-allocation locks, without writing to their files.
    with run20.allocation_lock():
        if args.resume:
            before = c.read_json(audit_owner / run60.BEFORE, sealed=True)
            audit = c.read_json(audit_owner / run60.AUDIT, sealed=True)
            verify_workspace(before)
        else:
            for owner in OWNERS.values():
                run60.fresh(owner)
            print('[preflight] scanning local seed history and SHA-256 inventory', flush=True)
            before, audit = run60.audited_snapshot(blocks)
        verify_reuse(audit, before, allowed)
        if not args.resume:
            audit_owner.mkdir()
            c.write_json(audit_owner / run60.BEFORE, before)
            c.write_json(audit_owner / run60.AUDIT, audit)
        for lots, owner in OWNERS.items():
            config = dict(schema=SCHEMA, inventory=lots, market=reference[ARCHIVES[lots][0][0]]['market'],
                          device='cuda', workers=WORKERS, policies=list(POLICIES[lots]), blocks=blocks,
                          producer_commit=gfa.PRODUCER_REVISION, approved_sha256=allowed[lots], frozen_tensor_sha256=states[lots],
                          audit_sha256=c.sha(audit_owner / run60.AUDIT), inventory_sha256=c.sha(audit_owner / run60.BEFORE),
                          global_history='unverified')
            if not owner.exists():
                owner.mkdir()
            if (owner / 'config.json').exists():
                c.require(args.resume and c.read_json(owner / 'config.json', sealed=True) == config,
                          'Resume configuration or seed provenance differs.')
            else:
                c.write_json(owner / 'seed_manifest.json', dict(seeds=seeds_for(lots), source=ARCHIVES[lots][0][0].name,
                             config_sha256=c.fingerprint(config)))
                c.write_json(owner / 'config.json', config)
            manifest = c.read_json(owner / 'seed_manifest.json', sealed=True)
            c.require(manifest['seeds'] == seeds_for(lots) and manifest['config_sha256'] == c.fingerprint(config),
                      'Reproduction manifest changed.')
        guard()
        print(f'[preflight PASS] {len(before["files"]):,} SHA-256 entries, {len(audit["coverage_gaps"])} history gaps', flush=True)
        # Verify both inventories before opening either full cohort.
        for lots, owner in OWNERS.items():
            pool = t20.NativePool20(WORKERS) if lots == 20 else c.NativePool(WORKERS)
            try:
                result = smoke(lots, pool, inputs[lots])
            finally:
                pool.close()
            write_local(owner, 'smoke_verification.json', result)
            print(f'[smoke PASS] Strategic{lots}: {result}', flush=True)
        guard()
        results = {}
        for lots, owner in OWNERS.items():
            config = c.read_json(owner / 'config.json', sealed=True)
            with closing(open_journal(owner, config)) as db:
                index = journal_progress(db, lots)
                seeds = seeds_for(lots)
                pool = t20.NativePool20(WORKERS) if lots == 20 else c.NativePool(WORKERS)
                try:
                    for first in range(index, COUNT, CHUNK):
                        batch = seeds[first:first+CHUNK]
                        save_batch(db, rollout(lots, pool, inputs[lots], batch), lots, batch)
                        done = first + len(batch)
                        print(f'[native] Strategic{lots} {done*5:,}/50,000 committed episodes', flush=True)
                finally:
                    pool.close()
                c.require(journal_progress(db, lots) == COUNT, 'Incomplete native cohort.')
                results[lots] = write_report(owner, lots, db)
                print(f'[comparison] Strategic{lots} {results[lots]["verdict"]}', flush=True)
        guard()
        print('[integrity] rehashing protected pre-existing files', flush=True)
        verify_workspace(before)
        for lots, owner in OWNERS.items():
            write_local(owner, 'integrity_verification.json', dict(verified_files=len(before['files']),
                        frozen_states=states[lots], global_history='unverified', history_gaps=len(audit['coverage_gaps'])))
            result = results[lots]
            c.write_json(owner / 'complete.json', dict(schema=SCHEMA, status='complete', verdict=result['verdict'],
                         native_episodes=result['native_episodes'], matched_seeds=result['matched_seeds'],
                         artifact_sha256={p.name: c.sha(p) for p in sorted(owner.iterdir()) if p.is_file()}))
        print('[complete] 100,000 newly executed native episodes', flush=True)


if __name__ == '__main__':
    main()
