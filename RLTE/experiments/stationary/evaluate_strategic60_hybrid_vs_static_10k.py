"""Evaluate the two frozen Strategic60 policies on 10,000 matched native seeds."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import os
from pathlib import Path
import sys
from time import monotonic

sys.dont_write_bytecode = True

import numpy as np

from experiments.stationary import evaluate_hybrid_temporal60 as hybrid
from experiments.stationary.evaluate_regime_moe_specialists_v2 import audit_seed_history
from regimemoe.common.paths import recorded_location
from regimemoe.routing.static import strategic60_selector_common as c
from regimemoe.routing.temporal import temporal_router60 as temporal


SCHEMA = 'strategic60_hybrid_vs_static_10k_v1'
RUNS = hybrid.RUNS
OUTPUT = RUNS / SCHEMA
SOURCE = Path(__file__).resolve().relative_to(c.ROOT).as_posix()
TEST = 'tests/test_strategic60_hybrid_vs_static_10k.py'
NEW_SOURCES = (SOURCE, TEST)
BEFORE = 'workspace_inventory_before.json'
AUDIT = 'seed_provenance.json'
COUNT = 10_000
SMOKE_COUNT = 12
BOOTSTRAP_REPLICATES = 20_000
TIE_TOLERANCE = 1e-12
NAMES = {hybrid.STATIC: 'Static-Old60', hybrid.HYBRID: 'Hybrid-Temporal60'}
CANDIDATES = {
    'evaluation_3260000000': dict(start=3_260_000_000, capacity=COUNT),
    'evaluation_3270000000': dict(start=3_270_000_000, capacity=COUNT),
    'smoke_3250000000': dict(start=3_250_000_000, capacity=SMOKE_COUNT),
    'smoke_3280000000': dict(start=3_280_000_000, capacity=SMOKE_COUNT),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def workspace_paths(owner):
    files, directories = [], []

    def scan(directory):
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path == owner:
                    continue
                relative = path.relative_to(c.ROOT).as_posix()
                c.require(not entry.is_symlink(), 'Unexpected workspace link: ' + relative)
                if entry.is_dir(follow_symlinks=False):
                    directories.append(relative)
                    scan(path)
                else:
                    c.require(entry.is_file(follow_symlinks=False), 'Unsupported workspace entry: ' + relative)
                    files.append(relative)

    scan(c.ROOT)
    return sorted(files), sorted(directories)


def stable_sha(relative):
    with (c.ROOT / relative).open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    c.require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
              'File changed while hashing: ' + relative)
    return digest


def hashed_files(files):
    with ThreadPoolExecutor(max_workers=12) as executor:
        return dict(zip(files, executor.map(stable_sha, files)))


def snapshot(owner):
    started = utc_now()
    files, directories = workspace_paths(owner)
    return dict(algorithm='sha256', root=str(c.ROOT), files=hashed_files(files), directories=directories,
                links={}, scope='before_run', started_at_utc=started, finished_at_utc=utc_now())


def require_same_paths(owner, expected_files, expected_dirs):
    files, directories = workspace_paths(owner)
    for kind, actual, expected in (('file', files, expected_files), ('directory', directories, expected_dirs)):
        missing = sorted(set(expected) - set(actual))
        new = sorted(set(actual) - set(expected))
        c.require(not missing and not new,
                  f'Unexpected workspace {kind} changes outside the new owner: missing={missing[:10]}, new={new[:10]}')


def audit_exclusions(owner):
    return [owner, *(c.ROOT / name for name in NEW_SOURCES)]


def verify_audit(audit, before, owner, *, sources=NEW_SOURCES):
    c.require(audit['audit_schema'] == 'specialist_seed_preflight_v2'
              and [recorded_location(path) for path in audit['roots']] == [c.ROOT] and audit['global_history'] == 'unverified'
              and audit['machine_certifies_globally_unseen'] is False
              and {recorded_location(path) for path in audit['excluded']} == {owner, *(c.ROOT / name for name in sources)},
              'Wrong seed audit scope.')
    files = before['files']
    audited = {}
    historical_root, = audit['roots']
    for row in audit['inventory']:
        relative = Path(row['path']).relative_to(historical_root)
        c.require('..' not in relative.parts, 'Seed audit entry escapes its recorded root.')
        name = relative.as_posix()
        c.require(name not in audited and row['sha256'] == files.get(name),
                  'Seed audit differs from the SHA-256 inventory: ' + name)
        audited[name] = row['sha256']
    skipped = {'.git', '__pycache__', '.venv', 'node_modules'}
    expected = {name for name in files if name not in sources and not skipped.intersection(Path(name).parts)}
    c.require(audited.keys() == expected, 'Seed audit did not inventory the expected workspace files.')


def audited_snapshot(blocks):
    """Capture the current workspace and its seed audit in a single full scan."""
    started = utc_now()
    files, directories = workspace_paths(None)
    audit = audit_seed_history([c.ROOT], blocks)
    c.require(audit['audit_schema'] == 'specialist_seed_preflight_v2' and audit['roots'] == [str(c.ROOT)] and not audit['excluded']
              and audit['global_history'] == 'unverified' and audit['machine_certifies_globally_unseen'] is False,
              'Wrong current seed audit scope.')
    audited = {Path(row['path']).relative_to(c.ROOT).as_posix(): row['sha256'] for row in audit['inventory']}
    skipped = {'.git', '__pycache__', '.venv', 'node_modules'}
    omitted = {name for name in files if skipped.intersection((c.ROOT / name).parts)}
    c.require(len(audited) == len(audit['inventory']) and audited.keys() == set(files) - omitted,
              'Current seed audit did not inventory the expected workspace files.')
    before = dict(algorithm='sha256', root=str(c.ROOT), files=dict(audited, **hashed_files(sorted(omitted))),
                  directories=directories, links={}, scope='before_run', started_at_utc=started, finished_at_utc=utc_now())
    require_same_paths(None, before['files'], directories)
    return before, audit


def choose_blocks(audit):
    c.require(audit['candidates'].keys() == CANDIDATES.keys(), 'Unexpected audited seed blocks.')
    chosen = {}
    for name, block in CANDIDATES.items():
        entry = audit['candidates'][name]
        start, capacity = block['start'], block['capacity']
        c.require((entry['seed_start'], entry['capacity'], entry['seed_end']) == (start, capacity, start + capacity - 1)
                  and entry['local_status'] == ('collision' if entry['overlaps'] else 'no_local_collision_found'),
                  'Seed audit candidate does not match its declared extent or status.')
        if not entry['overlaps']:
            chosen.setdefault(name.split('_')[0], dict(block, count=capacity, seed_end=entry['seed_end']))
    c.require(chosen.keys() == {'evaluation', 'smoke'}, 'No collision-free pair of evaluation and smoke reservations.')
    a, b = chosen['evaluation'], chosen['smoke']
    c.require(a['seed_end'] < b['start'] or b['seed_end'] < a['start'], 'Smoke and evaluation overlap.')
    return chosen


def fresh(path):
    c.require(not os.path.lexists(path), f'Destination already exists: {path}')
    return path


@contextmanager
def allocation_lock():
    # Coordinate with other Strategic60 runners without creating or writing a
    # lock file in the old runs tree.
    import fcntl
    with (RUNS / '.strategic60_selector_allocation.lock').open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def frozen_inputs(phase1_config):
    current = hybrid.identity(phase1_config)
    path = hybrid.OUTPUT / 'config.json'
    receipt_path = hybrid.OUTPUT / 'complete.json'
    prior = c.read_json(path, sealed=True)
    receipt = c.read_json(receipt_path, sealed=True)
    identity = prior['inputs']
    # The historical evaluator hash describes the producer of the receipt.
    comparable = dict(identity, evaluator_sha256=current['evaluator_sha256'])
    c.require(receipt['schema'] == hybrid.SCHEMA and receipt['mode'] == 'research'
              and receipt['config_sha256'] == c.fingerprint(prior)
              and receipt['artifact_sha256']['config.json'] == c.sha(path)
              and comparable == current and prior['confirmations'] == hybrid.CONFIRMATIONS == 2
              and prior['thresholds'] == phase1_config['thresholds'],
              'Frozen inputs or Hybrid implementation differ from the validated stationary benchmark.')
    return dict(identity, reference_complete_sha256=c.sha(receipt_path), thresholds=prior['thresholds'],
                confirmations=hybrid.CONFIRMATIONS, temporal_feature_schema=phase1_config['feature_schema'])


def register(owner, use_preflight, provider, inputs, workers):
    if use_preflight:
        c.require(owner.is_dir() and {p.name for p in owner.iterdir()} == {BEFORE, AUDIT},
                  'Prepared owner must contain only the initial workspace inventory and seed audit.')
        before = c.read_json(owner / BEFORE)
        audit = c.read_json(owner / AUDIT)
    else:
        fresh(owner)
        before = snapshot(owner)
        print('[preflight] auditing complete seed capacities and local histories', flush=True)
        audit = audit_seed_history([c.ROOT], CANDIDATES, exclude=audit_exclusions(owner))

    c.require(before['algorithm'] == 'sha256' and not before['links']
              and before['scope'] in ('before_implementation', 'before_run'), 'Invalid initial workspace inventory.')
    source_sha = {name: c.sha(c.ROOT / name) for name in NEW_SOURCES}
    expected_files = dict(before['files'])
    for name, digest in source_sha.items():
        c.require(expected_files.setdefault(name, digest) == digest, 'Evaluator/test source changed: ' + name)
    require_same_paths(owner, expected_files, before['directories'])
    verify_audit(audit, before, owner)
    blocks = choose_blocks(audit)
    seeds = {role: list(range(b['start'], b['seed_end'] + 1)) for role, b in blocks.items()}
    if not use_preflight:
        owner.mkdir()
        c.write_json(fresh(owner / BEFORE), before, sealed=False)
        c.write_json(fresh(owner / AUDIT), audit, sealed=False)
    config = dict(schema=SCHEMA, market=c.MARKET, policies=list(NAMES.values()), deterministic=True,
        frozen_inputs=inputs, source_sha256=source_sha, workers=workers, device=provider.device,
        versions=dict(python=sys.version.split()[0], torch=str(provider.torch.__version__), numpy=np.__version__,
                      gymnasium=version('gymnasium'), scikit_learn=version('scikit-learn')),
        cuda_device=provider.torch.cuda.get_device_name() if provider.device == 'cuda' else None,
        seed_blocks=blocks, global_history='unverified', bootstrap_seed=c.BOOTSTRAP_SEED,
        bootstrap_replicates=BOOTSTRAP_REPLICATES, tie_tolerance=TIE_TOLERANCE, diagnostic_margin=hybrid.MARGIN,
        seed_audit_sha256=c.sha(owner / AUDIT), workspace_inventory_before_sha256=c.sha(owner / BEFORE))
    c.write_json(fresh(owner / 'seed_manifest.json'), dict(schema=SCHEMA, config_sha256=c.fingerprint(config),
        seed_blocks=blocks, seeds=seeds, audit_sha256=config['seed_audit_sha256'], global_history='unverified'))
    c.write_json(fresh(owner / 'config.json'), config)
    return config, seeds, before, expected_files, len(audit['coverage_gaps']), len(audit['inventory'])


def validate_groups(episodes, seeds):
    groups = temporal.matched_episodes(episodes, seeds, tuple(NAMES))
    pairs = []
    for group in groups:
        static, dynamic = group[hybrid.STATIC], group[hybrid.HYBRID]
        hybrid.initial_equivalence(group)
        for episode in (static, dynamic):
            steps = episode['steps']
            c.require(episode['native_direction'] in ('buy', 'sell') and episode['remaining_inventory'] == 0
                      and 0 < len(steps) == episode['decisions'] <= temporal.N_DECISIONS
                      and steps[-1]['done'] is True and steps[-1]['inventory_after'] == 0
                      and not any(row['done'] for row in steps[:-1])
                      and np.isfinite(episode['reward']) and episode['reward'] == steps[-1]['cumulative_reward']
                      and all(row['seed'] == episode['seed'] and row['policy'] == episode['policy']
                              and row['native_direction'] == episode['native_direction'] for row in steps),
                      f'Incomplete or inconsistent native episode: {episode["episode_id"]}')
        prefix = temporal.native_prefix(static, dynamic)
        delta = dynamic['reward'] - static['reward']
        c.require(static['expert_switches'] == 0 and (dynamic['expert_switches'] > 0
                  or prefix['first_action_divergence'] is None), 'Native action changed without a Hybrid switch.')
        if prefix['first_action_divergence'] is None:
            c.require(delta == 0 and static['passive_fill_share'] == dynamic['passive_fill_share'],
                      'Identical native actions produced different terminal results.')
        pairs.append(dict(seed=static['seed'], native_direction=static['native_direction'],
            reward_static_old60=static['reward'], reward_hybrid_temporal60=dynamic['reward'],
            hybrid_minus_static_old=delta, hybrid_switches=dynamic['expert_switches'], **prefix))
    return groups, pairs


def native_run(pool, provider, old, model, seeds, workers, *, probe=False, progress=False):
    episodes, groups, pairs = [], [], []
    c.require(seeds and len(seeds) == len(set(seeds)) and workers > 0, 'Invalid matched rollout seeds/workers.')
    next_log = 512
    for first in range(0, len(seeds), workers):
        batch = seeds[first:first + workers]
        batch_episodes = []
        for policy, rollout in ((hybrid.STATIC, temporal.rollout_batch), (hybrid.HYBRID, hybrid.hybrid_rollout)):
            batch_episodes.extend(rollout(pool, provider, batch, policy, frozen_old=old, temporal=model,
                                          confirmations=hybrid.CONFIRMATIONS, probe_native=probe))
        matched, paired = validate_groups(batch_episodes, batch)
        episodes.extend(batch_episodes)
        groups.extend(matched)
        pairs.extend(paired)
        done = first + len(batch)
        if progress and (done >= next_log or done == len(seeds)):
            print(f'[native/{provider.device}] {done:,}/{len(seeds):,} matched seeds, {len(episodes):,} episodes', flush=True)
            next_log = done + 512
    return episodes, groups, pairs


def smoke_test(pool, provider, old, model, seeds, workers):
    started = monotonic()
    episodes, groups, _ = native_run(pool, provider, old, model, seeds, workers, probe=True)
    originals = {g[hybrid.STATIC]['seed']: g for g in groups}
    directions = Counter(e['native_direction'] for e in (g[hybrid.STATIC] for g in groups))
    c.require(directions['buy'] and directions['sell'], 'Smoke seeds must include natural BUY and SELL.')
    replay_seeds = [next(seed for seed, g in originals.items() if g[hybrid.STATIC]['native_direction'] == direction)
                    for direction in ('buy', 'sell')]
    replay, repeats, _ = native_run(pool, provider, old, model, replay_seeds, workers, probe=True)
    for seed, group in zip(replay_seeds, repeats):
        mismatch = c.first_difference(originals[seed], group)
        c.require(mismatch is None, f'Deterministic replay differed at seed {seed}: {mismatch}')
    probes = sum('native_rng_probe_sha256' in row for e in episodes + replay for row in e['steps'])
    c.require(probes == sum(len(e['steps']) for e in episodes + replay), 'Missing native state/RNG smoke probes.')
    return dict(status='passed', device=provider.device, seeds=seeds, native_episodes=len(episodes),
                exact_initial_matches=len(groups), natural_directions=directions, replay_seeds=replay_seeds,
                exact_replay_episodes=len(replay), native_state_rng_probes=probes,
                hybrid_switches=sum(g[hybrid.HYBRID]['expert_switches'] for g in groups), seconds=monotonic() - started)


def summarize(groups, pairs):
    helper = c.helpers()
    metrics, bootstrap_seeds = {}, {}
    for label in ('ALL', 'BUY', 'SELL'):
        chosen = [(g, r) for g, r in zip(groups, pairs) if label == 'ALL' or r['native_direction'].upper() == label]
        c.require(len(chosen) >= 2, 'At least two matched seeds required in each reported population.')
        delta = np.array([r['hybrid_minus_static_old'] for _, r in chosen], dtype=float)
        bootstrap_seeds[label] = c.metrics20.derived_seed(c.BOOTSTRAP_SEED, SCHEMA, label)
        draws = helper.bootstrap_means(delta[:, None], BOOTSTRAP_REPLICATES, bootstrap_seeds[label])[:, 0]
        paired = helper.paired_statistics(delta, draws, tolerance=TIE_TOLERANCE)
        paired.update(negative_count=int((delta < 0).sum()), largest_observed_degradation=float(delta.min())
                      if (delta < 0).any() else None, worst_seed=min((r for _, r in chosen),
                      key=lambda row: row['hybrid_minus_static_old'])['seed'],
                      ci_lower_above_exploratory_margin=paired['CI95'][0] > hybrid.MARGIN)
        policies = {}
        for key, name in NAMES.items():
            population = [g[key] for g, _ in chosen]
            policies[name] = dict(hybrid.policy_metrics(population),
                switches_per_episode_histogram=dict(sorted(Counter(e['expert_switches'] for e in population).items())))
        metrics[label] = dict(matched_seeds=len(chosen), paired=paired, policies=policies)
    return dict(primary='Hybrid-Temporal60 minus Static-Old60', native_episodes=2 * len(pairs),
        exact_initial_matches=len(pairs), identical_action_trajectories=sum(r['first_action_divergence'] is None for r in pairs),
        sample_std_ddof=1, bootstrap_replicates=BOOTSTRAP_REPLICATES, bootstrap_seed=c.BOOTSTRAP_SEED,
        bootstrap_seeds=bootstrap_seeds, bootstrap_unit='whole matched episode seed', tie_tolerance=TIE_TOLERANCE,
        diagnostic_margin=hybrid.MARGIN, diagnostic_margin_is_formal=False, populations=metrics)


def export_rows(episodes):
    def export(row):
        policy = NAMES[row['policy']]
        return dict(row, policy=policy, episode_id=f'{policy}:{row["seed"]}')

    return ([export(dict(row, initial_expert=episode['steps'][0]['selected_expert'],
                          initial_probability_buy=episode['steps'][0]['probability_buy']))
             for row, episode in zip(hybrid.phase1.episode_rows(episodes), episodes)],
            [export(row) for episode in episodes for row in episode['steps']])


def render_report(config, summary, smoke, integrity, gaps, audited):
    groups = summary['populations']
    all_ = groups['ALL']
    block = config['seed_blocks']['evaluation']
    old = all_['policies'][NAMES[hybrid.STATIC]]
    new = all_['policies'][NAMES[hybrid.HYBRID]]
    paired = all_['paired']
    lines = ['# Strategic60 · Static-Old60 và Hybrid-Temporal60', '', '## A. Cấu hình đánh giá', '',
        'Native Strategic60, SELL 60 lots, T=150 giây, bước 15 giây, 147 observation và 7 action components. '
        'StrategicAgent lấy hướng BUY/SELL tự nhiên và giữ hướng đó trong mỗi episode.', '',
        f'Hai policy chạy deterministic bằng {config["device"].upper()} với {config["workers"]} simulator workers. '
        'Hybrid dùng Static-Old tại t=0 rồi dùng classifier temporal với cửa sổ ba observation và hai xác nhận liên tiếp.', '',
        f'Mỗi policy chạy native trên {block["count"]:,} seed từ {block["start"]:,} đến {block["seed_end"]:,}. '
        f'Kiểm toán cục bộ rà {audited:,} file và ghi nhận {gaps} khoảng trống đọc hoặc diễn giải dữ liệu. '
        'Lịch sử toàn cục là `unverified`.', '',
        '| Frozen expert | Selected update | Checkpoint SHA-256 |', '|---|---:|---|']
    for key, item in config['frozen_inputs']['experts'].items():
        lines.append(f'| {key} | {item["selected_update"]} | `{item["file_sha256"]}` |')
    inputs = config['frozen_inputs']
    lines += ['', '| Frozen classifier | Model SHA-256 | Normalizer SHA-256 |', '|---|---|---|',
        f'| Static-Old | `{inputs["old_classifier"]["classifier_sha256"]}` | `{inputs["old_classifier"]["normalizer_sha256"]}` |',
        f'| Temporal | `{inputs["phase1_sha256"]["training/model.json"]}` | `{inputs["phase1_sha256"]["training/normalizer.json"]}` |',
        '', '## B. Native episode reward', '',
        '| Policy | N | Mean | Sample std | Median | Min | Max | BUY mean | SELL mean |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in all_['policies'].items():
        r = row['reward']
        buy, sell = (groups[label]['policies'][name]['reward']['mean'] for label in ('BUY', 'SELL'))
        lines.append(f'| {name} | {r["n"]:,} | {r["mean"]:.6f} | {r["std"]:.6f} | {r["median"]:.6f} | '
                     f'{r["minimum"]:.6f} | {r["maximum"]:.6f} | {buy:.6f} | {sell:.6f} |')
    lines += ['', '## C. So sánh theo cặp', '',
        'Δ = Hybrid-Temporal60 − Static-Old60. Bootstrap percentile dùng 20.000 lượt lấy mẫu lại theo cặp seed nguyên vẹn. '
        f'RNG gốc {config["bootstrap_seed"]}. Tie khi |Δ| ≤ {TIE_TOLERANCE:g}.', '',
        '| Nhóm | N | Mean Δ | Median Δ | CI95% | Win / loss / tie | Cận dưới > −0,05 |',
        '|---|---:|---:|---:|---|---|---|']
    for label, group in groups.items():
        p = group['paired']
        rates = ' / '.join(f'{p[key]:.2%}' for key in ('win_rate', 'loss_rate', 'tie_rate'))
        lines.append(f'| {label} | {p["n"]:,} | {p["mean"]:+.6f} | {p["median"]:+.6f} | '
                     f'[{p["CI95"][0]:+.6f}, {p["CI95"][1]:+.6f}] | {rates} | '
                     f'{"Có" if p["ci_lower_above_exploratory_margin"] else "Không"} |')
    lines += ['', '| Policy | Worst 5% mean | Thời gian hoàn thành (giây) | Passive fill | Switch / episode có switch | A-on-BUY | F-on-SELL |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in all_['policies'].items():
        lines.append(f'| {name} | {row["reward"]["worst5pct_mean"]:.6f} | {row["completion_time"]["mean"]:.3f} | '
                     f'{row["passive_fill_share"]["mean"]:.2%} | {row["total_expert_switches"]:,} / '
                     f'{row["episodes_with_switch"]:,} | {row["A_on_BUY"]["count"]:,} | {row["F_on_SELL"]["count"]:,} |')
    transitions = ', '.join(f'{a}→{b} {n:,}' for a, row in new['expert_transition_matrix'].items()
                            for b, n in row.items() if a != b and n) or '0'
    histogram = ', '.join(f'{n:,} episode đổi {k} lần' for k, n in new['switches_per_episode_histogram'].items())
    lower, upper = paired['CI95']
    zero = 'CI95% bao gồm 0, nên chênh lệch trung bình chưa phân biệt được với 0.' if lower <= 0 <= upper else (
        'CI95% nằm trên 0.' if lower > 0 else 'CI95% nằm dưới 0.')
    preservation = ('Dữ liệu ủng hộ việc duy trì hiệu năng trên benchmark stationary theo mốc chẩn đoán −0,05.'
                    if paired['ci_lower_above_exploratory_margin'] else
                    'Cận dưới chưa vượt mốc chẩn đoán −0,05, nên benchmark chưa ủng hộ kết luận duy trì theo mốc đó.')
    worst = paired['largest_observed_degradation']
    loss = (f'{paired["negative_count"]:,} seed có Δ âm. Mức giảm lớn nhất là {worst:+.6f} tại seed '
            f'{paired["worst_seed"]}.' if worst is not None else 'Không có seed có Δ âm.')
    same_sign = np.sign(groups['BUY']['paired']['mean']) == np.sign(groups['SELL']['paired']['mean'])
    lines += ['', '## D. Diễn giải', '', f'{preservation} {zero} Mốc −0,05 mang tính thăm dò. '
        'Thiết kế này chưa xác lập biên non-inferiority có cơ sở khoa học.', '',
        f'{loss} Trung bình 5% Δ thấp nhất là {paired["worst5pct_mean"]:+.6f}. '
        f'Trung bình đuôi reward 5% thay đổi từ {old["reward"]["worst5pct_mean"]:.6f} '
        f'đến {new["reward"]["worst5pct_mean"]:.6f}.', '',
        f'Hybrid đổi expert trong {new["episodes_with_switch"]:,}/{all_["matched_seeds"]:,} episode '
        f'({new["episodes_with_switch"] / all_["matched_seeds"]:.2%}). Phân bố gồm {histogram}. '
        f'Các chuyển đổi gồm {transitions}.', '',
        f'Δ trung bình BUY và SELL {"cùng dấu" if same_sign else "khác dấu"}. '
        'Bảng CI theo hướng mô tả độ bất định trong từng nhóm. Thiết kế này không kiểm định tương tác giữa hai nhóm.', '',
        'Benchmark cung cấp đối chứng stationary cho nghiên cứu dynamic-regime sau này. Hiệu năng khi hướng đổi giữa episode '
        'cần được đo bằng thí nghiệm riêng.', '', '## E. Xác minh', '',
        f'{summary["native_episodes"]:,} episode hoàn tất, {summary["exact_initial_matches"]:,} cặp khớp chính xác t=0. '
        f'{summary["identical_action_trajectories"]:,} cặp gửi chuỗi action giống nhau suốt episode.', '',
        f'Smoke {smoke["native_episodes"]} episode và replay {smoke["exact_replay_episodes"]} episode khớp chính xác. '
        f'Kiểm tra state/RNG native trên {smoke["native_state_rng_probes"]} quyết định smoke và replay.', '',
        f'Đối chiếu SHA-256 xác nhận {integrity["preexisting_files_verified"]:,} file gốc giữ nguyên. '
        'Chi tiết seed, metadata, kết quả theo episode và theo bước nằm trong các artifact cùng thư mục.', '']
    return '\n'.join(lines).encode('utf-8')


def run(owner, device, workers, use_preflight):
    c.require(workers > 0 and owner.parent == RUNS and not owner.is_symlink(), 'Use a direct, fresh evaluation owner under regime_market_runs.')
    if not use_preflight:
        fresh(owner)
    phase1_config, model = hybrid.load_phase1()
    provider, old = hybrid.load_provider(device, phase1_config)
    inputs = frozen_inputs(phase1_config)
    with allocation_lock():
        config, seeds, before, expected_files, gaps, audited = register(owner, use_preflight, provider, inputs, workers)
    c.require(len(seeds['evaluation']) == COUNT and len(seeds['smoke']) == SMOKE_COUNT, 'Wrong research or smoke count.')
    print(f'[registered] {seeds["evaluation"][0]}–{seeds["evaluation"][-1]}, {audited:,} files audited, {gaps} coverage gaps', flush=True)
    pool = c.NativePool(workers)
    try:
        smoke = smoke_test(pool, provider, old, model, seeds['smoke'], workers)
        c.write_json(fresh(owner / 'smoke_verification.json'), smoke)
        print(f'[smoke passed] {smoke}', flush=True)
        hybrid.phase1.input_guard(phase1_config, provider, frozen=True)
        hybrid.verify_phase1_pins()
        started = monotonic()
        episodes, groups, pairs = native_run(pool, provider, old, model, seeds['evaluation'], workers, progress=True)
    finally:
        pool.close()
    c.require(len(groups) == COUNT and len(episodes) == 2 * COUNT, 'Wrong completed research episode count.')
    summary = summarize(groups, pairs)
    summary['native_run_seconds'] = monotonic() - started
    episode_rows, step_rows = export_rows(episodes)
    c.write_csv(fresh(owner / 'episodes.csv'), episode_rows)
    c.write_csv(fresh(owner / 'steps.csv'), step_rows)
    c.write_csv(fresh(owner / 'paired_rewards.csv'), pairs)
    c.write_json(fresh(owner / 'summary_metrics.json'), summary)

    states = provider.guard(files=True)
    hybrid.phase1.input_guard(phase1_config, frozen=True)
    hybrid.verify_phase1_pins()
    c.require(inputs == frozen_inputs(phase1_config), 'Frozen input identity changed.')
    c.require(c.sha(owner / BEFORE) == config['workspace_inventory_before_sha256']
              and c.sha(owner / AUDIT) == config['seed_audit_sha256'], 'Inventory or seed audit changed.')
    require_same_paths(owner, expected_files, before['directories'])
    print(f'[integrity] verifying all {len(expected_files):,} protected file SHA-256 hashes', flush=True)
    files = sorted(expected_files)
    with ThreadPoolExecutor(max_workers=12) as executor:
        for name, digest in zip(files, executor.map(stable_sha, files)):
            c.require(expected_files[name] == digest, 'Protected file changed: ' + name)
    require_same_paths(owner, expected_files, before['directories'])
    integrity = dict(status='passed', before_inventory_scope=before['scope'],
        before_inventory_sha256=config['workspace_inventory_before_sha256'], preexisting_files_verified=len(before['files']),
        preexisting_directories_verified=len(before['directories']), evaluator_and_test_sha256=config['source_sha256'],
        changed_files=[], missing_files=[], extra_workspace_entries=[], frozen_expert_state_sha256=states,
        frozen_inputs_before=config['frozen_inputs'], frozen_inputs_after=inputs, verification_finished_at_utc=utc_now())
    c.write_json(fresh(owner / 'integrity_verification.json'), integrity)
    c.write_new(fresh(owner / 'REPORT.md'), render_report(config, summary, smoke, integrity, gaps, audited))
    artifacts = (BEFORE, AUDIT, 'config.json', 'seed_manifest.json', 'smoke_verification.json', 'episodes.csv',
                 'steps.csv', 'paired_rewards.csv', 'summary_metrics.json', 'integrity_verification.json', 'REPORT.md')
    c.require({p.name for p in owner.iterdir()} == set(artifacts), 'Unexpected evaluation artifacts before sealing.')
    c.write_json(fresh(owner / 'complete.json'), dict(schema=SCHEMA, status='complete', config_sha256=c.fingerprint(config),
        policies=list(NAMES.values()), matched_seeds=COUNT, native_episodes=2 * COUNT, decision_rows=len(step_rows),
        artifact_sha256={name: c.sha(owner / name) for name in artifacts}, finished_at_utc=utc_now()))
    print(f'[complete] {owner}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--use-preflight', action='store_true', help='Use an inventory-only owner with a verified seed audit.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    run(args.output_dir.absolute(), args.device, args.workers, args.use_preflight)


if __name__ == '__main__':
    main()
