"""Offline Phase4B composition and paired statistics. No native module imports."""
from __future__ import annotations

from contextlib import nullcontext

import argparse
import math
import os
from pathlib import Path

import numpy as np
from regimemoe.routing.static import strategic_router_phase4b as c


COMPARISONS = (('Selector', 'G'), ('Selector', 'R1'), ('Selector', 'R2'),
               ('Selector', 'Oracle_FA'), ('Oracle_FA', 'G'), ('Oracle_FA', 'Selector'))


def align_population(rows_by_policy, seeds):
    c.require(len(seeds) == len(set(seeds)) and len(seeds) > 0, 'Duplicate/empty seed manifest.')
    c.require(set(rows_by_policy) == set(c.NATIVE_POLICIES), 'Missing native control policy.')
    aligned = {}
    for policy, rows in rows_by_policy.items():
        mapping = {r['seed']: r for r in rows}
        c.require(len(mapping) == len(rows) and set(mapping) == set(seeds), 'Missing/duplicate native seed rows: ' + policy)
        c.require(all(math.isfinite(r['reward']) and r['remaining_inventory'] == 0 for r in rows), 'Invalid native reward/inventory.')
        aligned[policy] = [mapping[s] for s in seeds]
    for i in range(len(seeds)):
        c.compare_initial_episodes([aligned[p][i] for p in c.NATIVE_POLICIES])
    return aligned


def compose_causal_selector(pure_rows, causal_choice):
    """Choice contains no reward or native label; lookup happens after identity."""
    expert = causal_choice['expert']
    c.require(expert in c.EXPERT_KEYS, 'Invalid frozen expert choice.')
    source = pure_rows[expert]  # first access to selected return, after expert fixed
    return dict(source, policy='Selector', source_policy=expert, source_seed=source['seed'],
                execution_evidence='Exact pure-expert trajectory composition conditional on native equivalence.')


def compose_privileged_direction_oracle(pure_rows, native_direction):
    """Privileged offline diagnostic only; never imported by causal inference."""
    c.require(native_direction in ('buy', 'sell'), 'Invalid privileged Oracle label.')
    expert = 'F' if native_direction == 'buy' else 'A'; source = pure_rows[expert]
    return dict(source, policy='Oracle_FA', source_policy=expert, source_seed=source['seed'],
                execution_evidence='Privileged reset-direction pure-expert reference; not a universal upper bound.')


def derived_seed(base, label):
    return int.from_bytes(__import__('hashlib').sha256((str(base) + '|' + label).encode()).digest()[:8], 'little')


def bootstrap_means(matrix, replicates, seed):
    x = np.asarray(matrix, dtype=float)
    c.require(x.ndim == 2 and len(x) > 0 and np.isfinite(x).all() and replicates >= 100, 'Invalid paired bootstrap input.')
    rng = np.random.default_rng(seed); chunks = []
    for first in range(0, replicates, 128):
        index = rng.integers(0, len(x), size=(min(128, replicates - first), len(x)))
        chunks.append(x[index].mean(axis=1))  # the entire policy vector stays paired
    return np.concatenate(chunks, axis=0)


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def distribution(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return dict(n=0, mean=None, median=None, std=None, standard_error=None, minimum=None, maximum=None, quantiles=None, worst5pct_mean=None)
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)), std=float(x.std(ddof=1)) if len(x) > 1 else None,
        standard_error=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None,
        minimum=float(x.min()), maximum=float(x.max()), quantiles=np.quantile(x, [0., .01, .05, .25, .5, .75, .95, .99, 1.]).tolist(),
        worst5pct_mean=float(np.sort(x)[:max(1, math.ceil(.05 * len(x)))].mean()))


def paired_statistics(delta, bootstrap_delta, tolerance=1e-12):
    x = np.asarray(delta, dtype=float); result = distribution(x)
    if not len(x):
        return dict(result, CI95=None, win_rate=None, loss_rate=None, tie_rate=None)
    return dict(result, CI95=interval(bootstrap_delta) if len(x) >= 2 else None,
        win_rate=float((x > tolerance).mean()), loss_rate=float((x < -tolerance).mean()), tie_rate=float((np.abs(x) <= tolerance).mean()))


def headroom(selector_delta, oracle_delta, boot_selector, boot_oracle, config):
    ci = interval(boot_oracle); floor = config['oracle_denominator_floor']
    positive = boot_oracle > floor; fraction = float(positive.mean())
    supported = oracle_delta > floor and ci[0] > 0 and fraction >= config['oracle_ratio_min_positive_bootstrap_fraction']
    return dict(Oracle_minus_G=oracle_delta, Oracle_minus_G_CI95=ci, Selector_minus_G=selector_delta,
        denominator_floor=floor, positive_bootstrap_denominator_fraction=fraction,
        interpretable=supported, H=float(selector_delta / oracle_delta) if supported else None,
        H_CI95=interval(boot_selector[positive] / boot_oracle[positive]) if supported else None,
        reason='Positive, supported denominator.' if supported else 'Oracle headroom nonpositive, nearzero or uncertain; ratio not interpretable.',
        clipped_to_unit_interval=False, oracle_is_universal_upper_bound=False)


def outcome_masks(direction, choices):
    d = np.asarray(direction); e = np.asarray(choices)
    return {'correct_F_on_BUY': (d == 'buy') & (e == 'F'), 'correct_A_on_SELL': (d == 'sell') & (e == 'A'),
        'G_abstention_BUY': (d == 'buy') & (e == 'G'), 'G_abstention_SELL': (d == 'sell') & (e == 'G'),
        'wrong_A_on_BUY': (d == 'buy') & (e == 'A'), 'wrong_F_on_SELL': (d == 'sell') & (e == 'F')}


def compute_statistics(all_rows, choices, config):
    policies = c.ALL_POLICIES
    matrix = np.asarray([[all_rows[p][i]['reward'] for p in policies] for i in range(len(choices))], dtype=float)
    directions = np.array([r['native_direction'] for r in all_rows['G']]); selected = np.array([v['expert'] for v in choices])
    bootstrap = bootstrap_means(matrix, config['bootstrap_replicates'], config['bootstrap_seed'])
    performance = {}; paired = []; regime_rows = []; outcome_rows = []; boot_details = {}
    for j, policy in enumerate(policies):
        values = matrix[:, j]; rows = all_rows[policy]
        performance[policy] = dict(distribution(values), reward_CI95=interval(bootstrap[:, j]), complete_episodes=len(rows), missing_invalid_episodes=0,
            mean_completion_time=float(np.mean([r['completion_time'] for r in rows])),
            mean_passive_fill_share=float(np.mean([r['passive_fill_share'] for r in rows])),
            mean_action_allocations={k: float(np.mean([r[k] for r in rows])) for k in ('action_market_mean', 'action_limit_mean', 'action_inactive_mean')})
    scopes = {'ALL': np.ones(len(matrix), dtype=bool), 'BUY': directions == 'buy', 'SELL': directions == 'sell'}
    scoped_boot = {'ALL': bootstrap}
    for name in ('BUY', 'SELL'):
        mask = scopes[name]
        scoped_boot[name] = bootstrap_means(matrix[mask], config['bootstrap_replicates'], derived_seed(config['bootstrap_seed'], name)) if mask.any() else None
    for scope, mask in scopes.items():
        for policy in policies:
            j = policies.index(policy); values = matrix[mask, j]
            ci = interval(scoped_boot[scope][:, j]) if mask.sum() >= 2 else None
            regime_rows.append(dict(policy=policy, population=scope, **distribution(values), CI95=ci))
        for candidate, reference in COMPARISONS:
            a = policies.index(candidate); b = policies.index(reference)
            delta = matrix[mask, a] - matrix[mask, b]
            boot_delta = scoped_boot[scope][:, a] - scoped_boot[scope][:, b] if mask.any() else np.array([])
            paired.append(dict(candidate=candidate, reference=reference, population=scope,
                **paired_statistics(delta, boot_delta, config['reward_tie_tolerance'])))
            boot_details[scope + '/' + candidate + '-' + reference] = boot_delta.tolist()
    balanced = {}
    if scopes['BUY'].any() and scopes['SELL'].any():
        balanced_boot = .5 * scoped_boot['BUY'] + .5 * scoped_boot['SELL']
        balanced_means = .5 * matrix[scopes['BUY']].mean(0) + .5 * matrix[scopes['SELL']].mean(0)
        for j, p in enumerate(policies):
            balanced[p] = dict(mean=float(balanced_means[j]), CI95=interval(balanced_boot[:, j]))
        balanced['paired'] = [dict(candidate=a, reference=b, mean=float(balanced_means[policies.index(a)] - balanced_means[policies.index(b)]),
            CI95=interval(balanced_boot[:, policies.index(a)] - balanced_boot[:, policies.index(b)])) for a, b in COMPARISONS]
    else:
        balanced['unavailable'] = 'One native direction absent; do not replace primary natural mean.'
    for label, mask in outcome_masks(directions, selected).items():
        x = matrix[mask]; count = len(x); summary = dict(group=label, episodes=count, caution_small_subset=count < 10)
        summary.update({p + '_mean': float(x[:, j].mean()) if count else None for j, p in enumerate(policies)})
        delta = x[:, policies.index('Selector')] - x[:, policies.index('G')]
        boot = bootstrap_means(x, config['bootstrap_replicates'], derived_seed(config['bootstrap_seed'], label)) if count >= 2 else None
        summary.update(paired_statistics(delta, boot[:, policies.index('Selector')] - boot[:, policies.index('G')] if boot is not None else np.array([])))
        summary['contribution_to_overall_Selector_minus_G'] = float(delta.sum() / len(matrix))
        outcome_rows.append(summary)
    total_delta = float((matrix[:, policies.index('Selector')] - matrix[:, policies.index('G')]).mean())
    c.require(abs(sum(r['contribution_to_overall_Selector_minus_G'] for r in outcome_rows) - total_delta) < 1e-12, 'Classification decomposition does not sum to primary endpoint.')
    oracle_delta = float((matrix[:, policies.index('Oracle_FA')] - matrix[:, policies.index('G')]).mean())
    capture = headroom(total_delta, oracle_delta, bootstrap[:, policies.index('Selector')] - bootstrap[:, policies.index('G')],
        bootstrap[:, policies.index('Oracle_FA')] - bootstrap[:, policies.index('G')], config)
    return dict(performance=performance, paired=paired, regime=regime_rows, balanced=balanced, outcomes=outcome_rows,
        control_vs_G={p: dict(mean=float((matrix[:, j] - matrix[:, policies.index('G')]).mean()),
            CI95=interval(bootstrap[:, j] - bootstrap[:, policies.index('G')])) for j, p in enumerate(policies)},
        headroom=capture, bootstrap=boot_details, BUY_episodes=int(scopes['BUY'].sum()), SELL_episodes=int(scopes['SELL'].sum()),
        primary='Natural-population Selector-G', missing_invalid_episodes=0,
        interpretation='Frozen, predeclared confirmation benchmark; local seed history checked, global history unverified; no broad generalization claims.')


def load_complete_population(owner, config, inputs):
    c.verify_equivalence(owner, config)
    rows = {}; evidence = {}; trajectories = {}
    for policy in c.NATIVE_POLICIES:
        _, rows[policy], trajectories[policy] = c.verify_policy_receipt(owner, policy, config)
        relative = f'confirmation/{policy}/complete.json'; evidence[relative] = c.sha(c.inside(owner, relative))
        for seed in config['plan']['confirmation_seeds']:
            rel = c.seed_directory('confirmation', policy, seed) + '/result.json'
            result_path = c.inside(owner, rel); result = c.read_sealed(result_path)
            evidence[rel] = c.sha(result_path)
            for key in ('trajectory', 'attempt'):
                evidence[result[key]] = result[key + '_sha256']
    aligned = align_population(rows, config['plan']['confirmation_seeds'])
    selector_rows = []; oracle_rows = []; decision_rows = []; oracle_refs = []; choices = []
    for i, seed in enumerate(config['plan']['confirmation_seeds']):
        precommit = c.verify_precommit(owner, seed, inputs['classifier'], config)
        # Selection is already frozen, recomputed only from initial causal signals.
        choice = precommit['choice']; choices.append(choice)
        c.require(choice == aligned['G'][i]['classifier_choice'], 'Precommit/G initial observation mismatch.')
        source = {p: aligned[p][i] for p in c.NATIVE_POLICIES}
        selector = compose_causal_selector(source, choice)
        oracle = compose_privileged_direction_oracle(source, source['G']['native_direction'])
        selector_rows.append(selector); oracle_rows.append(oracle)
        decision_rows.append(dict(seed=seed, **choice, native_direction_for_offline_diagnostics=source['G']['native_direction'],
            selected_native_trajectory=c.read_sealed(c.inside(owner, c.seed_directory('confirmation', choice['expert'], seed) + '/result.json'))['trajectory'],
            classifier_sha256=c.PINS['classifier'], classification_used_reward=False))
        oracle_refs.append(dict(seed=seed, native_direction=source['G']['native_direction'], source_policy=oracle['source_policy'],
            reward=oracle['reward'], privileged_reference=True, universal_upper_bound=False))
        rel = f'selection/seed_{seed}.json'; evidence[rel] = c.sha(c.inside(owner, rel))
    aligned['Selector'] = selector_rows; aligned['Oracle_FA'] = oracle_rows
    return aligned, choices, decision_rows, oracle_refs, evidence


def show(value):
    return 'N/A' if value is None else f'{value:.6f}'


def ci_text(value):
    return 'N/A' if value is None else '[' + '; '.join(show(v) for v in value) + ']'


def markdown_report(result, config, evidence):
    lookup = {(r['candidate'], r['reference'], r['population']): r for r in result['paired']}
    group = {(r['policy'], r['population']): r for r in result['regime']}
    primary = lookup['Selector', 'G', 'ALL']; oracle = lookup['Oracle_FA', 'G', 'ALL']
    if primary['CI95'][0] > 0:
        verdict = 'Có bằng chứng Selector cải thiện native reward so với G trên confirmation population này.'
    elif primary['CI95'][1] < 0:
        verdict = 'Frozen Selector kém G trên confirmation population này.'
    else:
        verdict = 'Chưa có bằng chứng thuyết phục Selector cải thiện reward so với G; CI chứa0 không chứng minh equivalence.'
    lines = ['# PHASE 4B — FROZEN CAUSAL SELECTOR EXECUTION BENCHMARK', '', '## 1. Kết luận', '', verdict,
        'Đây là benchmark frozen, không tuning trên confirmation. Global seed history vẫn unverified; không ngoại suy sang generator khác hoặc live market.', '',
        '## 2. Population và integrity', '',
        f"512matched seeds; BUY={result['BUY_episodes']}, SELL={result['SELL_episodes']}. Năm native policies ×512=2560episodes; Selector và Oracle ghép từ complete pure-expert trajectories sau native equivalence PASS. Smoke population tách riêng.",
        'Invalid/missing episodes=0 chỉ sau khi mọi guard đã pass; nếu thiếu một seed script dừng trước report. Native SELL20,T150,dt15,natural direction, rewards/rounding/forced liquidation giữ nguyên.', '',
        '## 3. Matched policy comparison', '', '| Policy | Mean reward | BUY | SELL | Δ vs G | CI95 Δ vs G |', '|---|---:|---:|---:|---:|---|']
    for policy in c.ALL_POLICIES:
        p = result['performance'][policy]
        delta = p['mean'] - result['performance']['G']['mean']
        pair = lookup.get((policy, 'G', 'ALL'))
        # Extra controls vsG are descriptive; computed from the same shared bootstrap vector below.
        ci = pair['CI95'] if pair else result['control_vs_G'][policy]['CI95'] if policy != 'G' else [0., 0.]
        lines.append(f"| {policy} | {show(p['mean'])} | {show(group[policy,'BUY']['mean'])} | {show(group[policy,'SELL']['mean'])} | {show(delta)} | {ci_text(ci)} |")
    lines += ['', 'Per-policy median/std/SE/range/quantiles/tails, reward CIs và execution metrics nằm trong summary_metrics.json. Passive fill share là native limit_sells/20.', '',
        '## 4. Predeclared paired endpoints', '', '| So sánh | Tập | Mean Δ | CI95 | Win/loss/tie | Worst5% Δ mean |', '|---|---|---:|---|---|---:|']
    for p in result['paired']:
        lines.append(f"| {p['candidate']}−{p['reference']} | {p['population']} | {show(p['mean'])} | {ci_text(p['CI95'])} | {show(p['win_rate'])}/{show(p['loss_rate'])}/{show(p['tie_rate'])} | {show(p['worst5pct_mean'])} |")
    lines += ['', '20000percentile bootstrap replicates resample exact episode seeds, giữ toàn bộ vector outcomes ghép cặp. Selector−G là endpoint chính; secondary/subgroup CIs descriptive, không tuyên bố familywise significance.', '',
        '## 5. Oracle headroom', '', str(result['headroom']),
        'Oracle dùng privileged direction chỉ offline, không phải theoretical maximum. H không clamp[0,1]; chỉ tính khi Oracle−G positive và CI lower>0, đủ positive bootstrap denominators. Direct Oracle−Selector luôn báo riêng.', '',
        '## 6. Natural và direction-balanced means', '',
        'Natural population mean là primary. Balanced=0.5BUY+0.5SELL dùng đúng matched policies và within-direction bootstrap; chỉ diagnostic, không đổi objective hậu nghiệm.',
        str(result['balanced']), '', '## 7. Classification outcome decomposition', '',
        '| Nhóm | N | Selector mean | G mean | Δ mean | CI95 | Đóng góp vào Δ toàn tập |', '|---|---:|---:|---:|---:|---|---:|']
    for g in result['outcomes']:
        lines.append(f"| {g['group']} | {g['episodes']} | {show(g['Selector_mean'])} | {show(g['G_mean'])} | {show(g['mean'])} | {ci_text(g['CI95'])} | {show(g['contribution_to_overall_Selector_minus_G'])} |")
    lines += ['', 'Không giấu wrong-A-on-BUY losses. NhómN<10 được gắn caution; N<2 không có interval đáng diễn giải. Các nhóm cộng đúng Δ toàn tập.', '',
        '## 8. Câu hỏi nghiên cứu', '']
    for number, pair, question in [(1, ('Selector', 'G'), 'Selector hơn G?'), (2, ('Selector', 'R1'), 'Selector hơn R1?'),
        (3, ('Selector', 'R2'), 'Selector hơn R2?'), (4, ('Oracle_FA', 'G'), 'Oracle advantage có replicate?')]:
        p = lookup[pair[0], pair[1], 'ALL']
        lines.append(f"{number}. {question} MeanΔ={show(p['mean'])}, CI95={ci_text(p['CI95'])}; interpret theo endpoint predeclaration, không dùng absolute historical means.")
    lines += [f"5. Oracle capture: H={show(result['headroom']['H'])}; interpretable={result['headroom']['interpretable']}.",
        '6. Benefit BUY/SELL: xem paired subgroup rows; không đổi primary objective theo subgroup thắng.',
        '7. A-on-SELL: correct_A_on_SELL đo realized selected pure-A−G; F/A full control subgroup means cũng có trong regime_decomposition.csv.',
        '8. Incorrect A-on-BUY: wrong_A_on_BUY báo count, losses và contribution; không dùng historical proxy thay actual returns.',
        '9. G abstention: selected−G=0 trên abstention groups theo construction; usefulness so với alternative selection chưa được cô lập bằng ablation. F/A means cùng subset được lưu để mô tả.',
        '10. Correct direction có expert advantage không: xem correct_F_on_BUY/correct_A_on_SELL và uncertainty; label đúng không đảm bảo episode reward hơnG.',
        '11. Pure selection so với soft Routers: Selector−R1/R2 trên cùng new seeds; khác policy-induced paths, không cô lập causal effect của blending.',
        '12. Paired estimates: toàn bộ seed vector resampled jointly; confirmation benchmark frozen nhưng chỉ một expert set/training seed và global historical coverage chưa đầy đủ.', '',
        '## 9. Equivalence, causal ordering và provenance', '',
        'Classifier đọc duy nhất first observation; nguyên hệ số full precision và thresholds. Precommit lưu trước first G action, không reward/direction input. Session chọn đúng một expert, dùng wrapper.sample deterministic nguyên bản batch1, không blending hoặc per-step reclassification.',
        'Native smoke so action, observations, inventory, native order/event logs, LOB/queue/RNG fingerprints và terminal metadata với tolerance0; so public trajectory worker cũ cho cảF/G/A. Native order logs là post-processing log objects, không khẳng định là một pre-fill requested-limit feed riêng.',
        'Stitching là exact conditional trên frozen stateless wrapper và verified native contract; không chứng minh mọi state có thể. Confirmation reset equality và per-seed trajectory integrity còn được kiểm tra. Nếu equivalence fail, report execution claims bị chặn; không tự fallback.',
        f"Run config SHA={c.fingerprint(config)}; classifier SHA={c.PINS['classifier']}; normalizer SHA={c.PINS['normalizer']}; {len(evidence)}receipt/evidence files được bind vào complete.json.",
        '420M/450M final-test reservations không mở/chạy. Không retrain/refit/tune và không dùng confirmation để đổi thresholds. Không gọi kết quả classifier accuracy là execution success.', '']
    if oracle['CI95'][0] <= 0:
        lines += ['**Oracle advantage chưa được xác nhận rõ trên population này; không ép diễn giải headroom ratio.**', '']
    return '\n'.join(lines)


def make_plots(path, result):
    plots = path / 'plots'; plots.mkdir(); os.environ['MPLCONFIGDIR'] = str(plots / '.mplcache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = [r for r in result['paired'] if r['population'] == 'ALL']
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for i, row in enumerate(data):
        ax.plot(row['CI95'], [i, i], color='tab:blue'); ax.plot(row['mean'], i, 'o', color='tab:blue')
    ax.set_yticks(range(len(data)), [r['candidate'] + ' - ' + r['reference'] for r in data]); ax.axvline(0, color='black', linestyle='--')
    ax.set_xlabel('Paired native reward difference, percentile CI95'); fig.savefig(plots / 'paired_differences.png', dpi=160); plt.close(fig)
    data = [r for r in result['paired'] if r['candidate'] == 'Selector' and r['reference'] == 'G']
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for i, row in enumerate(data):
        if row['CI95'] is not None:
            ax.plot([i, i], row['CI95'], color='tab:blue'); ax.plot(i, row['mean'], 'o')
    ax.set_xticks(range(len(data)), [r['population'] for r in data]); ax.axhline(0, color='black', linestyle='--')
    ax.set_ylabel('Selector-G paired native reward'); fig.savefig(plots / 'regime_decomposition.png', dpi=160); plt.close(fig)


def publish_same_or_new(path, source):
    if path.exists():
        c.require(c.sha(path) == c.sha(source), 'Existing Phase4B analysis output differs; never overwrite.')
    else:
        c.write_new(path, source.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=c.OWNER)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only', action='store_true'); mode.add_argument('--analyze', action='store_true')
    parser.add_argument('--resume', action='store_true'); parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args(argv); inputs = c.load_static_inputs(); owner = c.check_owner_path(args.output_dir)
    historical = args.verify_only and (owner / 'complete.json').is_file()
    config, manifest = c.verify_owner(owner, inputs, historical=historical)
    with nullcontext() if historical else c.OwnerLock(owner):
        if (owner / 'complete.json').exists():
            c.require(args.verify_only, 'Final report already exists; use --verify-only, never overwrite.')
            done = c.read_sealed(owner / 'complete.json')
            c.require(done['config_sha256'] == c.fingerprint(config), 'Final completion identity mismatch.')
            for rel, digest in done['artifact_sha256'].items():
                c.require(c.sha(c.inside(owner, rel)) == digest, 'Completed output changed: ' + rel)
        rows, choices, decisions, oracle, evidence = load_complete_population(owner, config, inputs)
        if args.verify_only:
            inputs['ledger'].unchanged(); print('Verified five complete matched native policies, equivalence evidence and frozen causal composition inputs.'); return
        parent = owner / 'analysis'; previous = sorted(parent.glob('attempt_*')) if parent.exists() else []
        c.require(args.resume or not previous, 'Incomplete analysis exists; explicit --resume required; old attempts preserved.')
        parent.mkdir(exist_ok=True); attempt = parent / f'attempt_{len(previous):04d}'; attempt.mkdir(exist_ok=False)
        c.write_json(attempt / 'attempt.json', dict(config_sha256=c.fingerprint(config), input_receipt_sha256=evidence,
            bootstrap_seed=config['bootstrap_seed'], bootstrap_replicates=config['bootstrap_replicates']), sealed=True)
        try:
            result = compute_statistics(rows, choices, config)
            uncommitted = []
            for policy in c.NATIVE_POLICIES:
                for seed in config['plan']['confirmation_seeds']:
                    base = c.inside(owner, c.seed_directory('confirmation', policy, seed))
                    committed = c.read_sealed(base / 'result.json')['attempt']
                    uncommitted.extend(p.relative_to(owner).as_posix() for p in base.glob('attempt_*/attempt.json')
                                       if p.relative_to(owner).as_posix() != committed)
            result['execution_accounting'] = dict(complete_committed_native_confirmation_episodes=2560,
                uncommitted_attempts_preserved=uncommitted,
                total_actual_simulator_exposures='2560 confirmation trajectories plus separately recorded smoke; interruptions may add unknown partial/uncommitted exposures.')
            c.write_csv(attempt / 'per_policy_episodes.csv', [row for policy in c.ALL_POLICIES for row in rows[policy]])
            c.write_csv(attempt / 'selector_decisions.csv', decisions); c.write_csv(attempt / 'oracle_composition.csv', oracle)
            c.write_csv(attempt / 'paired_comparisons.csv', result['paired']); c.write_csv(attempt / 'regime_decomposition.csv', result['regime'])
            c.write_csv(attempt / 'classification_outcome_analysis.csv', result['outcomes'])
            c.write_json(attempt / 'bootstrap_results.json', dict(unit='paired unique seed vector', seed=config['bootstrap_seed'],
                replicates=config['bootstrap_replicates'], distribution=result.pop('bootstrap')))
            c.write_json(attempt / 'summary_metrics.json', result)
            report = markdown_report(result, config, evidence)
            if not args.no_plots:
                make_plots(attempt, result)
                report += '\n![Paired estimates](plots/paired_differences.png)\n\n![Direction decomposition](plots/regime_decomposition.png)\n'
            else:
                report += '\nPlots omitted explicitly; numerical endpoints unchanged.\n'
            c.write_new(attempt / 'PHASE4B_EXECUTION_RESULTS.md', report.encode())
            inputs['ledger'].unchanged()
            for rel, digest in evidence.items():
                c.require(c.sha(c.inside(owner, rel)) == digest, 'Native evidence changed during analysis.')
            outputs = {}
            for source in sorted(attempt.rglob('*')):
                if not source.is_file() or '.mplcache' in source.parts or source.name == 'attempt.json':
                    continue
                rel = source.relative_to(attempt); target = owner / rel
                publish_same_or_new(target, source); outputs[rel.as_posix()] = c.sha(target)
            outputs.update(evidence)
            for name in ('run_config.json', 'seed_manifest.json', 'equivalence_verification.json', 'input_sha256.json',
                         'classifier_identity.json', 'frozen_policy_identities.json', 'seed_provenance.json'):
                outputs[name] = c.sha(owner / name)
            c.write_json(owner / 'complete.json', dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config),
                native_confirmation_episodes=2560, matched_seeds=512, composed_policies=['Selector', 'Oracle_FA'],
                artifact_sha256=outputs, input_files_unchanged=True, equivalence_passed=True,
                classifier_refitted=False, thresholds_tuned=False, final_test_run=False, global_seed_history='unverified'), sealed=True)
            print('Phase4B report: ' + str(owner / 'PHASE4B_EXECUTION_RESULTS.md'), flush=True)
        except BaseException as error:
            c.write_json(attempt / 'error.json', dict(type=type(error).__name__, message=str(error), completed=False))
            raise


if __name__ == '__main__':
    main()
