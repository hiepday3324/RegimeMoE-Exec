"""Recompute the Noise/Flow audit from existing files only, without simulator imports."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'regime_market_runs'
REFERENCE = RUNS / 'pressure_diagnostics_ref250_v1'
INTERACTION = RUNS / 'pressure_diagnostics_interaction250_v1'
STRATEGIC = RUNS / 'strategic_regime_audit'
HELDOUT = RUNS / 'flow20_FA300_heldout_eval_v3_seeds280M_290M'
BO = RUNS / 'flow20_router_BO20_seed0'
SOURCES = (
    'simulation/agents.py', 'simulation/market_gym.py', 'config/config.py',
    'limit_order_book/limit_order_book.py', 'rl_files/MOE.py',
    'train_regime_moe_market_v6.py', 'train_regime_moe_specialists.py',
    'initial_shape/noise_65.npz', 'initial_shape/noise_flow_65.npz',
)
SIGNALS = {
    'OBI': 'raw_obi', 'MOF_total': 'raw_mof', 'drift': 'raw_drift',
    'cum_mid': 'cum_mid', 'MOF_external': 'external_mof_requested',
    'P': 'legacy_pressure', 'Q': 'generator_q_snapshot',
}
REPS = 10000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tree_hash(value):
    # JSON-only subset of train_regime_moe_specialists.tree_hash, the original BO seal.
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, list):
            digest.update(f'list{len(item)}'.encode())
            for part in item:
                visit(part)
        else:
            digest.update(f'{type(item).__name__}:{json.dumps(item, allow_nan=False)}'.encode())

    visit(value)
    return digest.hexdigest()


def verify_payload(record):
    payload = {k: v for k, v in record.items() if k != 'payload_sha256'}
    require(tree_hash(payload) == record['payload_sha256'], 'Invalid BO payload seal')


def rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def vec(records, key):
    values = np.array([float(r[key]) for r in records])
    require(np.isfinite(values).all(), f'Nonfinite {key}')
    return values


def keyed(records):
    result = {}
    for row in records:
        seed = int(row['seed'])
        require(seed not in result, f'Duplicate seed {seed}')
        result[seed] = row
    return result


def corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def mean(values):
    return float(np.mean(values)) if len(values) else None


def bootstrap_means(values, rng):
    batches = []
    for start in range(0, REPS, 100):
        idx = rng.integers(len(values), size=(min(100, REPS - start), len(values)))
        batches.append(values[idx].mean(axis=1))
    return np.concatenate(batches)


def comparison(x, y, rng, paired=False):
    result = dict(n_x=len(x), n_y=len(y), mean_x=mean(x), mean_y=mean(y))
    if min(len(x), len(y)) < 2:
        return result
    delta = x - y if paired else None
    sims = (bootstrap_means(delta, rng) if paired else
            bootstrap_means(x, rng) - bootstrap_means(y, rng))
    low, high = np.quantile(sims, [.025, .975])
    result.update(difference=float(x.mean() - y.mean()), ci95=[float(low), float(high)])
    if paired:
        result.update(win=mean(delta > 1e-12), tie=mean(np.abs(delta) <= 1e-12))
    return result


def seed_range(seeds):
    return dict(n=len(seeds), minimum=min(seeds), maximum=max(seeds))


def grouped_decisions(path, scenarios):
    result = defaultdict(lambda: defaultdict(list))
    for row in rows(path):
        if row['scenario'] in scenarios and row['row_kind'] == 'decision':
            result[row['scenario']][int(row['seed'])].append(row)
    require(set(result) == set(scenarios), f'Missing scenarios in {path}')
    for scenario, episodes in result.items():
        require(len(episodes) == 50, f'Unexpected count in {scenario}')
        for seed, records in episodes.items():
            records.sort(key=lambda r: float(r['time']))
            times = vec(records, 'time')
            require(np.array_equal(times, 15 * np.arange(len(times))) and len(times) <= 10,
                    f'Invalid native decision grid {scenario}/{seed}')
            cumulative = vec(records, 'mid') - float(records[0]['mid'])
            for row, value in zip(records, cumulative):
                row['cum_mid'] = value
    return result


def signal_metrics(series):
    arrays = list(series)
    signs = [np.sign(x) for x in arrays]
    nonzero = [x[x != 0] for x in signs]
    initial = [x for x in signs if x[0] != 0 and len(x) > 1]
    later = [x for x in arrays if len(x) > 1]
    pooled = np.concatenate(arrays)
    acf = [r for x in later if (r := corr(x[:-1], x[1:])) is not None]
    runs = [len(list(run)) for x in signs for sign, run in itertools.groupby(x) if sign != 0]
    adjacent = np.concatenate([x[:-1] * x[1:] for x in signs])
    return dict(
        episodes=len(arrays), decisions=len(pooled), mean=mean(pooled),
        p05=float(np.quantile(pooled, .05)), median=float(np.median(pooled)),
        p95=float(np.quantile(pooled, .95)), positive=mean(pooled > 0),
        negative=mean(pooled < 0), neutral=mean(pooled == 0),
        adjacent_opposite=mean(adjacent < 0),
        episodes_any_reversal=mean([np.any(x[:-1] * x[1:] < 0) for x in nonzero]),
        median_nonzero_run_decisions=float(np.median(runs)) if runs else None,
        n_lag1_defined=len(acf), within_episode_lag1_mean=mean(acf),
        n_nonzero_initial=len(initial),
        future_matches_initial=mean([np.mean(x[1:] == x[0]) for x in initial]),
        future_opposite_initial=mean([np.mean(x[1:] == -x[0]) for x in initial]),
        episodes_any_opposite_initial=mean([np.any(x[1:] == -x[0]) for x in initial]),
        corr_initial_future_mean=corr([x[0] for x in later], [x[1:].mean() for x in later]),
    )


def analyze_traces(result, time_rows, groups):
    for scenario, episodes in groups.items():
        matrices = {name: [vec(rs, key) for rs in episodes.values()] for name, key in SIGNALS.items()}
        result[scenario] = dict(
            seeds=seed_range(episodes), signals={name: signal_metrics(arrays) for name, arrays in matrices.items()},
        )
        pooled = {name: np.concatenate(xs) for name, xs in matrices.items()}
        result[scenario]['signal_pairs'] = {
            f'{a}/{b}': dict(
                pearson=corr(pooled[a], pooled[b]),
                same_nonzero_sign=mean(np.sign(pooled[a]) * np.sign(pooled[b]) > 0),
                opposite_sign=mean(np.sign(pooled[a]) * np.sign(pooled[b]) < 0),
                same_sign_including_zero=mean(np.sign(pooled[a]) == np.sign(pooled[b])),
            ) for a, b in itertools.combinations(SIGNALS, 2)
        }
        result[scenario]['strict_all_three_agreement'] = mean(
            (np.sign(pooled['OBI']) == np.sign(pooled['MOF_total']))
            & (np.sign(pooled['OBI']) == np.sign(pooled['drift'])) & (pooled['OBI'] != 0)
        )
        for t in range(0, 150, 15):
            for name, key in SIGNALS.items():
                at_t = [r for rs in episodes.values() for r in rs if float(r['time']) == t]
                values = vec(at_t, key)
                p0 = np.array([float(episodes[int(r['seed'])][0]['legacy_pressure']) for r in at_t])
                for label, mask in [('all', np.ones(len(p0), dtype=bool)), ('P0>0', p0 > 0), ('P0<0', p0 < 0)]:
                    xs = values[mask]
                    time_rows.append(dict(scenario=scenario, time=t, signal=name, reset_group=label,
                                          n=len(xs), mean=mean(xs), positive=mean(xs > 0),
                                          negative=mean(xs < 0), neutral=mean(xs == 0)))
        valid_next = [r for rs in episodes.values() for r in rs
                      if r['forward_seconds'] and float(r['forward_seconds']) == 15
                      and float(r['next_time']) < 150]
        result[scenario]['correlation_with_next_mid_change'] = {
            name: corr(vec(valid_next, key), vec(valid_next, 'next_mid_change'))
            for name, key in SIGNALS.items()
        }


def realized_flow(path, groups, outcomes):
    totals = {k: {seed: [0., 0.] for seed in episodes} for k, episodes in groups.items()}
    for r in rows(path):
        scenario, seed = r['scenario'], int(r['seed'])
        if scenario not in totals or r['agent_id'] == 'rl_agent':
            continue
        time = float(r['time'])
        if 0 <= time < float(outcomes[scenario][seed]['termination_time']):
            require(r['type'] == 'market' and r['direction'] in ('buy', 'sell'), 'Invalid market event')
            totals[scenario][seed][r['direction'] == 'sell'] += float(r['volume'])
    return {k: {seed: (buy - sell) / (buy + sell) if buy + sell else 0.
                for seed, (buy, sell) in by_seed.items()} for k, by_seed in totals.items()}


def economic_panels(groups, outcomes, net_flow, rng):
    panels = {}
    for scenario, episodes in groups.items():
        table = [outcomes[scenario][seed] for seed in episodes]
        require(set(episodes) == set(outcomes[scenario]), f'Outcomes mismatch {scenario}')
        require(np.all(vec(table, 'terminal_inventory') == 0), f'Unfinished episodes {scenario}')
        pressures = {
            'P0': np.array([float(rs[0]['legacy_pressure']) for rs in episodes.values()]),
            'external_MOF0': np.array([float(rs[0]['external_mof_requested']) for rs in episodes.values()]),
            'realized_external_net_flow': np.array([net_flow[scenario][seed] for seed in episodes]),
        }
        metrics = {'reward': vec(table, 'reward'), 'time': vec(table, 'termination_time')}
        if all(len(rs) > 1 for rs in episodes.values()):
            for label in ('OBI', 'MOF_external', 'drift', 'cum_mid', 'P'):
                metrics['post_reset_mean_' + label] = np.array([
                    vec(rs[1:], SIGNALS[label]).mean() for rs in episodes.values()
                ])
        if 'passive_fill_rate' in table[0]:
            metrics['passive_share'] = vec(table, 'passive_fill_rate')
        if 'terminal_pre_liquidation' in table[0]:
            metrics['mid_pre_liquidation_minus_mid0'] = np.array([
                json.loads(row['terminal_pre_liquidation'])['mid'] - float(rs[0]['mid'])
                for row, rs in zip(table, episodes.values())
            ])
        panels[scenario] = dict(
            means={name: mean(xs) for name, xs in metrics.items()},
            sample_std_reward=float(metrics['reward'].std(ddof=1)),
            groups={label: dict(
                n_neutral=int(np.count_nonzero(p == 0)),
                contrasts={name: comparison(xs[p > 0], xs[p < 0], rng)
                           for name, xs in metrics.items()},
            ) for label, p in pressures.items()},
        )
    return panels


def aligned_policies(tables, calibration):
    seeds = sorted(tables['G'])
    require(all(set(tab) == set(seeds) for tab in tables.values()), 'Policy seeds do not align')
    signals = np.array([json.loads(tables['G'][s]['initial_signals']) for s in seeds])
    require(signals.shape == (len(seeds), 3) and np.isfinite(signals).all(), 'Bad reset signals')
    rewards = {}
    passive = {}
    mismatch = {}
    for name, table in tables.items():
        records = [table[s] for s in seeds]
        require(all(r['market'] == 'flow' and float(r['remaining_volume']) == 0
                    and not r['strategic_direction'] for r in records), f'Wrong market/completion {name}')
        require(np.array_equal(signals, np.array([json.loads(r['initial_signals']) for r in records])),
                f'Reset signals differ for {name}')
        rewards[name] = vec(records, 'reward')
        passive[name] = vec(records, 'passive_fill_rate')
        if all(r.get('routing_mismatch') for r in records):
            mismatch[name] = [json.loads(r['routing_mismatch']) for r in records]
    p0 = ((signals - calibration['mean']) / calibration['std']).mean(axis=1)
    return seeds, rewards, passive, p0, mismatch


def expert_panel(rewards, passive, mask, rng):
    selected = {p: x[mask] for p, x in rewards.items()}
    return dict(
        n=int(mask.sum()),
        rewards={p: dict(mean=mean(x), std=float(x.std(ddof=1)),
                         passive=mean(passive[p][mask])) for p, x in selected.items()},
        paired={f'{p}-{q}': comparison(selected[p], selected[q], rng, paired=True)
                for p, q in [('F_best', 'G'), ('A_best', 'G'), ('F_best', 'A_best')]},
    )


def generator_metrics(groups, path):
    """Use native event inputs, with decisions separately summarized in signal_metrics."""
    per_seed = {name: {seed: [0, 0, 0, 0, 0.] for seed in episodes}
                for name, episodes in groups.items()}
    for r in rows(path):
        name = r['scenario']
        if name not in per_seed or not 0 <= float(r['time']) < 150 or r['available'] != 'True':
            continue
        buy, sell, q = float(r['native_lambda_buy']), float(r['native_lambda_sell']), float(r['q_lambda'])
        require(abs((buy - sell) / (buy + sell) - q) < 1e-10, 'Generator Q mismatch')
        bucket = per_seed[name][int(r['seed'])]
        bucket[0] += 1
        bucket[1] += q > 0
        bucket[2] += q < 0
        bucket[3] += q == 0
        bucket[4] += abs(q)
    result = {}
    for name, episodes in per_seed.items():
        values = np.array(list(episodes.values()))
        require(np.all(values[:, 0] > 0), 'Missing generator event data')
        fractions = values[:, 1:] / values[:, :1]
        result[name] = dict(available_events=int(values[:, 0].sum()),
                            mean_episode_positive=mean(fractions[:, 0]),
                            mean_episode_negative=mean(fractions[:, 1]),
                            mean_episode_neutral=mean(fractions[:, 2]),
                            mean_episode_abs_q=mean(fractions[:, 3]),
                            episodes_with_both_signs=int(np.sum(np.all(values[:, 1:3] > 0, axis=1))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    script = Path(__file__).resolve()
    source_only = output == script.parent and output.is_dir() and set(output.iterdir()) == {script}
    require(output.is_relative_to(RUNS) and output != RUNS and (source_only or not output.exists()),
            'Use a fresh output directory under regime_market_runs or the audit source-only directory')
    inputs = {}

    def pin(path, expected=None):
        digest = sha(path)
        require(expected is None or digest == expected, f'Historical checksum mismatch {path}')
        inputs[path] = digest
        return path

    def sealed(directory, seal, files):
        receipt = load(pin(directory / seal))
        require(receipt['passed'] is True, f'Incomplete source {directory}')
        return {name: pin(directory / name, receipt['artifact_sha256'][name]) for name in files}

    ref = sealed(REFERENCE, 'complete.json', [
        'decision_signals.csv', 'episode_outcomes.csv', 'market_events.csv',
        'generator_events.csv', 'diagnostic_config.json', 'seed_manifest.json',
    ])
    active = sealed(INTERACTION, 'complete.json', [
        'decision_signals.csv', 'episode_outcomes.csv', 'market_events.csv',
        'action_decisions.csv', 'diagnostic_config.json', 'seed_manifest.json',
    ])
    strat = sealed(STRATEGIC, 'final_audit_seal.json', [
        'statistical_comparison.csv', 'temporal_persistence.csv', 'per_decision_discrimination.csv',
        'STRATEGIC_REGIME_AUDIT.md', 'experiment_config.json',
    ])
    cfg = load(ref['diagnostic_config.json'])
    active_cfg = load(active['diagnostic_config.json'])
    require(active_cfg['reference_complete_sha256'] == inputs[REFERENCE / 'complete.json'],
            'Interaction parent receipt mismatch')
    for name in SOURCES:
        pin(ROOT / name, cfg['source_sha256']['/mnt/d/RegimeMoE-Exec/RLTE/' + name])
    for expert in active_cfg['checkpoints'].values():
        pin(ROOT / expert['checkpoint'].split('/RLTE/', 1)[1], expert['file_sha256'])
    head = (ROOT.parent / '.git/HEAD').read_text().strip()
    ref_name = head.removeprefix('ref: ')
    commit = (ROOT.parent / '.git' / ref_name).read_text().strip() if head.startswith('ref: ') else head
    rng = np.random.default_rng(20261109)
    reference = grouped_decisions(ref['decision_signals.csv'], ['noise_natural', 'flow_natural', 'strategic_natural'])
    interaction = grouped_decisions(active['decision_signals.csv'], [
        'noise_natural_twap', 'flow_natural_G', 'flow_natural_F_best', 'flow_natural_A_best', 'strategic_natural_twap',
    ])
    measures = {}
    temporal = []
    economic = {}
    for paths, groups in [(ref, reference), (active, interaction)]:
        outcomes = {name: keyed(r for r in rows(paths['episode_outcomes.csv']) if r['scenario'] == name)
                    for name in groups}
        analyze_traces(measures, temporal, groups)
        flow = realized_flow(paths['market_events.csv'], groups, outcomes)
        economic.update(economic_panels(groups, outcomes, flow, rng))
    for name, episodes in interaction.items():
        parent = reference[episodes[next(iter(episodes))][0]['market'] + '_natural']
        require(set(episodes) == set(parent), f'Interaction seeds differ {name}')
        for seed, rs in episodes.items():
            require(all(rs[0][k] == parent[seed][0][k]
                        for k in ('raw_obi', 'raw_mof', 'raw_drift', 'mid', 'actual_strategic_direction')),
                    f'Interaction initial observations differ {name}/{seed}')

    config = load(pin(HELDOUT / 'evaluation_config.json'))
    require(load(pin(HELDOUT / 'complete.json'))['passed'], 'Incomplete Flow held-out run')
    calibration = config['calibration']
    require(calibration == cfg['calibration'], 'Flow start calibration differs')
    for policy, expert in [('G', 'generalist'), ('F_best', 'favorable'), ('A_best', 'adverse')]:
        require(config['policies'][policy] == active_cfg['checkpoints'][expert], 'Historical expert identity differs')
    heldout = {}
    heldout_seeds = set()
    heldout_rewards = {}
    for group, sign in [('favorable', 1), ('adverse', -1)]:
        manifest = load(pin(HELDOUT / f'{group}_seed_manifest.json'))['seeds']
        tables = {p: keyed(rows(pin(HELDOUT / f'{group}_{p}_episodes.csv')))
                  for p in ('G', 'F_best', 'A_best')}
        seeds, rewards, passive, p0, mismatch = aligned_policies(tables, calibration)
        require(len(seeds) == 10000 and sorted(manifest) == seeds and not heldout_seeds.intersection(seeds),
                'Held-out seed manifest mismatch')
        require(np.all(sign * p0 > 0), 'Wrong recomputed Flow reset label')
        heldout_seeds.update(seeds)
        heldout_rewards[group] = rewards
        heldout[group] = expert_panel(rewards, passive, np.ones(len(seeds), dtype=bool), rng)
        heldout[group]['seeds'] = seed_range(seeds)
        heldout[group]['persistence'] = {}
        require(len(mismatch) == 3, 'Missing routing mismatch diagnostics')
        for p, diagnostics in mismatch.items():
            require(len(diagnostics) == len(seeds) and np.allclose(
                [d['initial_pressure'] for d in diagnostics], p0, atol=1e-7, rtol=0), 'Recorded P0 mismatch')
            steps = np.array([d['decisions'] for d in diagnostics])
            require(np.array_equal(steps, vec([tables[p][s] for s in seeds], 'steps')), 'Step count mismatch')
            opposite = np.array([d['instantaneous_pressure_opposite_fraction'] for d in diagnostics])
            heldout[group]['persistence'][p] = dict(
                any_opposite=mean([d['any_pressure_sign_flip'] for d in diagnostics]),
                episode_mean_opposite_fraction=mean(opposite),
                post_reset_decision_weighted_opposite_fraction=float(np.dot(opposite, steps) / (steps - 1).sum()),
                allstep_normalized_opposite_fraction=mean(
                    [d['router_standardized_equal_weight_proxy_opposite_fraction'] for d in diagnostics]),
            )
    pos, neg = heldout_rewards['favorable'], heldout_rewards['adverse']
    heldout['reward_stratum_interactions'] = {
        'G_positive_minus_negative': comparison(pos['G'], neg['G'], rng),
        'F_advantage_positive_minus_negative': comparison(
            pos['F_best'] - pos['G'], neg['F_best'] - neg['G'], rng),
        'A_advantage_negative_minus_positive': comparison(
            neg['A_best'] - neg['G'], pos['A_best'] - pos['G'], rng),
    }

    # The BO population is an already inspected, unconditioned validation population.
    bo_receipt = load(pin(BO / 'complete.json'))
    verify_payload(bo_receipt)
    require(bo_receipt['final_test_run'] is False, 'Unexpected final-test usage')
    bo_manifest = pin(BO / 'validation_seed_manifest.json')
    controls = {}
    for p in ('G', 'F_best', 'A_best'):
        path = BO / 'controls' / p / 'result.json'
        record = load(pin(path))
        verify_payload(record)
        require(record['frozen_identity'] == active_cfg['frozen_identity']
                and record['config_sha256'] == bo_receipt['config_sha256']
                and record['summary'] == bo_receipt['validation_controls'][p], f'BO control mismatch: {p}')
        controls[p] = keyed(rows(pin(BO / record['episode_csv'], record['episode_csv_sha256'])))
        require(abs(vec(list(controls[p].values()), 'reward').mean() - record['summary']['mean_reward']) < 1e-12,
                f'BO control reward summary differs: {p}')
    seeds, rewards, passive, p0, _ = aligned_policies(controls, calibration)
    require(len(seeds) == 2000 and sorted(load(bo_manifest)['seeds']) == seeds
            and not heldout_seeds.intersection(seeds), 'Wrong BO validation population')
    validation = {label: expert_panel(rewards, passive, mask, rng) for label, mask in [
        ('all', np.ones(len(seeds), dtype=bool)), ('P0>0', p0 > 0), ('P0<0', p0 < 0),
    ]}
    validation['seeds'] = seed_range(seeds)
    trial = bo_receipt['selected_trial']
    selected = load(pin(BO / 'trials' / f'trial_{trial:04d}' / 'result.json'))
    verify_payload(selected)
    require(tree_hash({k: v for k, v in selected.items() if k != 'payload_sha256'})
            == bo_receipt['completed_result_sha256'][trial]
            and selected['trial'] == trial and selected['validation_manifest_sha256'] == inputs[bo_manifest],
            'BO selected trial identity mismatch')
    validation['historical_router_validation_means'] = dict(
        default=bo_receipt['validation_controls']['MoE_default']['mean_reward'],
        selected=selected['summary']['mean_reward'],
    )

    actions = defaultdict(list)
    for r in rows(active['action_decisions.csv']):
        if r['market'] != 'flow':
            continue
        queries = json.loads(r['counterqueries'])
        flow_sign = int(np.sign(float(r['external_mof_requested'])))
        for expert in ('F_best', 'A_best'):
            a, g = queries[expert], queries['G']
            actions[r['policy'], expert, flow_sign].append((
                np.abs(np.subtract(a['action'], g['action'])).sum(),
                a['targets'] != g['targets'],
                np.abs(np.subtract(a['targets'], g['targets'])).sum(),
            ))
    action_rows = [dict(host=host, expert=expert, external_mof_sign=sign, n=len(xs),
                        continuous_l1=mean([x[0] for x in xs]),
                        lot_disagreement=mean([x[1] for x in xs]), integer_l1=mean([x[2] for x in xs]))
                   for (host, expert, sign), xs in sorted(actions.items())]

    metrics = dict(
        signals=measures, economic=economic, heldout_Flow20=heldout,
        unconditioned_BO_validation_Flow20=validation, same_state_actions=action_rows,
        generator_events=generator_metrics(reference, ref['generator_events.csv']),
        strategic_natural_differences=[r for r in rows(strat['statistical_comparison.csv'])
                                      if r['experiment'] == 'natural'],
        strategic_natural_auc=[r for r in rows(strat['per_decision_discrimination.csv'])
                               if r['experiment'] == 'natural'],
        strategic_natural_persistence=[r for r in rows(strat['temporal_persistence.csv'])
                                       if r['experiment'] == 'natural'],
    )
    require(all(sha(path) == digest for path, digest in inputs.items()), 'Audit inputs changed during analysis')
    provenance = dict(branch_ref=head, head_commit=commit, source_snapshot_sha256={
        name: inputs[ROOT / name] for name in SOURCES
    }, existing_input_sha256={str(p.relative_to(ROOT)).replace('\\', '/'): h for p, h in inputs.items()},
        simulator_invocations=0, new_seeds=0, global_seed_history='unverified',
        bootstrap_replicates=REPS, bootstrap_seed=20261109, numpy=np.__version__,
        heldout_integrity='Original receipt is pass/count only. Seed, labels, pairing and current SHA-256 checked.')
    output.mkdir(exist_ok=source_only)
    for name, value in [('summary_metrics.json', metrics), ('provenance.json', provenance)]:
        with (output / name).open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    with (output / 'decision_time_metrics.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(temporal[0]))
        writer.writeheader()
        writer.writerows(temporal)
    print(f'Wrote metrics to {output}; verified {len(inputs)} source/input hashes before and after.')


if __name__ == '__main__':
    main()
