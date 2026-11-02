"""Paired policy interactions using the immutable native pressure-study runner.

Only per-instance delegation hooks are installed. Original sources, checkpoints,
reference artifacts and RNG streams are never changed. Recorded-state expert
queries are deterministic predictions, not simulator counterfactual rollouts.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import diagnose_pressure_regimes as d
import optimize_regime_moe_router as frozen_loader

NAMES = {'G': 'generalist', 'F_best': 'favorable', 'A_best': 'adverse'}
ROOT = d.ROOT
REFERENCE = ROOT / 'regime_market_runs/pressure_diagnostics_ref250_v1'


def native_targets(action, inventory):
    """Exact sequential np.round/min/leftover convention of native RLAgent."""
    action = np.asarray(action)
    d.require(action.shape == (7,) and np.isfinite(action).all() and (action >= 0).all()
              and abs(action.sum() - 1) < 1e-6, 'Invalid action.')
    remaining = inventory
    targets = []
    for fraction in action:
        volume = min(np.round(fraction * inventory).astype(int), remaining)
        remaining -= volume
        targets.append(int(volume))
    targets[-1] += int(remaining)
    d.require(sum(targets) == inventory, 'Rounded budget mismatch.')
    return targets


def queries(models, observation, inventory):
    x = torch.as_tensor(np.array(observation, copy=True), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        actions = {label: models.experts[name].sample(x, True)[0][0].cpu().numpy().copy()
                   for label, name in NAMES.items()}
    return {label: dict(action=action.tolist(), targets=native_targets(action, inventory))
            for label, action in actions.items()}


class InteractionTrace:
    """Copy returned states, native targets and native fill updates exactly once."""
    def __init__(self, env, models, flow):
        self.env, self.models, self.flow = env, models, flow
        self.actions, self.fills, self.inventory_path = [], [], []
        self.observation = self.info = None
        self.current = None
        reset, step = env.reset, env.step
        agent = env.agents['rl_agent']
        generate, update = agent.generate_order, agent.update_position
        generate_code = generate.__func__.__code__

        def reset_once(*args, **kwargs):
            result = reset(*args, **kwargs)
            self.observation = np.array(result[0], copy=True)
            self.info = copy.deepcopy(result[1])
            self.inventory_path.append(dict(time=float(self.info['time']), inventory=float(agent.volume),
                                            active_volume=float(agent.active_volume)))
            return result

        def step_once(action):
            row = dict(time=float(self.info['time']), inventory_before=float(agent.volume),
                       active_before=float(agent.active_volume), action=np.array(action, copy=True).tolist(),
                       predicted_targets=native_targets(action, agent.volume),
                       observation=self.observation.tolist(), counterqueries={}, native_targets=None,
                       native_orders=[], reward_before=float(agent.cummulative_reward))
            if flow:
                row['counterqueries'] = queries(models, self.observation, agent.volume)
            self.current = row
            result = step(action)
            row.update(next_time=float(result[4]['time']), inventory_after=float(agent.volume),
                       active_after=float(agent.active_volume), step_reward=float(result[1]),
                       passive_filled_lots=float(agent.limit_sells), aggressive_filled_lots=float(agent.market_sells),
                       terminated=bool(result[2]), truncated=bool(result[3]))
            d.require(row['native_targets'] == row['predicted_targets'], 'Native integer allocation differs from reconstruction.')
            self.actions.append(row)
            self.observation = np.array(result[0], copy=True)
            self.info = copy.deepcopy(result[4])
            self.inventory_path.append(dict(time=float(self.info['time']), inventory=float(agent.volume),
                                            active_volume=float(agent.active_volume)))
            return result

        def generate_once(lob, time, action):
            prior = sys.getprofile()
            captured = {}
            def capture(frame, event, arg):
                if prior is not None:
                    prior(frame, event, arg)
                if frame.f_code is generate_code and event == 'return' and time < 150:
                    captured['targets'] = [int(v) for v in frame.f_locals['target_volumes']]
            sys.setprofile(capture)
            try:
                orders = generate(lob, time, action)
            finally:
                sys.setprofile(prior)
            if time < 150:
                d.require(self.current is not None and self.current['time'] == float(time), 'Decision/agent event mismatch.')
                self.current['native_targets'] = captured['targets']
                self.current['native_orders'] = [d.order_record(order) for order in orders]
            return orders

        def update_once(message):
            before = dict(inventory=float(agent.volume), passive=float(agent.limit_sells),
                          aggressive=float(agent.market_sells), reward=float(agent.cummulative_reward))
            # Copy values before the native update can mutate any referenced order.
            order = getattr(message, 'order', None)
            time = float(order.time) if order is not None else None
            result = update(message)
            passive = float(agent.limit_sells) - before['passive']
            aggressive = float(agent.market_sells) - before['aggressive']
            if passive or aggressive:
                d.require(self.current is not None, 'Unexpected predecision execution fill.')
                self.fills.append(dict(time=time, decision_time=self.current['time'],
                    kind='passive' if passive else 'aggressive', lots=passive + aggressive,
                    native_reward=float(agent.cummulative_reward) - before['reward'],
                    inventory_before=before['inventory'], inventory_after=float(agent.volume),
                    originating_agent=getattr(order, 'agent_id', None),
                    forced_liquidation=bool(aggressive and time >= 150)))
            return result

        env.reset, env.step = reset_once, step_once
        agent.generate_order, agent.update_position = generate_once, update_once


def interaction_rollout(inputs, scenario, market, seed, policy, models):
    traces = []
    original_factory = inputs.base.environment
    def factory(*args, **kwargs):
        env = original_factory(*args, **kwargs)
        traces.append(InteractionTrace(env, models, market == 'flow'))
        return env
    base = copy.copy(inputs.base)
    base.environment = factory
    wrapped = copy.copy(inputs)
    wrapped.base = base
    result = d.rollout(wrapped, scenario, market, seed, policy=policy, models=models)
    trace = traces[0]
    d.require(len(trace.actions) == len(result['decisions']), 'Action/state pairing failed.')
    by_time = {row['time']: row for row in result['decisions']}
    for row in trace.actions:
        signal = by_time[row['time']]
        row.update({key: signal[key] for key in ('legacy_pressure', 'raw_obi', 'raw_mof', 'raw_drift',
                    'external_mof_requested', 'external_mof_executed', 'generator_q_snapshot')})
        if market == 'flow':
            d.require(row['action'] == row['counterqueries'][policy]['action'], 'Recorded-state inference differs from acting policy.')
        # Native reward/fill attribution to the preceding decision, not future signals.
    for fill in trace.fills:
        signal = by_time[fill['decision_time']]
        fill.update({key: signal[key] for key in ('legacy_pressure', 'external_mof_requested', 'raw_mof')})
    last = trace.actions[-1]
    passive = last['passive_filled_lots']
    aggressive = last['aggressive_filled_lots']
    d.require(passive + aggressive == 20 and sum(fill['lots'] for fill in trace.fills) == 20,
              'Native fills do not reconcile to inventory.')
    d.require(np.isclose(sum(fill['native_reward'] for fill in trace.fills), result['reward']), 'Fill reward reconciliation failed.')
    result.update(action_trace=trace.actions, fill_trace=trace.fills, inventory_path=trace.inventory_path,
                  passive_fill_rate=passive / 20, passive_lots=passive, aggressive_lots=aggressive,
                  forced_liquidation_lots=sum(f['lots'] for f in trace.fills if f['forced_liquidation']))
    return result


def parity(inputs, frozen):
    cases = []
    for market, policy, seed in [('flow', 'G', 1940000011), ('flow', 'F_best', 1940000011),
            ('flow', 'A_best', 1940000011), ('noise', 'twap', 1930000011), ('strategic', 'twap', 1950000011)]:
        print(f'[parity] {market} {policy} seed={seed}', flush=True)
        scenario = market + '_natural_' + policy
        baseline = d.rollout(inputs, scenario, market, seed, policy=policy, models=frozen.model, instrumented=False)
        observed = interaction_rollout(inputs, scenario, market, seed, policy, frozen.model)
        delta = d.first_difference(baseline['signature'], observed['signature'])
        d.require(delta is None, 'Interaction instrumentation parity failed at ' + str(delta))
        cases.append(dict(market=market, policy=policy, seed=seed, passed=True,
                          baseline=baseline['signature'], instrumented=observed['signature']))
    frozen_loader.guard(frozen.model, frozen.identity, frozen.hashes)
    return dict(passed=True, cases=cases, verification_trajectories=10,
                interpretation='Functional replays outside pilot clusters; not research samples.')


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def paired_difference(left, right):
    d.require(set(left) == set(right), 'Paired seed mismatch.')
    values = np.array([left[s] - right[s] for s in sorted(left)])
    # Local RNG, fixed analysis seed; no simulator/model/global RNG use.
    rng = np.random.default_rng(42601102)
    boot = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return dict(n=len(values), mean=float(values.mean()), std=float(values.std(ddof=1)),
                bootstrap_replicates=10000, ci95=np.quantile(boot, [.025, .975]).tolist(),
                win_rate=float((values > 1e-12).mean()), tie_rate=float((abs(values) <= 1e-12).mean()),
                interpretation='Exploratory paired market-seed contrasts; policy paths can diverge.')


def make_analysis(results, reference):
    refs = {(row['market'], int(row['seed'])): row for row in read_rows(reference / 'episode_outcomes.csv')
            if row['forced_direction'] == ''}
    ref_decisions = defaultdict(list)
    for row in read_rows(reference / 'decision_signals.csv'):
        if row['row_kind'] == 'decision' and row['forced_direction'] == '':
            ref_decisions[(row['market'], int(row['seed']))].append(row)
    report = dict(policies={}, same_state_disagreement={}, paired_rewards={}, pressure_associations={},
                  reference_alignment={}, bootstrap_unit='episode seed cluster', confirmatory=False)
    grouped = {name: [r for r in results if r['scenario'] == name] for name in sorted({r['scenario'] for r in results})}
    for name, episodes in grouped.items():
        actions = [a for r in episodes for a in r['action_trace']]
        decisions = [a for r in episodes for a in r['decisions']]
        report['policies'][name] = dict(episodes=len(episodes), decisions=len(actions),
            reward=d.distribution([r['reward'] for r in episodes]),
            passive_fill_rate=d.distribution([r['passive_fill_rate'] for r in episodes]),
            forced_liquidation_lots=d.distribution([r['forced_liquidation_lots'] for r in episodes]),
            termination_time=d.distribution([r['termination_time'] for r in episodes]),
            completed_zero_inventory=sum(r['terminal_inventory'] == 0 for r in episodes),
            mean_continuous_action=np.mean([a['action'] for a in actions], axis=0).tolist(),
            mean_native_target_lots=np.mean([a['native_targets'] for a in actions], axis=0).tolist(),
            total_vs_external_mof_abs_difference=d.distribution([abs(a['raw_mof'] - a['external_mof_requested']) for a in decisions]),
            total_vs_external_mof_sign_disagreement=float(np.mean([np.sign(a['raw_mof']) != np.sign(a['external_mof_requested']) for a in decisions])),
            pressure_means={key:d.distribution([a[key] for a in decisions]) for key in
                            ('raw_obi', 'raw_drift', 'raw_mof', 'external_mof_requested', 'generator_q_snapshot')},
            inventory_by_time={str(time):dict(n=sum(any(v['time']==time for v in r['inventory_path']) for r in episodes),
                mean_observed=d.distribution([v['inventory'] for r in episodes for v in r['inventory_path'] if v['time']==time]))
                for time in range(0,151,15)})
        aligned = []
        initial_equal = []
        for r in episodes:
            ref = refs[(r['market'], r['seed'])]
            signature = json.loads(ref['signature'])
            initial_equal.append(r['signature']['observations'][0] == signature['observations'][0])
            previous = {float(a['time']):a for a in ref_decisions[(r['market'], r['seed'])]}
            for a in r['decisions']:
                if a['time'] in previous:
                    b = previous[a['time']]
                    aligned.append({key:abs(float(a[key])-float(b[key])) for key in
                                    ('external_mof_requested','raw_mof','raw_obi','raw_drift','generator_q_snapshot')})
        d.require(all(initial_equal), 'Initial state differs from the verified paired reference.')
        report['reference_alignment'][name] = dict(initial_states_exact=sum(initial_equal),
            matched_observed_times=len(aligned), mean_absolute_difference={key:float(np.mean([v[key] for v in aligned])) for key in aligned[0]},
            interpretation='Compare common observed times only; no zero padding after early completion.')
        # Native reward increments and fills are grouped by the causal preceding decision.
        associations = {}
        for channel in ('legacy_pressure', 'external_mof_requested'):
            associations[channel] = {}
            for sign, predicate in [('buy', lambda x:x>0), ('sell', lambda x:x<0), ('neutral', lambda x:x==0)]:
                selected = [a for a in actions if predicate(a[channel])]
                fills = [f for r in episodes for f in r['fill_trace'] if predicate(f[channel])]
                associations[channel][sign] = dict(decisions=len(selected),
                    mean_action=np.mean([a['action'] for a in selected],axis=0).tolist() if selected else None,
                    mean_native_targets=np.mean([a['native_targets'] for a in selected],axis=0).tolist() if selected else None,
                    native_step_reward=d.distribution([a['step_reward'] for a in selected]),
                    passive_lots=sum(f['lots'] for f in fills if f['kind']=='passive'),
                    aggressive_lots=sum(f['lots'] for f in fills if f['kind']=='aggressive'),
                    filled_lots_reward_sum=sum(f['native_reward'] for f in fills))
        report['pressure_associations'][name] = associations
        report['policies'][name]['by_initial_pressure'] = {
            channel: {sign: dict(episodes=len(selected),
                reward=d.distribution([r['reward'] for r in selected]),
                passive_fill_rate=d.distribution([r['passive_fill_rate'] for r in selected]))
                for sign, selected in [(sign,[r for r in episodes if np.sign(r['decisions'][0][channel])==value])
                    for sign,value in [('buy',1),('sell',-1),('neutral',0)]]}
            for channel in ('legacy_pressure','external_mof_requested')}
    flow = [r for r in results if r['market']=='flow']
    for left,right in itertools.combinations(NAMES,2):
        label=left+' minus '+right
        report['paired_rewards'][label]=paired_difference(
            {r['seed']:r['reward'] for r in flow if r['policy']==left},
            {r['seed']:r['reward'] for r in flow if r['policy']==right})
        report['paired_rewards'][label]['by_initial_pressure'] = {}
        for channel in ('legacy_pressure','external_mof_requested'):
            report['paired_rewards'][label]['by_initial_pressure'][channel] = {}
            for sign,value in [('buy',1),('sell',-1),('neutral',0)]:
                left_rows={r['seed']:r['reward'] for r in flow if r['policy']==left and np.sign(r['decisions'][0][channel])==value}
                right_rows={r['seed']:r['reward'] for r in flow if r['policy']==right and np.sign(r['decisions'][0][channel])==value}
                if left_rows:
                    report['paired_rewards'][label]['by_initial_pressure'][channel][sign]=paired_difference(left_rows,right_rows)
        contexts={}
        for host in NAMES:
            host_episodes=[r for r in flow if r['policy']==host]
            states=[a for r in host_episodes for a in r['action_trace']]
            def disagreements(states):
                if not states:return dict(n=0)
                continuous=[float(np.abs(np.array(a['counterqueries'][left]['action'])-np.array(a['counterqueries'][right]['action'])).sum()) for a in states]
                integer=[np.abs(np.array(a['counterqueries'][left]['targets'])-np.array(a['counterqueries'][right]['targets'])) for a in states]
                return dict(n=len(states), mean_action_L1=float(np.mean(continuous)),
                    continuous_disagreement_rate=float(np.mean(np.array(continuous)>1e-8)),
                    integer_disagreement_rate=float(np.mean([v.sum()>0 for v in integer])),
                    mean_integer_L1=float(np.mean([v.sum() for v in integer])),
                    mean_market_lot_abs_difference=float(np.mean([v[0] for v in integer])),
                    mean_integer_L1_per_episode=d.distribution([np.mean([np.abs(np.array(a['counterqueries'][left]['targets'])-np.array(a['counterqueries'][right]['targets'])).sum() for a in r['action_trace']]) for r in host_episodes]))
            contexts[host]=dict(all=disagreements(states), by_external_pressure={sign:disagreements([a for a in states if np.sign(a['external_mof_requested'])==value]) for sign,value in [('buy',1),('sell',-1),('neutral',0)]})
        report['same_state_disagreement'][label]=contexts
    return report


def render_report(analysis, summary, reference_summary):
    lines=['# Paired pressure interaction diagnostics','','## Scope and provenance',
        '250 trajectories: Flow G400/F-best280/A-best200 on the same 50 seed clusters; Noise TWAP and natural Strategic TWAP on 50 paired reference seeds each. Prior reference episodes were read, not rerun. This is an explicitly reused diagnostic dataset, not a fresh held-out test. Policies can change future market paths. Frozen deterministic experts; native SELL20/T150/delta15/reward unchanged. No training, BO, checkpoint or threshold selection.',
        '', '## Outcomes', '', '| Policy/scenario | N | Reward mean +/- sample std | Passive fill fraction | Mean finish time | Zero inventory |', '|---|---:|---:|---:|---:|---:|']
    for name,p in analysis['policies'].items():
        lines.append(f"| {name} | {p['episodes']} | {p['reward']['mean']:.4f} +/- {p['reward']['std']:.4f} | {p['passive_fill_rate']['mean']:.3f} | {p['termination_time']['mean']:.2f} | {p['completed_zero_inventory']} |")
    lines += ['', '## Pressure persistence: inactive reference versus interaction', '',
        '| Scenario | P future sign match: ref / active | External MOF future sign match: ref / active | P any opposite initial: ref / active | Total/external MOF sign disagreement |', '|---|---:|---:|---:|---:|']
    def pct(value):return 'NA' if value is None else f'{value:.1%}'
    for name,stats in summary['scenarios'].items():
        market=next(r for r in analysis['policies'] if r==name).split('_')[0]
        ref=reference_summary['scenarios'][market+'_natural']
        p,e=stats['channels']['legacy_pressure'],stats['channels']['external_mof_requested']
        rp,re=ref['channels']['legacy_pressure'],ref['channels']['external_mof_requested']
        lines.append(f"| {name} | {pct(rp['episode_future_match']['mean'])} / {pct(p['episode_future_match']['mean'])} | {pct(re['episode_future_match']['mean'])} / {pct(e['episode_future_match']['mean'])} | {pct(rp['probability_any_opposite_initial'])} / {pct(p['probability_any_opposite_initial'])} | {pct(analysis['policies'][name]['total_vs_external_mof_sign_disagreement'])} |")
    lines += ['', 'Pressure summaries use observed native predecision windows. Early completion changes exposure; late missing windows are not zero. Persistence averages can be affected by policy-dependent stopping. Raw MOF includes own aggressive SELL orders; external-only flow excludes the RL agent but still responds endogenously to its LOB actions.', '', '## Same-state deterministic expert disagreement', '',
        'All three policies were queried on copied, identical returned observations and the same remaining inventory on each host trajectory. Counterqueries do not step the simulator. Rounded targets use native sequential bankers rounding, available-budget capping and inactive leftovers, and were checked against actual native generation for the acting policy. Targets are desired holdings, not new order submissions or fills.', '',
        '| Pair | Host policy | N states | Mean continuous L1 | Integer target disagreement | Mean integer L1 (lots) |', '|---|---|---:|---:|---:|---:|']
    for pair,hosts in analysis['same_state_disagreement'].items():
        for host,v in hosts.items():
            a=v['all'];lines.append(f"| {pair} | {host} | {a['n']} | {a['mean_action_L1']:.4f} | {a['integer_disagreement_rate']:.1%} | {a['mean_integer_L1']:.3f} |")
    lines += ['', '## Exploratory paired rewards', '', '| Contrast | Mean difference | 95% paired bootstrap CI | Win / tie |', '|---|---:|---:|---:|']
    for pair,v in analysis['paired_rewards'].items():
        lines.append(f"| {pair} | {v['mean']:.5f} | [{v['ci95'][0]:.5f}, {v['ci95'][1]:.5f}] | {v['win_rate']:.1%} / {v['tie_rate']:.1%} |")
    lines += ['', '10,000 bootstrap replicates, episode-seed resampling. These intervals describe this small reused diagnostic sample; no multiplicity correction or confirmatory claim.', '', '## Allocation, fill and pressure associations', '',
        'interaction_analysis.json contains continuous seven-component allocations, actual integer target allocations, per-host same-state disagreement by external pressure, and preceding-decision pressure bins for native reward increments and fill lots. action_decisions.csv records every copied observation and all three same-state expert queries. execution_fills.csv records native passive/aggressive fills, forced liquidation, reward increments and inventory; inventory_paths.csv includes observed stopping times.', '',
        'Fill/reward binning uses pressure known at the preceding decision, not signals measured after the fill. Episode comparisons by common initial pressure are valid paired exploratory contrasts; contemporaneous states and terminal rewards do not establish optimal decisions. Full-episode reward and passive-fill fractions should not be read as causal effects of the binned pressure.', '', '## Interpretation and next experiments', '',
        '- Determine useful specialization from paired reward contrasts and pressure-conditional same-state behavior together; action disagreement alone does not prove advantage.',
        '- Compare external flow with total MOF before interpreting a SELL policy as operating in externally sell-driven conditions.',
        '- If reset-pressure persistence remains weak, do not repeat a P0-sign full-episode 300-update run. Stronger thresholds require predictive validation; none is selected here.',
        '- Test a causal external-pressure predictor on separate diagnostic/validation splits, then compare specialist fine-tuning with an equal-extra-compute Generalist across multiple training seeds.',
        '- Same seed is a common random initialization/driver stream, not an identical realized market path. Late survivors are policy-selected.',
        '- Noise/Strategic TWAP comparisons establish policy-interaction sensitivity for this execution schedule, not within-market expert specialization.',
        '- Frozen Flow G calibration remains a reference index on Noise/Strategic, not their validated normalization.',
        '- N=50 per market; no passive-fill opportunity counterfactual, causal optimal-action proof or threshold optimization is supplied.',
        '- All local overlaps must be explained by the verified parent reference; external history remains unverified.']
    return '\n'.join(lines)+'\n'


def execute(args):
    output=args.output_dir.resolve()
    d.require(not output.exists(), 'Use a new output directory.')
    torch.set_num_threads(1)
    inputs=d.load_inputs(); frozen=frozen_loader.load_frozen(frozen_loader.DEFAULT_TRAIN,'cpu')
    d.require({k:v['selected_update'] for k,v in frozen.provenance.items()} ==
              {'generalist':400,'favorable':280,'adverse':200}, 'Unexpected selected checkpoints.')
    cfg=d.read_json(args.reference_dir/'diagnostic_config.json')
    blocks=cfg['seed_blocks']
    print('[preflight] audit complete blocks; allow only verified parent reference reuse',flush=True)
    audit=d.preflight(inputs,blocks,args.reference_dir)
    print('[verification] active-policy native instrumentation parity',flush=True)
    parity_report=parity(inputs,frozen)
    hashes=dict(inputs.hashes,**frozen.hashes)
    hashes[str(Path(__file__).resolve())]=d.t.hash_file(__file__)
    d.t.original.check_unchanged(hashes)
    count=2 if args.smoke_test else 50
    d.require(cfg['episodes_per_scenario']==50,'Expected completed 250-episode reference pilot.')
    config=dict(schema=1,kind='paired_pressure_interaction_diagnostic',reference_directory=str(args.reference_dir.resolve()),
        reference_complete_sha256=d.t.hash_file(args.reference_dir/'complete.json'),seed_blocks=blocks,
        episodes_per_policy=count,settings=vars(d.SETTINGS),checkpoints=frozen.provenance,
        frozen_identity=frozen.identity,source_sha256=hashes,versions=cfg['versions'],
        reuse='Explicit parent diagnostic seed reuse; not fresh independent testing',global_history='unverified',
        no_threshold_or_checkpoint_selection=True,bootstrap_replicates=10000,device='cpu',
        instrumentation='instance delegation; copied observations; native target return-frame capture; native fill deltas')
    config['config_sha256']=d.t.v6.configuration_fingerprint(config)
    output.mkdir(parents=True,exist_ok=False)
    d.write_json(output/'diagnostic_config.json',config)
    d.write_json(output/'seed_provenance.json',audit)
    d.write_json(output/'instrumentation_parity.json',parity_report)
    jobs=[]
    for _,market,_ in d.SCENARIOS[:3]:
        for policy in (NAMES if market=='flow' else ('twap',)):
            jobs.extend((market+'_natural_'+policy,market,blocks[market]['start']+i,policy) for i in range(count))
    d.write_json(output/'seed_manifest.json',dict(status='intentionally_paired_diagnostic_reuse',
        jobs=[dict(scenario=s,market=m,seed=seed,policy=policy) for s,m,seed,policy in jobs]))
    names=('decision_signals.csv','episode_metrics.csv','episode_outcomes.csv','market_events.csv','generator_events.csv',
           'action_decisions.csv','execution_fills.csv','inventory_paths.csv')
    writers={name:d.TableWriter(output/name) for name in names}
    results=[];metrics=[]
    try:
        for i,(scenario,market,seed,policy) in enumerate(jobs):
            result=interaction_rollout(inputs,scenario,market,seed,policy,frozen.model)
            results.append(result)
            meta=dict(scenario=scenario,market=market,seed=seed,policy=policy,forced_direction=None,actual_direction=result['direction'])
            writers['decision_signals.csv'].add(result['decisions']+[result['terminal_snapshot']])
            episode=[d.episode_metrics(result,c) for c in d.CHANNELS];metrics.extend(episode)
            writers['episode_metrics.csv'].add(episode)
            for name,key in [('market_events.csv','events'),('generator_events.csv','generator_events'),
                             ('action_decisions.csv','action_trace'),('execution_fills.csv','fill_trace'),('inventory_paths.csv','inventory_path')]:
                writers[name].add([dict(**meta,**row) for row in result[key]])
            writers['episode_outcomes.csv'].add([dict(**meta,**{key:result[key] for key in ('reward','termination_time','terminal_inventory',
                'passive_fill_rate','passive_lots','aggressive_lots','forced_liquidation_lots','signature')})])
            if (i+1)%10==0 or i+1==len(jobs):print(f'[interaction] {i+1}/{len(jobs)} {scenario}',flush=True)
    except BaseException as error:
        d.write_json(output/'incomplete.json',dict(type=type(error).__name__,error=str(error),episodes=len(results)))
        raise
    finally:
        for writer in writers.values():writer.close()
    summary=d.summarize(results,metrics)
    analysis=make_analysis(results,args.reference_dir)
    d.write_json(output/'scenario_summary.json',summary);d.write_json(output/'interaction_analysis.json',analysis)
    with (output/'pressure_interaction_report.md').open('x',encoding='utf-8') as stream:
        stream.write(render_report(analysis,summary,d.read_json(args.reference_dir/'scenario_summary.json')))
    frozen_loader.guard(frozen.model,frozen.identity,hashes)
    changed=[item['path'] for item in audit['inventory'] if d.t.hash_file(item['path'])!=item['sha256']]
    d.require(not changed, 'Pre-existing artifact changed: '+str(changed[:5]))
    d.write_json(output/'complete.json',dict(passed=True,episodes=len(results),verification_trajectories=10,
        immutable_inventory_files=len(audit['inventory']),global_seed_history='unverified',reference250_rerun=False,
        expert_training_run=False,bo_run=False,config_sha256=config['config_sha256'],
        artifact_sha256={p.name:d.t.hash_file(p) for p in output.iterdir() if p.is_file()}))
    print('[complete]',output,flush=True)
    return results,analysis


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--reference-dir',type=Path,default=REFERENCE)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--smoke-test',action='store_true',help='Only first two explicitly paired reference seeds per policy.')
    return parser.parse_args()


if __name__=='__main__':execute(parse_args())
