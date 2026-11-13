"""Matched native Strategic60 ablation of frozen static and stepwise routing.

Stepwise applies a classifier fitted at t=0 to later observations. Interpret
the later scores in light of this shift in the input distribution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from regimemoe.routing.static import strategic60_selector_common as c


SCHEMA = 'strategic60_selector_stepwise_ablation_v1'
RUNS = c.ROOT / 'regime_market_runs'
POLICIES = ('Static', 'Stepwise', 'Always-G')
CAPACITY = 10_000
RESEARCH_START, SMOKE_START = 3_160_000_000, 3_170_000_000
BOOTSTRAP_REPLICATES = 20_000
SHIFT = 'Classifier fitted at t=0. Stepwise applies frozen scores and thresholds to later pre-action observations.'
CLASSIFIER_PINS = {
    'classifier_sha256': '5735fe30641bd021c09aaac6fae8fea2936ec888fe39842bfc027c171ec96811',
    'normalizer_sha256': 'd26bad986b4b8615e3c300649000a61c67e31e07cebbf30c3c5993816116c603',
    'complete_sha256': 'dfaaa895066b6618bc9248424c141cdc939dff955a1cfa3f22e98bf7f4dc9a57',
}


def score_observation(classifier, observation):
    # FrozenClassifier.decide has a t=0 guard. Keep its scalar math and
    # float32 normalization when evaluating a later native observation.
    raw = c.extract_features(observation)
    c.require(raw.shape == (3,), 'One observation per routing decision.')
    z = classifier.normalizer.normalize(raw)
    logit = float(z.astype(float) @ np.asarray(classifier.coefficient, dtype=float) + classifier.intercept)
    probability = float(np.exp(-np.logaddexp(0., -logit)))
    return probability, c.choose_probability(probability), raw.tolist(), z.tolist()


def native_exchange(pool, command, entries):
    rows = pool.exchange(command, entries)
    c.require(len(rows) == len(entries) and {row[0] for row in rows} == {entry[0] for entry in entries},
              f'Native {command} did not return every slot exactly once.')
    return rows


def rollout_batch(pool, provider, classifier, seeds, policy, *, probe_native=False):
    c.require(policy in POLICIES and seeds and len(set(seeds)) == len(seeds), 'Invalid policy/seed batch.')
    helper = c.helpers()
    horizon, dt = c.MARKET['terminal_time'], c.MARKET['time_delta']
    jobs = [(slot, 'strategic', seed, None) for slot, seed in enumerate(seeds)]
    current, episodes, initial_choices = {}, {}, {}
    for slot, observation, info, _, evidence in native_exchange(pool, 'start', jobs):
        direction = info['native_direction']
        c.require(type(direction) is str and direction in ('buy', 'sell')
                  and info['time'] == 0 and info['volume'] == 60 and info['reward'] == 0
                  and evidence['native_feature_match'] is True, 'Invalid natural Strategic60 reset.')
        current[slot] = observation, info
        episodes[slot] = dict(seed=seeds[slot], policy=policy, native_direction=direction, steps=[])

    for decision in range(horizon // dt):
        if not current:
            break
        entries = [(slot,) for slot in sorted(current)]
        native_before = dict(native_exchange(pool, 'probe', entries)) if probe_native else {}
        rng_before = c.decision_rng_identity(provider)
        actions = []
        for slot, in entries:
            observation, info = current[slot]
            episode = episodes[slot]
            observation_sha = c.array_hash(observation)
            probability, suggested, raw, normalized = score_observation(classifier, observation)
            if decision == 0:
                initial = classifier.decide(observation)
                c.require((probability, suggested, raw, normalized, observation_sha) ==
                          (initial.probability_buy, initial.expert, list(initial.raw), list(initial.normalized),
                           initial.initial_observation_sha256), 'Stepwise scoring disagrees with frozen Static at t=0.')
                initial_choices[slot] = initial
            initial = initial_choices[slot]
            if policy == 'Static':
                expert, routing_probability = initial.expert, initial.probability_buy
            elif policy == 'Stepwise':
                expert, routing_probability = suggested, probability
            else:
                expert, routing_probability = 'G', None
            action = provider.action(expert, observation)
            c.require(c.array_hash(observation) == observation_sha, 'Routing or inference mutated the native observation.')
            previous = episode['steps'][-1] if episode['steps'] else None
            c.require(info['time'] == decision * dt and
                      (previous is None or (info['volume'], observation_sha) ==
                       (previous['inventory_after'], previous['observation_after_sha256'])),
                      'Native state continuity failed before an action.')
            direction = episode['native_direction']
            episode['steps'].append(dict(seed=episode['seed'], policy=policy, native_direction=direction,
                decision=decision, time_before=info['time'], inventory_before=info['volume'],
                observation_before_sha256=observation_sha, raw=raw, normalized=normalized,
                probability_buy=probability, routing_probability_buy=routing_probability,
                classifier_expert=suggested, selected_expert=expert,
                switched=previous is not None and expert != previous['selected_expert'],
                specialist_error=(expert, direction) in (('A', 'buy'), ('F', 'sell')),
                action=action.tolist(), target_lots=helper.target_replica(action, info['volume']),
                native_rng_probe_sha256=None))
            actions.append((slot, action))
        c.require(c.decision_rng_identity(provider) == rng_before, 'Routing/inference consumed Python/NumPy/Torch RNG.')
        if probe_native:
            for slot, after_probe in native_exchange(pool, 'probe', entries):
                difference = c.first_difference(native_before[slot], after_probe)
                c.require(difference is None, f'Native state/RNG changed during routing at seed {seeds[slot]}, '
                          f'{policy} decision {decision}: {difference}')
                episodes[slot]['steps'][-1]['native_rng_probe_sha256'] = after_probe['rng_sha256']

        # The existing slot receives only an action. No reset or order/inventory
        # replacement happens when the chosen expert changes.
        next_current = {}
        for slot, observation, reward, done, info, _, evidence in native_exchange(pool, 'step', actions):
            episode = episodes[slot]
            row = episode['steps'][-1]
            before = current[slot][1]
            c.require(info['native_direction'] == episode['native_direction'] and evidence['native_feature_match'] is True
                      and 0 <= info['volume'] <= before['volume']
                      and before['time'] <= info['time'] <= min(before['time'] + dt, horizon)
                      and math.isfinite(reward) and abs(before['reward'] + reward - info['reward']) < 1e-8,
                      'Invalid native transition or changing Strategic direction.')
            row.update(time_after=info['time'], inventory_after=info['volume'], step_reward=reward,
                       cumulative_reward=info['reward'], observation_after_sha256=c.array_hash(observation), done=done)
            if done:
                c.require(info['volume'] == 0 and 0 <= info['passive_fill_rate'] <= 1
                          and abs(sum(step['step_reward'] for step in episode['steps']) - info['reward']) < 1e-8,
                          'Incomplete or inconsistent native terminal outcome.')
                episode.update(reward=info['reward'], completion_time=info['time'], remaining_inventory=info['volume'],
                               passive_fill_share=info['passive_fill_rate'], completed_before_horizon=info['time'] < horizon,
                               decisions=len(episode['steps']), expert_switches=sum(step['switched'] for step in episode['steps']),
                               specialist_errors=sum(step['specialist_error'] for step in episode['steps']))
            else:
                next_current[slot] = observation, info
        current = next_current
    c.require(not current, 'Native episode did not finish within the 150-second horizon.')
    return [episodes[slot] for slot in range(len(seeds))]


def matched_episodes(episodes, seeds, policies):
    aligned = {policy: {} for policy in policies}
    for episode in episodes:
        table = aligned[episode['policy']]
        c.require(episode['seed'] not in table, 'Duplicate native episode.')
        table[episode['seed']] = episode
    c.require(len(set(seeds)) == len(seeds) and all(set(table) == set(seeds) for table in aligned.values()),
              'Native policies did not use identical seed sets.')
    groups = [[aligned[policy][seed] for policy in policies] for seed in seeds]
    reset_fields = ('observation_before_sha256', 'probability_buy', 'raw', 'normalized', 'classifier_expert')
    for group in groups:
        initial = [episode['steps'][0] for episode in group]
        c.require(len({episode['native_direction'] for episode in group}) == 1
                  and all(all(row[key] == initial[0][key] for key in reset_fields) for row in initial)
                  and all(initial[0][key] == initial[1][key] for key in ('selected_expert', 'action')),
                  f'Matched reset or Static/Stepwise first-action mismatch at seed {group[0]["seed"]}.')
    return groups


def policy_metrics(episodes):
    steps = [step for episode in episodes for step in episode['steps']]
    assignments = Counter(step['selected_expert'] for step in steps)
    directions = Counter(step['native_direction'] for step in steps)
    errors = Counter(step['native_direction'] for step in steps if step['specialist_error'])
    distribution = c.helpers().distribution
    return dict(episodes=len(episodes), decisions=len(steps),
        reward=distribution([e['reward'] for e in episodes]),
        completion_time=distribution([e['completion_time'] for e in episodes]),
        completed_episodes=sum(e['remaining_inventory'] == 0 for e in episodes),
        completed_before_horizon=sum(e['completed_before_horizon'] for e in episodes),
        passive_fill_share=distribution([e['passive_fill_share'] for e in episodes]),
        expert_switches=distribution([e['expert_switches'] for e in episodes]),
        total_expert_switches=sum(e['expert_switches'] for e in episodes),
        episodes_with_switch=sum(e['expert_switches'] > 0 for e in episodes),
        selected_expert_decisions={expert: assignments[expert] for expert in ('G', 'F', 'A')},
        episodes_with_specialist_error=sum(e['specialist_errors'] > 0 for e in episodes),
        A_on_BUY=dict(count=errors['buy'], denominator=directions['buy'],
                      rate=errors['buy'] / directions['buy'] if directions['buy'] else None),
        F_on_SELL=dict(count=errors['sell'], denominator=directions['sell'],
                       rate=errors['sell'] / directions['sell'] if directions['sell'] else None))


def summarize(groups, policies):
    helper = c.helpers()
    comparisons = [('Stepwise-Static', 1, 0)]
    if 'Always-G' in policies:
        comparisons.extend([('Static-Always-G', 0, 2), ('Stepwise-Always-G', 1, 2)])
    populations = {}
    for label in ('ALL', 'BUY', 'SELL'):
        selected = [group for group in groups if label == 'ALL' or group[0]['native_direction'].upper() == label]
        population = dict(matched_seeds=len(selected), policies={}, paired={})
        if selected:
            rewards = np.asarray([[e['reward'] for e in group] for group in selected], dtype=float)
            bootstrap = helper.bootstrap_means(rewards, BOOTSTRAP_REPLICATES,
                                               c.metrics20.derived_seed(c.BOOTSTRAP_SEED, 'stepwise_ablation', label))
            population['policies'] = {policy: policy_metrics([group[index] for group in selected])
                                      for index, policy in enumerate(policies)}
            population['paired'] = {name: helper.paired_statistics(rewards[:, left] - rewards[:, right],
                                       bootstrap[:, left] - bootstrap[:, right]) for name, left, right in comparisons}
        populations[label] = population
    return dict(primary_comparison='Stepwise-Static', bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=c.BOOTSTRAP_SEED, sampling_unit='matched episode seed',
        quantile_levels=[0, .01, .05, .25, .5, .75, .95, .99, 1],
        distribution_shift=SHIFT, populations=populations)


def seed_block(start, count, parent_plan):
    c.require(0 <= start < start + CAPACITY <= 2**32 and 0 < count <= CAPACITY, 'Invalid seed block.')
    protected = list(parent_plan.values()) + [dict(start=s, capacity=CAPACITY) for s in (310_000_000, 420_000_000, 450_000_000)]
    for block in protected:
        c.require(start + CAPACITY <= block['start'] or block['start'] + block['capacity'] <= start,
                  f'Block overlaps a protected seed reservation at {block["start"]}.')
    return dict(start=start, capacity=CAPACITY, count=count)


def preflight(plan, *, preview_research=False):
    from experiments.stationary import evaluate_regime_moe_specialists_v2 as auditor

    candidates = dict(plan)
    if preview_research:
        candidates['research_candidate'] = dict(start=RESEARCH_START, capacity=CAPACITY)
    print('[preflight] auditing full seed capacity against local history', flush=True)
    report = auditor.audit_seed_history([c.ROOT], candidates)
    # Only the active block is reserved by this run. A smoke report also
    # previews the proposed research block without registering it.
    auditor.require_clean_audit(dict(report, candidates={key: report['candidates'][key] for key in plan}))
    print(f'[preflight] active block has no local overlap across {len(report["inventory"])} files. '
          f'Coverage gaps: {len(report["coverage_gaps"])}. Global history: unverified.', flush=True)
    if preview_research:
        print(f'[preflight] research candidate: {report["candidates"]["research_candidate"]["local_status"]}', flush=True)
    return report


def run(args):
    name = 'strategic60_selector_stepwise_ablation_' + ('smoke_v1' if args.smoke else 'v1')
    owner = (args.output_dir or RUNS / name).resolve()
    c.require(owner.parent == RUNS.resolve() and owner.name.startswith('strategic60_selector_stepwise_ablation_')
              and not owner.exists(), 'Use a fresh ablation output directory directly under regime_market_runs.')
    provider = c.FrozenExperts(args.device)
    parent = c.load_classifier(c.CLASSIFIER_OWNER, provider)
    c.require(parent['config']['mode'] == 'research' and all(parent['identity'][key] == value
              for key, value in CLASSIFIER_PINS.items()), 'The confirmed frozen Selector60 classifier/normalizer changed.')
    start = args.seed_start if args.seed_start is not None else SMOKE_START if args.smoke else RESEARCH_START
    count = 6 if args.smoke else 512
    plan = {'stepwise_ablation': seed_block(start, count, parent['config']['plan'])}
    other = RESEARCH_START if args.smoke else SMOKE_START
    c.require(start + CAPACITY <= other or other + CAPACITY <= start, 'Smoke and research seed capacities must be disjoint.')
    if args.preflight_only:
        preflight(plan)
        return

    seeds = list(range(start, start + count))
    policies = POLICIES if args.include_always_g else POLICIES[:2]
    source = Path(__file__).resolve()
    source_sha = c.sha(source)
    config = dict(schema=SCHEMA, mode='smoke' if args.smoke else 'research', seed_plan=plan,
        policies=list(policies), market=c.MARKET,
        features=dict(c.signal_schema(), prediction_timing='current native pre-action observation'),
        rule=dict(A_probability_buy_lte=.20, F_probability_buy_gte=.60, otherwise='G'),
        classifier=parent['identity'], experts=provider.identity, distribution_shift=SHIFT,
        static_probability_trace='Current scores are diagnostic. The routing score and expert are fixed at t=0.',
        native_probe_every_decision=args.smoke, parent_rng_check_every_action_batch=True,
        runtime=dict(device=args.device, workers=args.workers, policy_inference_batch_size=1, collection_batch_size=8,
                     versions=provider.base.runtime_metadata()['versions']),
        sources={**provider.sources, source.name: source_sha}, bootstrap_replicates=BOOTSTRAP_REPLICATES)
    config_sha = c.fingerprint(config)
    with c.OwnerLock(RUNS, '.strategic60_selector_allocation.lock'):
        audit = preflight(plan, preview_research=args.smoke)
        provider.guard(files=True)
        c.guard_classifier_parent(parent)
        c.require(c.sha(source) == source_sha, 'Ablation source changed during preflight.')
        owner.mkdir(exist_ok=False)
        c.write_json(owner / 'seed_manifest.json', dict(schema=SCHEMA, config_sha256=config_sha, seed_blocks=plan,
                     seeds=seeds, global_history='unverified'))
        c.write_json(owner / 'run_config.json', dict(config=config, config_sha256=config_sha))
        c.write_json(owner / 'seed_provenance.json', audit, sealed=False)

    episodes = []
    pool = c.NativePool(args.workers)
    try:
        for first in range(0, count, 8):
            batch = seeds[first:first + 8]
            for policy in policies:
                episodes.extend(rollout_batch(pool, provider, parent['classifier'], batch, policy, probe_native=args.smoke))
            print(f'[native] {first + len(batch)}/{count} seeds across {", ".join(policies)}', flush=True)
    finally:
        pool.close()
    groups = matched_episodes(episodes, seeds, policies)
    provider.guard(files=True)
    c.guard_classifier_parent(parent)
    c.require(c.sha(source) == source_sha, 'Ablation source changed during native evaluation.')
    summary = summarize(groups, policies)
    steps = [step for episode in episodes for step in episode['steps']]
    summary.update(schema=SCHEMA, mode=config['mode'], config_sha256=config_sha, native_episodes=len(episodes),
                   exact_t0_matches=count, parent_rng_checks_passed=True,
                   native_rng_probes=sum(step['native_rng_probe_sha256'] is not None for step in steps))
    c.write_csv(owner / 'steps.csv', steps)
    c.write_csv(owner / 'episodes.csv', [{key: val for key, val in e.items() if key != 'steps'} for e in episodes])
    c.write_csv(owner / 'paired_rewards.csv', [
        dict(seed=group[0]['seed'], native_direction=group[0]['native_direction'],
             stepwise_minus_static=group[1]['reward'] - group[0]['reward'],
             **{f'reward_{e["policy"]}': e['reward'] for e in group}) for group in groups])
    c.write_json(owner / 'summary_metrics.json', summary)
    files = ('seed_manifest.json', 'run_config.json', 'seed_provenance.json', 'steps.csv', 'episodes.csv',
             'paired_rewards.csv', 'summary_metrics.json')
    c.write_json(owner / 'complete.json', dict(schema=SCHEMA, config_sha256=config_sha, matched_seeds=count,
                 native_episodes=len(episodes), artifact_sha256={name: c.sha(owner / name) for name in files}))
    primary = summary['populations']['ALL']['paired']['Stepwise-Static']
    print(f'[paired] Stepwise-Static mean={primary["mean"]:+.6f} CI95={primary["CI95"]}', flush=True)
    print(f'[complete] {owner}', flush=True)


def self_test():
    import random
    import unittest
    from unittest.mock import patch

    normalizer = c.FrozenNormalizer((0.,) * 3, (1.,) * 3, 'fixture')
    classifier = c.FrozenClassifier((4., 0., 0.), 0., normalizer, 'fixture')

    def obs(decision):
        x = np.zeros(147, dtype=np.float32)
        x[0], x[1], x[143] = decision / 10, 1. - decision / 3, (1., 0., -1., 0.)[decision]
        return x

    class FakePool:
        def __init__(self, change_probe=False):
            self.starts = 0
            self.slots = {}
            self.probes = 0
            self.change_probe = change_probe

        def exchange(self, command, entries):
            rows = []
            if command == 'start':
                self.starts += 1
                for slot, market, seed, direction in entries:
                    assert (market, direction) == ('strategic', None)
                    info = dict(time=0, volume=60, native_direction='buy' if seed % 2 == 0 else 'sell',
                                reward=0., passive_fill_rate=0.)
                    self.slots[slot] = 0, info
                    rows.append((slot, obs(0), info, None, dict(native_feature_match=True)))
            elif command == 'probe':
                self.probes += 1
                for slot, in entries:
                    index, info = self.slots[slot]
                    stamp = self.probes if self.change_probe else index
                    rows.append((slot, dict(rng_sha256=str(stamp), info=info.copy())))
            else:
                assert command == 'step'
                for slot, action in entries:
                    index, info = self.slots[slot]
                    index += 1
                    reward = float(action.argmax())
                    info = dict(info, time=15 * index, volume=60 - 20 * index, reward=info['reward'] + reward)
                    self.slots[slot] = index, info
                    rows.append((slot, obs(index), reward, index == 3, info, None, dict(native_feature_match=True)))
            return rows

    class FakeExperts:
        def action(self, expert, observation):
            return np.eye(7, dtype=np.float32)[{'G': 0, 'F': 1, 'A': 3}[expert]]

    def fake_rng(_):
        return c.fingerprint((random.getstate(), np.random.get_state()))

    class Tests(unittest.TestCase):
        def collect(self, pool, policy, provider=None):
            with patch.object(c, 'decision_rng_identity', fake_rng):
                return rollout_batch(pool, provider or FakeExperts(), classifier, [2, 3], policy, probe_native=True)

        def test_exact_initial_score_and_thresholds(self):
            x = obs(0)
            initial = classifier.decide(x)
            self.assertEqual(score_observation(classifier, x)[:2], (initial.probability_buy, initial.expert))
            self.assertEqual([c.choose_probability(p) for p in (.20, .21, .59, .60)], ['A', 'G', 'G', 'F'])

        def test_switches_use_one_reset_and_preserve_state(self):
            pool = FakePool()
            episode = self.collect(pool, 'Stepwise')[0]
            self.assertEqual(pool.starts, 1)
            self.assertEqual([row['selected_expert'] for row in episode['steps']], ['F', 'G', 'A'])
            self.assertEqual([row['inventory_before'] for row in episode['steps']], [60, 40, 20])
            self.assertEqual(episode['expert_switches'], 2)
            self.assertEqual(episode['specialist_errors'], 1)

        def test_static_uses_t0_choice_on_later_observations(self):
            episode = self.collect(FakePool(), 'Static')[0]
            self.assertEqual([row['classifier_expert'] for row in episode['steps']], ['F', 'G', 'A'])
            self.assertEqual([row['selected_expert'] for row in episode['steps']], ['F', 'F', 'F'])
            self.assertEqual(episode['expert_switches'], 0)

        def test_detect_parent_rng_consumption(self):
            class DrawingExpert(FakeExperts):
                def action(self, expert, observation):
                    random.random()
                    return super().action(expert, observation)

            state = random.getstate()
            try:
                with self.assertRaisesRegex(ValueError, 'consumed Python/NumPy/Torch RNG'):
                    self.collect(FakePool(), 'Stepwise', DrawingExpert())
            finally:
                random.setstate(state)

        def test_detect_native_rng_change(self):
            with self.assertRaisesRegex(ValueError, 'Native state/RNG changed'):
                self.collect(FakePool(change_probe=True), 'Stepwise')

        def test_seed_matched_bootstrap_and_subgroups(self):
            rows = [e for policy in POLICIES for e in self.collect(FakePool(), policy)]
            groups = matched_episodes(list(reversed(rows)), [2, 3], POLICIES)
            metrics = summarize(groups, POLICIES)['populations']
            self.assertEqual(metrics['ALL']['paired']['Stepwise-Static']['CI95'], [1., 1.])
            self.assertEqual(metrics['BUY']['policies']['Stepwise']['A_on_BUY']['count'], 1)
            self.assertEqual(metrics['SELL']['policies']['Stepwise']['F_on_SELL']['count'], 1)
            rows[-1]['steps'][0]['observation_before_sha256'] = 'mismatch'
            with self.assertRaisesRegex(ValueError, 'Matched reset'):
                matched_episodes(rows, [2, 3], POLICIES)

        def test_unused_reservation_capacity_is_protected(self):
            plan = {'confirmation': dict(start=3_040_000_000, capacity=CAPACITY, count=512)}
            with self.assertRaisesRegex(ValueError, 'protected seed'):
                seed_block(3_040_009_999, 6, plan)
            self.assertEqual(seed_block(RESEARCH_START, 512, plan)['count'], 512)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='Six separately audited seeds with native state/RNG probes.')
    mode.add_argument('--preflight-only', action='store_true', help='Read-only audit of the proposed research block.')
    mode.add_argument('--run', action='store_true', help='Run 512 new matched seeds.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--include-always-g', action='store_true')
    parser.add_argument('--seed-start', type=int)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    run(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
