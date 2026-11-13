"""User-invoked Phase4B stages; importing does not execute any native workload."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import traceback
from types import SimpleNamespace

import numpy as np
from regimemoe.routing.static import strategic_router_phase4b as c


NATIVE_INFO_CONTRACT = 'phase4b_native_info_builtin_types_v2'


def canonical_native_direction(value):
    """Validate the native label before removing its NumPy scalar representation.

    Natural reset uses rng.choice -> np.str_; forced/native literals may be str.
    No case folding, generic object coercion or comparator normalization occurs.
    """
    c.require(type(value) in (str, np.str_), 'Invalid native direction type: ' + type(value).__name__)
    c.require(value in ('buy', 'sell'), 'Invalid native direction label; expected buy/sell.')
    result = str(value)
    c.require(type(result) is str, 'Native direction must be an exact built-in str.')
    return result


def canonical_native_info(info, direction):
    """Data-construction boundary shared by trace and legacy adapters (v2)."""
    return dict(time=float(info['time']), volume=float(info['volume']), reward=float(info['reward']),
        passive_fill_rate=float(info['passive_fill_rate']), native_direction=canonical_native_direction(direction))


def canonical_snapshot(value):
    """Copied diagnostic representation, including native nonfinite log sentinels."""
    if isinstance(value, np.ndarray):
        return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=c.array_hash(np.array(value, copy=True)))
    if isinstance(value, np.generic):
        return canonical_snapshot(value.item())
    if isinstance(value, dict):
        return {str(k): canonical_snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical_snapshot(v) for v in value]
    if isinstance(value, set):
        return sorted(canonical_snapshot(v) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        return {'native_nonfinite_sentinel': repr(value)}
    c.require(value is None or isinstance(value, (str, int, float, bool)), 'Unsupported native diagnostic object.')
    return value


def order_copy(order):
    fields = ('agent_id', 'type', 'side', 'time', 'volume', 'price', 'order_id', 'new_volume')
    return {name: canonical_snapshot(copy.deepcopy(getattr(order, name, None))) for name in fields}


def native_snapshot(env, first_order=0):
    """Read native logs/state only; no observation call, hook, transition or draw.

    Orders are the native post-processing logged objects, not a claimed separate
    pre-fill requested-limit feed. All arrays are copied before hashing.
    """
    lob = env.lob
    def rng_states():
        return {name + '.' + attribute: copy.deepcopy(getattr(agent, attribute).bit_generator.state)
            for name, agent in env.agents.items() for attribute in ('np_random', 'rng')
            if isinstance(getattr(agent, attribute, None), np.random.Generator)}
    rng_before = rng_states()
    logs = {k: canonical_snapshot(v) for k, v in vars(lob.data).items() if k != 'orders'}
    orders = [order_copy(o) for o in lob.data.orders]
    physical = dict(price_volume_map={side: list(lob.price_volume_map[side].items()) for side in ('bid', 'ask')},
        order_map={str(k): order_copy(v) for k, v in lob.order_map.items()},
        order_map_by_agent={str(k): sorted(v) for k, v in lob.order_map_by_agent.items()},
        price_map={side: {str(price): list(ids) for price, ids in lob.price_map[side].items()} for side in ('bid', 'ask')},
        queue=list(env.pq.queue), update_n=lob.update_n)
    execution = env.agents[env.execution_agent_id]
    account = {key: canonical_snapshot(copy.deepcopy(getattr(execution, key, None))) for key in
        ('volume', 'active_volume', 'cummulative_reward', 'limit_sells', 'market_sells', 'reference_bid_price', 'reference_mid_price')}
    result = dict(native_event_logs_sha256=c.fingerprint(logs), native_order_sequence_sha256=c.fingerprint(orders),
        book_queue_sha256=c.fingerprint(canonical_snapshot(physical)), account_sha256=c.fingerprint(account),
        rng_sha256=c.fingerprint(canonical_snapshot(rng_before)), rng_streams=sorted(rng_before), native_order_count=len(orders),
        execution_order_log=[v for v in orders[first_order:] if v['agent_id'] == env.execution_agent_id])
    rng_after = rng_states()
    c.require(c.fingerprint(canonical_snapshot(rng_before)) == c.fingerprint(canonical_snapshot(rng_after)),
        'Read-only snapshot consumed environment RNG.')
    return result


def packed_info(env, info):
    return canonical_native_info(info, env.agents['strategic_agent'].direction)


def trace_worker(connection, project_root):
    """Same native factory and native reset/step cadence as the existing worker."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path.insert(0, project_root)
    from regimemoe.routing.r1 import strategic_router_r1_common as r
    environments = {}; order_cursors = {}; reward_sums = {}
    settings = SimpleNamespace(num_lots=20, terminal_time=150, time_delta=15, drop_feature=None,
        device='cpu', gamma=1., market_types=['strategic'], deterministic=True)
    try:
        while True:
            command, payload = connection.recv()
            if command == 'close':
                break
            rows = []
            if command == 'start':
                for env in environments.values():
                    env.close()
                environments.clear(); order_cursors.clear(); reward_sums.clear()
                for slot, market, seed, forced in payload:
                    c.require(market == 'strategic' and forced is None, 'Native benchmark must remain natural Strategic20.')
                    env = r.environment(settings, market, seed, None); r.verify_environment(env, settings, market, None)
                    obs, info = env.reset()  # exactly one native reset observation
                    c.require(info['time'] == 0 and info['volume'] == 20 and info['reward'] == 0, 'Unexpected native reset.')
                    obs = np.array(obs, dtype=np.float32, copy=True)
                    c.require(obs.shape == (67,) and np.isfinite(obs).all(), 'Invalid reset observation.')
                    snap = native_snapshot(env); environments[slot] = env
                    order_cursors[slot] = len(env.lob.data.orders); reward_sums[slot] = 0.
                    rows.append((slot, obs, packed_info(env, info), snap))
            elif command == 'step':
                for slot, action in payload:
                    env = environments[slot]
                    obs, reward, terminated, truncated, info = env.step(action)  # unchanged submitted action
                    c.require(not truncated, 'Unexpected native truncation.')
                    obs = np.array(obs, dtype=np.float32, copy=True); reward_sums[slot] += float(reward)
                    c.require(np.isfinite(obs).all() and math.isfinite(float(reward)), 'Nonfinite native execution.')
                    snap = native_snapshot(env, order_cursors[slot]); order_cursors[slot] = len(env.lob.data.orders)
                    done = bool(terminated); final = packed_info(env, info)
                    if done:
                        c.require(info['volume'] == 0 and abs(reward_sums[slot] - info['reward']) < 1e-8, 'Native completion/reward mismatch.')
                        env.close(); del environments[slot]; del order_cursors[slot]; del reward_sums[slot]
                    rows.append((slot, obs, float(reward), done, final, snap))
            else:
                raise ValueError('Unknown native worker command.')
            connection.send(dict(ok=True, rows=rows))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(dict(ok=False, error=traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        for env in environments.values():
            env.close()
        connection.close()


class NativeTracePool:
    """Reuse V6 exchange/close transport; additive worker only copies native state."""
    def __init__(self, workers):
        import multiprocessing as mp
        from regimemoe.training.legacy import train_regime_moe_market_v6 as v6
        self.transport = v6.CpuMarketPool; self.allowed_market = 'strategic'
        self.connections = []; self.processes = []; context = mp.get_context('spawn')
        try:
            for _ in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=trace_worker, args=(child, str(c.ROOT)), daemon=True)
                process.start(); child.close(); self.connections.append(parent); self.processes.append(process)
        except BaseException:
            self.close(); raise

    def exchange(self, command, entries):
        return self.transport.exchange(self, command, entries)

    def close(self):
        return self.transport.close(self)


def target_replica(action, inventory):
    """Same native sequential np.round/clamp replica; logging only, never execution."""
    c.require(inventory > 0 and int(inventory) == inventory, 'Target replica requires positive integer lots.')
    inventory = int(inventory); available = inventory; result = []
    for v in action:
        amount = min(int(np.round(v * inventory)), available); result.append(amount); available -= amount
    result[-1] += available
    return result


def descriptor(owner, role, policy, seed, config):
    return dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), role=role, policy=policy, seed=seed,
        seed_manifest_sha256=c.sha(Path(owner) / 'seed_manifest.json'), identity_sha256=c.fingerprint(config['identity']))


def new_attempt(owner, role, policy, seed, config, resume):
    parent = c.inside(owner, c.seed_directory(role, policy, seed)); parent.mkdir(parents=True, exist_ok=True)
    c.require(not (parent / 'result.json').exists(), 'Never rerun a committed seed.')
    previous = sorted(p for p in parent.glob('attempt_*') if p.is_dir())
    c.require(resume or not previous, 'Uncommitted attempt exists; explicit --resume required.')
    expected = descriptor(owner, role, policy, seed, config)
    for attempt in previous:
        c.require(c.read_sealed(attempt / 'attempt.json') == expected, 'Incomplete attempt scientific configuration changed.')
    index = max([int(p.name.removeprefix('attempt_')) for p in previous], default=-1) + 1
    path = parent / f'attempt_{index:04d}'; path.mkdir(exist_ok=False)
    c.write_json(path / 'attempt.json', expected, sealed=True)
    if previous:
        print(f'[resume] explicitly replaying uncommitted {role}/{policy}/seed{seed}; preserving old attempts', flush=True)
    return path, expected


def precommit(owner, seed, choice, config):
    value = dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), seed=seed,
        classifier_sha256=c.PINS['classifier'], choice=choice.record(), committed_before_first_G_action=True)
    path = c.inside(owner, f'selection/seed_{seed}.json')
    if path.exists():
        c.require(c.read_sealed(path) == value, 'Persisted causal selection changed on replay.')
    else:
        c.write_json(path, value, sealed=True)


def publish_seed(owner, path, spec, trajectory, config, frozen_before, frozen_after):
    terminal = trajectory['terminal']; transitions = trajectory['transitions']; choice = trajectory['choice']
    action = np.asarray([t['action'] for t in transitions], dtype=float)
    row = dict(seed=spec['seed'], policy=spec['policy'], config_sha256=c.fingerprint(config),
        native_direction=terminal['native_direction'], reward=terminal['reward'], steps=len(transitions),
        completion_time=terminal['time'], remaining_inventory=terminal['volume'], passive_fill_share=terminal['passive_fill_rate'],
        action_market_mean=float(action[:, 0].mean()), action_limit_mean=float(action[:, 1:6].sum(1).mean()), action_inactive_mean=float(action[:, 6].mean()),
        initial_time=0., initial_raw=choice['raw'], initial_normalized=choice['normalized'],
        initial_observation_sha256=choice['initial_observation_sha256'], classifier_choice=choice,
        trajectory_sha256=c.fingerprint(trajectory))
    c.validate_episode(row, spec['seed'], spec['policy'], config)
    c.require(frozen_before == frozen_after, 'Frozen tensors changed before native commit.')
    c.write_json(path / 'trajectory.json', trajectory)
    result = dict(descriptor=spec, summary=row, frozen_before=frozen_before, frozen_after=frozen_after,
        trajectory=(path / 'trajectory.json').relative_to(owner).as_posix(), trajectory_sha256=c.sha(path / 'trajectory.json'),
        attempt=(path / 'attempt.json').relative_to(owner).as_posix(), attempt_sha256=c.sha(path / 'attempt.json'), native_execution_errors=[])
    c.write_json(path.parent / 'result.json', result, sealed=True)
    return row


def collect_batch(pool, provider, classifier, owner, config, role, policy, seeds, resume=False):
    """Per-slot episodes; batch1 policy inference is identical on every branch."""
    paths = {}; specs = {}; trajectories = {}; sessions = {}; current = {}; frozen = provider.guard()
    for slot, seed in enumerate(seeds):
        paths[slot], specs[slot] = new_attempt(owner, role, policy, seed, config, resume)
    try:
        starts = pool.exchange('start', [(slot, 'strategic', seed, None) for slot, seed in enumerate(seeds)])
        c.require({x[0] for x in starts} == set(range(len(seeds))), 'Wrong reset slot population.')
        for slot, observation, info, snapshot in starts:
            if policy == 'Selector':
                session = c.SelectorSession(classifier); choice = session.begin(observation)
                sessions[slot] = session
            else:
                choice = classifier.decide(observation)
            if role == 'confirmation':
                if policy == 'G':
                    precommit(owner, seeds[slot], choice, config)  # before first action/outcome
                else:
                    saved = c.verify_precommit(owner, seeds[slot], classifier, config)
                    c.require(saved['choice'] == choice.record(), 'Initial state differs from causal precommit.')
            trajectories[slot] = dict(seed=seeds[slot], policy=policy, config_sha256=c.fingerprint(config),
                initial_observation=observation.tolist() if role == 'smoke' else None,
                choice=choice.record(), initial_snapshot=snapshot, transitions=[], terminal=None)
            current[slot] = (observation, info, snapshot)
        for decision in range(10):
            if not current:
                break
            requests = []
            for slot in sorted(current):
                obs, info, snap = current[slot]
                c.require(info['volume'] > 0 and info['time'] == decision * 15, 'Wrong native decision boundary.')
                choice = trajectories[slot]['choice']
                if policy == 'Selector':
                    action = sessions[slot].action(obs, provider.action)
                    effective = sessions[slot].choice.expert
                else:
                    effective = choice['expert'] if policy == 'Reference' else policy
                    action = provider.action(effective, obs)
                record = dict(time_before=info['time'], inventory_before=info['volume'],
                    observation_before_sha256=c.array_hash(obs), observation_before=obs.tolist() if role == 'smoke' else None,
                    action=action.tolist(), effective_policy=effective, target_lots=target_replica(action, info['volume']),
                    native_before=snap)
                trajectories[slot]['transitions'].append(record); requests.append((slot, action))
            next_current = {}
            for slot, obs, reward, done, info, snap in pool.exchange('step', requests):
                transition = trajectories[slot]['transitions'][-1]
                transition.update(time_after=info['time'], inventory_after=info['volume'], step_reward=reward, done=done,
                    observation_after_sha256=c.array_hash(obs), observation_after=obs.tolist() if role == 'smoke' else None, native_after=snap)
                # Journal only new output; interrupted prefixes are never authoritative.
                c.write_json(paths[slot] / f'decision_{decision:02d}.json', transition)
                if done:
                    trajectories[slot]['terminal'] = info
                    publish_seed(owner, paths[slot], specs[slot], trajectories[slot], config, frozen, provider.guard())
                else:
                    next_current[slot] = (obs, info, snap)
            current = next_current
        c.require(not current, 'Native episode exceeded10decisions; no silent truncation.')
        return trajectories
    except BaseException as error:
        for slot, path in paths.items():
            if not (path.parent / 'result.json').exists() and not (path / 'error.json').exists():
                c.write_json(path / 'error.json', dict(type=type(error).__name__, message=str(error), counted_as_complete=False))
        raise


def legacy_reference(seed, expert, provider, workers):
    """Existing V6 worker, unchanged; compare its public trajectory to our reader."""
    from regimemoe.training.legacy import train_regime_moe_market_v6 as v6
    pool = v6.CpuMarketPool(c.ROOT, 20, workers, backend_module='regimemoe.routing.r1.strategic_router_r1_common', allowed_market='strategic')
    transitions = []
    try:
        slot, obs, raw, info = pool.exchange('start', [(0, 'strategic', seed, None)])[0]
        initial = obs.tolist()
        for _ in range(10):
            action = provider.action(expert, obs)
            row = dict(action=action.tolist(), observation_before_sha256=c.array_hash(obs), time_before=info['time'], inventory_before=info['volume'])
            slot, after, reward, done, raw, end = pool.exchange('step', [(0, action)])[0]
            row.update(observation_after_sha256=c.array_hash(after), time_after=end['time'], inventory_after=end['volume'], step_reward=reward, done=done)
            transitions.append(row)
            if done:
                return dict(seed=seed, expert=expert, initial_observation=initial, transitions=transitions,
                    terminal=canonical_native_info(end, end['strategic_direction']))
            obs, info = after, end
        raise ValueError('Existing native worker did not complete.')
    finally:
        pool.close()


def compare_legacy(reference, legacy):
    keys = ('action', 'observation_before_sha256', 'time_before', 'inventory_before',
            'observation_after_sha256', 'time_after', 'inventory_after', 'step_reward', 'done')
    projected = dict(seed=reference['seed'], expert=reference['choice']['expert'], initial_observation=reference['initial_observation'],
        transitions=[{k: row[k] for k in keys} for row in reference['transitions']], terminal=reference['terminal'])
    return c.first_difference(projected, legacy)


def run_smoke(owner, config, inputs, provider, resume):
    c.require(not (owner / 'confirmation').exists(), 'Smoke cannot execute after confirmation exposure.')
    if (owner / 'equivalence_verification.json').exists():
        c.require(resume, 'Equivalence already committed; use --resume only to verify it.')
        c.verify_equivalence(owner, config); return
    pool = NativeTracePool(config['smoke_pool_workers']); used = []; covered = set()
    evidence = {'runtime_frozen_state_identity.json': c.sha(owner / 'runtime_frozen_state_identity.json')}; mismatch = None
    try:
        for seed in config['plan']['smoke_seeds']:
            pair = {}
            for label in ('Reference', 'Selector'):
                result_path = c.inside(owner, c.seed_directory('smoke', label, seed) + '/result.json')
                if result_path.exists():
                    c.require(resume, 'Smoke receipt exists; explicit --resume required.')
                else:
                    collect_batch(pool, provider, inputs['classifier'], owner, config, 'smoke', label, [seed], resume)
                _, _, trajectory = c.verify_seed_receipt(owner, 'smoke', label, seed, config)
                pair[label] = trajectory
                evidence[result_path.relative_to(owner).as_posix()] = c.sha(result_path)
                attempt = c.read_sealed(result_path)
                for key in ('trajectory', 'attempt'):
                    evidence[attempt[key]] = attempt[key + '_sha256']
            used.append(seed)
            difference = c.first_difference(c.equality_signature(pair['Reference']), c.equality_signature(pair['Selector']))
            if difference:
                mismatch = dict(seed=seed, kind='selector_vs_standalone', first_difference=difference, trajectories=pair); break
            expert = pair['Reference']['choice']['expert']
            if expert not in covered:
                legacy_path = c.inside(owner, f'smoke/legacy_seed_{seed}.json')
                if legacy_path.exists():
                    c.require(resume, 'Legacy smoke result exists; explicit --resume required.')
                    legacy = c.read_json(legacy_path)
                else:
                    if resume:
                        print(f'[resume] replaying uncommitted legacy-worker smoke seed{seed}; no saved legacy receipt exists', flush=True)
                    legacy = legacy_reference(seed, expert, provider, config['legacy_equivalence_workers'])
                    c.write_json(legacy_path, legacy)
                evidence[legacy_path.relative_to(owner).as_posix()] = c.sha(legacy_path)
                difference = compare_legacy(pair['Reference'], legacy)
                if difference:
                    mismatch = dict(seed=seed, kind='trace_worker_vs_existing_worker', first_difference=difference,
                        reference=pair['Reference'], legacy=legacy); break
                covered.add(expert)
            print(f'[equivalence] seed={seed} branch={expert} covered={sorted(covered)}', flush=True)
            if covered == {'F', 'G', 'A'}:
                break
        if mismatch is None and covered != {'F', 'G', 'A'}:
            mismatch = dict(kind='insufficient_branch_coverage', covered=sorted(covered), approved_seed_cap=len(config['plan']['smoke_seeds']))
        if mismatch is not None:
            path = owner / 'equivalence_failure.json'
            c.require(not path.exists(), 'Previous equivalence failure remains immutable; inspect it before any new study.')
            c.write_json(path, dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), passed=False,
                native_info_contract=NATIVE_INFO_CONTRACT, mismatch=mismatch))
            raise ValueError('Native equivalence failed; confirmation stitching path blocked. No tolerance relaxation or automatic fallback.')
        provider.guard(files=True); inputs['ledger'].unchanged()
        c.write_json(owner / 'equivalence_verification.json', dict(schema=c.SCHEMA, config_sha256=c.fingerprint(config), passed=True,
            native_info_contract=NATIVE_INFO_CONTRACT,
            covered_experts=sorted(covered), smoke_seeds_used=used, comparison_tolerance=0.,
            native_episodes=2 * len(used) + len(covered), artifact_sha256=evidence,
            native_order_log_semantics='Post-processing native logged orders; snapshots never claim pre-fill requested limit amounts.',
            verified=['actions', 'all_observations', 'inventory', 'native_event_logs', 'native_order_sequence',
                'book_queue', 'RNG', 'terminal_reward', 'completion', 'original_worker_public_trajectory'],
            scope='Empirical smoke plus frozen stateless-policy identity; confirmation initial-state checks remain mandatory.'), sealed=True)
    finally:
        pool.close()


def run_confirmation(owner, config, inputs, provider, resume):
    c.verify_equivalence(owner, config)
    c.require(not (owner / 'equivalence_failure.json').exists(), 'Any saved equivalence failure blocks stitching.')
    c.require(not (owner / 'complete.json').exists(), 'Benchmark already analyzed; no native reruns.')
    seeds = config['plan']['confirmation_seeds']; pool = NativeTracePool(config['workers'])
    try:
        for policy in c.NATIVE_POLICIES:
            completion = c.inside(owner, f'confirmation/{policy}/complete.json')
            if completion.exists():
                c.require(resume, 'Completed policy exists; explicit --resume required.')
                c.verify_policy_receipt(owner, policy, config)
                print(f'[resume] {policy}:512 committed seeds verified; no reevaluation', flush=True); continue
            committed = []
            for seed in seeds:
                path = c.inside(owner, c.seed_directory('confirmation', policy, seed) + '/result.json')
                if path.exists():
                    c.require(resume, 'Committed seed exists; explicit --resume required.')
                    c.verify_seed_receipt(owner, 'confirmation', policy, seed, config); committed.append(seed)
            pending = [seed for seed in seeds if seed not in set(committed)]
            for first in range(0, len(pending), 32):
                collect_batch(pool, provider, inputs['classifier'], owner, config, 'confirmation', policy, pending[first:first + 32], resume)
                print(f'[confirmation] {policy}: {len(committed) + min(first + 32, len(pending))}/512', flush=True)
            hashes = {}
            for seed in seeds:
                c.verify_seed_receipt(owner, 'confirmation', policy, seed, config)
                relative = c.seed_directory('confirmation', policy, seed) + '/result.json'
                hashes[relative] = c.sha(c.inside(owner, relative))
            provider.guard(files=True); inputs['ledger'].unchanged()
            c.write_json(completion, dict(config_sha256=c.fingerprint(config), policy=policy, seeds=seeds, episodes=512,
                result_sha256=hashes, input_identity_sha256=c.fingerprint(config['identity']), complete=True), sealed=True)
    finally:
        pool.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--approve-seed-plan', action='store_true', help='User-issued seed approval/registration only; never starts simulation.')
    mode.add_argument('--smoke-equivalence', action='store_true')
    mode.add_argument('--run-confirmation', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=c.OWNER)
    parser.add_argument('--confirmation-seed-start', type=int, default=500000000)
    parser.add_argument('--smoke-seed-start', type=int, default=510000000)
    parser.add_argument('--smoke-seeds', type=int, default=32)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--approval-reference')
    parser.add_argument('--approved-seed-manifest', type=Path,
        help='Required for native smoke/confirmation; must name this owner\'s approved seed_manifest.json.')
    parser.add_argument('--acknowledge-history-gaps', action='store_true')
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv); owner = c.check_owner_path(args.output_dir)
    inputs = c.load_static_inputs()
    if args.approve_seed_plan:
        c.register_owner(owner, inputs, c.proposed_plan(args.confirmation_seed_start, args.smoke_seed_start, args.smoke_seeds, owner),
            args.device, args.workers, args.approval_reference, args.acknowledge_history_gaps)
        print('Approved seed plan registered; smoke and confirmation still require separate user commands.', flush=True); return
    if owner.exists():
        config, manifest = c.verify_owner(owner, inputs, args.device, args.workers)
        plan = config['plan']
        c.require(plan['seed_blocks']['confirmation']['start'] == args.confirmation_seed_start
            and plan['seed_blocks']['smoke']['start'] == args.smoke_seed_start and len(plan['smoke_seeds']) == args.smoke_seeds,
            'CLI seed plan differs from approved manifest.')
        audit = c.audit_plan(plan, owner=owner)
    else:
        c.require(args.preflight_only, 'Explicit seed approval/registration is required before any native run.')
        plan = c.proposed_plan(args.confirmation_seed_start, args.smoke_seed_start, args.smoke_seeds, owner)
        audit = c.audit_plan(plan)
    if args.preflight_only:
        inputs['ledger'].unchanged()
        print(json.dumps(dict(status='LOCAL_PREFLIGHT_ONLY', plan=plan, audit=audit,
            audit_schema='phase4b_unapproved_preflight_proposal_v1',
            frozen_identity=inputs['identity'], output_registered=owner.exists(), globally_unseen_verified=False,
            no_execution_started=True), ensure_ascii=False, indent=2), flush=True); return
    c.require(args.approved_seed_manifest is not None
        and args.approved_seed_manifest.resolve() == (owner / 'seed_manifest.json').resolve(),
        'Explicit --approved-seed-manifest for this owner is required before native execution.')
    c.require(c.read_sealed(args.approved_seed_manifest) == manifest, 'Supplied approved manifest changed.')
    with c.OwnerLock(owner):
        c.require(not (owner / 'equivalence_failure.json').exists(), 'Review immutable equivalence failure; no automatic retry or fallback.')
        if args.run_confirmation:
            c.verify_equivalence(owner, config)  # fail before allocating expert models if smoke has not passed
        provider = c.load_native_provider(config)
        state_record = dict(config_sha256=c.fingerprint(config), identity_sha256=c.fingerprint(config['identity']), state=provider.guard())
        state_file = owner / 'runtime_frozen_state_identity.json'
        if state_file.exists():
            c.require(c.read_sealed(state_file) == state_record, 'Frozen native runtime state differs from registered smoke state.')
        else:
            c.require(args.smoke_equivalence, 'Native smoke must bind runtime states before confirmation.')
            c.write_json(state_file, state_record, sealed=True)
        if args.smoke_equivalence:
            run_smoke(owner, config, inputs, provider, args.resume)
        else:
            run_confirmation(owner, config, inputs, provider, args.resume)
        provider.guard(files=True); inputs['ledger'].unchanged()


if __name__ == '__main__':
    main()
