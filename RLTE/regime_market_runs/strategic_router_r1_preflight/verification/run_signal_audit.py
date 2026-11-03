"""Read-only R1 feasibility experiment; no production router or calibration fit.

All newly written files live in this audit owner. Native simulation, observations,
policy actions and RNG calls are delegated unchanged. Anonymous requested tape is
a simulator diagnostic feed, NOT a claim that requested volume is public data.
"""
from __future__ import annotations
import argparse
import bisect
import copy
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import strategic_training_common as s
import diagnose_pressure_regimes as d

POLICIES = ('inactive', 'G', 'F_best', 'A_best', 'TWAP')
BLOCKS = dict(diagnostic=dict(start=370000000, capacity=10000),
              functional=dict(start=2330000000, capacity=1000))
SETTINGS = SimpleNamespace(num_lots=20, terminal_time=150, time_delta=15, drop_feature=None)


def require(value, message):
    if not value:
        raise AssertionError(message)


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(d.safe(value), f, indent=2, allow_nan=False)


def csv_new(path, rows):
    rows = list(rows)
    require(bool(rows), 'No rows to export: ' + str(path))
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def preflight():
    # Excludes only this newly created audit owner, never any previous experiment.
    report = s.audit_tools.audit_seed_history([ROOT], BLOCKS, exclude=[OUT])
    s.audit_tools.require_clean_audit(report)
    report['owner_exclusion_reason'] = 'New audit scripts/integrity inventory only; no prior episode outputs in this owner.'
    write(OUT / 'seed_provenance.json', report)
    return report


def load_models():
    torch.set_num_threads(1)
    parent = ROOT / 'regime_market_runs/strategic20_G400_seed0/strategic_lots_20/generalist_checkpoint.pt'
    base, g, info = s.load_strategic_g(parent, 'cpu')
    directory = ROOT / 'regime_market_runs/strategic20_FA300_from_G400_seed0'
    run = s.old.read_json(directory / 'run_config.json')
    config = run['config']
    require(run['config_sha256'] == s.v6.configuration_fingerprint(config), 'FA configuration fingerprint.')
    s.guard_parent(config, g, info)
    complete = s.old.read_json(directory / 'complete.json')
    require(complete['training_complete'] and complete['generalist_unchanged'], 'Incomplete specialists.')
    models = dict(G=g)
    details = dict(G=dict(path=str(parent), file_sha256=info['checkpoint_sha256'],
                          state_sha256=info['expert_sha256']))
    for label, stage in [('F_best', 'favorable'), ('A_best', 'adverse')]:
        record = complete['stages'][stage]
        require(record['updates'] == 300, 'Incomplete specialist training horizon.')
        for name, sha in record['artifact_sha256'].items():
            require(s.old.hash_file(directory / stage / name) == sha, 'Specialist artifact changed: ' + name)
        path = directory / stage / 'best_checkpoint.pt'
        with s.old.isolated_rng():
            model, payload = s.old.load_specialist(path, config, stage, 'validation_best', base, 'cpu')
        models[label] = model
        details[label] = dict(path=str(path), file_sha256=s.old.hash_file(path),
            state_sha256=s.old.state_hash(model), selected_update=payload['selected_update'],
            validation_score=payload['validation_score'], selection=payload['selection'],
            parent_state_sha256=payload['provenance']['parent_generalist_sha256'])
    gp = torch.load(parent, map_location='cpu', weights_only=True)
    details['G'].update(selected_update=gp['selected_update'], training_updates=400,
        validation_score=gp['training_stats']['best_validation_mean'], selection=gp['selection'])
    for model in models.values():
        model.eval().requires_grad_(False)
    return SimpleNamespace(base=base, models=models, info=info, provenance=details)


def identity(inputs):
    return {label:s.old.state_hash(model) for label,model in inputs.models.items()}


def sums(events, now, kind='requested'):
    # The processed prefix is essential: events at now not yet processed are absent.
    subset = [e for e in events if now - 15 <= e['time'] <= now]
    buy = sum(e[kind] for e in subset if e['side'] == 'ask')
    sell = sum(e[kind] for e in subset if e['side'] == 'bid')
    return float(buy), float(sell)


def imbalance(buy, sell):
    require(buy >= -1e-10 and sell >= -1e-10, 'Negative reconstructed external volume.')
    return (buy - sell) / (buy + sell) if buy + sell else 0.


def reconstruct(anonymous, own, now, kind='requested'):
    """No external ID, Strategic label, future price or terminal outcome input."""
    buy, sell = sums(anonymous, now, kind)
    own_buy, own_sell = sums(own, now, kind)
    return imbalance(buy-own_buy, sell-own_sell)


class Monitor:
    """Read-only copies after each native market request; no extra observations."""
    def __init__(self, env):
        self.env = env
        self.tape = []
        self.own = []
        self.oracle = []
        self.installed = False
        transition = env.transition
        def delegate(*args, **kwargs):
            if not self.installed:
                self.install()
                self.installed = True
            return transition(*args, **kwargs)
        env.transition = delegate

    def install(self):
        process = self.env.lob.process_order
        def delegate(order, *args, **kwargs):
            record = None
            if order.type == 'market':
                record = dict(time=float(order.time), side=str(order.side), requested=float(order.volume))
            msg = process(order, *args, **kwargs)
            if record is not None:
                record['filled'] = float(msg.filled_volume)
                self.tape.append(record.copy())
                # Own receipts are known to this execution agent. No other sender
                # IDs are passed into reconstruct(). They occur only in oracle.
                if order.agent_id == self.env.execution_agent_id:
                    self.own.append(record.copy())
                self.oracle.append(dict(record, sender=str(order.agent_id)))
            return msg
        self.env.lob.process_order = delegate


def fixed_action(policy, obs, inventory, models):
    if policy == 'inactive':
        return d.INACTIVE.copy()
    if policy == 'TWAP':
        x = np.zeros(7, dtype=float)
        x[0] = min(2., inventory) / inventory
        x[-1] = 1-x[0]
        return x
    with torch.inference_mode():
        return models[policy].deterministic_action(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].cpu().numpy().copy()


def signals(env, observation, info, monitor, policy, seed, direction):
    obs = np.array(observation, copy=True)
    require(obs.shape == (67,), 'Observation layout differs.')
    now = float(info['time'])
    lob = env.lob
    agent = env.agents[env.execution_agent_id]
    old = s.v6.load_backend(ROOT).extract_router_signals(env, now, obs)
    tb, ts = sums(monitor.tape, now)
    ob, os = sums(monitor.own, now)
    ext = reconstruct(monitor.tape, monitor.own, now)
    oracle = [e for e in monitor.oracle if e['sender'] != env.execution_agent_id]
    eb, es = sums(oracle, now)
    require(ext == imbalance(eb, es), 'Own-history and privileged external oracle differ.')
    require(np.float32(old[1]) == np.float32(imbalance(tb, ts)), 'Native total MOF vs tape mismatch.')
    times = lob.data.time_stamps
    require(max(times) <= now, 'Future native log entry.')
    mid = float((lob.data.best_bid_prices[-1] + lob.data.best_ask_prices[-1]) / 2)
    idx = bisect.bisect_left(times, now-15)
    drift = mid - (lob.data.best_bid_prices[idx] + lob.data.best_ask_prices[idx]) / 2
    cumulative = mid - agent.reference_mid_price
    require(np.float32(drift/10) == obs[-1], 'Short drift units or timestamp mismatch.')
    require(np.float32(cumulative/10) == obs[3], 'Cumulative price reference or index mismatch.')
    if now == 0:
        require(cumulative == 0. and obs[3] == 0., 'Nonzero cumulative change at reset.')
    b = np.asarray(lob.data.market_buy, dtype=float)
    z = np.asarray(lob.data.market_sell, dtype=float)
    mask = (np.asarray(times) >= now-15) & (np.asarray(times) <= now)
    require(float(b[mask].sum()) == tb and float(z[mask].sum()) == ts, 'Native aggregate requested volumes differ.')
    external_filled = reconstruct(monitor.tape, monitor.own, now, 'filled')
    all_own = [e for e in monitor.own if e['time'] <= now]
    return dict(policy=policy, seed=seed, direction=direction, time=now,
        split='development' if (seed-BLOCKS['diagnostic']['start'])%2 == 0 else 'diagnostic_assessment',
        inventory=float(info['volume']), total_mof=float(old[1]), external_mof=ext,
        external_mof_filled=external_filled, short_drift=float(old[2]), cumulative_change=float(obs[3]*10),
        obi=float(old[0]), mid=mid, reset_mid=float(agent.reference_mid_price),
        native_short_reference_time=float(times[idx]), native_short_reference_mid=float(mid-drift),
        total_buy_requested=tb,total_sell_requested=ts,own_buy_requested=ob,own_sell_requested=os,
        external_buy_requested=eb,external_sell_requested=es,
        own_market_volume_cumulative=sum(e['requested'] for e in all_own),
        own_filled_market_volume_cumulative=sum(e['filled'] for e in all_own),
        passive_filled_cumulative=float(agent.limit_sells),
        active_limit_volume=float(agent.active_volume),
        total_requested_minus_filled=sum(e['requested']-e['filled'] for e in monitor.tape if now-15<=e['time']<=now),
        native_mof_error=float(old[1])-imbalance(tb,ts),
        external_reconstruction_error=ext-imbalance(eb,es))


def rollout(inputs, policy, seed, instrumented=True):
    env = inputs.base.environment(SETTINGS, 'strategic', seed, None)
    inputs.base.verify_environment(env, SETTINGS, 'strategic', None)
    monitor = Monitor(env) if instrumented else None
    calls = [0]
    code = env.agents['rl_agent'].get_observation.__func__.__code__
    prior = sys.getprofile()
    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is code:
            calls[0] += 1
    observations, infos, actions, rewards, rows = [], [], [], [], []
    sys.setprofile(profile)
    try:
        obs, info = env.reset()
        direction = str(env.agents['strategic_agent'].direction) # labels ONLY in offline rows
        observations.append(np.array(obs, copy=True)); infos.append(copy.deepcopy(info))
        for _ in range(11):
            if monitor is not None:
                rows.append(signals(env, obs, info, monitor, policy, seed, direction))
            action = fixed_action(policy, np.array(obs,copy=True), float(info['volume']), inputs.models)
            require(action.shape == (7,) and np.isfinite(action).all() and (action>=0).all()
                    and abs(action.sum()-1)<1e-6, 'Invalid simplex action.')
            actions.append(action.copy())
            obs, reward, terminated, truncated, info = env.step(action)
            observations.append(np.array(obs,copy=True)); infos.append(copy.deepcopy(info)); rewards.append(float(reward))
            if terminated or truncated:
                break
        else:
            raise AssertionError('Did not complete native horizon.')
        require(info['volume'] == 0 and calls[0] == len(observations), 'Inventory/observation parity failure.')
        require(np.isclose(sum(rewards), info['reward']), 'Native reward mismatch.')
        signature = d.native_signature(env, observations, infos, actions, calls[0])
        return dict(policy=policy, seed=seed, direction=direction, rows=rows, signature=signature,
            observations=observations, events=[] if monitor is None else monitor.oracle,
            episode=dict(policy=policy,seed=seed,direction=direction,reward=float(info['reward']),
                passive_fill_share=float(info['passive_fill_rate']),completion_time=float(info['time']),
                terminal_inventory=float(info['volume']),decisions=len(actions),
                observation_calls=calls[0],market_sells=float(env.agents['rl_agent'].market_sells),
                action_market_mean=float(np.mean([a[0] for a in actions])),
                action_limit_mean=float(np.mean([a[1:6].sum() for a in actions])),
                action_inactive_mean=float(np.mean([a[6] for a in actions]))))
    finally:
        sys.setprofile(prior); env.close()


def global_rng():
    return d.digest(dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()))


def calibration_metadata(inputs):
    cp = torch.load(inputs.info['checkpoint'], map_location='cpu', weights_only=True)
    resume = s.safe_load(ROOT/'regime_market_runs/strategic20_G400_seed0/strategic_lots_20/generalist/training_resume.pt')
    shapes = {k:list(v.shape) for k,v in resume.items() if hasattr(v,'shape')}
    return dict(existing_signal_schema=['OBI','total_MOF_requested','native_short_drift'],
        normalizer_state=cp['normalizer_state_dict'], signal_count=int(resume['signal_count']),
        signal_mean=resume['signal_mean'],signal_m2=resume['signal_m2'], resume_keys=list(resume),
        top_level_array_shapes=shapes,last_history_keys=list(resume['history'][-1]),
        cumulative_observation_index=3, raw_observation_trajectories_saved=False,
        training_population='All stochastic G rollout decisions across updates 1..400, including early termination; not t0-only and not just selected update.',
        r1_normalizer_available=False, calibration_performed=False,
        no_training_replay_or_new_calibration=True)


def configuration(inputs):
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    names = ['simulation/agents.py','simulation/market_gym.py','config/config.py','rl_files/MOE.py',
        'rl_files/actor_critic.py','train_regime_moe_market_v6.py','strategic_training_common.py',
        'train_strategic_generalist.py','train_strategic_specialists.py','train_regime_moe_specialists.py',
        'optimize_regime_moe_router.py','evaluate_regime_moe_router.py',
        'limit_order_book/limit_order_book.py','diagnostics/audit_strategic_regimes.py']
    return dict(audit_schema='strategic_router_r1_feasibility',git_commit=commit,
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True).splitlines(),
        source_sha256={n:s.old.hash_file(ROOT/n) for n in names},
        diagnostic_source_sha256=s.old.hash_file(__file__),checkpoints=inputs.provenance,
        settings=vars(SETTINGS),market='strategic',forced_direction=None,execution_direction='sell',
        policies=list(POLICIES),episodes_per_policy=32,total_research_trajectories=160,
        functional_trajectories_budget=16,blocks=BLOCKS,
        diagnostic_split='Even offsets development, odd offsets assessment; declared before collection; no regime filtering.',
        no_router_no_BO_no_normalizer_fit=True,
        requested_external_feed_status='Simulator anonymous request tape minus own request history; not public executed-trade tape.',
        global_history='unverified', versions=inputs.base.runtime_metadata()['versions'])


def execute():
    require(not (OUT/'experiment_config.json').exists(), 'Audit already started; never overwrite.')
    start=time.monotonic()
    audit=preflight()
    print('[preflight] local collisions=0; global history unverified; gaps='+str(len(audit['coverage_gaps'])),flush=True)
    inputs=load_models(); before=identity(inputs)
    config=configuration(inputs)
    write(OUT/'experiment_config.json',config)
    write(OUT/'checkpoint_and_calibration_metadata.json',calibration_metadata(inputs))
    write(OUT/'seed_manifest.json',dict(seed_blocks=BLOCKS,
        episode_seeds=list(range(BLOCKS['diagnostic']['start'],BLOCKS['diagnostic']['start']+32)),
        policies=list(POLICIES),pairing='Same natural seed clusters; action-dependent market paths need not match.',
        purpose='Development/diagnostic only, never confirmatory or normalization data',global_history='unverified'))
    # Test suite performs native baseline/instrumented parity before collection.
    import importlib.util
    spec=importlib.util.spec_from_file_location('r1_tests',OUT/'verification/test_signal_audit.py')
    tests=importlib.util.module_from_spec(spec);spec.loader.exec_module(tests)
    test_result=tests.run(sys.modules[__name__],inputs)
    require(test_result['passed'],'Mandatory tests failed; no diagnostic collection.')
    episodes=[];decisions=[];events=[];native=[]
    collection_start=time.monotonic()
    for policy in POLICIES:
        for k in range(32):
            seed=BLOCKS['diagnostic']['start']+k
            result=rollout(inputs,policy,seed,True)
            episodes.append(result['episode']);decisions.extend(result['rows'])
            events.extend(dict(policy=policy,seed=seed,**e) for e in result['events'])
            native.append(dict(policy=policy,seed=seed,signature=result['signature']))
            require(before==identity(inputs),'Expert weights/buffers changed.')
            if (k+1)%8==0:print(f'[diagnostic] {policy}: {k+1}/32',flush=True)
    require(len(episodes)==160,'Episode count mismatch.')
    csv_new(OUT/'episode_metrics.csv',episodes)
    csv_new(OUT/'decision_metrics.csv',decisions)
    csv_new(OUT/'market_event_evidence.csv',events)
    write(OUT/'trajectory_signatures.json',native)
    write(OUT/'collection_complete.json',dict(passed=True,episodes=len(episodes),decisions=len(decisions),
        collection_seconds=time.monotonic()-collection_start,total_seconds=time.monotonic()-start,
        checkpoint_states_before=before,checkpoint_states_after=identity(inputs),
        no_training=True,no_BO=True,no_R1_implementation=True))


if __name__=='__main__':
    execute()
