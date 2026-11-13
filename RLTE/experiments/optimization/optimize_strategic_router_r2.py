"""User-invoked Strategic20 R2 experiment. No workload starts on import.

Authored implementation only: syntax, tests, CUDA, GP, simulator and performance
must be verified by the user. No final-test execution mode exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from regimemoe.routing.r2 import strategic_router_r2 as b

r = b.r
legacy = b.legacy
LIMITATIONS = [
    'Confirmation also selects best of top-k; selected paired CIs are descriptive and selection-biased, not final-test significance.',
    'Reduced G usage is not success; actual native mean execution reward is the only BO objective.',
    'R1 and R2 use different parameterizations/search spaces and development populations; reward differences do not isolate the E_G formula causally.',
    'GFA b/T and u/T have scale redundancy; nine stored parameters are not nine identifiable degrees of freedom.',
    'Bounds and neutral initialization influence GP search; one BO seed/frozen expert set is not a robustness study.',
    'Total MOF includes own orders; causal prices/flow and market paths depend on actions.',
    'Frozen selected-G calibration occupancy can differ from R1/R2 occupancy; no recalibration is allowed.',
    'Native direction is offline diagnostic metadata, never an inference input. Final-test reservations remain untouched.',
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ('preflight-only','check-pipeline','run-optimization','inspect-selected'):modes.add_argument('--'+flag,action='store_true')
    parser.add_argument('--phase1-dir',type=Path,default=b.DEFAULT_PHASE1)
    parser.add_argument('--phase2-dir',type=Path,default=b.DEFAULT_PHASE2)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--router-variant',choices=('gfa','ga'),default='gfa')
    for flag in ('n-trials','n-initial','episodes-per-trial','confirmation-episodes','top-k','bo-candidates'):
        parser.add_argument('--'+flag,type=int,default=None)
    for flag in ('validation-seed-start','confirmation-seed-start','final-test-seed-start','smoke-seed-start'):
        parser.add_argument('--'+flag,type=int,default=None)
    parser.add_argument('--bo-seed',type=int,default=0)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after-trials',type=int,default=None,
        help='Absolute committed-trial count; stops before confirmation even at the total budget. Remove on resume to finish.')
    parser.add_argument('--bootstrap-replicates',type=int,default=10000)
    parser.add_argument('--preflight-smoke',action='store_true',help='With --preflight-only, audit private pipeline-check roles/budget.')
    args = parser.parse_args(argv)
    require = r.require
    require(not args.preflight_smoke or args.preflight_only,'--preflight-smoke requires --preflight-only.')
    smoke = args.check_pipeline or args.preflight_smoke
    for key,value in (b.SMOKE_BUDGET if smoke else b.RESEARCH_BUDGETS[args.router_variant]).items():
        if getattr(args,key) is None:setattr(args,key,value)
    starts = (430000000,440000000,450000000) if args.router_variant == 'gfa' else (460000000,470000000,480000000)
    for key,value in zip(('validation_seed_start','confirmation_seed_start','final_test_seed_start'),starts):
        if getattr(args,key) is None:setattr(args,key,value)
    if args.smoke_seed_start is None:args.smoke_seed_start = 2360000000 if args.router_variant == 'gfa' else 2361000000
    require(2 <= args.n_initial <= args.n_trials <= 9999 and 1 <= args.top_k <= args.n_trials,'Invalid BO/initial/top-k budget.')
    require(1 <= args.episodes_per_trial <= 10000 and 1 <= args.confirmation_episodes <= 10000 and args.bo_candidates >= 1,'Invalid episode/acquisition budget.')
    require(0 <= args.bo_seed < 2**32-900000 and 1 <= args.workers <= 8 and args.bootstrap_replicates >= 10000,'Invalid RNG/workers/bootstrap budget.')
    require(args.stop_after_trials is None or 0 <= args.stop_after_trials <= args.n_trials,'Invalid trial stop count.')
    if smoke:
        require(args.n_trials <= 8 and args.n_initial <= 4 and args.top_k <= 3 and args.episodes_per_trial <= 16
            and args.confirmation_episodes <= 16 and args.bo_candidates <= 64,'Smoke must stay small.')
        require('smoke' in args.output_dir.name.lower(),'Smoke requires a separate output directory containing smoke.')
    return args


def make_config(args,frozen):
    research = b.make_blocks(args.validation_seed_start,args.confirmation_seed_start,args.final_test_seed_start)
    smoke = args.check_pipeline or args.preflight_smoke
    blocks = b.make_blocks(args.smoke_seed_start,args.smoke_seed_start+10000,args.smoke_seed_start+20000) if smoke else research
    if smoke:
        protected = list(research.values()) + [dict(start=n,capacity=10000) for n in
            (430000000,440000000,450000000,460000000,470000000,480000000)]
        for private in blocks.values():
            for other in protected:r.require(private['start']+10000 <= other['start'] or other['start']+10000 <= private['start'], 'Smoke overlaps research/final capacity.')
    runtime = r.backend()[0].runtime_metadata(); spec = b.parameter_spec(args.router_variant); normal = frozen.bundle.normalizer
    gpu = None
    if args.device == 'cuda':
        r.require(torch.cuda.is_available(),'CUDA unavailable; choose CPU explicitly for a distinct run.')
        gpu = dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
            tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),tf32_cudnn=bool(torch.backends.cudnn.allow_tf32))
    return dict(kind='strategic_r2_phase3_bo',schema=spec['schema'],router_variant=args.router_variant,parameter_spec=spec,
        mode='pipeline_check' if smoke else 'research',market=r.MARKET,architecture=r.ARCHITECTURE,signal_schema=r.signal_schema(),
        expert_order=list(b.EXPERT_ORDER),fusion=b.FUSION,phase1_dir=str(frozen.phase1_dir),phase2_dir=str(frozen.phase2_dir),
        frozen_identity=frozen.bundle.identity,r1_reference=frozen.reference,
        r1_reference_parameters={k:frozen.r1_metadata[k] for k in ('requested_parameters','applied_parameters')},
        frozen_normalizer=dict(mean=normal.mean.cpu().tolist(),std=normal.std.cpu().tolist(),signs=normal.signs.cpu().tolist(),count=int(normal.count)),
        **{key:getattr(args,key) for key in b.RESEARCH_BUDGETS['gfa']},bo_seed=args.bo_seed,ei_xi=.01,gp_alpha=1e-6,
        bo_algorithm='ConstantKernel*Matern(nu=2.5)+WhiteKernel; normalized inputs; GP/EI; fixed uniform acquisition candidates',
        trial0='neutral_reference',n_initial_includes_neutral=True,seed_blocks=blocks,
        population='Unconditioned naturally sampled Strategic20, complete SELL20 trajectories; no direction/reward filtering.',
        deterministic=True,batch_episodes=64,trace_episodes_per_evaluation=2,collapse_threshold=.9,
        collector_backend='CpuMarketPool/strategic_router_r1_common/natural_strategic',score_dtype='float64',fusion_dtype='float32',
        device=args.device,workers=args.workers,worker_change_on_resume='rejected',gpu=gpu,versions=runtime['versions'],git_commit=runtime['git_commit'],
        platform=runtime.get('platform'),python_executable=runtime.get('python_executable'),
        source_sha256=b.source_identity(),thread_environment={k:os.environ.get(k) for k in
            ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')},
        torch_num_threads=torch.get_num_threads(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        selection_method=b.SELECTION_METHOD,controls=list(b.CONTROLS),bootstrap_replicates=args.bootstrap_replicates,bootstrap_seed=args.bo_seed+900000,
        reward_tie_tolerance=1e-12,reward_std_ddof=1,objective='Mean terminal native execution reward of actual continuous fused actions.',
        confirmation_is_selection_data=True,normalizer_refitted=False,privileged_router_inputs=[],final_test_run=False,global_history='unverified')


def build_config(args,frozen):
    config = make_config(args,frozen)
    b.source_and_config_check(config)
    return config


def create_owner(owner,config,audit):
    owner.mkdir(parents=True,exist_ok=False)
    legacy.write_sealed(owner/'run_config.json',dict(config=config,config_sha256=r.fingerprint(config)))
    r.write_json_new(owner/'seed_provenance.json',audit)
    r.write_json_new(owner/'seed_reservations.json',dict(owner=str(owner),seed_blocks=config['seed_blocks'],schema=config['schema'],
        router_variant=config['router_variant'],global_history='unverified',final_test_run=False))
    for name,role in b.MANIFESTS.items():r.write_json_new(owner/name,b.manifest(config,role))


class EpisodeJournal:
    def __init__(self,path):
        self.stream = Path(path).open('x',newline='',encoding='utf-8')
        self.writer = csv.DictWriter(self.stream,fieldnames=b.EPISODE_FIELDS); self.writer.writeheader(); self.flush()
    def flush(self):self.stream.flush(); os.fsync(self.stream.fileno())
    def append(self,row):self.writer.writerow(row); self.flush()
    def close(self):self.stream.close()


def evaluate_policy(pool,policy,seeds,config,journal,label):
    """Native complete episodes; all lean decision records, no full obs archive."""
    r.require(seeds == b.role_seeds(config,'bo_validation') or seeds == b.role_seeds(config,'bo_confirmation'),
        'Collector accepts only complete declared validation/confirmation manifests, never final-test or arbitrary seeds.')
    policy.guard(files=True); episodes = []; decisions = []; traces = []; trace_seeds = set(seeds[:config['trace_episodes_per_evaluation']])
    for first in range(0,len(seeds),config['batch_episodes']):
        jobs = dict(enumerate(seeds[first:first+config['batch_episodes']]))
        starts = pool.exchange('start',[(slot,'strategic',seed,None) for slot,seed in jobs.items()])
        r.require({v[0] for v in starts} == set(jobs),'Worker reset slot mismatch.')
        active = {slot:(obs,raw,info) for slot,obs,raw,info in starts}; accum = {slot:[] for slot in jobs}
        for _ in range(10):
            if not active:break
            slots = sorted(active); states = np.stack([active[s][0] for s in slots]); expected = r.extract_r1_total(states)
            for i,slot in enumerate(slots):
                r.require(np.array_equal(expected[i],active[slot][1]) and active[slot][2]['volume'] > 0,'Wrong slot/signals/terminal observation.')
            # The inference API receives observations only, never info/direction.
            actions,details = policy(states); actions = actions.detach().cpu().numpy()
            data = {k:v.detach().cpu().numpy() for k,v in details.items() if isinstance(v,torch.Tensor)}
            requests = []
            for i,slot in enumerate(slots):
                info = active[slot][2]; inventory = float(info['volume']); expert = data.get('expert_actions')
                ga = data['generalist_action'][i] if expert is None else expert[i,1]
                decision = dict(seed=jobs[slot],time=float(info['time']),inventory_before=inventory,
                    raw_signals=data['raw_signals'][i].tolist(),normalized_signals=data['normalized_signals'][i].tolist(),
                    weights=data['weights'][i].tolist(),scores=data['scores'][i].tolist() if 'scores' in data else None,
                    logits=data['logits'][i].tolist() if 'logits' in data else None,action=actions[i].tolist(),generalist_action=ga.tolist(),
                    target_lots=r.rounded_lots(actions[i],inventory),G_target_lots=r.rounded_lots(ga,inventory))
                if jobs[slot] in trace_seeds:
                    decision['trace_expert_actions'] = expert[i].tolist() if expert is not None else None
                accum[slot].append(decision); requests.append((slot,actions[i]))
            next_active = {}
            for slot,obs,reward,done,raw,info in pool.exchange('step',requests):
                item = accum[slot]; item[-1].update(step_reward=float(reward),inventory_after=float(info['volume']))
                if done:
                    r.require(info['volume'] == 0 and math.isclose(sum(v['step_reward'] for v in item),float(info['reward']),rel_tol=0,abs_tol=1e-8),'Native terminal reward/inventory mismatch.')
                    direction = str(info['strategic_direction']); w = np.array([v['weights'] for v in item],dtype=np.float32)
                    action = np.array([v['action'] for v in item],dtype=np.float32)
                    row = dict(seed=jobs[slot],market='strategic',reward=float(info['reward']),native_direction=direction,steps=len(item),
                        completion_time=float(info['time']),remaining_inventory=float(info['volume']),passive_fill_share=float(info['passive_fill_rate']),
                        action_market_mean=float(action[:,0].mean()),action_limit_mean=float(action[:,1:6].sum(1).mean()),action_inactive_mean=float(action[:,6].mean()),
                        wF_mean=float(w[:,0].mean()),wG_mean=float(w[:,1].mean()),wA_mean=float(w[:,2].mean()))
                    journal.append(row); episodes.append(row)
                    for decision in item:
                        # The private label enters persisted diagnostics after
                        # termination only; it never enters policy inference.
                        decision['native_direction'] = direction
                        if decision['seed'] in trace_seeds:traces.append(dict(decision))
                        decisions.append({k:decision[k] for k in b.DECISION_FIELDS})
                else:next_active[slot] = (obs,raw,info)
            active = next_active
        r.require(not active,'Native episode exceeded10decisions.')
        print(f'[evaluation] {label}: {len(episodes)}/{len(seeds)} completed',flush=True)
    policy.guard(files=True)
    return legacy.validate_rows(episodes,seeds),decisions,traces


def evaluate_once(owner,config,policy,pool,parent,descriptor,ev,proposal=None,previous=None):
    parent = Path(parent); role = descriptor['role']; seeds = b.role_seeds(config,role)
    manifest_name = 'validation_seed_manifest.json' if role == 'bo_validation' else 'confirmation_seed_manifest.json'
    expected = dict(descriptor,manifest_sha256=r.hash_file(owner/manifest_name))
    if previous is not None:expected['previous_result_sha256'] = previous
    spec = dict(descriptor=expected,config_sha256=r.fingerprint(config),frozen_identity=config['frozen_identity'],
        r1_reference=config['r1_reference'],evaluation=ev,proposal=proposal)
    committed = parent/'result.json'
    if committed.exists():
        record = legacy.read_sealed(committed); b.validate_result(owner,record,expected,config)
        r.require(record['attempt_spec'] == spec,'Committed candidate differs from deterministic proposal.'); return record
    parent.mkdir(parents=True,exist_ok=True)
    for file in sorted(parent.glob('attempt_*/proposal.json')):r.require(legacy.read_sealed(file) == spec,'Interrupted attempt proposal changed.')
    old = [int(p.name[8:]) for p in parent.glob('attempt_[0-9][0-9][0-9][0-9]') if p.is_dir()]
    attempt = parent/f'attempt_{max(old,default=-1)+1:04d}'; attempt.mkdir(exist_ok=False)
    legacy.write_sealed(attempt/'proposal.json',spec); journal = EpisodeJournal(attempt/'episodes.csv'); started = time.monotonic()
    try:
        _,decisions,traces = evaluate_policy(pool,policy,seeds,config,journal,descriptor.get('control',f'trial{descriptor.get("trial")}'))
        journal.close(); b.write_csv_new(attempt/'decisions.csv',decisions,b.DECISION_FIELDS)
        r.write_json_new(attempt/'routing_trace.json',dict(predeclared_seeds=seeds[:config['trace_episodes_per_evaluation']],decisions=traces))
        # Calculate authoritative summaries from the persisted representations.
        episodes = legacy.read_episode_csv(attempt/'episodes.csv',seeds); saved = b.read_decisions(attempt/'decisions.csv')
        b.validate_decisions(saved,episodes,config,ev); r.write_json_new(attempt/'routing_diagnostics.json',b.routing_diagnostics(saved,config))
        policy.guard(files=True); r.verify_sources(config['source_sha256'])
        record = dict(expected,config_sha256=r.fingerprint(config),frozen_identity=config['frozen_identity'],r1_reference=config['r1_reference'],
            evaluation=ev,summary=legacy.summary(episodes),duration_seconds=time.monotonic()-started,native_execution_errors=[],attempt_spec=spec)
        if proposal is not None:record['proposal'] = proposal
        for key,name in b.RESULT_FILES.items():record[key] = (attempt/name).relative_to(owner).as_posix(); record[key+'_sha256'] = r.hash_file(attempt/name)
        b.validate_result(owner,record,expected,config); legacy.write_sealed(committed,record)
        return record
    except BaseException as error:
        journal.close(); r.write_json_new(attempt/'error.json',dict(kind='r2_incomplete_attempt',error_type=type(error).__name__,
            message=str(error),counted_as_completed=False,seconds=time.monotonic()-started)); raise


def result_report(owner,config,records,confirmations,controls,selected):
    seeds = b.role_seeds(config,'bo_confirmation'); candidates = dict(controls, selected=selected)
    rows = {name:legacy.read_episode_csv(legacy.inside(owner,v['episode_csv']),seeds) for name,v in candidates.items()}
    for value in confirmations:rows[f'trial_{value["trial"]}'] = legacy.read_episode_csv(legacy.inside(owner,value['episode_csv']),seeds)
    b.aligned_rows(rows,seeds)
    comparisons = {label:b.paired_statistics(rows['selected'],rows[label],config,'selected_minus_'+label) for label in b.CONTROLS}
    diagnostic = {name:r.read_json(legacy.inside(owner,v['routing_diagnostics'])) for name,v in candidates.items()}
    utilization_contrasts = {}
    for scope in ('ALL','BUY','SELL'):
        def subset(name):
            value = diagnostic[name]
            return value['all_decisions'] if scope == 'ALL' else value['by_native_direction'][scope.lower()]
        selected_group = subset('selected'); reference_group = subset('R1_optimized')
        if not selected_group['decisions'] or not reference_group['decisions']:
            utilization_contrasts[scope] = dict(status='unavailable_empty_subset'); continue
        utilization_contrasts[scope] = dict(
            decision_weight_mean_difference_R2_minus_R1=(np.array(selected_group['weights']['mean'])-reference_group['weights']['mean']).tolist(),
            episode_weight_mean_difference_R2_minus_R1=(np.array(selected_group['episode_mean_weights']['mean'])-reference_group['episode_mean_weights']['mean']).tolist(),
            R2_decisions=selected_group['decisions'],R1_decisions=reference_group['decisions'],expert_order=list(b.EXPERT_ORDER),
            caveat='Descriptive occupancy contrast on paired episode seeds; decisions/paths/completion can differ. Not a utilization success criterion or causal reward mechanism.')
    progression = []
    for index,value in enumerate(records):
        best = legacy.top_candidates(records[:index+1],1)[0]
        progression.append(dict(trial=index,mean_reward=value['summary']['mean_reward'],std_reward=value['summary']['std_reward'],
            best_trial_so_far=best['trial'],best_validation_mean=best['summary']['mean_reward'],duration_seconds=value['duration_seconds']))
    return dict(schema=config['schema'],router_variant=config['router_variant'],mode=config['mode'],selected_trial=selected['trial'],
        config_sha256=r.fingerprint(config),source_sha256=config['source_sha256'],
        selected_evaluation=selected['evaluation'],parameter_spec=config['parameter_spec'],selection_method=b.SELECTION_METHOD,
        validation_progression=progression,validation_summary=records[selected['trial']]['summary'],confirmation_summary=selected['summary'],
        confirmation_candidates=[dict(trial=v['trial'],summary=v['summary'],evaluation=v['evaluation']) for v in confirmations],
        confirmation_controls={k:v['summary'] for k,v in controls.items()},paired_confirmation_comparisons=comparisons,
        routing_diagnostics=diagnostic,utilization_contrasts_R2_minus_R1=utilization_contrasts,
        frozen_identity=config['frozen_identity'],r1_reference=config['r1_reference'],
        frozen_inputs_unchanged=True,normalizer_refitted=False,final_test_run=False,global_seed_history='unverified',limitations=LIMITATIONS)


def markdown_report(report):
    rows = [('selected_R2',report['confirmation_summary'])]+list(report['confirmation_controls'].items())
    table = '\n'.join(f'| {name} | {v["episodes"]} | {v["mean_reward"]:.6f} | {v["std_reward"]:.6f} | '
        f'{v["direction_subsets"]["buy"]["mean_reward"]} | {v["direction_subsets"]["sell"]["mean_reward"]} |' for name,v in rows)
    differences = '\n'.join(f'| R2−{label} / {scope} | {v.get("n",0)} | {v.get("mean_difference")} | {v.get("standard_error")} | '
        f'{v.get("ci95")} | {v.get("win_rate")} / {v.get("loss_rate")} / {v.get("tie_rate")} |' for label,scopes in
        report['paired_confirmation_comparisons'].items() for scope,v in scopes.items())
    weights = '\n'.join(f'| {name} / {scope} | {group.get("decisions")} | {group.get("weights",{}).get("mean")} | '
        f'{group.get("episode_mean_weights",{}).get("mean")} | {group.get("entropy",{}).get("mean")} | '
        f'{group.get("unique_max_fraction")} | {group.get("argmax_tie_fraction")} |' for name,diagnostic in report['routing_diagnostics'].items()
        for scope,group in [('ALL',diagnostic['all_decisions'])]+list(diagnostic['by_native_direction'].items()))
    return f'''# PHASE3 R2 — KẾT QUẢ DO USER-INVOKED RUNNER TẠO

Mode `{report['mode']}`, variant `{report['router_variant']}`, selected BO trial {report['selected_trial']} (zero-based). Native Strategic20, SELL20, natural directions, frozen G280/F140/A260 và Phase1 normalizer. Không final test. Nếu mode là pipeline_check thì đây chỉ là functional smoke, không là research-performance result hoặc optimized scientific checkpoint.

## Confirmation reward

| Policy | N | Mean | Std ddof1 | BUY mean | SELL mean |
| --- | --- | --- | --- | --- | --- |
{table}

## Paired confirmation comparisons

Join bằng exact seed và kiểm tra direction; không so với old confirmation rewards trên seeds khác.

| Comparison/subset | N | Mean Δ | SE | Descriptive CI95 | Win/loss/tie |
| --- | --- | --- | --- | --- | --- |
{differences}

Worst-tail và quantiles đầy đủ trong PHASE3_R2_RESULTS.json. Confirmation đã dùng chọn top-k winner; CI descriptive, không là final-test significance hoặc proof generalization. Mean improvement khác practical relevance; không có predeclared economic effect margin ở đây.

## Routing diagnostics

| Policy/subset | Decisions | Decision-weighted F/G/A | Episode-weighted F/G/A | Mean entropy nats | Unique argmax fractions | Tie fraction |
| --- | --- | --- | --- | --- | --- | --- |
{weights}

Scores/logits/weights/entropy/target histograms và by-time distributions tính từ toàn bộ saved lean decisions.csv, không suy từ mean weights. Ties được báo riêng; neutral F/G/A weights bằng nhau không là F preference. Late-time denominators chỉ gồm episodes chưa hoàn tất.

R2 giảm G weight, tăng F trên BUY hoặc tăng A trên SELL chỉ là utilization observations; **reduced G weight alone không là success**. Objective vẫn là native mean reward của fused actions. Direction chỉ dùng offline. Same-state G action/target disagreement không là counterfactual G reward. Target lots là replica của native allocation, không realized fills.

Numeric R2−R1 weight contrasts theo ALL/BUY/SELL, với cả decision weighting và episode weighting, nằm ở `utilization_contrasts_R2_minus_R1` trong JSON. Không pair từng decision khi trajectories/completion khác nhau.

## Selected parameters và selection

{json.dumps(report['selected_evaluation'],indent=2)}

Selection: {report['selection_method']}. Top-k confirmation candidates và BO progression được lưu riêng trong JSON. Controls không vào GP hoặc winner selection.

## Giới hạn khoa học

{chr(10).join('- '+line for line in report['limitations'])}

Primary G/F/A và optional G/A là experiments riêng, capacities riêng; không gọi cross-arm comparisons là paired nếu chưa có chung seed protocol được phê duyệt. Không tự quy reward change cho việc bỏ E_G: architecture, bounds, BO search/initialization và development distributions đều khác R1.
'''


def publish_once(path,value,sealed=False):
    if Path(path).exists():r.require((legacy.read_sealed(path) if sealed else r.read_json(path)) == value,'Existing final artifact differs: '+str(path))
    elif sealed:legacy.write_sealed(path,value)
    else:r.write_json_new(path,value)


def finish(owner,config,policy,records,confirmations,controls,plan):
    chosen = legacy.choose_confirmation(confirmations); policy.set_parameters(chosen['evaluation']['requested_parameters']); policy.guard(files=True)
    metadata = b.selected_metadata(config,records,chosen,plan)
    payload = dict(metadata=metadata,metadata_sha256=r.fingerprint(metadata),router_state_dict={k:v.detach().cpu().clone() for k,v in policy.router.state_dict().items()})
    checkpoint = owner/'selected_router.pt'
    if checkpoint.exists():
        old = torch.load(checkpoint,map_location='cpu',weights_only=True)
        r.require(set(old) == set(payload) and old['metadata'] == metadata and old['metadata_sha256'] == payload['metadata_sha256']
            and set(old['router_state_dict']) == set(payload['router_state_dict'])
            and all(torch.equal(old['router_state_dict'][k],v) for k,v in payload['router_state_dict'].items()),'Existing R2 selected checkpoint differs.')
    else:r.save_torch_new(checkpoint,payload)
    report = result_report(owner,config,records,confirmations,controls,chosen); publish_once(owner/'PHASE3_R2_RESULTS.json',report,sealed=True)
    markdown = markdown_report(report); mdpath = owner/'PHASE3_R2_RESULTS.md'
    if mdpath.exists():r.require(mdpath.read_text(encoding='utf-8') == markdown,'Existing R2 Markdown report differs.')
    else:r.write_bytes_new(mdpath,markdown.encode('utf-8'))
    done = dict(kind='strategic_r2_phase3_complete',config_sha256=r.fingerprint(config),selected_trial=chosen['trial'],
        selected_checkpoint_sha256=r.hash_file(checkpoint),validation_results=[r.fingerprint(v) for v in records],
        confirmation_results=[r.fingerprint(v) for v in confirmations],control_results={k:r.fingerprint(v) for k,v in controls.items()},
        report_sha256=r.hash_file(owner/'PHASE3_R2_RESULTS.json'),report_markdown_sha256=r.hash_file(mdpath),
        frozen_identity=config['frozen_identity'],r1_reference=config['r1_reference'],final_test_run=False)
    policy.guard(files=True); r.verify_sources(config['source_sha256'])
    publish_once(owner/'complete.json',done,sealed=True)


def verify_resume(owner,config):
    expected = dict(config=config,config_sha256=r.fingerprint(config))
    r.require(legacy.read_sealed(owner/'run_config.json') == expected,'Resume config/source/runtime/checkpoint mismatch. Worker/device/budget changes are rejected.')
    b.source_and_config_check(config); b.verify_manifests(owner,config)
    records = b.read_trials(owner,config); b.validate_snapshots(owner,config,records)
    return records


def run(args):
    if args.inspect_selected:
        policy,metadata = b.load_selected(args.output_dir,args.phase1_dir,args.phase2_dir,args.device)
        r.require(metadata['router_variant'] == args.router_variant,'Selected variant differs; specify --router-variant explicitly.')
        print(json.dumps(dict(selection=metadata,report=legacy.read_sealed(args.output_dir/'PHASE3_R2_RESULTS.json')),indent=2),flush=True)
        policy.guard(files=True); return
    torch.set_num_threads(1)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8'); torch.use_deterministic_algorithms(True)
    owner = args.output_dir.resolve(); parent = (r.ROOT/'regime_market_runs').resolve()
    r.require(owner.parent == parent,'Output must be a direct child of regime_market_runs.')
    r.require(args.resume or not owner.exists(),'Output exists; choose a NEW owner or exact --resume.')
    frozen = b.load_frozen_inputs(args.phase1_dir,args.phase2_dir,args.device); config = build_config(args,frozen)
    if args.resume:verify_resume(owner,config)
    def audit():
        try:return b.seed_preflight(config,owner if args.resume else None)
        except r.training.audit_tools.SeedCollisionError as error:
            print(json.dumps(dict(status='seed_preflight_rejected',ownership_created=False,candidates=error.report['candidates'],
                coverage_gaps=error.report.get('coverage_gaps',[]),global_history='unverified'),indent=2),flush=True); raise
    if args.preflight_only:
        report = audit(); print(json.dumps(dict(status='local_preflight_clean',ownership_created=False,candidates=report['candidates'],
            coverage_gaps=report.get('coverage_gaps',[]),global_history='unverified'),indent=2),flush=True)
        b.guard_frozen(frozen,files=True); return
    # Cooperating R2 owners serialize the audit+claim, so independent arms cannot
    # both pass a stale audit and silently claim identical capacities.
    with b.allocation_lock(parent):
        # Only the new R2 coordination lock is used, never a previous run's lock.
        report = audit()
        if not args.resume:create_owner(owner,config,report)
    with legacy.exclusive_lock(owner):
        records = verify_resume(owner,config); state = b.replay_proposals(records,config); b.optimizer_snapshot(owner,config,records)
        if (owner/'complete.json').exists():
            loaded,_ = b.load_selected(owner,args.phase1_dir,args.phase2_dir,args.device); loaded.guard(files=True)
            print('[Phase3] already complete; no episodes repeated',flush=True); return
        if args.stop_after_trials is not None and len(records) >= args.stop_after_trials:
            print(f'[Phase3] paused with {len(records)} committed trials; confirmation not started',flush=True); return
        policy = b.R2Policy(frozen,args.router_variant)
        pool = r.training.v6.CpuMarketPool(r.ROOT,20,args.workers,backend_module='regimemoe.routing.r1.strategic_router_r1_common',allowed_market='strategic')
        try:
            for index in range(len(records),config['n_trials']):
                proposal = b.propose(records,state,config); ev = proposal['evaluation']; policy.set_parameters(ev['requested_parameters'])
                previous = r.fingerprint(records[-1]) if records else r.fingerprint(config)
                value = evaluate_once(owner,config,policy,pool,owner/'trials'/f'trial_{index:04d}',
                    dict(kind='r2_bo_validation_result',role='bo_validation',trial=index),ev,proposal,previous)
                records.append(value); state = proposal['bo_rng_after']; b.optimizer_snapshot(owner,config,records)
                print(f'[R2 BO] {index+1}/{config["n_trials"]}: mean={value["summary"]["mean_reward"]:.6f}',flush=True)
                if args.stop_after_trials is not None and len(records) >= args.stop_after_trials:
                    print('[Phase3] explicit trial stop; resume without stop flag for confirmation',flush=True); return
            plan = b.confirmation_plan(owner,config,records); publish_once(owner/'confirmation_plan.json',plan,sealed=True)
            controls = {}
            for label in b.CONTROLS:
                if label == 'G':acting = b.GeneralistControl(frozen)
                elif label == 'R1_optimized':acting = b.FrozenR1Control(frozen)
                else:policy.set_parameters(b.parameter_spec(args.router_variant)['neutral']); acting = policy
                controls[label] = evaluate_once(owner,config,acting,pool,owner/'controls'/label,
                    dict(kind='r2_confirmation_control',role='bo_confirmation',control=label),b.evaluation(label,config))
            confirmations = []
            for rank,trial in enumerate(plan['trials']):
                ev = records[trial]['evaluation']; policy.set_parameters(ev['requested_parameters'])
                confirmations.append(evaluate_once(owner,config,policy,pool,owner/'confirmation'/f'rank_{rank:02d}',
                    dict(kind='r2_confirmation_result',role='bo_confirmation',rank=rank,trial=trial),ev))
            finish(owner,config,policy,records,confirmations,controls,plan)
            print('[Phase3] BO + confirmation committed; final-test reservation NOT executed',flush=True)
        finally:pool.close(); policy.guard(files=True)


if __name__ == '__main__':run(parse_args())
