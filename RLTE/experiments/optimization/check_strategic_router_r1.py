"""Phase1 only: training-side frozen-G calibration and default R1-Total checks.

No BO, parameter search, expert training or final benchmark entry point exists.
"""
from __future__ import annotations
import argparse
import importlib.util
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from regimemoe.routing.r1 import strategic_router_r1_common as r

DEFAULT_OUTPUT=r.ROOT/'regime_market_runs/strategic20_R1_total_phase1'


def pool(workers):
    return r.training.v6.CpuMarketPool(r.ROOT,20,workers,
        backend_module='regimemoe.routing.r1.strategic_router_r1_common',allowed_market='strategic')


def configuration(args,blocks):
    runtime=r.backend()[0].runtime_metadata()
    return dict(schema=r.SCHEMA_ID,phase='phase1_calibration_integration_verification',
        market=r.MARKET,policy_pin=r.PINS['generalist'],deterministic=True,episodes=args.calibration_episodes,
        selection='all_predeclared_natural_episodes',direction_filter=None,reward_filter=None,
        source_population='New frozen-selected-G training-side calibration; not original G400 moments.',
        seed_blocks=blocks,device=args.device,workers=args.workers,batch_episodes=64,
        signs=[1.,1.,1.],std_floor=r.STD_FLOOR,ddof=0,
        source_sha256=r.source_identity(),git_commit=runtime['git_commit'],versions=runtime['versions'],
        no_expert_updates=True,no_BO=True,no_final_benchmark=True,global_history='unverified')


def prepare(args):
    output=args.output_dir.resolve();blocks=r.seed_blocks(args.calibration_seed_start,args.verification_seed_start)
    config=configuration(args,blocks)
    if (output/'calibration_config.json').exists():
        r.require(args.resume,'Existing configured output requires explicit --resume.')
        r.require(r.read_json(output/'calibration_config.json')==config,'Resume source/config mismatch.')
    elif output.exists():
        r.require((output/'verification/immutable_before.json').is_file()
            and set(p.name for p in output.iterdir())=={'verification'},'Output exists and is not a fresh pre-inventoried Phase1 owner.')
    # Before allocating any calibration/verification seeds or collecting episodes.
    print('[preflight] auditing both complete seed capacities; global history remains unverified',flush=True)
    audit=r.seed_preflight(blocks,owner=output)
    if not output.exists():
        # CLI users get a pre-write inventory, too; existing experiment ownership
        # is never inferred from a directory name.
        before=[]
        for p in sorted(r.ROOT.rglob('*')):
            if p.is_file() and '.git' not in p.parts:before.append(dict(path=p.relative_to(r.ROOT).as_posix(),sha256=r.hash_file(p)))
        output.mkdir(parents=True,exist_ok=False)
        r.write_json_new(output/'verification/immutable_before.json',dict(audit_schema='r1_total_immutable_before',files=before))
    if not (output/'calibration_config.json').exists():
        r.write_json_new(output/'seed_provenance.json',audit)
        r.write_json_new(output/'calibration_config.json',config)
        r.write_json_new(output/'r1_signal_schema.json',r.signal_schema())
        r.write_json_new(output/'seed_reservations.json',dict(owner=str(output),schema=r.SCHEMA_ID,
            seed_plan=blocks,roles=dict(training_side_calibration='training-side, no reward/label filtering',
                functional_verification='Private functional replays only; never calibration/BO/test'),global_history='unverified'))
        r.write_json_new(output/'calibration_seed_manifest.json',dict(schema=r.SCHEMA_ID,role='training_side_calibration',
            owner=str(output),selection='all_predeclared_natural_episodes',seed_start=blocks['training_side_calibration']['start'],
            capacity=blocks['training_side_calibration']['capacity'],episodes=config['episodes'],
            seeds=list(range(args.calibration_seed_start,args.calibration_seed_start+config['episodes'])),
            global_history='unverified',no_audit_validation_or_test_reuse=True))
        r.write_json_new(output/'verification_seed_manifest.json',dict(schema=r.SCHEMA_ID,role='functional_verification',
            seed_block=blocks['functional_verification'],offsets=dict(native_parity=list(range(4)),worker_equivalence=list(range(16,20)),
                g_smoke=list(range(128,136)),r1_default_smoke=list(range(512,528)),cuda_smoke=[800,801]),
            intentional_replays='Baseline/instrumented parity and worker/replay checks reuse private seeds by design.',
            separate_from_calibration=True,global_history='unverified'))
    return output,config


def run_tests(output,inputs,verification_start,calibration=None):
    spec=importlib.util.spec_from_file_location('test_strategic_router_r1',r.ROOT/'tests/test_strategic_router_r1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    attempts=output/'verification/test_attempts';attempts.mkdir(exist_ok=True)
    attempt=attempts/f'{len(list(attempts.iterdir()))+1:03d}'
    attempt.mkdir(exist_ok=False)
    return module.run_tests(inputs,attempt,verification_start,calibration)


def g_smoke(output,inputs,config):
    destination=output/'verification/g_smoke.json'
    if destination.exists():
        record=r.read_json(destination);r.require(record['passed'],'Previous frozen-G smoke failed.');return record
    seeds=[config['seed_blocks']['functional_verification']['start']+i for i in range(128,136)]
    p=pool(min(2,config['workers']));start=time.monotonic()
    try:arrays,episodes,_=r.collect_jobs(p,inputs,seeds)
    finally:p.close()
    stats=r.StreamingMoments();stats.update(arrays['signals'])
    np.testing.assert_allclose(stats.mean,arrays['signals'].astype(np.float64).mean(0),rtol=1e-12,atol=1e-12)
    record=dict(passed=True,purpose='Functional frozen-G smoke only; these statistics are never used for R1.',
        seeds=seeds,episodes=len(episodes),valid_decisions=len(arrays['signals']),seconds=time.monotonic()-start,
        completion_times=[e['completion_time'] for e in episodes],all_inventory_zero=True)
    r.write_json_new(destination,record);return record


def save_arrays(path,arrays):
    data=io.BytesIO();np.savez_compressed(data,**arrays);r.write_bytes_new(path,data.getvalue())


def calibrate(output,inputs,config):
    if (output/'calibration_complete.json').exists():
        r.load_normalizer(output,inputs);return
    start=time.monotonic();manifest=r.read_json(output/'calibration_seed_manifest.json')
    moments=r.StreamingMoments();records=[];episode_rows=[];all_raw=[]
    directory=output/'calibration_batches';directory.mkdir(exist_ok=True)
    p=pool(config['workers'])
    try:
        for index,first in enumerate(range(0,config['episodes'],config['batch_episodes'])):
            seeds=manifest['seeds'][first:first+config['batch_episodes']]
            npz=directory/f'{index:04d}.npz';metadata=directory/f'{index:04d}.json'
            if metadata.exists():
                meta=r.read_json(metadata)
                r.require(meta['config_sha256']==r.fingerprint(config) and meta['seeds']==seeds
                    and meta['data_sha256']==r.hash_file(npz),'Calibration batch/resume provenance mismatch.')
                with np.load(npz,allow_pickle=False) as data:arrays={k:data[k].copy() for k in data.files}
                clean=meta['episodes']
            else:
                r.require(not npz.exists(),'Incomplete uncommitted batch; preserve it and use a fresh output, never overwrite.')
                arrays,episodes,_=r.collect_jobs(p,inputs,seeds)
                # Reward and latent direction never enter moments/selection/artifact.
                clean=[{k:e[k] for k in ('seed','steps','completion_time','remaining_inventory')} for e in episodes]
                save_arrays(npz,arrays)
                meta=dict(config_sha256=r.fingerprint(config),seeds=seeds,episodes=clean,data_sha256=r.hash_file(npz))
                r.write_json_new(metadata,meta)
            r.require([e['seed'] for e in clean]==seeds and all(e['remaining_inventory']==0 for e in clean),'Episode selection/incomplete batch.')
            r.require(set(arrays)=={'observations','signals','seeds','times','inventory'},'Wrong calibration arrays.')
            r.require(np.array_equal(arrays['signals'],r.extract_r1_total(arrays['observations'])),'Saved observations/signals differ.')
            r.require(len(arrays['signals'])==sum(e['steps'] for e in clean),'Wrong valid decision count.')
            r.require(set(arrays['seeds'])==set(seeds) and (arrays['inventory']>0).all(),'Wrong calibration population or terminal padding.')
            moments.update(arrays['signals']);all_raw.append(arrays['signals'].astype(np.float64));episode_rows.extend(clean)
            records.extend([dict(path=npz.relative_to(output).as_posix(),sha256=r.hash_file(npz)),
                            dict(path=metadata.relative_to(output).as_posix(),sha256=r.hash_file(metadata))])
            print(f'[calibration] frozen G: {len(episode_rows)}/{config["episodes"]} episodes; {moments.count} valid decisions',flush=True)
    finally:p.close()
    raw=np.concatenate(all_raw);direct_mean=raw.mean(0);direct_std=raw.std(0,ddof=0)
    np.testing.assert_allclose(moments.mean,direct_mean,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.sqrt(moments.m2/moments.count),direct_std,rtol=1e-12,atol=1e-12)
    r.require([e['seed'] for e in episode_rows]==manifest['seeds'],'Calibration omitted/duplicated episodes.')
    stats=dict(moments.statistics(),episodes=len(episode_rows),population=config['source_population'],
        deterministic=True,mean_absolute_streaming_numpy_error=float(np.max(np.abs(moments.mean-direct_mean))),
        std_absolute_streaming_numpy_error=float(np.max(np.abs(np.sqrt(moments.m2/moments.count)-direct_std))),
        episodes_completed_before_150=sum(e['completion_time']<150 for e in episode_rows),seconds_this_invocation=time.monotonic()-start)
    r.write_json_new(output/'calibration_statistics.json',stats)
    r.write_json_new(output/'calibration_data_manifest.json',dict(schema=r.SCHEMA_ID,role='training_side_calibration',
        episodes=episode_rows,batch_files=records,normalization_input_columns=list(r.FEATURE_NAMES),
        direction_and_reward_not_recorded_or_used_for_fitting=True))
    payload=r.calibration_record(output,inputs,config,manifest,stats)
    r.save_torch_new(output/'r1_normalizer.pt',payload)
    files=['calibration_config.json','calibration_seed_manifest.json','calibration_statistics.json','calibration_data_manifest.json',
        'r1_normalizer.pt','r1_signal_schema.json','seed_provenance.json']
    files.extend(item['path'] for item in records)
    r.write_json_new(output/'calibration_complete.json',dict(kind='r1_total_calibration_complete',schema=r.SCHEMA_ID,
        config_sha256=r.fingerprint(config),artifact_sha256={name:r.hash_file(output/name) for name in files},
        normalizer_sha256=r.hash_file(output/'r1_normalizer.pt'),immutable=True))
    r.load_normalizer(output,inputs)


def smoke(output,inputs,config):
    normal,_=r.load_normalizer(output,inputs)
    if not (output/'r1_router_initial.pt').exists():
        r.save_torch_new(output/'r1_router_initial.pt',r.router_record(output,inputs,normal))
    policy,record=r.load_router(output,inputs)
    destination=output/'smoke_rollouts.json'
    if destination.exists():
        return r.read_json(destination)
    seeds=[config['seed_blocks']['functional_verification']['start']+i for i in range(512,528)]
    p=pool(config['workers']);start=time.monotonic()
    try:arrays,episodes,traces=r.collect_jobs(p,inputs,seeds,policy,True)
    finally:p.close()
    r.require({e['native_direction_for_diagnostics_only'] for e in episodes}=={'buy','sell'},'Functional sample did not demonstrate both natural directions.')
    policy.guard()
    save_arrays(output/'smoke_observations.npz',arrays)
    result=dict(passed=True,purpose='Default-parameter functional smoke, not optimized or final performance evaluation.',
        router_parameters=record['parameters'],seeds=seeds,episodes=episodes,decision_traces=traces,
        valid_decisions=len(arrays['signals']),seconds=time.monotonic()-start,all_inventory_zero=True)
    r.write_json_new(destination,result)
    return result


def finalize(output,inputs,config,test_result,smoke_result):
    r.guard_experts(inputs)
    normal,calibration=r.load_normalizer(output,inputs);policy,router=r.load_router(output,inputs)
    stats=calibration['statistics'];policy.guard()
    inventory=r.read_json(output/'verification/immutable_before.json');changed=[]
    for row in inventory['files']:
        p=r.ROOT/row['path']
        if not p.is_file() or r.hash_file(p)!=row['sha256']:changed.append(row['path'])
    integrity=dict(passed=not changed,protected_files=len(inventory['files']),changed=changed,
        experts_before={name:pin['state_sha256'] for name,pin in r.PINS.items()},
        experts_after={name:r.state_hash(model) for name,model in inputs.experts.items()},
        checkpoint_files_before={name:pin['file_sha256'] for name,pin in r.PINS.items()},
        checkpoint_files_after={name:r.hash_file(r.ROOT/pin['path']) for name,pin in r.PINS.items()},
        all_eval=True,all_requires_grad_false=True,normalizer_state_sha256=r.state_hash(normal),router_default_only=True)
    r.write_json_new(output/'expert_integrity.json',integrity)
    r.require(not changed,'Protected original files changed; Phase2 NO-GO.')
    zero=torch.zeros((1,3),dtype=torch.float32,device=inputs.device)
    zero_c_z=float(normal(zero)[0,2])
    seeds=r.read_json(output/'seed_provenance.json')
    rows='\n'.join(f'| {name} | {stats["mean"][i]:.9f} | {stats["population_std"][i]:.9f} | {stats["effective_std"][i]:.9f} |'
                   for i,name in enumerate(r.FEATURE_NAMES))
    smoke_rows='\n'.join(f'| {e["seed"]} | {e["native_direction_for_diagnostics_only"]} | {e["reward"]:.4f} | {e["passive_fill_share"]:.3f} | {e["completion_time"]:.3f} | 0 |'
                         for e in smoke_result['episodes'])
    risk_resolutions=[
        ('R01','Resolved by approved Total MOF; no external feed, attribution or subtraction.'),
        ('R02','New1024-episode frozen-selected-G training-side calibration; old moments never reused.'),
        ('R03','Versioned semantic schema and strict normalizer/Router loader; R0 rejected.'),
        ('R04','Dedicated Strategic backend/runner; Flow BO/evaluator not imported.'),
        ('R05','Own orders intentionally retained; Total MOF and prices remain endogenous.'),
        ('R06','Returned obs only, native bisect_left semantics; no fallback window reconstruction.'),
        ('R07','C=obs3*10 reset reference; info[drift] never a feature.'),
        ('R08','All valid decisions; early completions counted without padding.'),
        ('R09','Raw C0=0 tested; standardized C0 can differ from0.'),
        ('R10','No feature selection or claims about independent information; later controlled ablation needed.'),
        ('R11','Unchanged symbolic equations; eG remains heuristic evidence, z sign relative to calibration mean.'),
        ('R12','No reward-based parameter/checkpoint selection; smoke is functional only.'),
        ('R13','Full new capacities audited; existing reservations preserved, global history unverified.'),
        ('R14','No extra observations/RNG; native adapter/instrumentation trajectory parity tested.'),
        ('R15','Code equations verified numerically; paper/Logic-Q source not independently available locally.')]
    r.write_json_new(output/'audit_risk_resolutions.json',dict(schema=r.SCHEMA_ID,findings=[dict(id=k,resolution=v) for k,v in risk_resolutions]))
    report=f'''# R1-TOTAL STRATEGIC20 — PHASE1

## Executive summary

**GO kỹ thuật để chuẩn bị Phase2 sau khi review; không phải BO success hoặc bằng chứng reward cải thiện.** Đã calibration {stats['episodes']} episodes tự nhiên bằng frozen selected G, ghép F/G/A và hoàn tất16episodes smoke với Router defaults. Không retrain/fine-tune experts, không BO, không finalbenchmark.

## Specification và source

Schema `{r.SCHEMA_ID}`, input `[obs63,obs66*10,obs3*10]` = Total MOF / native short drift / cumulative price change. Total MOF **bao gồm own market orders**; không external subtraction. Short drift giữ bisect_left/window nguyên bản; C dùng reference_mid_price tại reset sau warm-up, không info[drift]. Actor vẫn nhận67obs; symbolic Router native có9buffers defaults {r.DEFAULT_PARAMETERS}, thứ tựF/G/A và native convex action fusion/lot rounding không đổi.

Source: `simulation/agents.py:1063–1073,1173–1180,1198–1231`; `rl_files/MOE.py:111–228`. Commit `{config['git_commit']}`, versions/source hashes và exact settings trong calibration_config.json. G trained400 selected280; F trained300 selected140; A trained300 selected260. File/state hashes pin theo R1 preflight và được strict-verify trước/sau.

## Audit blockers và cách xử lý

'''+'\n'.join(f'- **{k}:** {v}' for k,v in risk_resolutions)+f'''

## Calibration protocol

Reservation **training_side_calibration** riêng, start{config['seed_blocks']['training_side_calibration']['start']}, capacity10000; lấy1024seeds liên tiếp trong manifest đã khai báo, không BUY/SELL hoặc reward filtering. Natural Strategic20, SELL20, T150, delta15, dropNone, frozen selected G deterministic, không optimizer. Đây là population calibration mới, **không tái tạo original G400 moments**.

{stats['episodes']} complete episodes; **{stats['count']} valid decisions**, {stats['episodes_completed_before_150']}episodes kết thúc trước150. Không terminal padding. Streaming float64 parallel-Welford, population std ddof0, signs[1,1,1], floor1e-6; native normalizer buffers float32. Mean/std streaming–direct NumPy sai số tối đa {stats['mean_absolute_streaming_numpy_error']:.3g}/{stats['std_absolute_streaming_numpy_error']:.3g}.

| Feature | Mean | Population std | Effective std |
|---|---:|---:|---:|
{rows}

RawC0=0 nhưng zC0={zero_c_z:.9f}; không ép standardized reset neutral về0. R1 normalizer được đóng băng sau calibration. Raw native observations/signals/time/inventory/seed lưu NPZ theo batch, không chứa reward hoặc native direction để fitting. Runtime calibration lần gọi này {stats['seconds_this_invocation']:.2f}s; batch resume chỉ nhận identical config/source/manifest/hash.

## Seed provenance

Calibration và functional capacities disjoint, không local collision qua artifact/config/reservation/manifest/reward evidence. Functional start{config['seed_blocks']['functional_verification']['start']}, capacity10000; offsets trong verification_seed_manifest.json. Baseline/instrumented và replay chủ ý dùng lại functional seeds, không là independent test. Không dùng350M/360M Strategic audit,370M preflight,280M/290M specialist tests,300M BO hoặc310M reservation.

Global_history vẫn **unverified**, {len(seeds['coverage_gaps'])}coverage gaps; không khẳng định global unseen/confirmatory. Calibration fit không dùng diagnostic/BO/validation/test data.

## Implementation files

- `strategic_router_r1_signals.py`: observation-only vectorized adapter và streaming moments.
- `strategic_router_r1_common.py`: native Strategic backend, pinned experts, unchanged RegimeMoE assembly và strict schema/provenance loaders.
- `check_strategic_router_r1.py`: seed preflight, tests, frozen-G calibration và default-only execution smoke; không có BO entry point.
- `tests/test_strategic_router_r1.py`: numerical, schema-negative, native parity, slot isolation và R0 regression tests.

Không sửa trainer, MOE.py, simulator, reward hoặc file experiment có trước.

## Tests và smoke

Final test status: **{test_result['passed']}**, tests_run={test_result['tests_run']}, failures={len(test_result['failures'])}. Logs/versioned attempts trong verification/test_attempts; nếu có lỗi trước đó, mọi log thất bại vẫn giữ nguyên. Tests kiểm tra correct indices/units/order; no future/RNG/extra observations; native Total MOF; population moments; early completion; strict checkpoint rejection; equations/simplex/integer lots; deterministic replay/worker slot isolation; R0 behavior.

Frozen-G precalibration smoke dùng8functional episodes, stats **không dùng fitting**. Production R1 loader đọc calibration artifact đã seal, default Router thực thi16natural episodes, cảBUY/SELL xuất hiện. Smoke runtime {smoke_result['seconds']:.2f}s, {smoke_result['valid_decisions']}valid decisions. Actual native simulator reward của fused actions; không xấp xỉ weighted expert rewards. Native direction chỉ là diagnostic label sau episode, không input của policy.

| Seed | Offline native direction | Native reward | Passive fill share | Completion time | Remaining |
|---|---|---:|---:|---:|---:|
{smoke_rows}

Đây là functional results, không expected-performance benchmark, không dùng để chọn tham số.

## Integrity và R0 compatibility

**{len(inventory['files'])}pre-existing files** giữ nguyên SHA-256; changed={changed}. Expert weights/buffers/file hashes trước/sau ghi trong expert_integrity.json. Normalizer/Router state hashes được guard trong inference và cuối stage. Không optimizer hoặc gradient updates. Old R0 extractor/formula/checkpoint files nguyên vẹn; regression tests so numerical formula và original normalizer/R0 inference, không diễn giải old3signals thành R1.

R1 initial artifact có status default_unoptimized_phase1, bo_optimized=False, final_selected=False, final_evaluated=False. Strict loader reject R0 schema, wrong order/units/market/architecture, old normalizer, bad expert hashes, missing provenance và nondefault/malformed parameters. Không gọi RegimeMoE.save/load format2 để giả R1 là R0.

## Remaining limitations và Phase2

Total MOF/price features có self-impact/endogenous feedback; không gọi là external. Calibration population chỉ một frozen-G policy/training seed; actual MoE rollout distribution có thể khác. z>0 là trên calibration mean, không phải luôn raw BUY-positive. Correlated price features và eG heuristic chưa được cải tiến; chưa có kết luận về reward hoặc optimal expert selection. Paper/Logic-Q chưa đối chiếu độc lập ngoài executable equations. CPU native tests/smoke là readiness evidence, không thay thế future validation và final test.

**GO cho Phase2 planning sau review kỹ thuật, không tự động thực thi.** Phase2 phải dùng Strategic-only validation/BO với budgets và reservations mới, đóng băng normalizer hiện tại, không dùng smoke/calibration rewards chọn Router và không dùng final test để tune. Phase1 kết thúc tại default Router functional verification.
'''
    r.write_bytes_new(output/'R1_TOTAL_PHASE1_REPORT.md',report.encode('utf-8'))
    verification=dict(schema=r.SCHEMA_ID,passed=True,phase2_technical_verdict='GO_FOR_REVIEW',
        tests=test_result,calibration_episodes=stats['episodes'],calibration_valid_decisions=stats['count'],
        smoke_episodes=len(smoke_result['episodes']),experts_unchanged=True,old_files_unchanged=True,
        protected_files=len(inventory['files']),no_BO=True,no_final_benchmark=True,
        no_expert_training=True,global_history='unverified',
        artifact_sha256={p.relative_to(output).as_posix():r.hash_file(p) for p in sorted(output.rglob('*')) if p.is_file()})
    r.write_json_new(output/'verification_results.json',verification)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--calibration-episodes',type=int,default=1024)
    p.add_argument('--calibration-seed-start',type=int,default=380000000)
    p.add_argument('--verification-seed-start',type=int,default=390000000)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    r.require(1<=args.workers<=8,'Use1..8 workers; never128subprocesses for this phase.')
    r.require(args.calibration_episodes==1024,'Phase1 research protocol is fixed at1024episodes; smaller checks use private smoke only.')
    r.require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable.')
    torch.set_num_threads(1)
    output,config=prepare(args)
    r.require(not (output/'verification_results.json').exists(),'Phase1 already complete; no overwrite or automatic rerun.')
    inputs=r.load_experts(args.device)
    result=run_tests(output,inputs,config['seed_blocks']['functional_verification']['start'])
    r.require(result['passed'],'Mandatory functional tests failed; calibration forbidden.')
    g_smoke(output,inputs,config)
    calibrate(output,inputs,config)
    smoke_result=smoke(output,inputs,config)
    post=run_tests(output,inputs,config['seed_blocks']['functional_verification']['start'],output)
    r.require(post['passed'],'Post-calibration artifact verification failed; no Phase2 GO.')
    final=dict(passed=result['passed'] and post['passed'],tests_run=result['tests_run']+post['tests_run'],
        failures=result['failures']+post['failures'],stages=[result,post])
    finalize(output,inputs,config,final,smoke_result)
    print('[Phase1 complete] default R1-Total functional verification only; no BO or final benchmark',flush=True)


if __name__=='__main__':main()
