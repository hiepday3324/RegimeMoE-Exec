"""Assemble the Vietnamese feasibility report from sealed diagnostic evidence."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import time

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def table(name):
    with (OUT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def csv_new(name,rows):
    with (OUT/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def f(x,n=3):return f'{float(x):.{n}f}' if x not in ('',None) else 'N/A'
def md(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])


def execute():
    start=time.monotonic()
    config=read('experiment_config.json');cal=read('checkpoint_and_calibration_metadata.json')
    collection=read('collection_complete.json');analysis=read('analysis_metadata.json')
    tests=read('verification/tests_v2/native_test_results.json');parity=read('verification/tests_v2/native_parity.json')
    contract=read('verification/router_contract_tests.json');seeds=read('verification/tests_v2/seed_preflight.json')
    comparison=table('signal_comparison.csv');corr=table('signal_correlation.csv')
    ep=table('episode_metrics.csv');dec=table('decision_metrics.csv')
    conditional=table('conditional_discrimination.csv');incremental=table('incremental_discrimination.csv')
    interaction=table('policy_interaction_comparison.csv');availability=table('decision_availability.csv')
    persistence=table('pressure_persistence.csv')
    policies=['inactive','G','F_best','A_best','TWAP']
    assert tests['passed'] and parity['passed'] and contract['passed'] and collection['passed'] and analysis['passed']
    assert len(ep)==160 and len(dec)==1377
    # Additional offline verification: exact seed pairing, reset equality and no
    # implicit terminal/late-time padding. No additional simulator trajectories.
    expected=set(range(370000000,370000032));checks=[]
    for policy in policies:
        group=[r for r in ep if r['policy']==policy]
        assert {int(r['seed']) for r in group}==expected and len(group)==32
        assert all(float(r['terminal_inventory'])==0 for r in group)
    checks.append('Exact 32 episode seed pairing across all five policies; all complete.')
    for seed in expected:
        rows=[r for r in dec if int(r['seed'])==seed and float(r['time'])==0]
        assert len(rows)==5
        for key in ['external_mof','short_drift','cumulative_change','total_mof','mid','reset_mid']:
            assert len({r[key] for r in rows})==1,key
        assert all(float(r['cumulative_change'])==0 for r in rows)
    checks.append('Reset signals identical across policies; cumulative exactly zero for all 160 episodes.')
    assert all(float(r['time'])<150 and float(r['inventory'])>0 for r in dec)
    assert all(float(r['external_reconstruction_error'])==0 for r in dec)
    assert all(float(r['native_short_reference_time'])<=float(r['time']) for r in dec)
    checks.append('No terminal decisions, future reference timestamps or external reconstruction errors.')
    model_provenance=read('verification/diagnostic_classifier_provenance.json')
    for model in model_provenance['models']:
        assert set(model['development_seeds']).isdisjoint(model['assessment_seeds'])
        assert len(model['development_seeds'])==16 and len(model['assessment_seeds'])==16
    checks.append('All diagnostic classifiers have disjoint predeclared development/assessment seed clusters.')
    rows=[r for r in comparison if r['scope']=='t=0' and r['signal']=='cumulative_change']
    assert len(rows)==5 and all(float(r['auc'])==.5 and float(r['zero_fraction'])==1 for r in rows)
    checks.append('Cumulative t0 AUC=0.5 and zero fraction=1 in every policy.')
    baseline=read('verification/immutable_before.json');changes=[]
    for record in baseline['files']:
        path=ROOT/record['path']
        if not path.is_file() or sha(path)!=record['sha256']:changes.append(record['path'])
    write('verification/immutable_after.json',dict(passed=not changes,protected_files=len(baseline['files']),changed=changes,seconds=time.monotonic()-start))
    assert not changes,'Protected files changed: '+str(changes)

    definitions=[
      dict(signal='External MOF requested',formula='(Btotal_requested-Bown_requested - (Stotal_requested-Sown_requested))/(Btotal_requested+Stotal_requested-Bown_requested-Sown_requested); 0 if denominator=0',
           native_source='simulation/agents.py:1173-1180 RLAgent.get_observation; limit_order_book/limit_order_book.py:206-290 LimitOrderBook._logging',
           observation_index='Not available as a native observation feature; total MOF is index63 / -4',units='dimensionless; volumes in lots',window='Native inclusive [t-15,t], processed event prefix only',
           requirements='Anonymous per-side absolute requested market volumes plus own rounded submitted market orders; diagnostic IDs only as validation oracle',
           causality='Causal inside simulator with event-prefix access; no direction/terminal price needed',deployment='BLOCKED without an explicitly available requested-volume feed; ratio-only observation insufficient'),
      dict(signal='External MOF executed alternative',formula='(Btrade-Bown_aggressor_fills - Strade+Sown_aggressor_fills)/(Btrade+Strade-Bown_aggressor_fills-Sown_aggressor_fills); 0 if denominator=0',
           native_source='limit_order_book/limit_order_book.py:308-337 process_order confirmations; diagnostics only, not native MOF feature',
           observation_index='Not in native observation',units='dimensionless; executed lots',window='Same causal processed prefix; live tape sequencing must be specified',
           requirements='Aggressor-signed executed trade tape and own matched aggressor fills; own passive fills are NOT subtracted',
           causality='Causal if those market/own data feeds exist',deployment='Feasible alternative but distinct feature semantics; needs separate calibration and feed assumptions'),
      dict(signal='Native short-term drift',formula='mid(last processed log) - mid(bisect_left(native timestamps,t-15))',
           native_source='simulation/agents.py:1198-1203 RLAgent.get_observation; rl_files/MOE.py:301-315 extract_router_signals',
           observation_index='66 / -1; multiply observation by10',units='native price units; 1 tick quote spacing, mid may move by0.5',window='Nominal15 native time units; first logged event >= t-15, not necessarily prior decision snapshot',
           requirements='Returned observation only',causality='All source log entries already processed; t0 includes warm-up',deployment='Causal; retain native semantics and units'),
      dict(signal='Cumulative price change',formula='current mid - fixed execution-agent reference_mid_price at reset',
           native_source='simulation/agents.py:1063-1073,1209 RLAgent.get_observation',
           observation_index='3; multiply observation by10',units='native price units',window='From t0 after native warm-up to current decision',
           requirements='Returned observation only; no future or terminal price',causality='Reference fixed at reset; exactly0 at t0',deployment='Causal and already observed by experts; do not substitute info[drift]'),
    ]
    csv_new('signal_definition_audit.csv',definitions)
    observability=[
      dict(input='Native total MOF',in_observation='yes index63',simulator_causal='yes',external_agent_ids='not needed',own_history='included, not removed',realistic_feed='Requested total not normally public; native simulator feature',status='NONE for existing native semantics; not External MOF'),
      dict(input='External requested MOF by sender oracle',in_observation='no',simulator_causal='yes',external_agent_ids='privileged',own_history='exclude RL sender for diagnostic oracle',realistic_feed='No deployment evidence for other sender IDs or unfilled requested volumes',status='BLOCKER for deployment as-is'),
      dict(input='External requested MOF by subtraction',in_observation='no; ratio insufficient',simulator_causal='yes; exact equality with oracle on1377 decisions',external_agent_ids='not needed by reconstruct()',own_history='causally known rounded own market submissions',realistic_feed='Requires absolute requested flow feed; current worker does not export it',status='BLOCKER: define data contract before implementation'),
      dict(input='External executed MOF',in_observation='no',simulator_causal='yes',external_agent_ids='not needed with signed tape + own fill receipts',own_history='own aggressor fills only',realistic_feed='Plausible with aggressor-side identification; feed assumptions must be explicit',status='MAJOR: alternative definition, not a silent replacement'),
      dict(input='Native short drift',in_observation='yes index66 *10',simulator_causal='yes',external_agent_ids='not needed',own_history='not required; price may reflect own impact',realistic_feed='Causal observed prices; native window needs replication',status='NONE for extraction; MAJOR for semantics portability'),
      dict(input='Cumulative change',in_observation='yes index3 *10',simulator_causal='yes',external_agent_ids='not needed',own_history='not required; price may reflect own impact',realistic_feed='Current price plus fixed reset reference',status='NONE for extraction; no information at t0'),
      dict(input='Strategic native direction',in_observation='no',simulator_causal='known privately at reset',external_agent_ids='privileged label',own_history='irrelevant',realistic_feed='Not a deployable input',status='BLOCKER if ever used as Router feature; used only as offline label here'),
    ]
    csv_new('observability_matrix.csv',observability)
    risks=[
      ('R01','BLOCKER','External requested volume feed','Native observation supplies a ratio, not absolute total volume; sender IDs and unfilled requests are simulator-private.','simulation/agents.py:1174-1180; limit_order_book/limit_order_book.py:230-236,285-290','Declare simulation-only request feed, or approve an executed-flow variant; never substitute total MOF.'),
      ('R02','BLOCKER','Missing R1 normalization provenance','G stores only3 old marginal means/M2; raw training states/order paths are absent.','train_regime_moe_market_v6.py:1229-1232,1265-1273; checkpoint_and_calibration_metadata.json','Approve a training-owned frozen-G calibration/replay protocol; no diagnostic/validation/test fitting.'),
      ('R03','MAJOR','Checkpoint feature identity','RegimeMoE.load checks format/order/tensor shapes but ignores saved signal_names; save hardcodes old SIGNAL_NAMES.','rl_files/MOE.py:22,230-256','New versioned signal schema and strict loader in separate R1 artifacts; reject old normalizer/schema.'),
      ('R04','BLOCKER','Flow-only BO/evaluation pipeline','Existing separate optimizer settings, input loader and selected-checkpoint kind are Flow-specific.','optimize_regime_moe_router.py:47-76,140-155; evaluate_regime_moe_router.py:19-43','New Strategic R1 orchestration using frozen Strategic experts; no changes to old Flow pipeline.'),
      ('R05','MAJOR','Own-order contamination and endogenous external flow','Total minus external differs at11.7% G,10.6% F,15.8% A decisions; external can still respond to own LOB impact.','policy_interaction_comparison.csv; simulation/agents.py:209-293','Causal own-history subtraction plus requested/executed parity; avoid interpreting external as exogenous.'),
      ('R06','MAJOR','Native window and fallback inconsistency','Native short drift uses bisect_left; extractor fallback uses bisect_right-1. Inclusive windows can repeat boundary events.','simulation/agents.py:1174-1175,1200; rl_files/MOE.py:311-333','Pin drop_feature=None, reuse returned observation; explicit prefix/window protocol and boundary tests.'),
      ('R07','MAJOR','Price reference mismatch','obs[3] resets after warm-up; info[drift] references InitialAgent fixed mid before warm-up.','simulation/agents.py:1063-1073; simulation/market_gym.py:269-274','Use obs[3]*10, never info[drift] as cumulative R1 input.'),
      ('R08','MAJOR','Active-policy shift and survivor sampling','1377 rather than1600 decisions; at135 F/A have no remaining SELL episodes.','decision_availability.csv; collection_complete.json','Report per-time denominators; no terminal padding; evaluate fused policy later using frozen validation protocol.'),
      ('R09','MINOR','Cumulative feature at reset','C0=0 and AUC0.5 in all policies; standardization may shift that physical zero.','signal_comparison.csv scope=t=0; rl_files/MOE.py:138-143','Record raw/standardized neutral semantics; no claim C helps first action.'),
      ('R10','MAJOR','Redundancy and additive evidence','Moderate pooled correlations; incremental benefit of every third signal not established.','signal_correlation.csv; incremental_discrimination.csv','Controlled feature ablations with identical BO/calibration budgets, not AUC-based reward claims.'),
      ('R11','MAJOR','Standardized orientation and G evidence','z>0 means above training mean; eG=1-|eF-eA| is heuristic conflict evidence, not learned predictive uncertainty.','rl_files/MOE.py:133-143,174-181','Keep equations for R1 comparison; disclose semantics and inspect weights under actual fused execution.'),
      ('R12','MAJOR','Classification versus best expert','Regime classification does not identify which expert maximizes execution reward.','conditional_discrimination.csv; episode_metrics.csv','Future paired expert advantage and fused-action validation; never weighted-average expert rewards.'),
      ('R13','MAJOR','Seed/calibration leakage and unknown history','No local candidate collisions;23 historical coverage gaps, external history unverified.','seed_provenance.json; verification/tests_v2/seed_preflight.json','Dedicated training calibration and separate Strategic BO/test reservations; preserve all old reservations.'),
      ('R14','MAJOR','Observation in-place side effects','get_observation normalizes native volume-log views in place; a second call can change behavior.','simulation/agents.py:1078-1097','Returned observations only; five-policy native parity passed, retain no-extra-call tests.'),
      ('R15','MINOR','Paper/Logic-Q verification unavailable','No PDF/TeX or requested memory documents found in repository/parent tree.','rl_files/MOE.py:1,147; train_regime_moe_market_v6.py:77-81,206-237','Code formula verified independently; do not claim independent paper or Logic-Q theorem verification.'),
    ]
    csv_new('implementation_risk_register.csv',[dict(id=i,severity=level,issue=issue,evidence=evidence,source=source,required_action=action) for i,level,issue,evidence,source,action in risks])
    auc_rows=[]
    for policy in policies:
        row=[policy]
        for signal in ['external_mof','short_drift','cumulative_change']:
            q=next(r for r in comparison if r['policy']==policy and r['signal']==signal and r['scope']=='all_available_decisions')
            row.append(f"{f(q['auc'])} [{f(q['auc_ci_low'])}; {f(q['auc_ci_high'])}]")
        auc_rows.append(row)
    norm=cal['normalizer_state'];cp_rows=[]
    for label,v in config['checkpoints'].items():
        cp_rows.append([label,v['selected_update'],v['file_sha256'],v['state_sha256']])
    conditional_rows=[]
    for key in ['MOF','Short','Cumulative','MOF+Short','MOF+Cumulative','Short+Cumulative','All']:
        row=[key]
        for policy in ['G','F_best','A_best']:
            q=next(r for r in conditional if r['policy']==policy and r['input_set']==key and r['scope']=='all_available_decisions')
            row.append(f(q['auc']))
        conditional_rows.append(row)
    corr_rows=[]
    for policy in ['G','F_best','A_best']:
        row=[policy]
        for x,y in [('external_mof','short_drift'),('external_mof','cumulative_change'),('short_drift','cumulative_change')]:
            q=next(r for r in corr if r['policy']==policy and r['scope']=='all_available_decisions' and r['signal_1']==x and r['signal_2']==y)
            row.append(f"{f(q['pearson'])} / {f(q['spearman'])}")
        corr_rows.append(row)
    signal_behavior=[]
    for policy in policies:
        for signal in ['external_mof','short_drift','cumulative_change']:
            q=next(r for r in comparison if r['policy']==policy and r['signal']==signal and r['scope']=='all_available_decisions')
            group=[r for r in persistence if r['policy']==policy and r['signal']==signal]
            signal_behavior.append([policy,signal,f"{100*float(q['zero_fraction']):.1f}%",f"{100*float(q['opposite_nonzero_fraction']):.1f}%",
                f"{100*statistics.mean(r['any_opposite']=='True' for r in group):.1f}%"])
    economic=[]
    for policy in policies:
        row=[policy]
        for direction in ['buy','sell']:
            g=[r for r in ep if r['policy']==policy and r['direction']==direction]
            rewards=[float(r['reward']) for r in g]
            row.extend([f'{statistics.mean(rewards):.3f} ± {statistics.stdev(rewards):.3f}',
                f'{100*statistics.mean(float(r["passive_fill_share"]) for r in g):.1f}%',
                f'{statistics.mean(float(r["completion_time"]) for r in g):.1f}'])
        economic.append(row)
    shifts=[]
    for r in interaction:
        shifts.append([r['policy'],f"{100*float(r['total_external_differ_fraction']):.1f}%",f(r['total_minus_external_mean']),
            f(r['cumulative_change_minus_inactive_mean']),f(r['external_mof_minus_inactive_mean'])])
    time_rows=[]
    for t in ['t=0','t=15','t=30','t=60','t=135']:
        q=[next(r for r in comparison if r['policy']=='G' and r['scope']==t and r['signal']==key) for key in ['external_mof','short_drift','cumulative_change']]
        time_rows.append([t,q[0]['buy_episodes']+'/'+q[0]['sell_episodes']]+[f(r['auc']) for r in q])

    report=f'''# ROUTER R1 — KIỂM ĐỊNH TIỀN TRIỂN KHAI

## 1. Executive verdict

**BLOCKED ở cấu hình hiện tại; R1 khả thi về kỹ thuật sau khi xử lý hai blocker về data contract và calibration.** Ba tín hiệu có thể được đọc nhân quả trong simulator, hai tín hiệu giá đã tồn tại trong observation. Diagnostic mới xác nhận chúng còn phân biệt native direction khi G/F/A hoạt động. Tuy nhiên, **External MOF theo requested volume chưa được chứng minh là observable ngoài simulator**, và **checkpoint G không chứa normalizer hợp lệ cho R1**. Chưa đủ điều kiện triển khai R1 như một Router hoàn chỉnh hoặc chạy BO.

Đây không phải kết luận R1 làm giảm/tăng reward. Không huấn luyện policy, fit Router, chạy BO, fit production normalizer hoặc đổi simulator. Classifier ở Section4 chỉ là phân tích diagnostic trên development split riêng.

Commit `{config['git_commit']}`. Root source là `D:/RegimeMoE-Exec/RLTE` / `/mnt/d/RegimeMoE-Exec/RLTE`. Hash từng source, cấu hình và checkpoint: `experiment_config.json`. Tracked source không đổi; các file mới chưa commit được ghi hash riêng. Không tìm thấy `PROJECT_MEMORY.md`, `PROJECT_HANDOFF.md`, `DECISION_LOG.md`, `EXPERIMENT_LOG.md`, PDF/TeX của paper hoặc Logic-Q trong repository/cây thư mục cha đã kiểm tra. Vì vậy chỉ xác minh công thức thực thi, không tuyên bố đã đối chiếu độc lập paper/Logic-Q.

Checkpoint thực tế là **Strategic G trained400, selected280; F trained300, selected140; A trained300, selected260**. Không dùng Flow20 checkpoints hoặc suy ra selected update từ tên G400.

{md(['Policy','Selected update','Checkpoint SHA-256','State SHA-256'],cp_rows)}

## 2. Exact R1 feature definitions

### External MOF: ba đối tượng khác nhau

Native `RLAgent.get_observation` (`simulation/agents.py:1173–1180`) dùng tổng **requested market volumes** trong `[t−15,t]`; observation index63 / `-4`. `LimitOrderBook._logging` (`limit_order_book/limit_order_book.py:206–290`) cộng `order.volume`, không cộng `msg.filled_volume`. Native MOF gồm cả RL execution market orders.

1. **Simulator oracle:** đọc processed market events và lọc sender≠RL. Nhân quả nhưng agent IDs của bên khác là privileged; chỉ dùng đối chiếu offline.
2. **Reconstruction nhân quả:** từ absolute anonymous requested totals B/S trừ known own requested submissions B/S, rồi tính imbalance. Không cần Strategic direction hoặc external IDs. Phải trừ **integer lots thực sự submit**, không trừ continuous action fractions. Own passive fills không phải own market submissions và không bị trừ.
3. **Native total MOF:** tỷ lệ trong observation; không tự biến thành external bằng đổi tên.

Tỷ lệ đơn lẻ không xác định absolute denominator, nên không thể trừ một own SELL volume đã biết để khôi phục external ratio duy nhất. Observation67 và worker messages hiện tại không đủ. Worker `train_regime_moe_market_v6.py:315–319,344–351,355–372` chỉ gửi old3 signals/obs/info; thêm external feed sau này cần worker/adapter riêng, không chỉ đổi thứ tự cột ở parent.

Diagnostic dựng anonymous requested tape và own receipts từ native process callbacks đã xảy ra, rồi so với privileged oracle. Equality chính xác trên **1377 decisions**. Điều này chứng minh tính nhân quả **trong simulator có feed đó**, không chứng minh requested tape hoặc sender IDs có sẵn trong thực tế. Public tape thường là executed trades, không chứa phần request chưa khớp. Nếu dùng executed-flow alternative, cần aggressor-signed tape và own aggressor-fill receipts; đây là thay đổi feature definition phải công bố, kiểm thử và calibration riêng.

Không epsilon dương trong phép đo hiện tại: denominator=0 trả0, denominator>0 chia đúng native convention. Định nghĩa R1 tương lai phải pin epsilon/zero policy; không âm thầm thay đổi. Các cửa sổ inclusive giữ nguyên native. Own boundary order tại t=0 chỉ xuất hiện sau action0 và có thể nằm trong window ở15. Chỉ dùng prefix **đã xử lý**, không đọc các event cùng timestamp còn trong queue. Không double-count event bên trong một window; overlap endpoint giữa windows là đặc tính native phải ghi rõ.

### Short-term drift

`simulation/agents.py:1198–1203`: `idx=bisect_left(log_times,t−15)`; D bằng last logged mid trừ mid ở log entry đầu có timestamp≥t−15. Native observation index66 / `-1` là D/10; `extract_router_signals` (`rl_files/MOE.py:301–315`) trả D bằng nhân10. Đơn vị là native price, quote spacing1, mid có thể đổi0.5. Tất cả log entries đã được xử lý và timestamp≤decision t. Không đọc future quote.

Đây **không nhất thiết là hiệu hai consecutive decision snapshots**: entry được chọn có thể là giá sau event ở boundary hoặc sau boundary. t0 dùng warm-up −15..0, nên D0 thường khác0. Own market/limit orders có thể ảnh hưởng subsequent mid; signal vẫn causal nhưng không exogenous.

Fallback `extract_router_signals` ở `rl_files/MOE.py:325–333` dùng `bisect_right(...)-1`, khác native. Full observation `drop_feature=None` đi nhánh observation311–315, không đi fallback. R1 phải giữ nhánh native này; không lén sửa timing để đẹp kết quả.

### Cumulative price change

`simulation/agents.py:1063–1073`: tại start_time=0, reference_mid_price lấy từ current best bid/ask sau native warm-up. `reference_mid_price` giữ cố định trong episode; observation index3 là `(current_mid-reference_mid_price)/10` (`:1209`). Vì vậy **C=obs[3]×10**, C0 chính xác0, không cần simulator modification, không có terminal/future price. Tests so trực tiếp với mid/reference ở từng prefix.

Không nhầm với D=obs[-1]×10 hoặc `info['drift']`: latter lấy reference InitialAgent initial mid (`simulation/market_gym.py:269–274`), trước warm-up, không phải reset execution reference. C phản ánh cả external dynamics và tác động của own policy; không gọi là external price trend.

Định nghĩa/data dependencies đầy đủ: `signal_definition_audit.csv`; observability: `observability_matrix.csv`.

## 3. Active-policy observability

### Protocol và giới hạn mẫu

CPU, natural Strategic20 (`forced_direction=None`), SELL20, T150, delta15, dropNone, observation67/action7. Dùng **32 seed clusters chung ×5 policies=160 trajectories**: inactive, frozen G, F-best, A-best, fixed TWAP market2lots/decision. Cả5 conditions có cùng20 BUY/12 SELL labels ở reset. Không chọn theo reward, không ép direction, không dùng direction làm policy/feature input. Paired seed không đảm bảo background/event paths giống nhau sau actions.

Collection **{collection['collection_seconds']:.2f}s**, native final test suite **{tests['seconds']:.2f}s**, native parity alone **{parity['seconds']:.2f}s**, offline analysis **{analysis['seconds']:.2f}s**. Preflight/checkpoint verification là chi phí riêng; thời gian từ continuation start tới collection completion {collection['total_seconds']:.2f}s. Không chạy nghiên cứu lớn.

Reserved capacity diagnostic370000000–370009999, dùng370000000–370000031. Functional2330000000–2330000999, dùng offsets0..4 cho paired baseline/instrumented replays và10 cho nonmutation reset check; replays có chủ ý, không tính là fresh independent episodes. Full capacities đã audit; không local collision với training/validation/test/manifests/reservations, gồm280M/290M/300M/310M và Strategic G/F/A1.7B. **{len(seeds['coverage_gaps'])} coverage gaps; global_history=unverified**. Không gọi đây là confirmatory test.

### External vs total và tác động thực thi

{md(['Policy','Decisions total≠external','Mean total−external','Mean C−inactive, common times','Mean external−inactive, common times'],shifts)}

Sai khác dùng tolerance1e−6 để bỏ float32 rounding. G/F/A total MOF bị own market SELL contamination; A có maximum absolute difference khoảng1.232. Total MOF có thể có **AUC cao hơn** external do own behavior tương quan direction: G0.896 so với external0.856. Không suy ra total là driver tốt hơn hoặc external chắc chắn tốt hơn cho reward. Ngoại sinh không đồng nghĩa loại own orders: Noise/Strategic phản ứng với book đã bị own executions thay đổi.

Trong pilot, requested và filled MOF bằng nhau ở mọi observed decision, requested−filled volume max0. Đây là **kết quả hữu hạn của mẫu**, không phải identity bảo đảm bởi LOB/API; giữ riêng hai fields để không che semantic gap. Diagnostic reconstruction chỉ dùng anonymous volumes+own history; external IDs nằm ở oracle offline và native direction chỉ ở labels.

No-extra-observation/no-extra-RNG parity đạt cho cả5 policies: exact observations, deterministic actions, rewards, terminal inventory/time, event logs, final LOB và RNG states. Không sửa in-place normalization của native volume views (`simulation/agents.py:1078–1097`); không gọi lại `get_observation`.

### Truncation và signal reversals

Tổng1377 decisions thay vì1600. G/F/A có thể hoàn thành từ31.82/37.61/9.78; inactive150 và TWAP135. Tại135: G còn20 BUY+1 SELL; F20 BUY+0 SELL; A15 BUY+0 SELL. AUC F/A tại đó **không xác định**, không được điền1.0. G AUC1.0 trên1 SELL không phải bằng chứng mạnh. Không tiếp tục simulator sau khi episode hoàn tất; không padding zero.

{md(['Policy','Signal','Zero decisions','Opposite-sign decisions','Episodes có ≥1 opposite decision'],signal_behavior)}

Fractions theo decision/episode khác nhau; pressure không cần cùng dấu mọi timestep. Inventory, prior own market-volume, active limit-volume và passive fills được lưu từng decision. Các strata `before_own_market`/`after_own_market` trong signal CSV là associations có time/regime/selection confounding, không phải causal impact estimates. Trước own market vẫn có thể đã có passive orders/fills.

### Reward và execution chỉ để mô tả

{md(['Policy','BUY reward mean±std','BUY passive','BUY mean completion','SELL reward mean±std','SELL passive','SELL mean completion'],economic)}

Mỗi nhóm BUY20/SELL12, frozen checkpoints đã chọn bằng training validation. Đây không phải test để xếp hạng policy hay chọn F/A checkpoint. Không suy ra optimal expert từ diagnostic reward; không tính weighted-average expert rewards thay cho fused simulator execution. All episodes inventory cuối0.

## 4. Comparison with the original Strategic20 audit

Prior inactive audit AUC External/D/C lần lượt0.8607/0.8021/0.9850 và OBI0.0486. Đây là bằng chứng môi trường lịch sử đã xem. Fresh32seed diagnostic hiện tại cho kết quả dưới đây; CI resample **episode clusters**, không coi timesteps độc lập.

{md(['Policy','External MOF AUC [95% CI]','Native short drift AUC [95% CI]','Cumulative AUC [95% CI]'],auc_rows)}

Hướng score cố định: lớn hơn dự đoán BUY; không đảo score để làm đẹp AUC. OBI dưới active policies vẫn inverse (G0.025,F0.024,A0.029); không dùng kết quả này để thay old Router trong task. D/C remain observable and informative under active experts, nhưng pooled AUC chịu survivor/time mixture. Pointwise intervals chưa hiệu chỉnh multiple comparisons; bootstrap300replicates cho pooled AUC,1000 cho episode mean differences nên chỉ là diagnostic uncertainty.

### Thông tin theo thời điểm

{md(['G decision','Available BUY/SELL','External MOF AUC','Short AUC','Cumulative AUC'],time_rows)}

C0=0/AUC0.5 cho mọi policy; tới15 đã có thông tin tích lũy. Không dùng high aggregate C AUC để tuyên bố nó giúp action đầu. D0/MOF0 dùng warm-up và có thông tin tại reset. `decision_availability.csv` ghi denominator ở mọi native time. Các late-time correlation/AUC chỉ trên survivors.

![Signals/time](plots/signals_by_policy_and_time.png)
![Per-time AUC](plots/auc_by_time.png)
![Episode distributions](plots/episode_signal_distributions.png)

### Correlation và incremental discrimination

{md(['Policy','MOF–D Pearson/Spearman','MOF–C Pearson/Spearman','D–C Pearson/Spearman'],corr_rows)}

Pooled correlations vừa phải, không phải đồng nhất hoàn toàn. Within BUY/SELL correlations giảm rõ: G D–C Pearson BUY0.099/SELL0.124 so với pooled0.430; một phần correlation phản ánh latent direction/time mixture. Có đầy đủ phân tích theo regime và mỗi decision trong `signal_correlation.csv`; tại t0 correlation với C không xác định vì variance0. Không diễn giải tương quan là causal hoặc độc lập thống kê.

Diagnostic classifiers: trước collection chia even seed offsets16episodes development, odd16episodes assessment. Fixed LogisticRegression C=1, scaler chỉ fit development, không search/tune, không dùng inventory/time/direction làm features. Native direction chỉ là supervised diagnostic label. Đây **không phải** production SignalNormalizer hay Router; không ghi model vào expert/Router artifacts. Resample assessment seed clusters với fitted classifiers cố định; CI không bao gồm development/training-seed variability.

{md(['Diagnostic input set','G assessment AUC','F assessment AUC','A assessment AUC'],conditional_rows)}

Thêm C vào MOF+D tăng assessment AUC G khoảng0.103 [0.055;0.157], F0.112 [0.067;0.152], A0.076 [0.022;0.157]. Nhưng **lợi ích riêng của signal thứ ba chưa được thiết lập**: All−(MOF+C) có CI chứa0 ở cả G/F/A; All−(D+C) cũng vậy. All−C nhỏ và conditional trên một development fit, không là bằng chứng model-family/routing superiority. G assessment tại t0 All AUC0.891 thấp hơn MOF+D0.922; không đủ mẫu để chọn kiến trúc theo chênh lệch này. C cho persistent trend, MOF/D cho reset/recent dynamics; có cơ sở thử ablation, chưa có cơ sở khẳng định cả3 cần thiết hoặc reward sẽ tăng.

Raw scores, conditional fits và drop-one CI: `signal_comparison.csv`, `conditional_discrimination.csv`, `incremental_discrimination.csv`. Dữ liệu assessment này hiện đã inspected research evidence; không dùng lại để tuyên bố fresh final test.

## 5. Normalization and checkpoint compatibility

### Calibration hiện có không đủ cho R1

G normalizer signs={norm['signs']}, mean={norm['mean']}, std={norm['std']}, count={norm['count']}. Source `train_regime_moe_market_v6.py:1229–1232,1265–1273` cập nhật moments từ **mọi G training decision** xuyên400 updates, không chỉ episode starts hoặc selected280. T0 calibration riêng ở `:1277–1278` cũng chỉ là old3; không dùng nó thay all-step population.

Resume chứa count/mean/M2 old3, optimizer/RNG/model/best-state/history và batch seed/direction summaries. Không lưu original raw observations, event flow hoặc C trajectory. Actor đã nhìn obs[3] khi training nhưng observation history không còn trong artifacts. Từ3 marginal moments không suy ra cumulative moments hoặc nonlinear external ratio moments. Original source `rollout_jobs` chỉ trả arrays tạm trong memory (`train_regime_moe_market_v6.py:455–542`); train stage không lưu full x/event histories. Không có đủ intermediate per-update models để tái sinh toàn bộ original stochastic path chỉ bằng final checkpoint.

**Không tái sử dụng OBI mean/std cho C; cũng không coi old total-MOF moments là external-MOF moments.** Có thể giữ đúng old D moments về units, nhưng phối hợp nó với2stats mới từ population khác cần protocol/provenance rõ; nên calibration cùng population cho toàn bộ R1.

Leakage-safe proposal (chưa chạy): lựa chọn trước một training-owned calibration protocol, freeze selected Strategic G; replay một subset seed đã thuộc G training reservation, hoặc cấp một split calibration mới chính thức thuộc training-side. Chỉ natural Strategic20, cùng causal extraction, không dùng reward/label để lọc. Nếu reuse training seeds phải ghi owner permission/intentional reuse, không gọi fresh data. Selected-G replay là **population calibration mới**, không tái tạo all400-update original moments; công bố khác biệt này. Đóng băng stats trước Router validation/BO/test. Không dùng370M diagnostics, previous350M/360M audit, BO validation hoặc held-out test để fit. Không cần retrain G hoặc gradient updates.

### Tái sử dụng toán học, không tái sử dụng feature identity

`SignalNormalizer` (`rl_files/MOE.py:111–143`) nhận3columns, signs±1, std floor1e−6; sau centering, z>0 là **trên training mean**, không tự tương đương raw buy-positive. C0raw=0 có thể thành z≠0. Đây là semantic cần công bố, không thay formula trong audit.

`SoftSymbolicRouter` (`rl_files/MOE.py:146–184`) giữ9buffers beta/theta/tau:

alpha=softmax(beta); f_i=sigmoid((z_i−theta_i)/tau_i); a_i=sigmoid((−z_i−theta_i)/tau_i);
eF=sum(alpha*f); eA=sum(alpha*a); eG=1−|eF−eA|; weights=normalize([eF,eG,eA]).

beta hữu hạn, theta/tau strictly positive (`:158–166`); code không buộc beta>0. Existing Flow BO bounds beta[-2,2], theta/tau[.05,2] (`optimize_regime_moe_router.py:32–33`). Monotonic positive z→F membership phù hợp raw BUY-positive MOF/upward price evidence, nhưng standardization thay mốc zero. Không bảo đảm BUY→F reward tốt nhất. eG là heuristic evidence ambiguity/conflict, **không** predictive uncertainty được học hoặc critic uncertainty. Hai correlated price votes có thể cùng đóng góp evidence; additive mixture không đòi conditional independence như Naive Bayes, nhưng cần ablation để tránh diễn giải double-counting như corroboration độc lập.

Không cần Router math/class mới: dùng class nguyên bản với extractor/data-provider và normalizer instance riêng. `RegimeMoE` (`:187–228`) vẫn freeze experts, trộn actions theo orderF/G/A, simulator xử lý rounded lots của fused action. Không đổi expert architecture hoặc checkpoint weights.

**Checkpoint semantically incompatible dù shapes giống.** `RegimeMoE.save` (`:230–243`) hardcode SIGNAL_NAMES cũ; `load` (`:245–256`) kiểm tra format/order và strict tensors nhưng bỏ qua signal_names. R1 cần outer/versioned schema với ordered names, requested/executed definition, units/window, normalization population/sources/count/hash, market, reference price, expert checkpoint hashes. Không được giả dạng old format2. Existing separate optimizer/evaluator hardcode Flow (`optimize_regime_moe_router.py:47–76,140–155`; `evaluate_regime_moe_router.py:35–43`); không dùng chúng cho Strategic chỉ bằng thay output dir.

Native formula checks trên synthetic inputs đạt5checks; code có verifier equations ở `train_regime_moe_market_v6.py:206–237`. Không có paper/Logic-Q bản local nên chưa thể kết luận logic motivation/theoretical claims khớp hoàn toàn paper.

## 6. Implementation risk register

{md(['ID','Severity','Finding','Việc cần làm'],[[i,l,issue,action] for i,l,issue,evidence,source,action in risks])}

Mỗi evidence/source cụ thể nằm trong `implementation_risk_register.csv`. Blocker là điều kiện cần xử lý trước implementation/BO, không phải lỗi weights hoặc lý do retrain experts. Native timing/normalization quirks được giữ nguyên trong mọi trajectories.

## 7. Minimal implementation proposal — CHƯA TRIỂN KHAI

1. **P0 — chốt data contract.** Chọn requested external với simulator-only absolute anonymous request feed được công bố, hoặc executed external với signed tape+own fills. Không đổi ngầm definition; own-history reconciliation không được đọc external IDs/Strategic direction tại inference.
2. **P0 — phê duyệt training-side calibration.** Standalone replay/calibration runner frozen G, seed owner/preflight riêng, protocol/population pin trước chạy; export normalizer source/feature hashes. Không fit bằng diagnostic này. Giữ G/F/A unchanged.
3. **P1 — adapter/extractor riêng** (ví dụ `strategic_router_r1_signals.py`): per-slot causal history, processed event sequencing, inclusive15window, exact integer own requests/receipts, C=obs[3]*10, D=obs[-1]*10. New worker exports cần riêng; không sửa immutable simulator/trainer/MOE.py. Native direction chỉ nằm evaluation labels, không extractor API.
4. **P1 — checkpoint R1 version riêng và strict loader.** New signal schema, fresh normalizer instance, frozen original `SoftSymbolicRouter` class; reject R0 schema/normalizer/market/expert hash mismatch. Không tạo mathematical Router class mới chỉ vì đổi3features; wrapper/versioned artifact đủ.
5. **P1 — Strategic-only BO/evaluation orchestration riêng** (ví dụ `optimize_strategic_router_r1.py`, `evaluate_strategic_router_r1.py`) sau review. Không reuse Flow inputs/selected-router artifact. Separate validation/test seed reservations, model and normalizer hashes before/after; run fused actions in simulator.
6. **P1 — tests**: native CPU parity dưới frozen G/F/A và fused policy, no extra observations/RNG, empty/inclusive windows, requested≠filled fixture, own passive-fill exclusion, t0/C reference, same event timestamp sequencing, independent vector-slot reset histories, schema rejection, normalizer source/count, old R0 regression, checkpoint resume. CUDA smoke chỉ cần ở implementation stage; audit hiện tại CPU-native.
7. **P2 — fair experiments**: identical experts, BO budgets, natural validation seeds và independent finaltest, controlsG/F/A/defaultR0. Nếu R1 dùng calibration population mới, thêm R0 được calibration cùng training-side population như một separate control, giữ R0legacy kết quả bất biến; nếu không, ghi rõ feature+normalization-population confounding. Ablate MOF+D vs MOF+C vs all3 trên validation, không chọn theo finaltest hoặc diagnostic classifier AUC. Không chạy gì trong task này.

Toàn bộ trên là proposal. Những code mới đã thực thi ở task này chỉ là feasibility instrumentation/statistical report dưới audit owner, không phải R1 production pipeline.

## 8. Final recommendation

**1. Can R1 use genuine causal External MOF?** Có trong simulator với anonymous absolute flow+own causal history, đã khớp oracle exact1377decisions. Không thể từ ratio-only observation; requested flow chưa deployable/public verified. Nếu yêu cầu realistic online deployment ngay, signal này **BLOCKED** cho đến khi chốt feed/alternative.

**2. Does cumulative change already exist?** Có: obs[3]×10, reset mid sau warm-up, C0=0, không future/terminal price. Không dùng info['drift'].

**3. Complementary or redundant?** Có thông tin khác nhau theo horizon: MOF/D tại reset, C cho accumulated trend; correlations vừa phải nhưng phần increment của signal thứ ba chưa chắc. N32/assessment16 không đủ chứng minh mọi3 cần thiết. Chưa có bằng chứng reward benefit.

**4. Reuse Soft Symbolic Router?** Có, giữ9parameters và weighted action fusion nguyên bản. Cần schema/extractor/normalizer riêng, không đổi equations.

**5. Use existing G without retraining?** Có cho frozen expert weights; đã strict-load selected280 và F140/A260 từ đúng parent. Không thể dùng old3 normalizer như R1 calibration.

**6. Must recalibrate?** Có. Không thể phục hồi moments hợp lệ R1 từ artifacts hiện có. Cần protocol training-side riêng; audit/Router validation/test không được dùng fit.

**7. Resolve before BO?** Feed definition/realistic assumptions, training-only calibration provenance, strict signal/version compatibility, Strategic-only orchestration, worker history sequencing, active fused-policy parity và independent reservations. Classification ≠ reward-optimal routing.

**8. Ready for implementation?** Chưa sẵn sàng như một experiment hoàn chỉnh. Có thể thiết kế adapter sau khi người dùng chấp thuận data contract và calibration protocol; chưa BO/production R1 trong trạng thái hiện tại.

### Verification và preservation

Final7/7native/functional tests PASS; parity5/5policies PASS;5synthetic native-router contract checks PASS;5offline dataset checks PASS. Lần đầu có1test error do serializer không hỗ trợ LimitOrder trong snapshot, đã dừng trước research collection; report cũ giữ nguyên, v2 chỉ sửa diagnostic test serialization. Không sửa simulator/Router để tests pass. Chi tiết `verification/native_test_results.json`, `verification/tests_v2/`, `verification/router_contract_tests.json`.

SHA-256 trước/sau của **{len(baseline['files'])} files có trước audit** đều bất biến, bao gồm source, G/F/A và Flow/A1/A2/A3/prior audit artifacts. Expert state hashes trước/sau bitwise equal. Config/seed manifest ghi bằng exclusive-create; không overwrite outputs cũ. Full details `verification_results.json` và `verification/immutable_after.json`.

**Go/no-go: NO-GO cho BO/triển khai R1 hoàn chỉnh lúc này. Ưu tiên: (1) chốt External-MOF data contract; (2) phê duyệt và thực hiện training-side calibration riêng; (3) thêm schema/loader và causal worker adapter riêng; (4) native/fused-policy parity; (5) mới cân nhắc Strategic validation BO và feature ablations. Không retrain G/F/A.**
'''
    with (OUT/'ROUTER_R1_PREFLIGHT_AUDIT.md').open('x',encoding='utf-8') as stream:stream.write(report)
    verification=dict(audit_schema='strategic_router_r1_final_verification',verdict='BLOCKED',
        blocker_summary=['External requested-flow feed/deployment contract unresolved','No legitimate R1 normalizer available from saved G moments'],
        native_tests=tests,native_parity=dict(passed=True,policies=5),router_contract=contract,
        offline_dataset_checks=dict(passed=True,checks=checks),protected_files=len(baseline['files']),
        original_files_unchanged=True,expert_states_unchanged=collection['checkpoint_states_before']==collection['checkpoint_states_after'],
        episode_counts=160,decision_counts=1377,global_seed_history='unverified',
        no_training=True,no_BO=True,no_production_R1_implementation=True,no_R1_normalizer_fit=True,
        artifact_sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
        collection_seconds=collection['collection_seconds'],analysis_seconds=analysis['seconds'])
    write('verification_results.json',verification)
    print('Final audit: BLOCKED; all old files unchanged; verification artifacts sealed.')


if __name__=='__main__':execute()
