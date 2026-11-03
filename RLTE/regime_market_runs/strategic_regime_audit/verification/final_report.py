"""Scientific review of sealed observations; no additional simulations."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
DATA=Path(__file__).resolve().parents[1]


def sha(path):
    path=Path(path)
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def rows(name):
    with (DATA/name).open(newline='') as stream:return list(csv.DictReader(stream))


def main():
    complete=json.loads((DATA/'complete.json').read_text())
    for name,value in complete['artifact_sha256'].items():assert sha(DATA/name)==value,name
    cfg=json.loads((DATA/'experiment_config.json').read_text())
    for name,value in cfg['source']['source_sha256'].items():assert sha(ROOT/name)==value,name
    baseline=json.loads((DATA/'verification/immutable_before.json').read_text())
    after=[dict(path=r['path'],sha256=sha(ROOT/r['path'])) for r in baseline['files']]
    assert all(a['sha256']==b['sha256'] for a,b in zip(after,baseline['files']))
    with (DATA/'verification/immutable_after.json').open('x') as stream:
        json.dump(dict(passed=True,files=after,changed=[]),stream,indent=2)
    stats={(r['experiment'],r['metric']):r for r in rows('statistical_comparison.csv')}
    decisions=rows('decision_metrics.csv');episodes=rows('episode_metrics.csv')
    steps=[r for r in rows('per_decision_discrimination.csv') if r['experiment']=='natural']
    ownership=[r for r in rows('book_ownership_diagnostic.csv') if r['experiment']=='natural']
    assert len(episodes)==400 and len(decisions)==4000
    assert all(float(r['terminal_inventory'])==0 and float(r['termination_time'])==150 for r in episodes)
    assert all(float(r['mof_external'])==float(r['mof_total']) for r in decisions)
    time_rows=rows('temporal_comparison.csv');fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    colors={'buy':'#167c55','sell':'#b14545'}
    for side in ('buy','sell'):
        records=sorted([r for r in time_rows if r['experiment']=='natural' and r['signal']=='cumulative_mid_change'],key=lambda r:int(r['time']))
        end=stats[('natural','cumulative_mid_change')]
        x=[int(r['time']) for r in records]+[150]
        y=[float(r[side+'_mean']) for r in records]+[float(end[side+'_mean'])]
        lo=[float(r[side+'_mean_ci_low']) for r in records]+[float(end[side+'_mean_ci_low'])]
        hi=[float(r[side+'_mean_ci_high']) for r in records]+[float(end[side+'_mean_ci_high'])]
        axes[0].plot(x,y,color=colors[side],label=side.upper());axes[0].fill_between(x,lo,hi,color=colors[side],alpha=.18)
        for index,key in enumerate(('bid_depth5','ask_depth5'),1):
            x=list(range(0,150,15));y=[np.mean([float(r[key]) for r in decisions if r['experiment']=='natural' and r['direction']==side and float(r['time'])==t]) for t in x]
            axes[index].plot(x,y,color=colors[side],label=side.upper())
    for ax,title in zip(axes,('Mid change; t=150 BEFORE liquidation','Native five-index BID depth','Native five-index ASK depth')):
        ax.set_title(title);ax.set_xlabel('Native time');ax.legend()
    axes[0].axvline(150,ls=':',color='gray');axes[0].set_ylabel('Native price units')
    axes[1].set_ylabel('Lots');axes[2].set_ylabel('Lots')
    fig.savefig(DATA/'plots/full_horizon_and_liquidity.png',dpi=160);plt.close(fig)

    executive=('**PASS — hai môi trường Strategic BUY/SELL được phân tách rõ về flow, giá và điều kiện SELL execution trong pilot này.** '
        'Natural sampling cho external MOF BUY−SELL = **0,6252 [0,5845; 0,6663]**, cumulative mid-price change = **7,905 [7,685; 8,125]** '
        'đơn vị giá và reward dưới cùng inactive SELL reference = **7,659 [7,4275; 7,8795]**. Hedges g tương ứng **4,25; 9,69; 9,29**. '
        'Chênh lệch giá khoảng 7,9 native ticks lớn so với quoted spread trung bình khoảng 1,1 tick và biến thiên giữa episodes. '
        'Kết luận dựa trên cỡ hiệu ứng, uncertainty, tính bền qua thời gian và ý nghĩa kinh tế; không tối ưu ngưỡng PASS sau khi xem dữ liệu. '
        'Đây là PASS cho thiết kế môi trường, không phải bằng chứng F/A sẽ vượt G hoặc Router sẽ khai thác được lợi thế.')
    answers={
        'Q1':'**Có.** Natural BUY có mean external MOF +0,3079 ± 0,1484; SELL −0,3173 ± 0,1445. BUY−SELL có CI 95% [0,5845; 0,6663]. Controlled contrast +0,6284 [0,5888; 0,6678]. Khác biệt tồn tại trong cả natural distribution và intervention.',
        'Q2':'**Có.** Native short-drift means +0,3530 và −0,3420; chênh lệch +0,6950 [0,6680; 0,7225]. Cumulative mid change từ reset đến trước liquidation +4,025 và −3,880; chênh lệch CI [7,685; 8,125]. Đơn vị giá native, không phải observation đã chia 10. Drift native và hiệu hai decision snapshots không bị gộp.',
        'Q3':'**OBI phân biệt mạnh nhưng theo chiều ngược với OBI>0=BUY.** Mean −0,1940 ở BUY và +0,1895 ở SELL, chênh lệch −0,3836 [−0,4096; −0,3567]. Per-decision raw-score AUC=0,0486, episode-mean AUC=0,0041. Phân rã depth bên dưới hỗ trợ vai trò của InitialAgent liquidity trong frame giá dịch chuyển. Không tự đảo score để quảng cáo accuracy hoặc đổi Router.',
        'Q4':'**Có ở mức phân phối conditional theo direction trong suốt horizon.** MOF BUY−SELL: early +0,6840 [0,6261; 0,7440], middle +0,6026 [0,5360; 0,6691], late +0,5695 [0,4996; 0,6387]. Drift separation còn ở middle/late. MOF cùng dấu driver 71,6% BUY và 74,4% SELL decisions; 91%/89% episodes vẫn có ít nhất một nonzero reversal. Persistent driver không đòi hỏi mọi timestep phải cùng dấu.',
        'Q5':'**Có.** Natural episodes dùng forced_direction=None, chỉ chọn nhãn thật tại reset trước policy action. Mean flow, price paths và reward trong natural cohorts phân tách rõ. Forced experiment chỉ là bằng chứng bổ trợ; không được thay natural distribution của training.',
        'Q6':'**Có dưới cùng reference SELL policy.** Reward BUY +3,3670 ± 0,8898; SELL −4,2920 ± 0,7468. Chênh lệch +7,6590 [7,4275; 7,8795]; controlled paired contrast +7,9305 [7,7510; 8,1060]. Native reward trừ best bid riêng tại reset nên không chỉ là khác biệt absolute initial price. Không suy ra optimal policy, timing hoặc passive-fill probability từ inactive reference.',
        'Q7':'**Tách được sender và activity chính xác.** 22.000 Strategic market orders gồm warm-up đều đúng native direction, volume 1, cadence 3. Trong 0≤t<150 mỗi episode có 50 Strategic market lots đúng một hướng. Natural Noise-only MOF là −0,1159 dưới BUY và +0,1315 dưới SELL: background có feedback endogenous, không phải noise độc lập. RL có 0 preterminal orders và đúng 400 native liquidation SELL20 orders; total=external MOF ở mọi preterminal decision.',
        'Q8':'**Có đủ cơ sở giữ natural Strategic BUY→F và SELL→A.** Các conditional distributions có flow, price paths và SELL outcomes khác biệt lớn, tồn tại qua các phase và có corroboration từ paired intervention. Không đồng nhất label với dấu OBI/MOF/drift luôn đúng. Không dùng P0, tự đổi Router hoặc khẳng định lợi ích MoE. Policy specialization cần kiểm chứng riêng qua validation, equal-compute Generalist controls và nhiều training seeds.'}
    recommendation=('**Có. Giữ nguyên natural direction conditioning: Strategic BUY → F, Strategic SELL → A; cả hai vẫn SELL execution.** '
        'Không thay simulator parameters, không chuyển sang forced-direction training. Không fit threshold hoặc chọn checkpoint bằng audit này. '
        'F/A chỉ được chạy khi người dùng quyết định sau review; task này không huấn luyện G/F/A hay Router.')
    text=(DATA/'EVIDENCE_REPORT.md').read_text(encoding='utf-8')
    text=text.replace('Kết luận được trình bày bằng các effect sizes và CI dưới đây; không tự chọn ngưỡng pressure hoặc checkpoint. Không có policy/Router được huấn luyện.',executive)
    text=text.replace('Q1–Q8 cần được đọc cùng CI, đồ thị thời gian và giới hạn ở trên; không suy ra PASS chỉ vì tồn tại direction label. Phần kết luận cuối được bổ sung sau khi kiểm tra số liệu và integrity.',
        '\n\n'.join('**'+key+'.** '+answers[key] for key in sorted(answers))+'\n\n'+recommendation)
    text=text.replace('| Experiment / signal | Raw-score ROC-AUC [95% CI] | Sign balanced accuracy |',
        '**Bảng dưới dùng episode means hoặc endpoint cuối episode; có thể dùng future aggregation nên không phải causal Router accuracy tại một decision.**\n\n| Experiment / signal | Raw-score ROC-AUC [95% CI] | Sign balanced accuracy |')
    table=['### Discrimination tại decision hiện tại','','CI resample cả episode và giữ 10 decisions trong cùng cluster. Không fit classifier hoặc đảo score.','',
           '| Natural signal | Per-decision AUC [95% CI] | Sign balanced accuracy |','|---|---:|---:|']
    for row in steps:
        table.append(f"| {row['signal']} | {float(row['roc_auc']):.4f} [{float(row['auc_ci_low']):.4f}; {float(row['auc_ci_high']):.4f}] | {float(row['balanced_accuracy']):.1%} |")
    table+=['','MOF strict sign agreement 73,0%; native drift chỉ 44,1% vì 51,3% decisions có drift=0. Drift balanced accuracy 69,75% khi neutral half-credit. Observability hữu ích nhưng không hoàn hảo. Cumulative change tại t=0 bằng 0 theo định nghĩa; per-time AUC lưu trong direction_discrimination_by_time.csv.']
    text=text.replace('## 5. Temporal analysis','\n'.join(table)+'\n\n## 5. Temporal analysis')
    table=['### Vì sao OBI có thể ngược direction?','','Phân rã mean five-index depth natural (lots):','',
        '| Driver / book side | InitialAgent residual | NoiseAgent | StrategicAgent |','|---|---:|---:|---:|']
    for row in ownership:
        table.append(f"| {row['direction']} / {row['book_side']} | {float(row['initial_agent_depth5_residual_mean']):.3f} | {float(row['noise_agent_depth5_mean']):.3f} | {float(row['strategic_agent_depth5_mean']):.3f} |")
    table+=['','InitialAgent tạo ladder cố định, symmetric tại khởi tạo (`simulation/agents.py:1368`). level2 đếm từ opposite best và bao gồm empty levels (`limit_order_book/limit_order_book.py:585`). Khi BUY đẩy frame giá lên, initial BID có thể ở lại phía sau trong khi initial ASK phía trước vẫn ở trong cửa sổ; SELL có pattern ngược. Residual tuân conservation vì chỉ Initial/Noise/Strategic có resting liquidity, inactive RL không có orders. Dữ liệu hỗ trợ cơ chế này nhưng chưa cô lập mọi ảnh hưởng depletion/cancellation bằng simulator ablation.',
        '', 'Native OBI tính trước bước chia volume views và khớp physical-book OBI trong tests. Nghịch dấu không phải lỗi exporter; OBI là stock trong moving frame, MOF là signed flow.']
    text=text.replace('## 3. Experiment protocol','\n'.join(table)+'\n\n## 3. Experiment protocol')
    text=text.replace('## 7. Limitations','![Full-horizon price and liquidity](plots/full_horizon_and_liquidity.png)\n\n## 7. Limitations')
    extra=('### Timing và normalization artifacts được giữ nguyên\n\n'
        'Native drift dùng bisect_left (`simulation/agents.py:1200`): trừ mid tại log entry đầu tiên có timestamp ≥ t−15, không nhất thiết là mid ở observation trước. Trên cửa sổ chung 15..135, native minus snapshot drift trung bình −0,0817 cho BUY và +0,0928 cho SELL. Full-horizon mean physical drift mỗi 15 đơn vị là +0,4025/−0,3880. Khoảng 135→pre-150 vẫn có +0,405/−0,385. t=0 native drift bao gồm warm-up.\n\n'
        'get_observation normalize NumPy views của volume logs tại chỗ (`simulation/agents.py:1093`–1097). Snapshot Q dùng logged input khác Q từ raw physical depth trung bình khoảng 0,065/0,066. Đây không chứng minh mọi native rate sau đó đều bị ảnh hưởng: book events tiếp theo có thể cập nhật logs. Inspector kiểm tra native sampled-rate formula; simulator không bị sửa.\n\n'
        'Observation priority −1 dừng trước execution=0, Noise=1, Strategic=2 tại cùng boundary. MOF code inclusive [t−15,t], nhưng một số events tại boundary chưa được xử lý. Terminal MOF sau RL SELL20 bị self-contamination; pressure statistics dùng decisions 0..135, price endpoint lấy trước liquidation. terminal_mof_attribution.csv tái dựng pre/post terminal từ events, không gọi thêm observation.\n\n'
        'Passive SELL fill probability chưa được đo. Requested external market-BUY volume natural mean 93,67 ở BUY và 55,56 ở SELL là activity proxy. Reference không đặt limit orders, passive-fill share=0 cả hai phía.\n\n')
    text=text.replace('## 8. Recommendation and Q1–Q8',extra+'## 8. Recommendation and Q1–Q8')
    validation=('### Kiểm thử, provenance và integrity\n\n'
        'Final tests PASS 10/10: native natural/forced BUY/forced SELL parity, no-extra-RNG/observations, book non-mutation, no model loading, CPU smoke và exports. Smoke đầu tiên lỗi trùng cột direction đã được bảo toàn ở verification/tests_v1; exporter tách market-order direction khỏi Strategic label và tests_v2 PASS. Production không gặp lỗi.\n\n'
        'Đã chạy 400 trajectories. Không mở rộng lên 500 mỗi nhóm vì runtime projection 1711 giây vượt budget collection 1200 giây khai báo trước. Collection và analysis khoảng 313 giây, không gồm preflight. Sample expansion không dùng effect size hoặc significance.\n\n'
        'Natural capacity 350000000–350009999, dùng 350000000–350000199; controlled capacity 360000000–360009999, dùng 360000000–360000099 cho 100 dependent pairs. Không local overlaps; 23 coverage gaps, global_history=unverified. Natural có 200 episode units; controlled có 100 cluster units. Verification replays dùng block riêng, không nằm trong nghiên cứu chính.\n\n'
        f'Tất cả {len(after):,} file có trước task giữ nguyên SHA-256; runner cũng bảo vệ 3.004 preflight inventory entries. Không chỉnh checkpoint, source hoặc prior artifacts. Phân tích bổ sung đọc sealed raw files, không simulation hoặc inference thêm.\n\n### Source evidence')
    text=text.replace('### Source evidence',validation)
    for old,new in [('Executive conclusion','Kết luận tổng quan'),('Verified simulator mechanics','Cơ chế simulator đã xác minh'),
        ('Experiment protocol','Giao thức thí nghiệm'),('BUY vs SELL results','Kết quả BUY vs SELL'),('Temporal analysis','Phân tích thời gian'),
        ('Execution relevance','Ý nghĩa đối với SELL execution'),('Limitations','Giới hạn'),('Recommendation and Q1–Q8','Khuyến nghị và trả lời Q1–Q8')]:
        text=text.replace(old,new)
    text+='\n\n> Có đủ cơ sở thực nghiệm để giữ nguyên cách chia Strategic BUY → F và Strategic SELL → A cho training không?\n\n'+recommendation+'\n'
    with (DATA/'STRATEGIC_REGIME_AUDIT.md').open('x',encoding='utf-8') as stream:stream.write(text)
    with (DATA/'report_provenance.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(audit_schema='scientific_review',verdict='PASS',executive=executive,answers=answers,recommendation=recommendation,
            evidence_complete_sha256=sha(DATA/'complete.json'),report_sha256=sha(DATA/'STRATEGIC_REGIME_AUDIT.md'),
            review_method_sha256=sha(__file__),additional_simulations=0,thresholds_fitted=False),stream,ensure_ascii=False,indent=2)
    print('Final Vietnamese report: PASS for environment separation. Original files unchanged:',len(after))


if __name__=='__main__':
    # Complete an empty provenance file left by an interrupted serialization.
    # Never rewrite measured data, figures or the scientific report.
    provenance=DATA/'report_provenance.json'
    if (DATA/'STRATEGIC_REGIME_AUDIT.md').exists() and provenance.exists() and provenance.stat().st_size==0:
        evidence=json.loads((DATA/'complete.json').read_text())
        for name,value in evidence['artifact_sha256'].items():assert sha(DATA/name)==value,name
        with provenance.open('w',encoding='utf-8') as stream:
            json.dump(dict(audit_schema='scientific_review',verdict='PASS',evidence_complete_sha256=sha(DATA/'complete.json'),
                report_sha256=sha(DATA/'STRATEGIC_REGIME_AUDIT.md'),review_method_sha256=sha(__file__),
                additional_simulations=0,thresholds_fitted=False,serialization_repaired_without_changing_report=True),
                stream,ensure_ascii=False,indent=2)
        print('Scientific review provenance completed; report and raw evidence unchanged.')
    else:main()
