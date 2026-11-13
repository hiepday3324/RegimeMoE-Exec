# Bản đồ migration

Các đường dẫn tính từ `RLTE/`. Tên tệp giữ nguyên để đối chiếu với receipt. CLI mới dùng tên module đầy đủ, bỏ đuôi `.py`.

| Tệp cũ | Đích mới |
|---|---|
| `analyze_strategic_router_phase4a.py` | [`experiments/classification/analyze_strategic_router_phase4a.py`](../experiments/classification/analyze_strategic_router_phase4a.py) |
| `analyze_strategic_router_phase4b.py` | [`diagnostics/analyze_strategic_router_phase4b.py`](../diagnostics/analyze_strategic_router_phase4b.py) |
| `check_strategic_router_r1.py` | [`experiments/optimization/check_strategic_router_r1.py`](../experiments/optimization/check_strategic_router_r1.py) |
| `dynamic_strategic.py` | [`regimemoe/environments/dynamic/dynamic_strategic.py`](../regimemoe/environments/dynamic/dynamic_strategic.py) |
| `evaluate_dynamic_strategic.py` | [`experiments/dynamic/evaluate_dynamic_strategic.py`](../experiments/dynamic/evaluate_dynamic_strategic.py) |
| `evaluate_generalist_ablation_v6.py` | [`experiments/ablations/evaluate_generalist_ablation_v6.py`](../experiments/ablations/evaluate_generalist_ablation_v6.py) |
| `evaluate_hybrid_temporal60.py` | [`experiments/stationary/evaluate_hybrid_temporal60.py`](../experiments/stationary/evaluate_hybrid_temporal60.py) |
| `evaluate_regime_moe_specialists.py` | [`experiments/stationary/evaluate_regime_moe_specialists.py`](../experiments/stationary/evaluate_regime_moe_specialists.py) |
| `evaluate_regime_moe_specialists_v2.py` | [`experiments/stationary/evaluate_regime_moe_specialists_v2.py`](../experiments/stationary/evaluate_regime_moe_specialists_v2.py) |
| `evaluate_strategic_router_phase4b.py` | [`experiments/stationary/evaluate_strategic_router_phase4b.py`](../experiments/stationary/evaluate_strategic_router_phase4b.py) |
| `evaluate_strategic60_causal_selector.py` | [`experiments/stationary/evaluate_strategic60_causal_selector.py`](../experiments/stationary/evaluate_strategic60_causal_selector.py) |
| `evaluate_strategic60_gfa_10k.py` | [`experiments/stationary/evaluate_strategic60_gfa_10k.py`](../experiments/stationary/evaluate_strategic60_gfa_10k.py) |
| `evaluate_strategic60_hybrid_vs_static_10k.py` | [`experiments/stationary/evaluate_strategic60_hybrid_vs_static_10k.py`](../experiments/stationary/evaluate_strategic60_hybrid_vs_static_10k.py) |
| `evaluate_strategic60_selector_ablation.py` | [`experiments/ablations/evaluate_strategic60_selector_ablation.py`](../experiments/ablations/evaluate_strategic60_selector_ablation.py) |
| `optimize_strategic_router_r1.py` | [`experiments/optimization/optimize_strategic_router_r1.py`](../experiments/optimization/optimize_strategic_router_r1.py) |
| `optimize_strategic_router_r2.py` | [`experiments/optimization/optimize_strategic_router_r2.py`](../experiments/optimization/optimize_strategic_router_r2.py) |
| `run_temporal_router20.py` | [`experiments/classification/run_temporal_router20.py`](../experiments/classification/run_temporal_router20.py) |
| `run_temporal_router60.py` | [`experiments/classification/run_temporal_router60.py`](../experiments/classification/run_temporal_router60.py) |
| `strategic_router_phase4b.py` | [`regimemoe/routing/static/strategic_router_phase4b.py`](../regimemoe/routing/static/strategic_router_phase4b.py) |
| `strategic_router_r1_bo.py` | [`regimemoe/routing/r1/strategic_router_r1_bo.py`](../regimemoe/routing/r1/strategic_router_r1_bo.py) |
| `strategic_router_r1_common.py` | [`regimemoe/routing/r1/strategic_router_r1_common.py`](../regimemoe/routing/r1/strategic_router_r1_common.py) |
| `strategic_router_r1_signals.py` | [`regimemoe/routing/r1/strategic_router_r1_signals.py`](../regimemoe/routing/r1/strategic_router_r1_signals.py) |
| `strategic_router_r2.py` | [`regimemoe/routing/r2/strategic_router_r2.py`](../regimemoe/routing/r2/strategic_router_r2.py) |
| `strategic_training_common.py` | [`regimemoe/training/strategic20/strategic_training_common.py`](../regimemoe/training/strategic20/strategic_training_common.py) |
| `strategic60_selector_common.py` | [`regimemoe/routing/static/strategic60_selector_common.py`](../regimemoe/routing/static/strategic60_selector_common.py) |
| `strategic60_training_common.py` | [`regimemoe/training/strategic60/strategic60_training_common.py`](../regimemoe/training/strategic60/strategic60_training_common.py) |
| `temporal_router20.py` | [`regimemoe/routing/temporal/temporal_router20.py`](../regimemoe/routing/temporal/temporal_router20.py) |
| `temporal_router60.py` | [`regimemoe/routing/temporal/temporal_router60.py`](../regimemoe/routing/temporal/temporal_router60.py) |
| `train_regime_moe_market_v6.py` | [`regimemoe/training/legacy/train_regime_moe_market_v6.py`](../regimemoe/training/legacy/train_regime_moe_market_v6.py) |
| `train_regime_moe_specialists.py` | [`regimemoe/training/legacy/train_regime_moe_specialists.py`](../regimemoe/training/legacy/train_regime_moe_specialists.py) |
| `train_strategic_generalist.py` | [`experiments/training/train_strategic_generalist.py`](../experiments/training/train_strategic_generalist.py) |
| `train_strategic_specialists.py` | [`experiments/training/train_strategic_specialists.py`](../experiments/training/train_strategic_specialists.py) |
| `train_strategic60_causal_selector.py` | [`experiments/classification/train_strategic60_causal_selector.py`](../experiments/classification/train_strategic60_causal_selector.py) |
| `train_strategic60_generalist.py` | [`experiments/training/train_strategic60_generalist.py`](../experiments/training/train_strategic60_generalist.py) |
| `train_strategic60_specialists.py` | [`experiments/training/train_strategic60_specialists.py`](../experiments/training/train_strategic60_specialists.py) |

## Tương thích

- Thay bare imports bằng package imports. Trainer G gọi F/A qua `python -m`. Worker V6 nạp `rl_files.MOE` và backend R1 theo tên package. AST adapter của kernel vẫn đọc tệp của module đã nhập. Selector60 vẫn giới hạn các hàm Phase4B mà AST loader được phép dùng.
- Bỏ các hằng SHA của Python V6, A1 loader, evaluator Flow và bảng source pins của Selector60 khỏi điều kiện nạp frozen inputs. Bỏ yêu cầu một Git HEAD cố định trong Dynamic. Hash source của run hiện tại và kiểm tra resume cùng cấu hình tiếp tục được ghi và so sánh.
- Kiểm tra read-only trên Phase4B đã công bố tách khỏi điều kiện mở lại owner để chạy native. Phase4A và loader R1/R2 tiếp tục kiểm tra trial, seal, config và checkpoint. Hash lịch sử trong receipt được giữ nguyên.
- Khôi phục các helper đọc LOB trong `diagnostics/pressure_inspection.py` từ Git history trước `60e5f66`. Chúng là dependency của chẩn đoán Strategic và test R1. CLI Pressure đã nghỉ vẫn ở lịch sử Git.
- Mã bên trong owner lịch sử và native RLTE nằm ngoài phạm vi di chuyển. Nhánh `Paper` và remote vẫn giữ nguyên. Việc tái lập một lần chạy đã niêm phong cần checkout và artifacts đúng thời điểm đó.

## Xác nhận migration

| Kiểm tra | Kết quả |
|---|---|
| Di chuyển và đường dẫn | 35/35 script, 0 script Python ở gốc. Đổi trực tiếp 104 import ở lượt di chuyển, 10 vị trí suy ra root và 6 chuỗi backend R1. Sửa hai subprocess G → F/A. |
| Cú pháp, import và CLI | 75 tệp Python biên dịch, 38 module import, 25 entrypoint qua `--help`. |
| Pytest | 257 pass, 0 fail, 1 skip, 47 subtest pass. R1/R2 và Temporal20 chạy lại riêng sau rà soát cuối, 64 pass đã nằm trong tổng trên. |
| Bộ xác nhận bổ sung | 19 R1, 7 training Strategic20, 16 evaluator Flow, 7 specialist Flow, 15 training Strategic60 và 25 classifier60. Tổng 89 pass, 0 fail. |
| Frozen loading và resume | G/F/A20 và G/F/A60, static/temporal classifiers, normalizers, R1 trial 64 và R2 trial 71 nạp được. Đọc đủ sáu training resume files Strategic20/60. Synthetic Strategic60 kiểm tra interrupted resume với optimizer, RNG và cursor. |
| Parity | 135 bước CUDA từ observation lưu trước migration cho Strategic20/60. Route, feature trong bản ghi, xác suất, hysteresis và bytes action khớp chính xác. Với mỗi R1/R2, 8 observation lưu sẵn cho kết quả giống hệt phần triển khai số từ Paper, gồm weights, signals và actions. |
| Native smoke | 21 episode tạm, Strategic20 và Strategic60, 10 replay khớp chính xác giữa 1 và 8 worker. No-switch parity trên cả hai inventory. 18 transition được xác nhận trong batch đầu. Audit dải 4180037600–4180037607 sạch cục bộ. Bốn seed đã sử dụng. |
| Kiểm tra chỉ đọc | Phase4A kiểm tra 28.672 hàng t0. Phase4B v2 kiểm tra đủ năm policy, equivalence và frozen classifier. GFA60 xác minh receipt nguồn và 10.000 seed đã công bố. |
| Toàn vẹn | 44.542 tệp được bảo vệ giữ SHA-256 và tập đường dẫn, gồm đủ 44.327 tệp trong `regime_market_runs/`. |

17 ca legacy được để ngoài phạm vi chạy vì dùng seed đã ghi nhận hoặc yêu cầu huấn luyện fixture native. Các ca còn lại chạy theo tập con với đầu ra tạm. Tổng cộng 346 test pass, không tính các lượt chạy lại và 47 subtest. Smoke Phase4B yêu cầu một owner và seed riêng được cấp phép nên ca opt-in này được skip. Không chạy full training, BO96, 10K benchmark hay Dynamic pilot.

Migration không tiếp tục training hoặc BO trong owner lịch sử. Resume đã xác minh schema và đọc state cũ, còn config của run mới vẫn phải khớp đăng ký ban đầu. GFA60 10K có quy tắc reuse gắn với audit và owner đã công bố. CLI `--verify-only` xác minh nguồn, không khởi động lại cohort. Các script pilot được đóng băng tại owner gốc vẫn có thể yêu cầu checkout theo thời điểm công bố.

Baseline gồm 44.608 tệp. SHA-256 của inventory JSONL là `0087e69367f850a08914107ae4d2376da8453c741db284d0f07f202368f860e0`. Hash chung của hai tệp kết quả parity là `765575d8ad572d79e9b847f1cd3f3a264233ab173018874c9fcef8ce3efe5a26`. Log và bằng chứng tạm của lượt xác nhận nằm tại `/tmp/regimemoe-migration-bx2gozzp/` trong WSL.
