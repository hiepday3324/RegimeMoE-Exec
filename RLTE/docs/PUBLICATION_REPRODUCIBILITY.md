# Tái lập RegimeMoE-Exec

Chạy các module từ thư mục RLTE bằng môi trường Python đã cài các dependency của dự án. Với CUDA, đặt `CUBLAS_WORKSPACE_CONFIG=:4096:8` theo cấu hình deterministic của gói mô hình. Ba cấu hình trong `experiments/protocols/` ghi SHA-256 của nguồn lịch sử dùng để trích tham số. Trình nạp kiểm tra SHA-256 của chính các cấu hình này. Các đường dẫn trong phần provenance dùng để tra cứu khi kiểm toán.

## Huấn luyện expert

| Bước | Strategic20 | Strategic60 |
|---|---|---|
| G từ khởi tạo mới | `experiments.training.train_strategic_generalist` | `experiments.training.train_strategic60_generalist` |
| F/A từ G đã chọn | `experiments.training.train_strategic_specialists` | `experiments.training.train_strategic60_specialists` |

`expert_training.json` chứa cấu hình thực tế của G400/F-A300 và sáu phân vùng seed cho mỗi inventory. G huấn luyện 400 update, mỗi update 1.280 episode, với learning rate 0,0005. F/A huấn luyện 300 update mỗi expert, mỗi update 1.280 trajectory đủ điều kiện BUY hoặc SELL, với learning rate 0,0001. Cả hai dùng actor và critic Adam riêng, epsilon 1e-5, clip gradient ở 1 và giữ hàm reward RLTE. Validation deterministic mỗi 20 update dùng 100 episode cho G và 300 cho mỗi specialist. F/A bắt đầu từ hai bản sao độc lập của G có validation tốt nhất, khởi tạo optimizer riêng và đưa checkpoint kế thừa tại update 0 vào quy trình chọn.

Để đăng ký nghiên cứu mới, cung cấp `--output-dir` dành riêng và `--seed-offset` cho cả pipeline. Giữ cùng offset và cấu hình khi resume. `--then-specialists` chuyển checkpoint G đã chọn sang một owner F/A riêng. Khi chạy F/A riêng, `--generalist-checkpoint` chọn bản xuất G đã hoàn thành ở pipeline mới hoặc ở một owner lịch sử để xác minh bằng loader gốc. Bỏ tùy chọn này để dùng G280 hoặc G320 đã xác thực từ `models/`. Vẫn cần phân vùng mới, đã qua kiểm tra va chạm. Chế độ `--preflight-only` của Strategic60 kiểm tra cấu hình và seed trước khi đăng ký. Các phân vùng đã công bố vẫn được bảo vệ ngay cả trong bản sao không có lịch sử.

## Huấn luyện classifier

```bash
python -B -m experiments.classification.reproduce_classifiers --family temporal_5s --inventory 60 --describe
```

`classifier_training.json` ghi phân vùng và các tham số gốc. Khi chủ động tái lập, chọn `--collect` hoặc `--fit-from INPUT`, thêm `--reproduce-published` và một `--output-dir regime_market_runs/publication_classifier_<name>` mới. `--collect` chạy simulator. `--fit-from` dùng tập dữ liệu có receipt hoặc bản sao đúng SHA-256 của dữ liệu đã công bố, sau đó xuất tham số và chẩn đoán vào `fit.json` trong owner mới.

| Họ mô hình | Dữ liệu và quy tắc |
|---|---|
| Static-15s, Strategic20 | Một dòng trước hành động tại t=0 mỗi seed, 256 development và 512 secondary. Dùng moments Phase1 đã đóng băng, lấy từ bundle. Có thể truyền trực tiếp bản sao `classification_predictions.csv` đã niêm phong. Quyết định ngưỡng dựa trên dự đoán out-of-fold của development. |
| Static-15s, Strategic60 | 1.024 episode G cho chuẩn hóa trên mọi quan sát hợp lệ. Fit logistic với 256 reset development, đánh giá secondary trên 512 reset, giữ ngưỡng A ≤ 0,20 và F ≥ 0,60. |
| Temporal-15s | 512 seed train và 128 seed development, mỗi seed có G, F, A và Static-Old. Dùng rolling ba quan sát, trọng số theo regime, policy nguồn, episode và quyết định. Fit trên train với chia fold theo seed. Giữ hai lần xác nhận cho Strategic20. Tùy chọn `--select-hysteresis` tái lập so sánh 2 và 3 xác nhận theo reward native trên development cho Strategic60, dùng Temporal ngay tại reset như producer gốc. |
| Temporal-5s | Với mỗi inventory, 336 train, 112 development và 224 test, từng seed chạy G, F và A. Giữ lịch Stationary, fixed và seeded-random theo chỉ số seed. Fit normalization và logistic trên train, xét cửa sổ 3/7 và C 0,1/1/10 theo Brier có trọng số trên development. Giữ thứ tự phá hòa theo cửa sổ ngắn hơn rồi C nhỏ hơn. |

Tập dữ liệu đã công bố dùng cho Temporal-15s có tên `train_observations.npz` và `development_observations.npz`. Temporal-5s dùng `train.npz`, `development.npz` và `test.npz` theo từng inventory. Bộ thu mới giữ thứ tự mẫu và suy luận batch-one, chạy từng episode lần lượt. Việc kiểm chứng Phase 3E chỉ dùng các quan sát đã lưu và fixture.

## Chuẩn bị cohort đánh giá

```bash
python -B -m experiments.protocols.prepare_evaluation --study dynamic --inventory 60 --scenario S4 \
  --reproduce-published --output-dir regime_market_runs/publication_evaluation_dynamic60_s4
```

Lệnh chuẩn bị tạo `seeds.json` và `registration.json`. Dùng **cùng tệp seed cho mọi policy trong ô đánh giá**. Chọn `--research-seeds PATH` để đăng ký seed mới qua kiểm tra phân vùng đã công bố và audit lịch sử cục bộ. Hồ sơ nghiên cứu mới có thêm `seed_audit.json`. Receipt ghi hình thức đăng ký và phạm vi lịch sử toàn cục là `unverified`.

- Stationary dùng `experiments.stationary.evaluate_stationary` cho G, F, A, Static-Old và Hybrid-Temporal.
- Dynamic dùng `experiments.dynamic.evaluate_dual_clock` cho G15, F15, A15, DualClock MoE và Oracle15.
- SL, TWAP và Heuristic POV dùng `experiments.baselines.evaluate_baselines`. Chọn `--study baselines` để chuẩn bị cohort khớp với Stationary hoặc Dynamic.

Mỗi runner nhận `--inventory`, `--policy`, `--seeds` và một `--output` JSONL chưa tồn tại. Dynamic và baseline còn nhận `--scenario`. `evaluation.json` ghi cấu hình thị trường, định nghĩa reward, lịch đảo chiều và đăng ký thống kê. Hai inventory Stationary dùng hai cohort riêng. Dynamic dùng cùng danh sách 10.000 seed ở các scenario và hai inventory. Khi so sánh ghép cặp, giữ quan hệ này trong mỗi lượt bootstrap.

## Xác minh kết quả lịch sử và ablation

Luồng xác minh lịch sử chạy từ cây đầy đủ trong kho nghiên cứu, gồm receipt, hash, tape và revision của producer. [Bản đồ kết quả và hướng dẫn khôi phục](../results/README.md) chỉ rõ đường dẫn tới Stationary, Dynamic, baseline và Phase 3V. Đối chiếu các kết quả cũ bằng script, dữ liệu và môi trường tương ứng trong cây đó.

Sổ `experiments/protocols/historical_seed_reservations.json` ghi hợp các khoảng seed phát hiện bởi bộ audit trước khi dọn. Cơ chế đăng ký seed hiện có tiếp tục đọc sổ này và các run cục bộ mới. Các khoảng được giữ đúng biên và `global_history=unverified` được giữ nguyên.

Phạm vi ablation vẫn chờ xác nhận. Kho lưu các owner, mã và thử nghiệm Flow20 A1/A1I/A2/A3, R1/R2/BO, Static/Stepwise/Temporal60 và các so sánh Dynamic 5s. Các tóm tắt chọn lọc trong `results/ablations/` có provenance riêng.
