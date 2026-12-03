# Cấu trúc RegimeMoE-Exec trong RLTE

```text
RLTE/
├── config/
├── initial_shape/
├── limit_order_book/
├── simulation/
├── rl_files/
├── regimemoe/
├── models/
├── experiments/
├── results/
├── tests/
├── docs/
└── regime_market_runs/
```

- `config/`, `initial_shape/`, `limit_order_book/`, `simulation/` và `rl_files/` giữ toàn bộ tệp nguồn và tài sản native RLTE. `rl_files/MOE.py` chứa kiến trúc Logistic-Normal dùng cho expert.
- `regimemoe/` chứa loader đóng băng, feature và kernel huấn luyện, Stationary, Dynamic DualClock và baseline. Một số module mang tên lịch sử vẫn cung cấp hàm dùng chung cho huấn luyện, trích đặc trưng và kiểm tra seed.
- `models/` giữ 23 tệp đã xác minh của gói Phase 3A. `experiments/` cung cấp entry point cho expert, classifier, các đánh giá và protocol.
- `results/` chứa bản sao nguyên byte của kết quả đã chọn cùng bản đồ nguồn. `regime_market_runs/` là nơi lưu đầu ra cục bộ của lần chạy mới.

Kho nghiên cứu giữ nguyên bố cục trước dọn, gồm mã các producer, Git, dữ liệu gốc và mọi kết quả ablation. Xem [chạy và tái lập](RUN_GUIDE.md), [kết quả](../results/README.md) và [báo cáo dọn repository](REPOSITORY_CLEANUP.md).
