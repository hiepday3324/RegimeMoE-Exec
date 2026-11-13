# Cấu trúc RegimeMoE trong RLTE

```text
RLTE/
├── config/ · initial_shape/ · limit_order_book/ · simulation/ · rl_files/
├── regimemoe/
│   ├── common/                      # Phân giải root, source và artifact
│   ├── training/{strategic20,strategic60,legacy}/
│   ├── routing/{r1,r2,static,temporal}/
│   └── environments/dynamic/
├── experiments/
│   ├── training/
│   ├── classification/
│   ├── optimization/
│   ├── stationary/
│   ├── dynamic/
│   └── ablations/
├── diagnostics/
├── tests/
├── docs/
├── notebooks/
└── regime_market_runs/
```

- Năm thư mục native RLTE ở đầu cây giữ simulator, config, initial book và actor-critic gốc. Dynamic là adapter của native RLTE.
- `regimemoe/` chứa logic dùng lại. Training của expert tách theo inventory. Kernel V6 và specialist vẫn được dùng trong cả hai pipeline. Các phiên bản R1/R2, Static và Temporal giữ interface và mục tiêu nghiên cứu riêng.
- `experiments/` chứa CLI. `classification/` lưu pipeline học regime, còn `training/` huấn luyện expert thực thi. `optimization/` chứa các thí nghiệm symbolic đã có. Router nhận diện regime. G/F/A học hành vi thực thi.
- `diagnostics/` chứa bộ phân tích offline và native audit. Các notebook lịch sử giữ vị trí và đường dẫn dữ liệu.
- Đặt source của nghiên cứu mới trong package tương ứng, thêm CLI bằng `python -m` và dùng một owner phẳng mới dưới `regime_market_runs/`. Kiểm tra cả sức chứa seed, không chỉ số seed thực thi. Artifact, seed manifest và receipt của mỗi run ở cùng owner. Dùng khóa và cơ chế publish của pipeline tương ứng.

## Đường dẫn và định danh

`regimemoe.common.paths` lấy root theo vị trí package và ánh xạ các tên source cũ. Artifact giữ nguyên đường dẫn trong owner. Đường dẫn lưu từ WSL hoặc Windows được phân giải trước khi đọc. Guard bên trong owner tiếp tục từ chối tham chiếu thoát ra ngoài.

Với frozen inference, hash source producer được đọc như metadata lịch sử. Hash checkpoint, trạng thái tensor, classifier, normalizer, dữ liệu, cấu hình và receipt vẫn được kiểm tra. Đăng ký run mới ghi source đang chạy. Resume của run đã đăng ký vẫn ràng buộc cấu hình, input và source snapshot của chính run đó.

Các script đã niêm phong trong `regime_market_runs/` giữ nguyên. Các script đó có thể cần snapshot checkout cũ, đúng byte của tệp từng nằm ngoài Git và đúng môi trường. Xem [bản đồ migration](MIGRATION_MAP.md) và [lệnh chạy](RUN_GUIDE.md).
