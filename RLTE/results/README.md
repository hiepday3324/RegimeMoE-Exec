# Kết quả xuất bản và nguồn gốc

| Nhóm | Bằng chứng |
|---|---|
| Stationary | `stationary/` lưu thống kê Hybrid-Temporal, Static-Old và G/F/A theo inventory, tách riêng các receipt tái lập hậu migration |
| Dynamic | `dynamic/` lưu đánh giá 15 giây của DualClock, Oracle15 và ba expert, cùng các bảng và hình đã niêm phong |
| Baseline | `external_baselines/` lưu các bảng bài báo, đối chiếu ghép cặp và hình của SL, TWAP và Heuristic POV |
| Ablation | `ablations/` lưu các tóm tắt hiện có của Stepwise, Binary 5s, FixedReset, Stationary DualClock, Flow và R1/R2. Phạm vi ablation trong bản thảo vẫn chờ xác nhận |
| Kiểm chứng | `verification/phase3v/` lưu báo cáo 512 tập, seed, kết quả đối chiếu và receipt nguồn |

[Bản đồ provenance](provenance.json) ghi SHA-256, đường dẫn gốc, receipt và vị trí của từng tệp trong kho. Các bảng và hình được sao chép nguyên byte. `source_receipt.json` là receipt từ producer gốc. Những đường dẫn chi tiết bên trong receipt và báo cáo cũ được giải từ owner đầy đủ trong kho.

Kho nghiên cứu nằm tại `D:/RegimeMoE-Exec-ResearchArchive-Phase3F-v1/`. Thư mục `original/` là cây Git trước dọn. Kiểm tra bằng `metadata/restore_precleanup.py --verify` hoặc chạy `--restore` với một đường dẫn mới nằm ngoài repository. Sau khi khôi phục, dùng môi trường gốc và quy trình chỉ đọc của producer trong bản sao đó. Raw episode, execution trace, dữ liệu classifier, mã cũ, các lần thử thất bại và kết quả âm đều nằm trong kho. [Hồ sơ Phase 3F](../docs/REPOSITORY_CLEANUP.md).
