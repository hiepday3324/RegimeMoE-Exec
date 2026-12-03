# Phase 3F — Dọn repository

Kho nghiên cứu nằm ở `D:/RegimeMoE-Exec-ResearchArchive-Phase3F-v1/`. Bản sao trước dọn gồm 51,924 tệp với 7,904,378,028 byte, kể cả Git. `metadata/original_manifest.json` lưu từng đường dẫn và SHA-256. Thử khôi phục riêng đã đối chiếu 1,381 tệp, chạy `git fsck --full --no-dangling`, đọc lại SQLite/NPZ và xác minh receipt Phase 3V. Bộ kiểm tra gốc của Stationary chạy ở chế độ chỉ đọc trên cây lưu trữ.

Cây xuất bản giữ simulator, hai asset khởi tạo, kiến trúc Logistic-Normal, kernel G/F/A, các pipeline classifier và đánh giá, 23 tệp mô hình đóng băng và các kiểm thử offline. Mã numerics của R1 và một số module mang tên legacy tiếp tục phục vụ feature, kernel hoặc kiểm tra seed. Bộ fixture chỉ thay danh sách thư mục copy để phản ánh cây xuất bản.

Có 50,335 tệp gốc chỉ nằm trong kho sau khi dọn. Bản kê từng đường dẫn giữ lại, chuyển vào kho hoặc cập nhật nằm trong `metadata/cleanup_plan.json` và `metadata/final_integrity.json`. Dữ liệu raw, checkpoint cũ, thí nghiệm chưa thành công và mã ablation còn trong cây đầy đủ. Phạm vi ablation của bản thảo vẫn chờ xác nhận.

Các bảng và hình trong `results/` dùng đúng byte nguồn. Sổ seed công bố giữ 39,041 khoảng seed mà bộ audit trước dọn phát hiện. Phạm vi lịch sử toàn cục vẫn là `unverified`.

Xem [sơ đồ nguồn kết quả](../results/README.md) và [hướng dẫn chạy](RUN_GUIDE.md). Kết quả kiểm thử, thống kê dung lượng sau dọn và trạng thái Git có trong hồ sơ `metadata/final_integrity.json` của kho.
