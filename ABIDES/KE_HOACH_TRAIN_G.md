# Kế hoạch sửa các điểm không nhất quán của training G — 2026-10-30

Phạm vi đã được yêu cầu: giữ ABIDES và sửa workflow G standalone theo LN cơ sở trong RLTE. Không chuyển simulator, không thay baseline bằng LNVR, không chạy ngân sách nghiên cứu dài. Mốc đối chiếu là RLTE mục 4, 6.3 và phụ lục A.4; local RLTE code có khác biệt và được giữ thành chế độ `rlte-code` riêng.

## Thay đổi được trình bày trước khi triển khai

1. Thống nhất cấu hình CLI và Python API: mặc định `paper`, năm mức limit / bảy thành phần action, 400 update, 1280 complete episodes/update, raw advantage và full critic MSE, variance 1 → 0.1, final-update selection. Các lời gọi/test legacy phải chỉ định `rlte-code` rõ ràng; giữ evaluator đọc artifact cũ.
2. Sửa evaluator nạp chiều model từ metadata, đối chiếu limit_levels/action_dim, hỗ trợ artifact bốn và bảy chiều, giữ strict state-dict loading và bảo vệ output/holdout.
3. Paper dùng seed mới cho từng episode, kể cả calibration: một khoảng seed train liên tục, không lặp trong run, đủ ngân sách trước khi bắt đầu. Episode chưa commit được replay đúng khi resume. Metadata lưu khoảng seed gọn thay vì hàng trăm nghìn số; loader đọc cả danh sách cũ và khoảng mới. Legacy có lựa chọn replay rõ ràng.
4. Paper dùng fixed-units preprocessing với mean=0 và scale=[1,1,1,1,1,1e-4,10,10,10,10,10]: giữ năm feature tỷ lệ, đổi log-price-impact sang basis points, biểu diễn spread/direction/mid-price increments theo đơn vị 10 cents. Lưu tên feature, đơn vị và vector scale; không fit từ một trajectory inactive, không cần calibration (`normalizer_seeds=0`). Đây là thích nghi thang đo cho 11 feature ABIDES theo nguyên tắc chuẩn hóa từng feature trong A.6, không tuyên bố feature tương đương hay scale tối ưu. Giữ `training-inactive` là lựa chọn legacy rõ ràng.
5. Giữ batching theo complete episodes như công thức paper; ghi explicit batch unit, số transition thực và sequential collection. Không ép 12800 transitions vào ABIDES hay gọi đó là 128 workers. Không thay pipeline MoE cũ thành G mới một cách ngầm định.
6. Đồng bộ README, hướng dẫn, launcher paper và legacy, ý nghĩa checkpoint/selection, default seed/normalizer. Các smoke cũ được ghi đúng là legacy-style; không đổi hoặc ghi đè artifact cũ.
7. Kiểm thử loader bốn/bảy chiều, config, seed overlap/exhaustion, fixed feature units / legacy train-only preprocessing và resume tái lập; chạy nhóm regression G và smoke ABIDES CPU ngắn train → save → resume → standalone holdout. Báo riêng bằng chứng fixture, smoke, CUDA và ngân sách dài.

## Cách áp dụng an toàn

Checkout đích `/mnt/f/RegimeMoE-Exec` nằm ngoài vùng ghi của workspace MARLlib. Mã được chuẩn bị và kiểm thử trong bản sao `/tmp/g-ln-fix-20261030-xlbkubo8/repo`. Khi áp dụng, kiểm tra hash từng file gốc để không ghi đè thay đổi đồng thời, giữ bản sao trước sửa; quyền ghi checkout đích được yêu cầu qua sandbox ở bước áp dụng.

## Kết quả kiểm tra

Đã triển khai cấu hình chung, seed fresh với range gọn, fixed-units preprocessing, loader theo metadata và tài liệu paper/legacy nhất quán. 101 kiểm thử tập trung passed (4 dependency/deprecation warnings). Smoke ABIDES Xu CPU: 2 update, 2 episode, 18 transitions, 7 thành phần action; resume sau hoàn tất, holdout mới và đánh giá artifact bốn thành phần cũ đều thành công. Xem [bằng chứng và lệnh](results/generalist-paper-fix-20261030/VERIFICATION.md).

Đường MoE legacy và môi trường ABIDES không thay đổi. Seed test nội bộ 2000000 chạy đủ 78 bước nhưng còn 2 cổ phần, được ghi theo penalty hiện có; vì vậy không dùng smoke này làm bằng chứng khắc phục terminal-fill/timing. Chưa chạy CUDA hay ngân sách nghiên cứu dài. Các artifact 20261028 vẫn giữ nguyên và chỉ chứng minh workflow legacy trước đây.
