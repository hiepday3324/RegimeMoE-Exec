# Đối chiếu luồng công thức — RegimeMoE(1).pdf

Tài liệu chuẩn: **Luồng Logic dự án**, 27/09/2026, công thức (1)–(111),
được xác định theo ảnh đối chiếu người dùng gửi. Không dùng công thức tích trong
Methodology của Report2.pdf cho router này.

| Công thức | Code trong abides_gym/execution | Cách thực hiện |
|---|---|---|
| (5)–(15) | actor_critic.py, distributions.py, LearnedExpert.act | Gaussian → thêm logit 0 → softmax; phép nghịch log(a_k/a_last) |
| (16)–(30) | RegimeMoEPolicy | Ba expert độc lập, cùng kiến trúc, cùng quan sát |
| (31)–(35) | ObservableSignals, SignalNormalizer | Lấy tín hiệu, z-score bằng thống kê chỉ từ train |
| (36)–(46) | SymbolicRouter.route | theta và tau dương riêng cho từng tín hiệu; sigmoid hai hướng |
| (47)–(55) | SymbolicRouter.route | alpha=softmax(beta); EF=sum(alpha*mF), EA=sum(alpha*mA) |
| (56)–(69) | SymbolicRouter.route | EG=1-abs(EF-EA); chia ba bằng chứng cho tổng |
| (70)–(77) | RegimeMoEPolicy.act | Trộn allocation đã lấy mẫu: weights @ actions |
| (78)–(83) | learning.run_training | Giữ luồng G → copy F/A → fine-tune → freeze |
| (84)–(91) | learning.calibrate_router | BO đúng 9 biến beta[3], theta[3], tau[3]; chỉ dùng validation |
| (92)–(111) | load_bundle, LearnedExpert, RegimeMoEPolicy | Nạp thống kê và tham số cố định; không update khi inference |

## Phạm vi sửa

Không thay thuật toán train expert, cách phân nhóm F/A, reward hay simulator.
Gaussian covariance cố định 0.25*I là một trường hợp của Sigma trong công thức
(7); tài liệu luồng toán học này không yêu cầu covariance phụ thuộc trạng thái.
Không cần thay actor chỉ vì Methodology của Report2 dùng ký hiệu khác.

Chuẩn hóa router và chuẩn hóa observation cho actor là **hai bộ thống kê riêng**.
Router fit trên các bước có dữ liệu hợp lệ khi G chạy trên seed train. Thống kê
được lưu trong manifest; validation/test không fit lại. Nếu feature có std=0,
scale=1 là xử lý suy biến được công bố, không phải công thức bổ sung của draft.

MOF trong ABIDES hiện là dữ liệu aggressive trade flow sẵn có, bao gồm cả limit
order khớp ngay. Đây vẫn là proxy đầu vào, không thể khẳng định là dữ liệu chỉ từ
market orders. F/A vẫn là proxy dựa trên fundamental của bản trước. Những lựa
chọn về dữ liệu này không được ngụy trang thành nội dung đã quy định trong draft.

Checkpoint v1 bị từ chối vì dùng công thức router khác và thiếu thống kê z-score.
Script calibrate_execution.py giữ nguyên từng byte trọng số expert, tạo checkpoint
v2 mới sau khi fit thống kê train và tối ưu router. Bản v1 được giữ để truy nguyên.

Bộ kiểm thử gồm giá trị tính tay cho bằng chứng xung đột, z-score, softness riêng,
softmax trọng số, điều kiện theta/tau dương, phép logistic và checkpoint round-trip.

## Kiểm tra bản sửa

80 tests passed (Python 3.8), gồm 14 tests native và 66 tests starter.
Đã fit chuẩn hóa từ 102 quan sát hợp lệ chỉ từ seed train.
Đã chạy 4 lượt BO, mỗi lượt đủ 9 tham số, trên seed validation 19–20.
Trọng số F/G/A khớp byte-for-byte với checkpoint cũ.

| Seed | Policy | Đã bán / 1000 | Reward |
|---|---|---:|---:|
| 21 | moe | 139 | -887.9015 |
| 22 | moe | 985 | -51.7350 |
| 21 | single | 139 | -887.9015 |
| 22 | single | 997 | -44.0990 |

Đây là smoke test trên seed đã dùng trước, không phải kết quả chứng minh hiệu quả MoE.

Nạp checkpoint v2 và chạy lại seed 22 cho reward -51.735, khớp lượt calibration.
