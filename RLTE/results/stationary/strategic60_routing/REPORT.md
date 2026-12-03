# Strategic60 · Static-Old60 và Hybrid-Temporal60

## A. Cấu hình đánh giá

Native Strategic60, SELL 60 lots, T=150 giây, bước 15 giây, 147 observation và 7 action components. StrategicAgent lấy hướng BUY/SELL tự nhiên và giữ hướng đó trong mỗi episode.

Hai policy chạy deterministic bằng CUDA với 8 simulator workers. Hybrid dùng Static-Old tại t=0 rồi dùng classifier temporal với cửa sổ ba observation và hai xác nhận liên tiếp.

Mỗi policy chạy native trên 10,000 seed từ 3,260,000,000 đến 3,260,009,999. Kiểm toán cục bộ rà 44,099 file và ghi nhận 23 khoảng trống đọc hoặc diễn giải dữ liệu. Lịch sử toàn cục là `unverified`.

| Frozen expert | Selected update | Checkpoint SHA-256 |
|---|---:|---|
| G | 320 | `556abbce08708f6e9fe75e06828b1e6adb275d6f3ea74904dcb5a6001ac356df` |
| F | 180 | `a2f0e12f9a9ce1b5280b283ec0201a9bd17ee6565665d0950e8db3ec56d42191` |
| A | 300 | `cc0a523d0ec2a67e424c1147d218ffca2adcb39214699101c28f05576350886a` |

| Frozen classifier | Model SHA-256 | Normalizer SHA-256 |
|---|---|---|
| Static-Old | `5735fe30641bd021c09aaac6fae8fea2936ec888fe39842bfc027c171ec96811` | `d26bad986b4b8615e3c300649000a61c67e31e07cebbf30c3c5993816116c603` |
| Temporal | `1bf3a6d7ceba245400691d863f493af7ff52874a622623a2b22600e99bcc28da` | `290810ef8c579061443d70e6370c422eb38d5e2da4cb67ec0aee8d4cb512db3f` |

## B. Native episode reward

| Policy | N | Mean | Sample std | Median | Min | Max | BUY mean | SELL mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static-Old60 | 10,000 | 0.346328 | 2.176285 | -0.758333 | -5.283333 | 4.783333 | 2.356680 | -1.712858 |
| Hybrid-Temporal60 | 10,000 | 0.346505 | 2.175744 | -0.766667 | -5.183333 | 4.783333 | 2.356031 | -1.711835 |

## C. So sánh theo cặp

Δ = Hybrid-Temporal60 − Static-Old60. Bootstrap percentile dùng 20.000 lượt lấy mẫu lại theo cặp seed nguyên vẹn. RNG gốc 20261106. Tie khi |Δ| ≤ 1e-12.

| Nhóm | N | Mean Δ | Median Δ | CI95% | Win / loss / tie | Cận dưới > −0,05 |
|---|---:|---:|---:|---|---|---|
| ALL | 10,000 | +0.000177 | +0.000000 | [-0.001380, +0.001758] | 2.74% / 3.09% / 94.17% | Có |
| BUY | 5,060 | -0.000649 | +0.000000 | [-0.003584, +0.002286] | 3.06% / 4.05% / 92.89% | Có |
| SELL | 4,940 | +0.001022 | +0.000000 | [+0.000125, +0.001964] | 2.41% / 2.11% / 95.49% | Có |

| Policy | Worst 5% mean | Thời gian hoàn thành (giây) | Passive fill | Switch / episode có switch | A-on-BUY | F-on-SELL |
|---|---:|---:|---:|---:|---:|---:|
| Static-Old60 | -2.980967 | 85.830 | 26.58% | 0 / 0 | 166 | 1,075 |
| Hybrid-Temporal60 | -2.965633 | 85.796 | 26.57% | 1,224 / 1,181 | 166 | 692 |

## D. Diễn giải

Dữ liệu ủng hộ việc duy trì hiệu năng trên benchmark stationary theo mốc chẩn đoán −0,05. CI95% bao gồm 0, nên chênh lệch trung bình chưa phân biệt được với 0. Mốc −0,05 mang tính thăm dò. Thiết kế này chưa xác lập biên non-inferiority có cơ sở khoa học.

349 seed có Δ âm. Mức giảm lớn nhất là -2.333333 tại seed 3260003456. Trung bình 5% Δ thấp nhất là -0.103667. Trung bình đuôi reward 5% thay đổi từ -2.980967 đến -2.965633.

Hybrid đổi expert trong 1,181/10,000 episode (11.81%). Phân bố gồm 8,819 episode đổi 0 lần, 1,138 episode đổi 1 lần, 43 episode đổi 2 lần. Các chuyển đổi gồm G→F 426, G→A 534, F→G 40, F→A 204, A→G 10, A→F 10.

Δ trung bình BUY và SELL khác dấu. Bảng CI theo hướng mô tả độ bất định trong từng nhóm. Thiết kế này không kiểm định tương tác giữa hai nhóm.

Benchmark cung cấp đối chứng stationary cho nghiên cứu dynamic-regime sau này. Hiệu năng khi hướng đổi giữa episode cần được đo bằng thí nghiệm riêng.

## E. Xác minh

20,000 episode hoàn tất, 10,000 cặp khớp chính xác t=0. 8,819 cặp gửi chuỗi action giống nhau suốt episode.

Smoke 24 episode và replay 4 episode khớp chính xác. Kiểm tra state/RNG native trên 200 quyết định smoke và replay.

Đối chiếu SHA-256 xác nhận 44,105 file gốc giữ nguyên. Chi tiết seed, metadata, kết quả theo episode và theo bước nằm trong các artifact cùng thư mục.
