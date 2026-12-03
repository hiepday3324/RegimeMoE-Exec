# Phase 3V — Kiểm chứng tương đương native

**Kết luận chung: PASS trên phạm vi tham chiếu đã lưu.** Cả 512 tập kiểm chứng chính hoàn tất trong gói xuất bản độc lập. Mọi trường đối chiếu khớp chính xác. Độ lệch tuyệt đối lớn nhất giữa bản ghi mới và bản ghi niêm phong là **0**. Có **0** lỗi chạy, **0** lượt trùng và **0** lần chạy lại runner lịch sử.

## Cấu hình và seed

| Thành phần | Cấu hình đã kiểm chứng | Số ô | Tập native | Kết quả |
|---|---|---:|---:|---|
| Stationary | Strategic20/60 × G, F, A, Static-Old, Hybrid-Temporal | 10 | 80 | PASS |
| Dynamic | Strategic20/60 × S1/S4/S5 × G15, F15, A15, DualClock MoE, Oracle15 | 30 | 240 | PASS |
| SL | Strategic20/60 × Stationary/S1/S4/S5 | 8 | 64 | PASS |
| TWAP | Strategic20/60 × Stationary/S1/S4/S5 | 8 | 64 | PASS |
| Heuristic POV | Strategic20/60 × Stationary/S1/S4/S5 | 8 | 64 | PASS |
| **Tổng** | | **64** | **512** | **PASS** |

Mỗi ô dùng đúng tám seed đã đánh giá, gồm bốn BUY và bốn SELL. Việc chọn seed dùng dữ liệu niêm phong trước lượt native đầu tiên. Ứng viên được xếp theo các kiểu bao phủ có trong kho, gồm hoàn tất sớm, khớp một phần, thanh lý, đảo chiều đã thực thi hoặc được quan sát, và đổi chuyên gia. Seed nhỏ nhất được ưu tiên khi mức bao phủ bằng nhau. Đây là mẫu kiểm tra hồi quy theo cấu hình.

Danh sách đầy đủ từng seed, nguồn và phạm vi bao phủ nằm trong [seeds.csv](comparisons/seeds.csv) và [manifest chốt trước khi chạy](manifests/selection.json). Kết quả từng ô nằm trong [cell_results.csv](comparisons/cell_results.csv).

Các cấu hình giữ hướng thực thi SELL, khởi động thị trường 15 giây, thời hạn 150 giây và nhịp thực thi 15 giây. StrategicAgent dùng lệnh thị trường 1 lot, lệnh giới hạn 2 lots và nhịp 3 giây. Stationary giữ nguyên hướng. Lịch đảo chiều Dynamic lần lượt là S1 `[75]`, S4 `[36,111]`, S5 `[36,75,114]`. DualClock duy trì lịch sử ba quan sát cách nhau 5 giây và chỉ chấm Temporal tại biên thực thi 15 giây. POV dùng tỷ lệ trên tổng khối lượng 10% với Strategic20 và 30% với Strategic60, tương ứng hệ số trên khối lượng ngoại sinh `1/9` và `3/7`.

## Nguồn tham chiếu

| Nguồn niêm phong | Bản ghi chính | SHA-256 của receipt |
|---|---|---|
| `strategic20_10k_reproduction_postmigration_v1` | `rollouts.sqlite3`, receipt EXACT PASS với kho Stationary gốc | `c863ae12ebbda9ffae07a6f215546300976a5f4989eba002cce9457d7ef512d2` |
| `strategic60_10k_reproduction_postmigration_v1` | `rollouts.sqlite3`, receipt EXACT PASS với kho Stationary gốc | `c62cad0f158443ee742c622dddfcca91997958f863cc7043ea397ac22ec4fcfd` |
| `dynamic_dual_clock_final_10k_v1` | Phân vùng `decisions/*.npz` và `episodes/native_episode_summary.csv` | `f5936d34bc0492407c4c0f03127d0a298025f18ac7ac73ff571fac1ddf48c4a1` |
| `external_baseline_final_10k_v1` | CSV tóm tắt và khối SQLite chứa trace cho từng episode | `da7bd7582e438a25bf4d5c23affb90e499013c9e1786db12886310c6effb5ed5` |

[Danh mục nguồn](manifests/source_artifacts.json) ghi đủ 464 đường dẫn và SHA-256, gồm archive, receipt, cấu hình và manifest seed được dùng. Bộ chọn kiểm tra hash bản ghi SQLite, hash trace nén sau giải nén và hash từng mảng NPZ theo định dạng tương ứng. [Bản ghi tham chiếu đã chọn](references/expected.jsonl) được chốt trước khi chạy. Manifest của gói mô hình có SHA-256 `8a0ce37cec855742c97e966b839ce8f3d24215c07d3058fa128e536fc3b63b22`.

## Kết quả đối chiếu theo trường

| Thành phần | Phạm vi khớp | Độ lệch lớn nhất |
|---|---|---:|
| Stationary | 531 quyết định. Hướng ban đầu, SHA-256 quan sát trước/sau bước, thời điểm, đặc trưng và xác suất đã lưu, đề cử và chuyển chuyên gia, hành động, tồn kho, reward, tỷ lệ khớp thụ động, thời điểm kết thúc | 0 |
| Dynamic | 1.564 quyết định và 1.640 lần gọi thực thi. Năm hash khởi tạo, quan sát 15s, tick router, đặc trưng và xác suất, chuyên gia, hành động, đảo chiều, 4.451 yêu cầu lệnh, 2.962 chân khớp có giá, tồn kho, bid tham chiếu, thanh lý, reward và kết thúc | 0 |
| SL / TWAP / Heuristic POV | Tất cả trường của 192 bản tóm tắt và trace, gồm 1.446 lần gọi thực thi và 3.845 chân khớp có giá. Các trường gồm biên quan sát, lệnh và hủy, giá, khối lượng, đảo chiều, tồn kho, thanh lý, reward cùng 653 quyết định POV có khối lượng ngoại sinh tích lũy và mục tiêu thực thi | 0 |

Có **394.776 giá trị vô hướng** được đối chiếu, trong đó **333.683 giá trị số**. Trường rời rạc, hash và biểu diễn IEEE-754 đã lưu được đối chiếu chính xác, gồm dấu của số 0. Sentinel NaN mang nghĩa thiếu được ánh xạ về null. Không có sự kiện phân kỳ trong [bảng theo trường](comparisons/field_level.csv) và [bản ghi phân kỳ](comparisons/first_divergences.json).

Reward đối chiếu trực tiếp đạt độ lệch 0 ở cả ba nhóm. Sai số lớn nhất khi *tái tính riêng* reward từ từng chân khớp có giá là `4,440892098500626e-16` ở Dynamic và POV, `8,881784197001252e-16` ở SL và TWAP. Kiểm tra kế toán này dùng các ngưỡng gốc `1e-10` ở bước đối chiếu số của Dynamic và `1e-12` cho baseline. Có 76 tập Dynamic và 127 tập baseline có thanh lý cuối kỳ đã đối chiếu bằng chân khớp thật. [Đối chiếu độc lập](comparisons/independent_cross_checks.json).

Trong 93 ca đảo chiều Dynamic trùng biên thực thi, hàng đợi đã phát đúng thứ tự ưu tiên quan sát `−1`, gọi thực thi `0`, StrategicAgent `2`. Cả 557 tick trung gian của DualClock giữ nguyên fingerprint của các hàng độ sâu đọc trực tiếp, trạng thái RNG, hàng đợi, lệnh mở và tài khoản được kiểm tra. Có 48 lần chấm Static lúc reset và 254 lần chấm Temporal tại biên thực thi. Mọi tick trung gian đều giữ xác suất ở trạng thái chưa chấm và khớp trace đã niêm phong.

## Kiểm chứng bộ thu thập classifier

**PASS với 18 lượt khởi tạo riêng**, gồm 16 tập hoàn chỉnh và hai lượt chỉ reset. Các lượt này tạo 175 bản quan sát hoặc đặc trưng để đối chiếu. Không có lần fit hoặc cập nhật trọng số.

| Bộ thu thập | Seed và policy nguồn | Lượt | Quan sát | Kết quả |
|---|---|---:|---:|---|
| Static-15s Strategic20 | G, `430000000` SELL và `430000001` BUY, development OOF | 2 chỉ reset | 2 | Nhãn, vector thô và chuẩn hóa khớp |
| Static-15s Strategic60 | G, `3000000000` BUY và `3000000001` SELL, calibration | 2 | 13 | Quan sát, hash, nhãn, đặc trưng và thời điểm khớp |
| Temporal-15s Strategic20/60 | `3310000001` BUY/train và `3190000000` SELL/development, mỗi seed với G/F/A/Static-Old | 8 | 51 | Quan sát, hash, nhãn và thời điểm khớp. Đặc trưng rolling tái dựng từ quan sát lưu cũng khớp |
| Temporal-5s Strategic20 | `3946700007` G/Stationary, `3946710030` F/fixed2, `3946720082` A/random2 | 3 | Xem tổng bên dưới | PASS cho TRAIN, DEVELOPMENT và TEST |
| Temporal-5s Strategic60 | `3946740013` G/random3, `3946750000` F/Stationary, `3946760002` A/fixed2 | 3 | 109 cho cả hai inventory | Quan sát, thời điểm, nhãn, đặc trưng hai cửa sổ và metadata khớp |

Nguồn thu thập gồm `strategic20_phase4a_causal_feasibility_v1/classification_predictions.csv`, tape calibration của `strategic60_causal_selector_classifier_v1`, các NPZ của Temporal-15s Strategic20/60 và các tập đã niêm phong trong `regime_classifier_5s_v1/data/`. [Danh mục SHA-256 đầy đủ](manifests/source_artifacts.json).

## Chạy độc lập và giới hạn

Mọi lượt đã chạy từ cùng một thư mục WSL tạm, với bốn worker, Python 3.11.0, NumPy 1.26.4, PyTorch 2.2.2+cu121 và RTX 3060. Gói tạm chứa mã xuất bản cần dùng, 23 tệp mô hình và cấu hình đóng băng, các protocol, `initial_shape/noise_flow_65.npz` và mã ghi kiểm chứng. Các worker chỉ nhận danh sách job. Gói tạm thiếu cả `regime_market_runs/` lẫn `.git`, và chốt kiểm tra đường dẫn từ chối truy cập kho gốc hoặc gọi Git. [Manifest bản sao và hash](manifests/standalone_copy.json).

- Tape Stationary có hash quan sát và tồn kho theo bước. Kho thiếu sổ lệnh hoặc RNG tại reset, chân khớp có giá, bid tham chiếu và cờ cùng số lượng thanh lý độc lập. 32 tập đến 150 giây chỉ được tính vào bao phủ thời hạn.
- Tape Dynamic đủ để đối chiếu năm hash reset, các mốc, quan sát và sự kiện thực thi được lưu. Kho thiếu log toàn bộ các chuyển trạng thái sổ lệnh sau reset và vector chuẩn hóa router theo từng tick. Đã ghi vector chuẩn hóa mới và so sánh đặc trưng thô cùng xác suất với kho.
- Tape baseline lưu giá bid/ask lúc gọi lệnh, thứ tự lệnh và chân khớp, mốc quan sát, cùng số batch. Kho thiếu ảnh chụp LOB và RNG đầy đủ, lịch sử từng sự kiện ngoại sinh và toàn bộ danh tính giao dịch trong ledger POV. PASS áp dụng cho trace và các bất biến đã kiểm tra.
- CSV Static20 lưu nhãn và đặc trưng reset, còn quan sát thô vắng mặt. Mốc 0 giây của hai probe này đến từ định nghĩa thu thập reset. Kết quả bitwise được xác lập trên cấu hình CUDA đã ghi.

## Toàn vẹn

SHA-256 trước và sau khớp cho **50.416/50.416** tệp có trước, tổng cộng 7.632.804.435 byte, gồm **23/23** tệp của gói mô hình. Có 0 tệp bị đổi, 0 tệp bị thiếu và 0 tệp mới bên ngoài thư mục kiểm chứng trong cây RLTE. Branch `RegimeMoE-Execution`, HEAD `932dd55a3a074423121210d8ca5232136c915ad7`, index và 12 refs ngoài Codex khớp. Trạng thái các thay đổi có từ trước được giữ nguyên. [Kiểm tra toàn vẹn](manifests/integrity.json) · [Kiểm tra Git](manifests/git_provenance.json).
