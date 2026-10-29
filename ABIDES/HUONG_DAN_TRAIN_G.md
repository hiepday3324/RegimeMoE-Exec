# Huấn luyện G độc lập theo LN trong bài RLTE

Trainer `train_generalist.py` giữ ABIDES và dùng LN cơ sở trong bài RLTE làm
mốc cho kiến trúc, khởi tạo, loss và lịch exploration. CLI và Python API cùng
mặc định `paper`; các lệnh dưới ghi rõ chế độ để tránh nhầm với `rlte-code`.
Đường `train_execution.py` của MoE vẫn dùng G legacy riêng và không tự động
chuyển sang cấu hình standalone này. Xem [kế hoạch sửa](KE_HOACH_TRAIN_G.md).

## Cấu hình paper và legacy

| Nội dung | `paper` mặc định | `rlte-code` khi chọn rõ |
| --- | --- | --- |
| Actor / critic | Hai mạng riêng 2×128, Tanh | Hai mạng riêng 2×128, Tanh |
| Gain orthogonal | 0.01; riêng output actor 1e-5 | Hidden √2, output critic 1, output actor 1e-5 |
| Bias output actor | Toàn −1 | −1, riêng latent cuối +1 |
| Số mức limit / thành phần action | 5 / 7 | 2 / 4 |
| Exploration | Variance tuyến tính 1 → 0.1; std là căn variance | Std tuyến tính 1 → 0.32 |
| Advantage | Raw, detach | Chuẩn hóa mean / sample std |
| Hệ số MSE critic trong tổng loss | 1 | 0.25 |
| Optimizer | Adam lr=5e-4, eps=1e-5 | Adam lr=5e-4, eps=1e-5 |
| Update / episode mỗi update | 400 / 1.280 | 2 / 2 |
| Seed strategy | `fresh` | `replay` |
| Observation normalization | `fixed-units` | `training-inactive` |
| Số seed calibration | 0 | 1 |
| Chọn model xuất `G.pt` | Update cuối | Reward validation trung bình cao nhất |
| Chu kỳ validation | Update cuối | Mỗi update |

Hai chế độ dùng return không discount, một bước optimizer mỗi batch và
không PPO clipping hay gradient clipping. Inference deterministic là
`softmax([mu, 0])`, tức biến đổi mean Gaussian, không phải kỳ vọng của phân
phối Logistic-Normal sau biến đổi. `paper` xuất model cuối dù reward
validation ở một update trước cao hơn; test không chọn checkpoint.

Đối chiếu paper dựa vào mục 4, mục 6.3, phụ lục A.4 và bảng A4–A5 của RLTE.
`rlte-code` mô tả source tham chiếu RLTE local, không phải bằng chứng source
chính thức của tác giả hay một run SOTA đã hoàn tất. LNVR học variance trong
phụ lục A.8 là biến thể riêng; trainer này dùng LN với variance schedule.

## Quan sát và seed

`fixed-units` không fit normalizer từ trajectory. Nó dùng mean bằng zero và
vector scale lưu vào artifact:

```text
[1, 1, 1, 1, 1, 1e-4, 10, 10, 10, 10, 10]
```

Theo thứ tự 11 feature ABIDES, năm giá trị đầu là holdings/time/difference
ratios và hai imbalance; giữ nguyên thang đo của chúng. Log-price-impact
được chia cho `1e-4` để biểu diễn theo basis points. Spread, direction feature
và ba mid-price increments được chia cho `10` cents. Đây là thích nghi đơn
vị feature cho ABIDES theo nguyên tắc chuẩn hóa từng feature; không khẳng
định observation giống RLTE hoặc các scale này tối ưu cho lợi nhuận.

Chế độ `training-inactive` vẫn fit từ các episode inactive của train rồi
đóng băng mean/scale trước learning và holdout; đây là lựa chọn legacy rõ
ràng. Đánh giá luôn đọc preprocessing đã lưu trong artifact, không áp lại
mặc định mới lên model cũ.

`--seed` điều khiển khởi tạo và lấy mẫu policy. `--train-start` bắt đầu dải
market seeds. Với `--seed-strategy fresh`, mỗi episode lấy seed kế tiếp, không
lặp lại seed của episode đã commit. Nếu có calibration, các seed đầu dành
riêng cho calibration. Khi ngắt giữa update, resume chạy lại phần chưa commit
với đúng seeds và trạng thái RNG của checkpoint.

Mặc định `paper` không cần `--train-seeds`: trainer tự dành đủ seed cho ngân
sách, tức 512.000 seed với 400 × 1.280 episode và không calibration. Nếu chỉ
định số seed không đủ, trainer báo lỗi trước khi tạo output. Artifact fresh
lưu dải gọn `{start, count}`; evaluator cũng đọc được danh sách seed ở
artifact cũ. Toàn bộ dải train được dành riêng, kể cả seed chưa dùng, phải
tách khỏi validation, test và holdout. `replay` lấy mẫu có hoàn lại từ pool
train, mặc định 1.024 seed cho `rlte-code`.

## Chuẩn bị

Chạy từ thư mục gốc `RegimeMoE-Exec` trong môi trường Python đã có phụ thuộc
ABIDES, NumPy và PyTorch:

```bash
conda activate abides
python ABIDES/train_generalist.py --help
python ABIDES/evaluate_generalist.py --help
python ABIDES/check_execution_device.py --device cpu
```

Hướng dẫn khôi phục môi trường nằm ở [README gốc](../README.md). Chọn output
mới; trainer từ chối dùng lại thư mục có dữ liệu nếu thiếu `--resume`.

## Smoke CPU ngắn

Lệnh này là ví dụ chạy mới: hai update, mỗi update đúng một episode train,
một episode validation ở update cuối và một episode test nội bộ. Không có
rollout fit normalizer. Thời gian và số transition phụ thuộc episode ABIDES:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-smoke-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2
```

Train dùng market seeds 7 và 8; validation dùng 1000000, test dùng 2000000.
Một episode chỉ có một transition vẫn là batch hợp lệ trong `paper` vì
advantage không chuẩn hóa. Riêng `rlte-code` có thể thu thêm episode để có
ít nhất hai transition trước khi chuẩn hóa advantage.

Log `training_complete` báo kết thúc workflow. `manifest.json` ghi actual
updates/episodes/transitions, setup, preprocessing, seed partitions, metric,
validation/test và update xuất model. Smoke không chứng minh hội tụ.

## Tiếp tục run bị gián đoạn

Giữ nguyên lệnh và toàn bộ cấu hình, device, source, môi trường; thêm `--resume`:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-smoke-new --resume \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 2 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 1 --validation-every 2
```

Checkpoint được commit ở ranh giới update. Không đổi `--updates` khi resume
vì nó quyết định lịch exploration. `training_resume.pt` chứa model, optimizer,
RNG, preprocessing và tiến độ. Nếu run đã hoàn tất, resume chỉ xác minh
artifact; nếu publication bị ngắt, resume có thể hoàn thành publication.

`status.json` ghi `running`, `failed` hoặc `complete` cùng tiến độ đã commit
và lỗi nếu có. Sau kill đột ngột hoặc lỗi ghi đĩa, status có thể cũ; kiểm tra
process và OS lock. Sự tồn tại của `run.lock` không chứng minh run đang chạy.

## Đánh giá holdout riêng

Evaluator nạp số chiều từ metadata và kiểm tra weights nghiêm ngặt, hỗ trợ
G mới bảy thành phần action và G cũ bốn thành phần. Nó giữ nguyên
mean/scale đã lưu. Seed đánh giá phải nằm ngoài cả dải train, validation và
test đã khai báo. Report và thư mục `.fills` phải chưa tồn tại:

```bash
python -u ABIDES/evaluate_generalist.py \
  --checkpoint ABIDES/checkpoints/generalist-ln-paper-smoke-new \
  --output ABIDES/results/generalist-ln-paper-smoke-new-holdout.json \
  --seed-start 3000000 --trajectories 1 --device cpu
```

Report có `status: complete` khi hoàn tất và các fill ledger nằm trong thư
mục cùng tên, đuôi `.fills`. Nếu lỗi sau khi report được tạo, report ghi
`status: error`; lỗi kiểm tra đầu vào có thể xảy ra trước khi tạo report.
Một seed holdout chỉ kiểm tra đường chạy, không phải benchmark.

## Pilot và ngân sách theo paper

Đây là lệnh minh họa chưa chạy. Pilot dưới dùng 10 update × 2 episode,
tổng cộng 20 fresh training seeds; validation mỗi 5 update:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-pilot-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 --train-seeds 20 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 2 \
  --updates 10 --batch-episodes 2 --validation-every 5
```

Lệnh đầy đủ dưới **chưa được thực thi**. Nó yêu cầu 512.000 episode train,
validation cuối và 10.000 episode test nội bộ. Bỏ `--train-seeds` để tự dành
đủ dải seed; đo runtime bằng pilot trước khi quyết định chạy:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-paper-full-new \
  --training-setup paper --limit-levels 5 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy fresh --train-start 7 \
  --observation-normalization fixed-units --normalizer-seeds 0 \
  --validation-start 1000000 --validation-seeds 2 \
  --test-start 2000000 --test-seeds 10000 \
  --updates 400 --batch-episodes 1280 --validation-every 400
```

Resume pilot/full bằng lệnh tương ứng giữ nguyên và thêm `--resume`.
`--device cuda` chỉ dùng sau kiểm tra CUDA và không làm simulator tự chạy
song song. Collector hiện thu tuần tự các episode hoàn chỉnh. Số trajectory
mỗi update bám công thức bài báo, nhưng không tái tạo 128 workers × 100
transitions của local RLTE runner; không gọi ngân sách ABIDES là 5,12 triệu
transitions. Số transition thực tế được đo và lưu trong artifact.

## Legacy, artifact cũ và giới hạn bằng chứng

Ví dụ ngắn để chọn rõ behavior standalone legacy:

```bash
python -u ABIDES/train_generalist.py \
  --output ABIDES/checkpoints/generalist-ln-legacy-smoke-new \
  --training-setup rlte-code --limit-levels 2 \
  --profile xu2025 --device cpu --seed 7 \
  --seed-strategy replay --train-start 7 --train-seeds 4 \
  --observation-normalization training-inactive --normalizer-seeds 1 \
  --validation-start 1000000 --validation-seeds 1 \
  --test-start 2000000 --test-seeds 1 \
  --updates 2 --batch-episodes 2 --validation-every 1
```

Hai artifact `generalist-ln-xu-smoke-20261028` và
`generalist-ln-xu-readme-smoke-20261028` là smoke **legacy-style lịch sử**:
CPU, bốn thành phần action, hai update, hai episode train, 12 transitions.
Chúng vẫn có thể đánh giá bằng weights/preprocessing đã lưu; chúng không
chứng minh paper setup mới đã chạy. Resume qua phiên bản source khác vẫn bị
chặn bởi fingerprint, đúng theo hợp đồng lưu trữ.

Định dạng G-only gồm `G.pt`, `manifest.json`, `run.json`, `status.json` và
`training_resume.pt`; nó không phải bundle F/G/A/router. Pipeline MoE cũ vẫn
có G 2×64, std cố định 0.5 và learning rate 3e-4; không dùng các kết quả đó làm
bằng chứng cho standalone paper trainer.

Profile `xu2025` vẫn là cấu hình ABIDES cục bộ. Những giới hạn timing/opening
và terminal fill receipt được theo dõi riêng trong
[báo cáo metric](XU_METRIC_REPORTING.md). Khớp setup LN không chứng minh
compliance môi trường, hội tụ hay lợi nhuận ngang RLTE.

## Kiểm tra ngày 2026-10-30

Đã đạt 101 kiểm thử tập trung, gồm paper/legacy, seed ranges, config, resume,
loader bốn/bảy thành phần và regression allocation/MoE. Smoke ABIDES Xu trên
CPU hoàn tất 2 update, 2 episode train với seed 7 và 8, tổng 18 transitions;
resume sau hoàn tất và một holdout qua CLI đều thành công. Artifact cũ bốn
thành phần cũng được đánh giá lại thành công.

Xem [verification.json](results/generalist-paper-fix-20261030/verification.json),
[các lệnh kiểm tra](results/generalist-paper-fix-20261030/VERIFICATION.md) và
[manifest smoke](checkpoints/generalist-ln-paper-smoke-20261030/manifest.json).
Kiểm tra được chạy trong bản sao tạm trước khi áp dụng; log giữ đúng đường dẫn
đã chạy. Đây là kiểm tra workflow CPU; chưa chạy ngân sách 400 × 1.280 hay CUDA.
