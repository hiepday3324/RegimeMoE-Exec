# ABIDES: chạy policy bằng CUDA

Bản vá này dành cho repo RegimeMoE-Exec đã có sửa lỗi IOC đang dùng trong cuộc trao đổi. Đây là code để cài trên máy WSL; chưa có kết quả chạy GPU trên máy đó.

## Phạm vi

| Công việc | Khi dùng `--device cuda` |
| --- | --- |
| Forward của actor F/G/A | GPU |
| Forward critic, backward và Adam khi train | GPU |
| Expert inference trong các lượt đánh giá của Bayes | GPU |
| Expert inference khi test, benchmark, so sánh MoE–G | GPU |
| ABIDES kernel, exchange, order book, agents, seed screening | CPU |
| `skopt.gp_minimize`, symbolic router, chuẩn hóa và NumPy sampling | CPU |

Các CLI train/run/calibrate/benchmark/compare nhận `--device cpu`, `cuda`, `cuda:N` hoặc `auto`. Mặc định vẫn là `cpu`. `auto` chọn CPU khi CUDA không khả dụng; `cuda` báo lỗi ngay nếu không dùng được, không tự chuyển sang CPU. `--screen-only` chỉ chạy mô phỏng CPU.

Mô hình vẫn dùng FP32. Không thay thuật toán học, reward, seed partitions, cách lấy mẫu NumPy hay cách làm tròn lệnh. TF32 bị tắt khi chọn CUDA. Kết quả CPU và CUDA vẫn có thể khác nhau do số học dấu phẩy động; không yêu cầu hai thiết bị khớp bitwise.

## 1. Áp dụng code

Lưu `ABIDES-GPU-support.zip` vào `F:\RegimeMoE-Exec`, rồi chạy trong WSL:

```bash
conda activate abides
cd /mnt/f/RegimeMoE-Exec
unzip -o ABIDES-GPU-support.zip
python -u ABIDES/check_execution_device.py --device cuda
```

Archive cập nhật code, tests và tài liệu dưới `ABIDES/`; không chứa checkpoint hay kết quả benchmark. Bản vá cũng tích hợp progress log/heartbeat của benchmark đã gửi trước đó. Thay đổi ở `order_book.py` chỉ bổ sung ngữ cảnh cho warning giá lệnh không hợp lệ, không sửa xử lý giá hay khớp lệnh.

## 2. Kiểm tra GPU thật

`check_execution_device.py` không chạy market simulation. Nó thực hiện CUDA matmul, forward/backward của actor–critic thật, Adam update và chuyển output về NumPy. Chỉ tiếp tục sau khi thấy dòng cuối có các trường sau (đây là các trường cần kiểm tra, không phải log đã chạy trên máy):

```json
{
  "event": "device_check_passed",
  "policy_device": "cuda:0",
  "cuda_kernel_verified": true,
  "actor_critic_forward_backward_verified": true,
  "parameter_device": "cuda:0",
  "numpy_bridge_verified": true
}
```

Log thật còn có tên GPU, compute capability, phiên bản Torch/CUDA và bộ nhớ đã cấp phát. Dòng `device_ready` riêng lẻ chỉ xác nhận bước chọn thiết bị/matmul; `device_check_passed` mới xác nhận cả forward/backward/update.

Nếu báo CUDA không khả dụng, kiểm tra trong đúng môi trường `abides`:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Nếu `nvidia-smi` không nằm trong PATH của WSL, thử `/usr/lib/wsl/lib/nvidia-smi`. WSL dùng driver NVIDIA từ Windows; không cài Linux NVIDIA display driver bên trong WSL.

Nếu Torch hiện tại là bản CPU, lựa chọn có wheel Linux x86-64 cho Python 3.8 là Torch 2.4.1 + CUDA 11.8:

```bash
python -m pip install "torch==2.4.1+cu118" --index-url https://download.pytorch.org/whl/cu118
python -u ABIDES/check_execution_device.py --device cuda
```

Không cần thay một bản Torch CUDA đang vượt qua kiểm tra. Lỗi kernel/driver/architecture phải được giải quyết trước khi chạy tác vụ dài; `torch.cuda.is_available()` một mình chưa đủ chứng minh mạng chạy được.

Nguồn cài đặt: [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/), [danh sách wheel cu118](https://download.pytorch.org/whl/cu118/torch/), [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

## 3. Chạy một trajectory bằng checkpoint hiện có

Không cần train lại để chuyển inference của checkpoint đã học sang GPU:

```bash
python -u ABIDES/run_execution.py \
  --policy moe --market xu2025 --seed 23 \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --device cuda
```

Kiểm tra `experts_ready` có `policy_device: cuda:0`, `actor_forward_verified: true`; sau đó có log từng step và kết quả episode. Nạp checkpoint luôn qua CPU trước rồi chuyển model sang thiết bị đã chọn. Checkpoint format 2 hiện có vẫn dùng được.

## 4. Train mới: G → F/A → Bayes → test

Dùng thư mục output mới:

```bash
python -u ABIDES/train_execution.py \
  --output ABIDES/checkpoints/xu2025-cuda \
  --profile xu2025 --train-seeds 12 --episodes 8 --bo-calls 4 \
  --device cuda
```

Lệnh này tự chạy tuần tự: screening trên train seeds; học G; khởi tạo F/A từ G rồi học F/A; fit router normalization trên train; Bayes chọn router trên validation; cuối cùng đánh giá MoE và G trên test. Không cần gọi riêng Bayes sau khi lệnh train hoàn tất.

`--episodes 8` là 8 episode cho mỗi stage G/F/A. Với seed mặc định 7 và 12 train seeds: train 7–18, validation 19–20, test 21–22. Đây vẫn là cấu hình chạy ngắn, chưa phải ngân sách huấn luyện đã được xác nhận đủ.

Khi thấy `event: saved`, thư mục output có:

- `F.pt`, `G.pt`, `A.pt`: trọng số lưu dưới dạng tensor CPU để có thể nạp trên cả CPU/GPU.
- `manifest.json`: router, preprocessing, các seed partitions, training updates, BO trials, test results và `compute` ghi thiết bị thực tế.
- `screening.jsonl`: tiến độ và chẩn đoán chọn seed.

Trong `updates`, các trường mới gồm `policy_device`, `rollout_seconds`, `policy_seconds`, `update_seconds`; chạy CUDA có thêm bộ nhớ hiện tại/đỉnh. `policy_seconds` đo phần inference và sampling trong rollout; rollout còn chứa thời gian reset/mô phỏng. Các trường này giúp xác định phần nào chiếm thời gian.

## 5. Benchmark và so sánh MoE–G bằng CUDA

Ví dụ dưới đây dùng checkpoint cũ để chỉ thay thiết bị inference. Nếu cần đánh giá lần train CUDA mới, đổi **cả hai** đường dẫn checkpoint thành `ABIDES/checkpoints/xu2025-cuda` và chọn tên output mới.

```bash
python -u ABIDES/benchmark_xu2025_baseline.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --trajectories 100 --device cuda \
  --output ABIDES/results/xu2025-ioc-fixed-cuda.csv

python -u ABIDES/compare_moe_generalist.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --moe-csv ABIDES/results/xu2025-ioc-fixed-cuda.csv \
  --output-dir ABIDES/results/xu2025-ioc-fixed-cuda-vs-g \
  --device cuda
```

Chờ benchmark đầu tiên hoàn tất rồi mới chạy lệnh so sánh. Seed benchmark mặc định bắt đầu sau mọi seed có trong manifest; với cấu hình trên là 23–122. So sánh dùng đúng các seed của CSV MoE.

Benchmark ghi CSV sau mỗi trajectory, kèm `.summary.json` và `.progress.jsonl`. Hoàn tất khi summary có `status: complete`, `trajectory_count: 100` và log có `benchmark_complete`.

Thư mục so sánh có `generalist.csv`, `paired.csv`, `comparison.csv`, `summary.json`, `progress.jsonl`. Hoàn tất khi summary có `status: complete`, `trajectory_count: 100` và log có `comparison_complete`. Cả hai summary ghi thiết bị inference trong `compute`.

CSV MoE cũ không ghi thiết bị được xem là kết quả CPU. Script sẽ từ chối ghép CSV đó với G chạy CUDA: muốn so sánh CUDA, chạy lại cả MoE và G bằng CUDA. Kết quả CPU cũ vẫn là một thí nghiệm riêng, giữ nguyên để tham khảo.

So sánh G có thể tiếp tục bằng cùng lệnh và thêm `--resume`, miễn checkpoint, code, dependency, input CSV và thiết bị không đổi. Các phiên comparison cũ đang dở không thể resume qua lần thay code này; chọn output mới. Benchmark MoE giữ các dòng đã hoàn tất khi lỗi/ngắt nhưng chưa hỗ trợ resume tự động.

Các metric local này vẫn chưa được xác nhận tương đương Profit/Execution Cost trong bài Xu; chuyển GPU không thay đổi định nghĩa benchmark.

## 6. Chỉ chạy lại Bayes

Nếu chủ động muốn tối ưu lại router của expert đã học, không train lại expert:

```bash
python -u ABIDES/calibrate_execution.py \
  --checkpoint ABIDES/checkpoints/xu2025-ioc-fixed \
  --output ABIDES/checkpoints/xu2025-ioc-fixed-cuda-recalibrated \
  --bo-calls 4 --device cuda
```

Script giữ byte của F/G/A.pt, ghi router mới vào thư mục mới và chạy test sau calibration. Bản vá truyền đúng `market_profile` từ manifest vào calibration/test (kể cả checkpoint rmsc04). Thiết bị lần recalibration được ghi riêng dưới `recalibration.compute`; thông tin compute của lần train gốc được giữ lại.

## 7. Kiểm chứng và giới hạn

Đã kiểm tra bằng Python 3.12 / Torch 2.4.1+cpu trong môi trường phát triển:

- 7 device/training/checkpoint tests đạt; 2 CUDA tests được skip vì không có GPU.
- 10 comparison tests đạt, gồm từ chối ghép CPU/CUDA và giữ khả năng resume.
- 10 progress/evaluation tests đạt, dùng environment fixtures; không chạy cả thị trường ABIDES.
- So sánh train trước/sau bản vá trên cùng fixture: 6 action, loss, gradient norm và 12 tensor tham số khớp chính xác sau 2 episode.
- CPU self-check forward/backward/Adam đạt; yêu cầu CUDA trên CPU-only runtime trả lỗi với exit code 1.
- Sáu CLI nhận `--device`; các file Python mới/sửa đã qua kiểm tra cú pháp Python 3.8. Recalibration đã kiểm tra truyền profile cho cả xu2025/rmsc04 và giữ byte trọng số.

Chưa chạy CUDA thật, toàn bộ training, hay benchmark 100 trajectory trong môi trường phát triển này. Trên máy đích, chạy self-check rồi một trajectory như trên trước khi chạy dài. Có thể chạy thêm các tests thiết bị thật bằng:

```bash
python ABIDES/abides-gym/tests/test_execution_device.py -v
```

Mạng nhỏ và mỗi lần quyết định vẫn cần chuyển output về NumPy. ABIDES vẫn chạy CPU, nên GPU có thể ít được sử dụng hoặc không làm tổng runtime nhanh hơn. Chưa có số đo speedup. Muốn đo, dùng cùng checkpoint, cùng danh sách seed và cùng phiên bản môi trường để chạy CPU/GPU vào hai output khác nhau rồi so `elapsed_seconds` cùng các kết quả; không dùng hai lần train khác nhau để kết luận tốc độ inference.
