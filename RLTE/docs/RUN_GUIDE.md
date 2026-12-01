# Chạy RegimeMoE sau migration

Mở WSL và chạy từ `RLTE/`. Các lệnh dùng runtime nghiên cứu đã có.

```bash
cd /mnt/d/RegimeMoE-Exec/RLTE
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/hiepday3324/miniforge3/envs/rlte/bin/python
```

## Lệnh kiểm tra

```bash
"$PY" -B -m experiments.training.train_strategic_generalist --help
"$PY" -B -m experiments.training.train_strategic60_generalist --device cpu --self-test
"$PY" -B -m experiments.classification.train_strategic60_causal_selector --self-test
"$PY" -B -m experiments.classification.analyze_strategic_router_phase4a --preflight-only
"$PY" -B -m diagnostics.analyze_strategic_router_phase4b --verify-only \
  --output-dir regime_market_runs/strategic20_phase4b_frozen_selector_v2
"$PY" -B -m experiments.stationary.evaluate_strategic60_gfa_10k --verify-only
"$PY" -B -m diagnostics.audit_strategic_regimes --help
```

## Huấn luyện expert

Chỉ dùng lệnh dưới khi đã chọn owner mới và seed offset để audit. `OFFSET20` và `OFFSET60` là độ dời do người chạy cung cấp. Độ dời bằng 0 giữ nguyên các dải lịch sử nên audit có thể từ chối một run mới. Dùng cùng cấu hình, owner và seed offset khi resume một run do mã đã migration đăng ký.

```bash
"$PY" -B -m experiments.training.train_strategic_generalist \
  --output-dir regime_market_runs/strategic20_G400_new --seed-offset "${OFFSET20:?Set OFFSET20}" \
  --then-specialists --device cuda --workers 8
"$PY" -B -m experiments.training.train_strategic60_generalist \
  --output-dir regime_market_runs/strategic60_G400_new --seed-offset "${OFFSET60:?Set OFFSET60}" \
  --then-specialists --device cuda --workers 8
```

CLI riêng cho F/A là `experiments.training.train_strategic_specialists` và `experiments.training.train_strategic60_specialists`. Truyền `--generalist-checkpoint`, `--output-dir`, cùng seed offset và chế độ với G. File resume lịch sử đọc được để kiểm tra. Tiếp tục một owner lịch sử yêu cầu snapshot producer phù hợp.

## Static và Temporal classifier

Phase4A dùng dữ liệu đã niêm phong. Lệnh fit offline cần `--analyze --output-dir` với một đường dẫn mới. Static60 và Temporal60 nhận đề xuất seed của từng vai trò trước khi đăng ký. Thay các biến seed bằng giá trị do người chạy đề xuất. Bộ audit từ chối dải đã đăng ký.

```bash
"$PY" -B -m experiments.classification.analyze_strategic_router_phase4a --analyze \
  --output-dir regime_market_runs/strategic20_phase4a_new
"$PY" -B -m experiments.classification.train_strategic60_causal_selector --fit-classifier \
  --output-dir regime_market_runs/strategic60_causal_selector_classifier_new \
  --calibration-seed-start "${CAL:?}" --development-seed-start "${DEV:?}" \
  --secondary-seed-start "${SECONDARY:?}" --equivalence-seed-start "${EQUIV:?}" \
  --confirmation-seed-start "${CONFIRM:?}" --future-final-seed-start "${FINAL:?}"
TEMP60=regime_market_runs/strategic60_temporal_router_phase1_new
"$PY" -B -m experiments.classification.run_temporal_router60 --collect --output-dir "$TEMP60" \
  --train-seed-start "${TRAIN60:?}" --development-seed-start "${DEV60:?}" \
  --evaluation-seed-start "${EVAL60:?}"
"$PY" -B -m experiments.classification.run_temporal_router60 --train --output-dir "$TEMP60"
"$PY" -B -m experiments.classification.run_temporal_router60 --select-hysteresis --output-dir "$TEMP60"
```

Temporal20 dùng một CLI cho fit và benchmark tĩnh. Lệnh này chạy **50.000 episode evaluation** sau khi fit, chỉ dùng khi có chủ đích chạy nghiên cứu mới.

```bash
"$PY" -B -m experiments.classification.run_temporal_router20 \
  --training-dir regime_market_runs/strategic20_temporal_router_new \
  --output-dir regime_market_runs/strategic20_five_policy_new \
  --train-seed-start "${TRAIN20:?}" --development-seed-start "${DEV20:?}" \
  --evaluation-seed-start "${EVAL20:?}" --smoke-seed-start "${SMOKE20:?}"
```

## Stationary evaluation

Temporal20 và Temporal60 có thể nạp model frozen và đăng ký owner mới với các seed riêng. Bỏ `--smoke-only` để chạy toàn bộ protocol nghiên cứu. Temporal60 vẫn hỗ trợ `--evaluate --output-dir "$TEMP60"` để tiếp tục pipeline cùng owner, với kiểm tra source và config nghiêm ngặt.

```bash
"$PY" -B -m experiments.classification.run_temporal_router20 --evaluate-only --smoke-only \
  --training-dir regime_market_runs/strategic20_temporal_router_isolated_v1 \
  --output-dir regime_market_runs/strategic20_five_policy_smoke_new \
  --smoke-seed-start "${SMOKE20:?}"
"$PY" -B -m experiments.classification.run_temporal_router60 --evaluate --smoke-only \
  --model-dir regime_market_runs/strategic60_temporal_router_phase1_v1 \
  --output-dir regime_market_runs/strategic60_temporal_router_evaluation_smoke_new \
  --evaluation-seed-start "${SMOKE60:?}"
```

Static60 xác minh classifier gốc và yêu cầu hai dải evaluation mới. Dùng cùng owner, seed, device và worker khi chuyển từ equivalence sang confirmation. Thêm `--resume` khi chạy confirmation sau equivalence.

```bash
"$PY" -B -m experiments.stationary.evaluate_strategic60_causal_selector --preflight-only \
  --output-dir regime_market_runs/strategic60_causal_selector_evaluation_new \
  --equivalence-seed-start "${EQUIV60:?}" --confirmation-seed-start "${CONFIRM60:?}"
```

Hybrid60 tạo smoke receipt riêng cho mã hiện tại từ tám seed mới đã audit. Preflight của evaluation xác minh receipt và dải evaluation mà không chạy native.

```bash
"$PY" -B -m experiments.stationary.evaluate_hybrid_temporal60 --smoke \
  --smoke-dir regime_market_runs/strategic60_hybrid_temporal_static_smoke_new \
  --smoke-seed-start "${HYBRID_SMOKE60:?}"
"$PY" -B -m experiments.stationary.evaluate_hybrid_temporal60 --evaluate --preflight-only \
  --smoke-dir regime_market_runs/strategic60_hybrid_temporal_static_smoke_new \
  --output-dir regime_market_runs/strategic60_hybrid_temporal_static_new \
  --seed-start "${HYBRID60:?}"
```

GFA60 xác minh mã producer từ Git cục bộ tại `168bbfb`, kiểm tra cohort và manifest đã niêm phong, rồi kiểm tra provenance của consumer hiện tại. `--verify-only` đọc cả kết quả G/F/A đã công bố nếu owner đó tồn tại. Smoke chỉ chạy expert trên seed mới. Evaluation đầy đủ chỉ dùng cohort đã công bố để ghép control G/F/A và phải ghi vào owner mới.

```bash
"$PY" -B -m experiments.stationary.evaluate_strategic60_gfa_10k --smoke-only \
  --output-dir regime_market_runs/strategic60_gfa_10k_smoke_new \
  --smoke-seed-start "${GFA_SMOKE60:?}"
```

Chạy lần lượt các lệnh đăng ký seed trong cùng checkout. Các runner dùng chung khóa cấp phát để hai tiến trình không thể giữ cùng một dải seed.

## Dynamic Phase 1

Dùng một owner Phase 1 mới và đề xuất một dải smoke chưa được đăng ký. `--prepare-owner` kiểm tra và đăng ký dải trước khi `--validate` chạy validation native có giới hạn. Chạy từ cùng checkout cho cả hai bước.

```bash
OWNER="$PWD/regime_market_runs/dynamic_strategic_phase1_validation_new"
"$PY" -B -m experiments.dynamic.evaluate_dynamic_strategic --prepare-owner \
  --owner "$OWNER" --smoke-seed-start "${DYNAMIC_SMOKE:?}"
TMPDIR="$OWNER" "$PY" -B -m experiments.dynamic.evaluate_dynamic_strategic --validate \
  --owner "$OWNER" --device cuda
```

Các lệnh chạy workload nghiên cứu ở trên là hướng dẫn sử dụng. Migration chỉ xác nhận `--help`, preflight, load frozen input, kiểm tra số học và smoke riêng với seed đã audit. Xem [kết quả cụ thể](MIGRATION_MAP.md#xác-nhận-migration).
