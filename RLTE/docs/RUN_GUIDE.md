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

```bash
"$PY" -B -m experiments.classification.run_temporal_router60 --evaluate --output-dir "$TEMP60"
"$PY" -B -m experiments.stationary.evaluate_hybrid_temporal60 --smoke \
  --smoke-dir regime_market_runs/strategic60_hybrid_temporal_static_smoke_new
"$PY" -B -m experiments.stationary.evaluate_hybrid_temporal60 --evaluate \
  --smoke-dir regime_market_runs/strategic60_hybrid_temporal_static_smoke_new \
  --output-dir regime_market_runs/strategic60_hybrid_temporal_static_new \
  --seed-start "${HYBRID60:?}"
```

Smoke của Hybrid60 theo protocol replay đã đăng ký. Benchmark GFA60 có scope reuse riêng gắn với cohort và owner đã công bố. Dùng `--verify-only` để kiểm tra dữ liệu nguồn mà không chạy lại. Xem `--help` của `experiments.stationary.evaluate_strategic_router_phase4b` và `experiments.stationary.evaluate_strategic60_causal_selector` để chọn stage đăng ký, equivalence hoặc confirmation.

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
