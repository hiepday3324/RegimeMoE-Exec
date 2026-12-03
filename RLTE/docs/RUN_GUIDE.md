# Chạy gói RegimeMoE-Exec

Chạy từ thư mục `RLTE/` với môi trường Python đã cài dependency trong `requirements.txt`. Môi trường kiểm chứng dùng Python 3.11, NumPy 1.26.4 và PyTorch 2.2.2+cu121. Với CUDA, đặt `CUBLAS_WORKSPACE_CONFIG=:4096:8` trước khi khởi động Python.

```bash
python -B -m experiments.stationary.evaluate_stationary --help
python -B -m experiments.dynamic.evaluate_dual_clock --help
python -B -m experiments.baselines.evaluate_baselines --help
python -B -m experiments.protocols.prepare_evaluation --help
python -B -m experiments.classification.reproduce_classifiers --family temporal_5s --inventory 60 --describe
```

[Cấu hình và quy trình tái lập](PUBLICATION_REPRODUCIBILITY.md) ghi bốn entry point huấn luyện G/F/A, các chế độ thu thập và fit classifier, cùng cách đăng ký cohort đã công bố hoặc seed mới. Những lệnh kiểm tra ở trên chỉ đọc cấu hình và tham số CLI.

```bash
python -B -m pytest -p no:cacheprovider tests
```

Các kiểm thử trong `tests/` dùng fixture hoặc khởi tạo môi trường trước reset. Kho nghiên cứu chứa các bộ kiểm thử tích hợp cũ, trong đó có ca thực thi native hoặc fit. [Hướng dẫn tra cứu và khôi phục kho](../results/README.md).
