# Loan Default Prediction · SDC Project 7

Dùng Apache Spark để dự đoán rủi ro vỡ nợ và cảnh báo khi có hồ sơ vay rủi ro cao.

**Yêu cầu** — Git, quyền truy cập repo, Python 3.11 và JDK 17. Đặt `JAVA_HOME` trỏ đến thư mục JDK 17.

## 1. Clone repo

```bash
git clone https://github.com/jingjohh/Loan-default-prediction-SDC-project.git
cd Loan-default-prediction-SDC-project
```

## 2. Tạo môi trường riêng trên mỗi máy

**Linux / macOS**

```bash
python3.11 -m venv ~/.venvs/sdc-loan
source ~/.venvs/sdc-loan/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv "$HOME\.venvs\sdc-loan"
& "$HOME\.venvs\sdc-loan\Scripts\Activate.ps1"
```

Khi mở terminal mới, chỉ cần chạy lại dòng kích hoạt thứ hai và kiểm tra `JAVA_HOME` nếu đã đặt tạm thời.

## 3. Cài dependencies và kiểm tra PySpark

Chạy trong terminal đã kích hoạt môi trường.

```bash
python -m pip install -r requirements.txt
python -c "from pyspark.sql import SparkSession; s = SparkSession.builder.master('local[4]').getOrCreate(); print(s.version, s.range(1000000).count()); s.stop()"
```

Nếu thấy `3.5.7 1000000`, Spark đã chạy thành công trên máy bạn.

## 4. Git workflow

Mỗi task dùng một branch riêng. Không push trực tiếp lên `main`.

| Task | Branch |
| --- | --- |
| 1. Data preprocessing | `feature/data-preprocessing` |
| 2. Feature engineering | `feature/feature-engineering` |
| 3. Model development | `feature/model-development` |
| 4. Model evaluation | `feature/model-evaluation` |
| 5. Streaming pipeline | `feature/streaming-pipeline` |
| 6. Performance optimization | `feature/performance-optimization` |
| 7. Documentation & deployment | `docs/deployment` |

**Bắt đầu task** (ví dụ Task 1)

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/data-preprocessing
```

**Sau khi code và kiểm thử**, thay đường dẫn và nội dung commit bên dưới cho phù hợp. Không commit dataset, model, thông tin đăng nhập hoặc môi trường ảo.

```bash
git add src/preprocessing.py
git diff --cached --stat
git commit -m "feat: implement loan data preprocessing"
git push -u origin HEAD
```

Đặt commit theo mẫu `<type>: <mô tả ngắn>`. Chọn `feat`, `fix`, `docs`, `perf`, `test`, `refactor` hoặc `chore`.

**Mở Pull Request vào `main`** và ghi cách kiểm thử. Nếu cần sửa, commit và push tiếp trên cùng branch để được duyệt lại. Khi có ít nhất một thành viên khác approve và mọi trao đổi đã được giải quyết, chọn **Squash and merge** rồi xóa branch trên GitHub.

## 5. Pipeline và artifacts (Scope 3 & 4)

Chạy thứ tự từ thư mục gốc (với `JAVA_HOME` trỏ tới JDK 17 và `.venv` đã kích hoạt):

```powershell
python -m src.run_pipeline clean
python -m src.run_pipeline split
python -m src.run_pipeline eda
python -m src.run_pipeline model
python -m src.run_pipeline export
python -m src.run_pipeline ablate   # optional: feature ablation (Train CV only)
```

- **Modeling**: CV dùng fold phân tầng cố định (deterministic stratified folds); ngưỡng low-income, class weight và preprocessing được fit riêng trong từng fold. Model A được đóng băng trên outer Train (không refit Train+Validation). Ngưỡng và Platt calibration chỉ fit trên Validation predictions của Model A.
- **Official prediction**: `outputs/predictions/test_predictions.parquet` chứa `probability_raw`, `probability_calibrated`, `threshold_raw`, `prediction_official`, `prediction_spark_default`, `policy_version`, `decision_threshold_space`, `artifact_fingerprint`. Quyết định chính thức luôn là `probability_raw >= threshold_raw` (xem `src/decision_policy.py`); `predicted-positive` nghĩa là dự báo default (cờ rủi ro), không phải phê duyệt tín dụng.
- **Artifacts**:
  - `models/loan_default_pipeline/`: Spark `PipelineModel` - artifact chính thức (mặc định).
  - `models/policy.json`: policy dùng chung (threshold raw/calibrated, Platt, decision rule).
  - `models/artifact_manifest.json`: manifest phiên bản hóa (schema 2.0, fingerprint, runtime versions, parity).
  - `models/model_vocabulary.json`: schema v2 cho raw-input adapter (vocabularies, unknown code = `len(vocabulary)`, normalization, imputer medians).
  - `models/model.pt` / `models/model_calibrated.pt`: TorchScript **tùy chọn** (chỉ hỗ trợ champion Logistic Regression; tree/ensemble và preassembled-vector artifact bị từ chối rõ ràng bằng `ExportError`).
- **Metrics**: CV PR-AUC là Spark `areaUnderPR` (`cv_pr_auc_spark_areaUnderPR`); Test PR-AUC là sklearn `average_precision_score` (`test_pr_auc_sklearn_average_precision`). `modeling_summary.json` / `test_metrics.json` ghi rõ `metric_definitions` và `assumptions` (recall floor 0.6, cost 5:1, permutation importance chỉ là partial-coordinate drop).
- **EDA**: `feature_shortlist.json` chỉ mang tính mô tả (`status: descriptive_only`, `used_for_training_selection: false`); training không đọc shortlist này.
- **Missing values**: cleaning fail-fast (`MissingDataError`) nếu feature bị thiếu; imputation chỉ diễn ra trong pipeline và được fit theo từng fold.
- **CV cache**: `--reuse-cv` chỉ dùng cho development và chỉ được chấp nhận khi fingerprint (config, data, splits, model zoo, code, runtime) khớp; run chính thức không dùng cờ này.
- **Tests**: `pytest -q` (cần JDK 17; trên Windows `conftest.py` tự tìm JDK trong `~/.jdks`).