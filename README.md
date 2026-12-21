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
