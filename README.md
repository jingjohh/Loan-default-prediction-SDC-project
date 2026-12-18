# Loan Default Prediction · SDC Project 7

Dùng Apache Spark để dự đoán rủi ro vỡ nợ và cảnh báo khi có hồ sơ vay rủi ro cao.

**Yêu cầu** — Git, quyền truy cập repo, Python 3.11 và JDK 17. Đặt `JAVA_HOME` trỏ đến thư mục JDK 17.

## 1. Clone repo

```bash
git clone https://github.com/jingjohh/Loan-default-prediction-SDC-project.git
cd Loan-default-prediction-SDC-project
```

## 2. Tạo môi trường riêng trên mỗi máy
Khuyến khích tạo virtual environment nhằm tránh việc xung đột các dependencies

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

## 3. Cài và kiểm tra PySpark

Chạy trong terminal đã kích hoạt môi trường.

```bash
python -m pip install pyspark==3.5.7
python -c "from pyspark.sql import SparkSession; s = SparkSession.builder.master('local[4]').getOrCreate(); print(s.version, s.range(1000000).count()); s.stop()"
```

Nếu thấy `3.5.7 1000000`, Spark đã chạy thành công trên máy bạn.
