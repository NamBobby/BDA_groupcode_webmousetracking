# Website Mouse Tracking by Spark

Hệ thống phân tích hành vi chuột trên website sử dụng **PySpark 3.5.3**, **MLlib**, **MLflow**, kết hợp **mô phỏng lập lịch DJSF** (Hu & Li, 2022) và **Web Demo Flask + JS Logger**.

Hiện tại repository đã hoàn thành **Vertical Slice End-to-End** chạy thông suốt từ khâu ingest dữ liệu, sinh bot, trích xuất đặc trưng, huấn luyện/đánh giá mô hình, thu job trace & mô phỏng lập lịch đến Web Demo (`12/12` test cases `pytest` đều pass).

---

## 1. Kiến trúc & Những gì đã hoàn thành

Hệ thống gồm **3 trụ cột** chính và **1 Web Demo**:

1. **Xử lý log chuột song song trên Spark (`src/etl/`, `src/bots/`, `src/features/`)**
   - **Dataset:** `SapiMouse` raw (`label=0`, Human) kết hợp bot sinh theo `SapiAgent` (`label=1`, chia 50/50 giữa `bot_bezier` và `bot_humancurve` qua `pyclick`, chạy headless không cần X11/DISPLAY).
   - **Làm sạch & Phân đoạn:** Khử trùng theo `(session_id, ts_ms, x, y, state)`, tách `sub_session_id` khi `idle_gap > 5000 ms`, cắt `action_id` tại `Released` (độ dài 10–128 điểm), chuẩn hóa tọa độ `[0, 1] × [0, 1]`, chia `train/test` 70/30 theo hash `user_id` (chống Data Leakage).
   - **Data Contract v1.0 (`src/common/schemas.py`):** Chuẩn hóa 2 bảng Parquet `mouse_events` và `job_traces` kèm hàm kiểm định tự động.
   - **Feature & Heatmap:** Dùng Spark Window Functions (`lag`, `lead`) trích xuất `16` đặc trưng động học (vận tốc, gia tốc, jerk, góc rẽ, độ cong, độ thẳng, $\Delta t$) và gộp lưới Heatmap `50×50` ngay trên Spark.

2. **Phân loại & Phân cụm bằng PySpark MLlib + MLflow (`src/ml/`)**
   - Huấn luyện **Random Forest**, **GBT** và **K-Means**, log toàn bộ params/metrics vào `sqlite:///mlflow.db`.
   - Đánh giá tách riêng trên `bot_bezier` và `bot_humancurve`. Kết quả kiểm chứng trên bản mẫu `10%` dữ liệu (`--sample-frac 0.1`):
     - **Random Forest (16 features):** `Overall F1 = 0.9395`, `ROC-AUC = 0.9829` (`bot_bezier`: F1 `0.9694`, `bot_humancurve`: F1 `0.9202`)
     - **GBT (16 features):** `Overall F1 = 0.9327`, `ROC-AUC = 0.9840` (`bot_bezier`: F1 `0.9636`, `bot_humancurve`: F1 `0.9113`)
     - **Ablation (`--no-time-features`, 13 đặc trưng hình học):** RF đạt `F1 = 0.9228`, GBT đạt `F1 = 0.9229` (chứng minh mô hình không học vẹt $\Delta t$).
     - **K-Means (`k=2,3,4`):** Silhouette đạt `0.3211` (`k=2`), `0.2418` (`k=3`), `0.3541` (`k=4`).

3. **Lập lịch Job theo paper DJSF (`src/scheduler/`)**
   - Cài đặt thuật toán **DJSF** (`Alg. 2` k-means 1D JCT alignment dùng vòng `while` chuẩn $\to$ `Alg. 3` job packing $\to$ `Alg. 1` sắp xếp theo $\text{JCE} = N_m / T_m$) và đối chiếu với **SJF**, **Tetris**.
   - Vượt qua `4/4` unit test kiểm chứng đúng các ví dụ toán học trong paper Hu & Li (2022) (Fig. 1, Table 2, Mục 4.3, Theorem 1).
   - `trace_runner.py` chạy thực tế các PySpark workload (`eda_count`, `heatmap_50x50`, `window_features`, `train_rf`, `train_kmeans`) đo `JCT`, `CPU`, `RAM` (qua `psutil`) và `Disk`, ghi thành `job_traces` rồi chạy mô phỏng trên `experiments.py`.

4. **Web Demo tương tác (`webapp/`, `src/etl/ingest_web.py`)**
   - Giao diện Flask nhúng `mouse_logger.js` bắt thao tác chuột thật hoặc giả lập Bot tuyến tính $\to$ lưu CSV vào `data/raw/web_logs/` $\to$ bấm nút chạy PySpark batch inference bằng `models/best_classifier` và vẽ Heatmap `50×50`.

---

## 2. Cấu trúc thư mục

```text
BDA_groupcode/
├── CLAUDE.md                 # Quy tắc kỹ thuật, anti-OOM & Data Contract v1.0
├── conf/project.yaml         # Cấu hình đường dẫn, Spark, ngưỡng ETL & capacity C
├── docs/
│   ├── PHASE1_DISCOVERY.md   # Báo cáo kiểm định dataset ứng viên & tài liệu
│   └── ARCHITECTURE.md       # Kiến trúc hệ thống & các quyết định đã chốt
├── references/sapiagent/     # Mã nguồn tham khảo SapiAgent
├── scripts/                  # Script kiểm định (discovery_profile.py)
├── src/
│   ├── common/               # config.py, spark_session.py, schemas.py
│   ├── etl/                  # ingest_sapimouse.py, ingest_web.py
│   ├── bots/                 # generate_bots.py (bezier & humancurve headless)
│   ├── features/             # window_features.py, heatmap.py
│   ├── ml/                   # train_classifier.py, cluster_kmeans.py
│   └── scheduler/            # models.py, kmeans1d.py, policies.py, simulator.py,
│                             # trace_runner.py, experiments.py
├── tests/                    # test_contract.py, test_ml_pipeline.py,
│                             # test_djsf_paper_examples.py, test_webapp.py
└── webapp/                   # app.py, templates/index.html, static/mouse_logger.js
```

---

## 3. Hướng dẫn cài đặt & Chạy

### 3.1 Yêu cầu môi trường
- **OS:** Ubuntu 22.04+ hoặc macOS
- **Python:** 3.10 – 3.12
- **Java:** **OpenJDK 17** *(Lưu ý: PySpark 3.5 không chạy với JDK 23 — cần trỏ `JAVA_HOME` về JDK 17)*

### 3.2 Cài đặt
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tải dữ liệu **SapiMouse raw** (không đưa lên GitHub vì dung lượng lớn) vào `data/raw/sapimouse/`:
```bash
mkdir -p data/raw/sapimouse && cd data/raw
curl -L -o sapimouse.zip http://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip
unzip -q sapimouse.zip -d _tmp && mv _tmp/sapimouse/* sapimouse/ && rm -rf _tmp sapimouse.zip
cd ../..
```

### 3.3 Chạy toàn bộ pipeline (Prototype 10% hoặc Full 100%)
Đặt biến môi trường trước khi chạy (thay `JAVA_HOME` bằng đường dẫn JDK 17 trên máy bạn):
```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64   # trên macOS prototype: $PWD/.tools/jdk-17.0.21.1+2/Contents/Home
export PYTHONPATH=$PWD
export MLFLOW_DISABLE_AGENT_HINT=1
```

Chạy tuần tự:
```bash
# 1. Ingest SapiMouse (--sample-frac 0.1 để test nhanh, 1.0 để chạy toàn bộ)
python -m src.etl.ingest_sapimouse --sample-frac 0.1

# 2. Sinh bot SapiAgent (bezier + humancurve)
python -m src.bots.generate_bots

# 3. Trích xuất đặc trưng Window & lưới Heatmap
python -m src.features.window_features
python -m src.features.heatmap

# 4. Huấn luyện RF, GBT, K-Means & log MLflow
python -m src.ml.train_classifier
python -m src.ml.cluster_kmeans --k-values 2 3 4

# 5. Thu Job Trace thật & chạy mô phỏng DJSF vs SJF vs Tetris
python -m src.scheduler.trace_runner --fractions 0.25 0.5 1.0 --reps 2
python -m src.scheduler.experiments --g-values 3 4 5 6 --eps-values 0.0 0.01 0.1 0.2
```

### 3.4 Chạy kiểm thử, MLflow UI & Web Demo
```bash
# Chạy toàn bộ 12 unit & integration tests
pytest -v tests/

# Xem dashboard MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Khởi chạy Web Demo tại http://127.0.0.1:5001
python -m webapp.app
```

---

## 4. Phân công công việc tiếp theo (5 thành viên)

Từ bộ khung Vertical Slice đang chạy ổn định, nhóm chia thành 4 luồng song song để nâng cấp lên bản hoàn chỉnh:

| Thành viên | Luồng phụ trách | Công việc cần làm tiếp | File / Module liên quan |
|---|---|---|---|
| **DEV 1** | Hạ tầng VM & Full ETL | Viết `scripts/setup_vm.sh` chuẩn hóa Ubuntu 22.04 (OpenJDK 17 + PySpark 3.5); chạy pipeline trên **100% dữ liệu (`--sample-frac 1.0`)** kiểm tra RAM/OOM; bổ sung unit test cho `ingest_sapimouse` & `generate_bots`. | `scripts/setup_vm.sh`, `conf/project.yaml`, `src/etl/` |
| **DEV 2** | Web Demo & Heatmap | Vẽ biểu đồ Heatmap so sánh **Human vs `bot_bezier` vs `bot_humancurve`** từ `heatmap_grid` lưu ra `reports/figures/`; nâng cấp giao diện `webapp/` (hiển thị biểu đồ xác suất từng action, cho phép tải lại log phiên cũ). | `src/features/heatmap.py`, `webapp/app.py`, `webapp/static/` |
| **DEV 3 (DS)** | PySpark MLlib & Tuning | Bổ sung `CrossValidator` / Hyperparameter Tuning cho RF & GBT; phân tích Feature Importance; xuất đường cong ROC/PR và ma trận nhầm lẫn ra `reports/figures/`; giữ KPI `F1 ≥ 0.85, AUC ≥ 0.90` trên 100% dữ liệu. | `src/ml/train_classifier.py`, `src/ml/cluster_kmeans.py` |
| **DEV 4** | Lập lịch DJSF (Trụ cột 3) | Chỉnh `cluster_capacity.cpu_cores` lên `4.0` (đúng VM 4 core), bổ sung workload nặng (`CrossValidator`, `GBT`) vào `trace_runner.py` để thu `150–200` job trace có độ lệch tài nguyên rõ $\to$ chứng minh DJSF vượt **cả SJF và Tetris**; xuất 5 biểu đồ KPI (Fig. 8–12 của paper). | `src/scheduler/trace_runner.py`, `src/scheduler/experiments.py` |
| **BA** | Nghiệp vụ & Báo cáo | Tổng hợp số liệu từ MLflow và `docs/PHASE1_DISCOVERY.md`; đối chiếu tài liệu môn học + paper (Hu & Li 2022, SapiMouse/SapiAgent, Tetris SIGCOMM'14); hoàn thiện báo cáo cuối kỳ, slide & kịch bản demo. | `docs/`, `reports/` |
