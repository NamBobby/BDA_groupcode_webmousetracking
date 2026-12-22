# CLAUDE.md – Website Mouse Tracking by Spark

> **Scope:** Vertical-Slice Prototype → End-to-End Pipeline (PySpark 3.5.3 · OpenJDK 17 · MLflow · Flask)

## 1. Môi trường & Quy tắc chống OOM (Bắt buộc)
- **Local dev (hiện tại):** `.venv/` (Python 3.12, `pyspark==3.5.3`) + `.tools/jdk-17.0.21.1+2/Contents/Home` (**không dùng JDK 23** — không tương thích Spark 3.5).
- **VM mục tiêu:** Ubuntu 22.04, 4–8 GB RAM, 4 cores, 30–40 GB disk, OpenJDK 17.
- **Anti-OOM:**
  - `spark.driver.memory` ≤ 50% RAM (VD: `2g`–`4g`), `spark.sql.shuffle.partitions = 8` (local).
  - Mọi bảng trung gian lưu **Parquet (snappy)**; **cấm** `.collect()` / `.toPandas()` nếu > 100K dòng.
  - Heatmap gộp thành lưới trên Spark trước khi đưa về driver.
  - Window functions luôn `partitionBy("session_id").orderBy("ts_ms", "seq")`; chỉ `.cache()` bảng feature.
  - Mọi script CLI hỗ trợ `--sample-frac` (VD: `0.1`) để chạy thử nhanh trong vài chục giây.

## 2. Dataset & Quy tắc xử lý dữ liệu
- **Nguồn duy nhất:** `SapiMouse` raw (`label=0`, Human) + bot sinh từ `SapiAgent` (`label=1`, 50% `bot_bezier` / 50% `bot_humancurve` qua `pyclick`, không dùng TensorFlow/Keras).
- **Làm sạch:**
  - Dedup theo `(session_id, ts_ms, x, y, state)`.
  - Kẹp `dt_ms = max(dt, 1)` để tránh chia cho 0 khi tính vận tốc/gia tốc.
  - Tách `sub_session_id` khi khoảng nghỉ `idle_gap > 5000 ms`.
- **Đơn vị ML chính = Action (stroke):** Chuỗi sự kiện kết thúc tại `Released` (độ dài 10–128 điểm). Tumbling window 15–30s chỉ dùng phụ cho EDA.
- **Timestamp của bot:** `bot_bezier` chia đều tổng thời lượng action gốc; `bot_humancurve` lấy mẫu $\Delta t$ từ phân phối $\Delta t$ của human **chỉ trong tập train**.
- **Train/Test Split:** Chia theo hash(`user_id`) tỷ lệ 70/30. Bot kế thừa `user_id` của action gốc để chống Data Leakage.
- **Heatmap:** Chuẩn hóa tọa độ về `[0, 1] × [0, 1]` (min-max theo session với SapiMouse; theo viewport thật với Web Demo).

## 3. Data Contract `v1.0` (`src/common/schemas.py`)
1. **`mouse_events`** (`data/curated/mouse_events/`, partition theo `source`):
   `source, user_id, session_id, session_type, sub_session_id, action_id, seq, ts_ms, x, y, x_norm, y_norm, viewport_w, viewport_h, button, state, label, split, ingest_version`.
2. **`job_traces`** (`data/traces/job_traces/`):
   `job_id, job_type, workload, data_fraction, params_json, input_rows, input_bytes, spark_master, driver_memory, shuffle_partitions, host_profile, start_ts, end_ts, jct_sec, cpu_cores_avg, ram_peak_mb, disk_mb, cpu_norm, ram_norm, disk_norm, status, rep, mlflow_run_id`.

## 4. MLlib, Lập lịch DJSF & Web Demo
- **MLlib (RF, GBT, K-Means) + MLflow:** Mục tiêu `F1 >= 0.85`, `ROC-AUC >= 0.90`. Khi đánh giá phân loại **bắt buộc báo cáo tách riêng metrics cho `bot_bezier` và `bot_humancurve`** bên cạnh tổng thể.
- **DJSF (Hu & Li, 2022):** Mô phỏng sự kiện rời rạc dựa trên trace (`job_traces`), thu trên **1 cấu hình VM tham chiếu duy nhất**. Pipeline `Alg.2 → Alg.3 → Alg.1`: dùng vòng `while` chuẩn cho k-means 1D (không đệ quy), `G ∈ {3,4,5,6}`, nhiễu `ε ∈ [0, 0.2]`, SJF mặc định nghiêm ngặt (`--backfill` tùy chọn). Đo đủ 5 KPI: Avg JCT, Throughput, JCE, Resource Utilization, Overhead.
- **Web Demo:** Flask + JS logger → CSV chuẩn `mouse_events` → bấm nút chạy PySpark batch (inference) → hiển thị Heatmap + dự đoán Human/Bot. Không dùng Kafka/Streaming.
