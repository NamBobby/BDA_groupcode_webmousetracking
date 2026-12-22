# ARCHIFY – Kiến trúc hệ thống *Website Mouse Tracking by Spark*

> Trạng thái: **ĐÃ CHỐT** (21/12/2026) · Dataset: **SapiMouse (raw) + bot sinh theo SapiAgent** · Dựa trên [PHASE1_DISCOVERY.md](PHASE1_DISCOVERY.md) và 8 câu trả lời `grill-me`.
> Số liệu đánh dấu (đo) lấy từ `docs/_notes/profile_sapimouse.json` hoặc đếm trực tiếp file; số đánh dấu (ước lượng) là dự tính.

---

## 0. Nhật ký quyết định

| ID | Quyết định | Nguồn |
|---|---|---|
| D1 | Dataset duy nhất: SapiMouse raw = Human (`label=0`); bot do SapiAgent sinh (`label=1`). Xoá Balabit và CaptchaSolve30k. | Bạn chốt |
| D2 | Mỗi người tự dựng VM Ubuntu 22.04, **4–8 GB RAM / 4 core / 30–40 GB đĩa**, OpenJDK **17** (Spark 3.5 không chạy với JDK 23 – đã gặp ở Phase 1). Quy tắc chống OOM bắt buộc (mục 5). | T1 |
| D3 | DJSF = **mô phỏng sự kiện rời rạc dựa trên trace** (trace-driven discrete-event simulation), không sửa lõi Spark scheduler. Pipeline Alg.2 → Alg.3 → Alg.1; k-means 1D dùng vòng `while`; G ∈ {3,4,5,6}; nhiễu ε ∈ [0, 0,2]. | T2 |
| D4 | Làm sạch: dedup theo `(session_id, ts_ms, x, y, state)`; `dt_ms = max(dt, 1)`; tách sub-session khi nghỉ > **5 s**. | T3 |
| D5 | **Đơn vị chính cho ML = action (stroke)**: chuỗi sự kiện kết thúc bằng `Released`, độ dài 10–128 điểm. Tumbling window 15 s chỉ là phương án phụ (EDA). *Lý do:* SapiAgent sinh bot **theo từng action**, không theo session; nếu dùng cửa sổ thời gian thì phải ghép bot thành session giả. Muốn đổi thì báo tôi. | T3 + ràng buộc SapiAgent |
| D6 | Mỗi human action sinh **1** bot action có cùng điểm đầu/cuối và cùng số điểm; loại bot chọn 50/50 giữa `bezier` (tuyến tính/cong đơn) và `humancurve` (pyclick, giống người) → hai lớp cân bằng. | B1 |
| D7 | **Timestamp của bot**: SapiAgent chỉ sinh (x, y), không sinh thời gian. Bot `bezier` chia đều thời lượng `time` của action gốc; bot `humancurve` lấy mẫu Δt từ phân phối Δt của human (tập train). Không làm vậy thì mô hình chỉ cần học "Δt đều" là phân biệt được → AUC ảo. | Phát hiện mới khi đọc code SapiAgent |
| D8 | Chia train/test **theo `user_id`** (hash cố định, 70/30). Bot thừa hưởng `user_id` của action gốc nên luôn nằm cùng split. Thống kê Δt cho D7 chỉ lấy từ tập train. | B2 |
| D9 | Heatmap: tọa độ chuẩn hoá về [0,1]² (min–max theo session với SapiMouse; theo viewport thật với web demo). | B3 |
| D10 | Demo: Flask + JS logger → file CSV theo schema `mouse_events` → nút bấm chạy PySpark batch → Heatmap + dự đoán Human/Bot. **Không** dùng Kafka/Streaming. | B4 |
| D11 | Job trace thu trên **một cấu hình VM tham chiếu duy nhất** (khuyến nghị 8 GB / 4 core). Không trộn JCT đo trên Mac M2 với PC i5. | Hệ quả của T1 + T2 |

Quy mô dữ liệu:
- Human (đo): 1.184.434 sự kiện, 245 session, 120 user. Một số user có nhiều file: user35 và user62 có 4 file, user85 có thêm `5min`.
- Theo thống kê action có sẵn của SapiAgent (đếm từ file): **21.394 action** (5.205 từ phiên 1 phút + 16.189 từ phiên 3 phút), độ dài trung vị 33–34 điểm, tổng **776.889 điểm**.
- Bot (ước lượng): khoảng 21,4K action, khoảng 0,78 M sự kiện. Tổng khoảng 2 M dòng, vừa sức VM 4–8 GB.

---

## 1. Sơ đồ luồng xử lý tổng thể

```mermaid
flowchart LR
  subgraph SRC["Nguồn dữ liệu"]
    A1["SapiMouse raw CSV<br/>120 user, 245 file"]
    A2["SapiAgent generator<br/>bezier / humancurve"]
    A3["Web demo JS logger<br/>Flask"]
  end

  subgraph BRONZE["Raw zone"]
    B1["data/raw/sapimouse"]
    B2["data/raw/bots"]
    B3["data/raw/web_logs"]
  end

  subgraph SILVER["Curated zone - Parquet"]
    C1["mouse_events<br/>DATA CONTRACT 1"]
  end

  subgraph GOLD["Feature zone - Parquet"]
    D1["action_features<br/>v, a, jerk, turn angle, curvature"]
    D2["heatmap_grid<br/>50x50 bins"]
  end

  subgraph ML["PySpark MLlib + MLflow"]
    E1["RF / GBT classifier"]
    E2["K-Means behaviour clusters"]
  end

  subgraph SCHED["Trụ cột 3 - DJSF"]
    F1["Workload runner<br/>light / medium / heavy"]
    F2["job_traces<br/>DATA CONTRACT 2"]
    F3["Simulator<br/>SJF / Tetris / DJSF"]
    F4["5 KPI của paper"]
  end

  A1 --> B1
  B1 -->|"action stats - train users"| A2
  A2 --> B2
  A3 --> B3
  B1 & B2 & B3 -->|"ingest + clean D4"| C1
  C1 -->|"Window lag/lead"| D1
  C1 --> D2
  D1 --> E1 & E2
  E1 -->|"model registry"| G["Web demo:<br/>Heatmap + Human/Bot"]
  D2 --> G
  B3 -.->|"batch on click"| G
  C1 & D1 & E1 -.->|"chạy với nhiều lát cắt dữ liệu"| F1
  F1 -->|"psutil + Spark listener"| F2 --> F3 --> F4
```

### 1.1 Chi tiết Trụ cột 3 (mô phỏng lập lịch)

```mermaid
flowchart TD
  T["job_traces.parquet<br/>N khoảng 150-200 job"] --> N["Thêm nhiễu JCT_p = JCT_r x (1 ± ε)<br/>ε ∈ {0, 0.001, 0.01, 0.1, 0.2}"]
  N --> S1["SJF<br/>sắp theo JCT_p tăng dần"]
  N --> S2["Tetris<br/>score = R_n · C_remain"]
  N --> K["Alg.2 k-means 1D theo JCT_p<br/>G ∈ {3,4,5,6} + G theo Eq.15"]
  K --> P["Alg.3 packing<br/>nhóm theo mean JCT tăng dần,<br/>trong nhóm theo R tăng dần"]
  P --> D["Alg.1 DJSF<br/>sắp job set theo JCE = N_m / T_m giảm dần"]
  S1 & S2 & D --> SIM["Discrete-event engine<br/>batch tại t=0, capacity C, chạy bằng JCT_r thật"]
  SIM --> M["Avg JCT · Throughput N*/T* · JCE từng set ·<br/>CPU/RAM/Disk utilisation theo thời gian · Overhead"]
  M --> ML2["MLflow experiment: scheduler_sim"]
```

Quy ước mô phỏng (để 3 thuật toán so sánh công bằng):
- Tất cả job nộp cùng lúc tại t = 0, giống paper.
- Không preempt. Lịch được quyết định theo `JCT_p` (giá trị dự đoán) nhưng thời gian chạy thật dùng `JCT_r`.
- Năng lực cụm C = ⟨2 CPU, 4096 MB RAM, 2048 MB disk⟩, có thể đổi trong `conf/project.yaml`.
- SJF mặc định chạy theo thứ tự nghiêm ngặt (job đầu hàng chưa đủ tài nguyên thì các job sau cũng phải chờ). Có cờ `--backfill` để thử biến thể cho job sau chen lên.
- DJSF đưa nguyên cả job set vào chạy khi R_m vừa với tài nguyên còn lại; từng job trả tài nguyên ngay khi xong.
- Có kiểm thử đơn vị bằng chính các ví dụ trong paper (mục 6).

---

## 2. Data Contract (chốt cuối Tuần 1, phiên bản `v1.0`)

> File code nguồn sự thật dự kiến: `src/common/schemas.py` (StructType PySpark). Đổi schema ⇒ tăng version + thông báo cả nhóm.

### 2.1 `mouse_events` – `data/curated/mouse_events/` (Parquet, partition theo `source`)

| Cột | Kiểu | Null? | Mô tả / Ràng buộc |
|---|---|---|---|
| `source` | string | Không | `sapimouse` \| `bot_bezier` \| `bot_humancurve` \| `web_demo` |
| `user_id` | string | Không | `u035`…; bot giữ `user_id` của action gốc; web: `web_<uuid8>` |
| `session_id` | string | Không | `u035_2020_05_14_3min`; bot: `bot_<session_gốc>`; web: `web_<uuid>` |
| `session_type` | string | Có | `1min` \| `3min` \| `5min` \| `web` |
| `sub_session_id` | int | Không | Tăng 1 khi nghỉ > 5000 ms (D4) |
| `action_id` | long | Có | Chỉ số action trong session (cắt tại `Released`); null cho sự kiện thừa ở cuối session |
| `seq` | int | Không | Thứ tự gốc trong file; dùng để phân định khi trùng `ts_ms` |
| `ts_ms` | long | Không | ms tính từ khi bắt đầu session; ≥ 0 |
| `x`, `y` | int | Không | Pixel; ≥ 0 |
| `x_norm`, `y_norm` | double | Không | ∈ [0,1] (D9) |
| `viewport_w`, `viewport_h` | int | Có | Chỉ có ở web demo |
| `button` | string | Không | `NoButton` \| `Left` \| `Right` \| `Scroll` |
| `state` | string | Không | `Move` \| `Drag` \| `Pressed` \| `Released` |
| `label` | int | Không | 0 = Human, 1 = Bot; web demo = −1 (chưa biết) |
| `split` | string | Không | `train` \| `test` \| `demo`, theo hash(`user_id`) (D8) |
| `ingest_version` | string | Không | ví dụ `v1.0` |

Kiểm tra chất lượng (pipeline phải fail nếu vi phạm): không null ở các cột "Không"; không trùng khóa dedup; `x_norm`, `y_norm` ∈ [0,1]; với mỗi `user_id` chỉ có đúng 1 giá trị `split`; với `split=train`, tỷ lệ lớp nằm trong khoảng 40–60 %.

### 2.2 `job_traces` – `data/traces/job_traces/` (Parquet; mỗi lần chạy một file)

| Cột | Kiểu | Mô tả |
|---|---|---|
| `job_id` | string | `j0001`… duy nhất |
| `job_type` | string | `light` \| `medium` \| `heavy` |
| `workload` | string | `eda_stats`, `heatmap`, `feat_window`, `train_rf`, `train_gbt`, `kmeans`, `cv_rf`… |
| `data_fraction` | double | 0,05–1,0 (lát cắt dữ liệu) |
| `params_json` | string | numTrees, maxDepth, k, số fold… |
| `input_rows`, `input_bytes` | long | Kích thước đầu vào |
| `spark_master`, `driver_memory`, `shuffle_partitions` | string/string/int | Cấu hình khi chạy (≤ C) |
| `host_profile` | string | Mã máy tham chiếu (D11) |
| `start_ts`, `end_ts` | timestamp | |
| `jct_sec` | double | `end_ts − start_ts` (wall-clock của riêng job, chạy đơn lẻ) |
| `cpu_cores_avg` | double | (user+sys CPU-time) / wall, cộng dồn cây tiến trình (driver + JVM) |
| `ram_peak_mb` | double | Peak RSS của cây tiến trình (lấy mẫu psutil 200 ms – giống script Phase 1) |
| `disk_mb` | double | Shuffle write + spill + output (Spark REST API / thư mục `spark.local.dir`) |
| `cpu_norm`, `ram_norm`, `disk_norm` | double | Chia cho C tương ứng; ∈ (0, 1] – job vượt C bị loại |
| `status` | string | `SUCCESS` \| `FAILED` \| `OOM` |
| `rep` | int | Lần lặp (≥ 3 lần/cấu hình, lấy trung vị) |
| `mlflow_run_id` | string | Liên kết sang MLflow |

Mục tiêu trace: khoảng 150–200 job, gồm ≥ 6 workload × ≥ 5 `data_fraction` × tham số × 3 lần lặp. Phân phối JCT phải trải dài ≥ 1 bậc độ lớn (paper dùng thang log₅) để k-means có cụm rõ.

---

## 3. Cấu trúc thư mục đề xuất (`Project/BDA_groupcode/`)

```text
BDA_groupcode/
├── README.md                  # cài đặt VM, cách chạy end-to-end
├── requirements.txt           # pyspark==3.5.3, mlflow, psutil, flask, pyclick, pandas, pyarrow, matplotlib
├── conf/
│   ├── project.yaml           # đường dẫn, capacity C, G, ε, seed, tỷ lệ split
│   └── spark-defaults.conf    # driver.memory, shuffle.partitions, local.dir
├── data/                      # (gitignore)
│   ├── raw/sapimouse/         # ← chuyển từ candidates/sapimouse_raw (Tuần 1)
│   ├── raw/bots/              # output generator
│   ├── raw/web_logs/          # CSV từ web demo
│   ├── curated/mouse_events/  # CONTRACT 1
│   ├── features/              # action_features, heatmap_grid
│   ├── traces/job_traces/     # CONTRACT 2
│   └── candidates/            # chỉ còn sapimouse, sapimouse_raw, sapiagent – dọn hẳn sau Tuần 1
├── src/
│   ├── common/                # spark_session.py, schemas.py, config.py, io.py
│   ├── etl/                   # ingest_sapimouse.py, ingest_web.py, clean.py, segment_actions.py
│   ├── bots/                  # generate_bots.py (bọc lại SapiAgent: bezier + humancurve, D6/D7)
│   ├── features/              # window_features.py, heatmap.py
│   ├── ml/                    # train_classifier.py (RF/GBT), cluster_kmeans.py, evaluate.py
│   └── scheduler/             # trace_runner.py, workloads.py, simulator.py,
│                              # policies/{sjf,tetris,djsf}.py, kmeans1d.py, metrics.py, experiments.py
├── webapp/                    # app.py (Flask), static/mouse_logger.js, templates/
├── notebooks/                 # EDA, hình cho báo cáo (chỉ đọc Parquet)
├── tests/                     # test_contract.py, test_clean.py, test_djsf_paper_examples.py
├── scripts/                   # setup_vm.sh, run_pipeline.sh, discovery_profile.py (Phase 1)
├── docs/                      # PHASE1_DISCOVERY.md, ARCHITECTURE.md, _notes/
├── reports/figures/
└── mlruns/                    # MLflow file store (gitignore)
```

---

## 4. Phân công 4 luồng × 3 tuần

| Luồng (người) | Tuần 1 | Tuần 2 | Tuần 3 |
|---|---|---|---|
| **L1 – Hạ tầng/ETL/Web** (2 DEV) | `setup_vm.sh`, `schemas.py`, ingest + clean + segment → `mouse_events` (chỉ human); chốt contract | EDA, heatmap người vs bot; khung Flask + JS logger | Nối web → pipeline batch → hiển thị dự đoán; hoàn thiện demo |
| **L2 – Bot/Feature/ML** (1 DEV/DS) | `generate_bots.py` (D6–D8), đưa bot vào `mouse_events` | `window_features.py`; RF/GBT/K-Means + MLflow; đạt F1 ≥ 0,85, AUC ≥ 0,90 | Tune bằng CrossValidator, phân tích lỗi, export model cho web |
| **L3 – Scheduler** (1 DEV) | `kmeans1d`, SJF/Tetris/DJSF + test theo ví dụ paper (trên trace giả) | `trace_runner.py` thu trace thật từ workload của L1/L2 | Thí nghiệm G ∈ {3..6}, ε, 5 KPI, hình vẽ |
| **L4 – BA/Báo cáo** (1 BA) | Đặc tả nghiệp vụ, KPI, khung báo cáo; tìm thêm tài liệu (SapiMouse/SapiAgent, Tetris SIGCOMM'14, Spark tuning) | Trực quan hoá, đối chiếu kết quả với paper | Báo cáo + slide + kịch bản demo |

Điểm phụ thuộc chính: L3 cần workload thật từ L1/L2 trước **giữa Tuần 2**. Nếu trễ, L3 vẫn tiến hành được trên trace giả có cùng schema.

---

## 5. Quy tắc chống OOM & tái lập (bắt buộc)

- `spark.driver.memory` ≤ 50 % RAM VM (4 GB với VM 8 GB); `spark.sql.shuffle.partitions = 8` (local), đặt `spark.local.dir` trên ổ có ≥ 10 GB trống.
- Mọi bảng trung gian ghi Parquet (snappy); không `collect()` hay `toPandas()` nếu kết quả có thể > 100K dòng. Heatmap phải gộp thành lưới trên Spark trước khi chuyển về driver.
- Window function luôn `partitionBy("session_id")` + `orderBy("ts_ms","seq")`; chỉ `cache()` bảng feature.
- Đặt seed cố định (`conf/project.yaml`); mỗi run ML hoặc mô phỏng đều log params, metrics, artefact lên MLflow.

---

## 6. Kiểm thử chấp nhận cho DJSF (lấy số từ chính paper)

| Ví dụ trong paper | Kỳ vọng |
|---|---|
| Fig. 1 – Job 1 (4 s, 100 % tài nguyên) và Jobs 2–5 (4,2 s, 25 % mỗi job) | Avg JCT của SJF = **7,36 s**; DJSF = **5,0 s** (giảm 32,07 %) |
| Fig. 4 / Table 2 – máy ⟨0,2,0,2,0,2⟩, 5 job | Điểm Tetris = 0,08 / 0,12 / 0,42 / 0,10 / 0,08 → chọn Job 3, JCE = **0,2** (theo paper) |
| §4.3 – 6 job, mỗi job R = 0,5, JCT = 1,2,5,6,9,10 | Có căn chỉnh JCT: tổng JCE = **1,533**; không căn chỉnh {1,6},{2,5},{3,4} = **0,755** |
| Theorem 1 | Với mọi J₁, J₂ sinh ngẫu nhiên, thứ tự theo JCE giảm dần cho tổng JCT ≤ thứ tự ngược |

> [!NOTE]
> Ví dụ Fig. 4 trong paper hơi mâu thuẫn: Job 3 yêu cầu ⟨0,8,0,7,0,6⟩, lớn hơn tài nguyên máy ⟨0,2,0,2,0,2⟩. Test chỉ dùng ví dụ này để kiểm cách tính điểm (tích vô hướng); ràng buộc "vừa tài nguyên" được kiểm riêng.

---

## 7. Rủi ro còn mở

| Rủi ro | Giảm thiểu |
|---|---|
| Bot quá dễ phân biệt → F1 ≈ 1 không thuyết phục | D7 + báo cáo riêng hiệu năng trên `bot_humancurve`; ablation bỏ các đặc trưng thời gian |
| Thư viện SapiAgent cần `pyclick`/Keras | Chỉ dùng `pyclick` + `BezierCurve` (không cần TF). Nhánh autoencoder ngoài phạm vi |
| JCT trên VM dao động | ≥ 3 lần lặp, lấy trung vị, cố định `host_profile` |
| Web demo có rất ít dữ liệu | Demo chỉ suy luận (inference), không huấn luyện lại; `label = -1` |
