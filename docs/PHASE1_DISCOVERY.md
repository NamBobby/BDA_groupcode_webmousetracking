# PHASE 1 – DISCOVERY: Kiểm định Dataset, Bản đồ tài liệu & Phản biện `grill-me`

> Đề tài: **Website Mouse Tracking by Spark** · Nhóm 5 người · 3 tuần · PySpark 3.5 (Local → Cluster) · MLflow
> Mọi con số bên dưới được tạo bởi [`scripts/discovery_profile.py`](../scripts/discovery_profile.py) (PySpark 3.5.3, JDK 17, `local[2]`, `driver.memory=2g` để giả lập VM nhỏ). Số liệu thô: `docs/_notes/profile_*.json`. **Không có số nào được ước đoán**, trừ khi ghi rõ "(ước lượng)".

---

## 0. Trạng thái tải dữ liệu (thực tế)

| # | Nguồn | Kết quả | Dung lượng trong `data/candidates/` | Ghi chú |
|---|---|---|---|---|
| 1 | GitHub Balabit | ✅ Tải **toàn bộ** | 241 MB (`balabit/`) | 10 user, 1.676 session |
| 2 | GitHub SapiMouse (repo) | ✅ Repo chỉ có **code + feature đã xử lý** (`input_csv_mouse`, |dx|,|dy| theo block 128) – *không có raw* | 36 MB (`sapimouse/`) | Raw log lấy từ trang tác giả `ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip` |
| 2' | SapiMouse raw (zip công khai của tác giả) | ✅ Tải & giải nén | 40 MB (`sapimouse_raw/`) | 120 user, 245 file session |
| 2b | GitHub SapiAgent | ✅ Chỉ **code** (không có data riêng, dùng lại SapiMouse) | 1 MB (`sapiagent/`) | Không profile được như dataset |
| 3 | HuggingFace CaptchaSolve30k | ⚠️ `test.jsonl` = **812 MB** (> 200 MB) → chỉ tải **100 MB đầu** (cắt đúng ranh giới dòng) = 613/30.000 session. `train.jsonl` **không tải** | 100 MB + README (`captchasolve30k/`) | Mẫu ≈ 2% tổng số session; số liệu chỉ đại diện cho mẫu |
| 4 | Kaggle #1 Stealth Bot | ❌ **Không tải được** – truy cập ẩn danh trả HTTP 404, máy không có `~/.kaggle/kaggle.json` | – | Cần **Kaggle API token** từ bạn |
| 5 | Kaggle #2 Daily Usage | ❌ Như trên | – | Như trên |

> [!IMPORTANT]
> Hai dataset Kaggle **chưa được kiểm định và chưa chấm điểm** (không bịa số). Nếu bạn muốn đưa vào vòng so sánh, hãy cung cấp token (`~/.kaggle/kaggle.json`) hoặc tải tay 2 file zip vào `data/candidates/`. Đặc biệt **Stealth Bot** có thể lấp đúng lỗ hổng *nhãn bot* mà cả 3 dataset còn lại đều thiếu.

Môi trường dựng được: `.venv` (pyspark 3.5.3) + `.tools/jdk-17` (JDK 23 mặc định của máy **không tương thích** Spark 3.5 → bắt buộc JDK 8/11/17; đây là điểm cần ghi vào tài liệu cài đặt VM).

---

## 1. Chấm điểm Dataset (thang 1–5)

### 1.1 Số liệu đo thực tế bằng PySpark

| Chỉ số | Balabit | SapiMouse (raw) | CaptchaSolve30k (mẫu 100 MB) |
|---|---|---|---|
| Số dòng | **4.609.929** | **1.184.434** | 1.604.005 (mẫu) |
| Số session | 1.676 | 245 | 613 (mẫu) |
| Số user | 10 | 120 | không có ID |
| Null (`session_id, ts, x, y, state`) | 0 % | 0 % | 0 % |
| Dòng trùng (session, ts, x, y, state) | 35.088 (0,76 %) | 17.816 (1,50 %) | 0 |
| Dòng có Δt ≤ 0 (trong session, sau sort) | **689.174 (14,95 %)** | 20.304 (1,71 %) | 0 |
| Dải x / y | 0–65535 / 0–65535 | 9–2549 / 48–1240 (pixel màn hình) | −5,3–206 / −125–200 (lưới 200×200 chuẩn hoá) |
| Tọa độ âm | 0 | 0 | 3.373 (0,21 %) |
| Timestamp lớn nhất | **4.292.978 s** (outlier) | 4.115 s | 59 s |
| `state` | Move, Pressed, Released, Drag, Down, Up | Move, Drag, Pressed, Released | Down, Move (suy từ `isDown`) |
| Dòng/session: min / p50 / p90 / p99 / max | 114 / 1.182 / 3.845 / **45.839** / **83.091** | 865 / 4.390 / 7.781 / 16.216 / 25.451 | 840 / 2.216 / 4.343 / 9.048 / 14.200 |
| CV (std/mean) dòng/session | **2,70** | 0,70 | 0,59 |
| max/median | **70,3×** | 5,8× | 6,4× |
| Nhãn sẵn có | `user_id` (10 lớp) + `is_illegal` cho **816** session (405 illegal / 411 legal) | `user_id` (120 lớp); **không** nhãn bot | `gameType` (3 lớp), `touchscreen`; **không** nhãn bot/user |
| Job đặc trưng (lag/Window: v, a, góc rẽ) – thời gian | 1,91 s (≈2,4 M dòng/s) | 1,28 s (≈0,9 M dòng/s) | 0,75 s (≈2,1 M dòng/s) |
| Tổng thời gian profile (load+DQ+feature) | 31,4 s | 12,2 s | 5,2 s |
| **Peak RSS** (driver Python + JVM) | **1.766 MB** | **996 MB** | 1.749 MB |

Lưu ý phát hiện quan trọng:
- **Balabit**: ~15 % dòng có Δt ≤ 0 (nhiều event cùng timestamp) ⇒ vận tốc = dist/Δt sẽ chia 0/vô cực nếu không lọc; tọa độ chạm trần 65535; có timestamp ≈ 2³² ms (nghi tràn số/sentinel). `session_id` không phải cột – phải suy ra từ tên file.
- **SapiMouse**: có 245 session thay vì 240 (120 user × 2) và có file thuộc nhóm "5min" (9.298 dòng) ⇒ đặt tên không đồng nhất; chỉ ~2 session/user.
- **CaptchaSolve30k**: tọa độ là lưới 200×200 đã chuẩn hoá, **lấy mẫu cố định 240 Hz** (không phải event-driven như chuột thật) ⇒ vận tốc/gia tốc mang tính nhân tạo; ~62 % tick có `isDown=true` (đây là game kéo-thả, không phải duyệt web). Ước lượng bản đầy đủ: 30.000 × ~2.617 dòng ≈ **78 triệu dòng** (ước lượng, chưa đo) – vượt xa RAM VM.

### 1.2 Bảng điểm

Quy tắc chấm (cố định trước khi xem điểm): C1 – 5 khi null≈0 và dup <2 % và Δt≤0 <2 % và không outlier tọa độ/thời gian; trừ 1 điểm cho mỗi nhóm lỗi. C2 – ≥2M dòng = 5; ≥500K = 4; <500K ≤3. C4 – CV: <0,5=2; 0,5–1=3; 1–2=4; >2=5. C5 – peak RSS <1,2 GB & <15 s = 5; <2 GB & <45 s = 4; còn lại 3.

| Tiêu chí | Balabit | SapiMouse | CaptchaSolve30k | Kaggle #1/#2 |
|---|---|---|---|---|
| C1 Schema & Data Quality | **3** (Δt≤0 15 %, outlier ts, tọa độ 65535, session_id từ tên file) | **5** | **4** (tick nhân tạo, tọa độ âm 0,2 %, thiếu `state` thật) | n/a |
| C2 Volume ≥ 500K | **5** (4,6 M) | **4** (1,18 M) | **4** (mẫu 1,6 M; bản full ~78 M ước lượng) | n/a |
| C3 Label Readiness (MLlib) | **3** (có nhãn `is_illegal` nhưng chỉ 816 session, tấn công là *giả lập bằng trộn user*; 10 lớp user) | **3** (120 lớp user nhưng ~2 session/user; không nhãn bot) | **2** (chỉ `gameType`/`touchscreen`, không bot/user) | n/a |
| C4 Session Skew (đa dạng JCT) | **5** (CV 2,70; max/median 70×) | **3** (CV 0,70; 5,8×) | **3** (CV 0,59; 6,4×) | n/a |
| C5 PySpark CPU/RAM | **4** (1,77 GB, 31 s) | **5** (1,0 GB, 12 s) | **3** (1,75 GB cho chỉ 100 MB JSON lồng nhau; bản full sẽ nổ) | n/a |
| C6 Uy tín & sát ngữ cảnh web | **4** (benchmark kinh điển, nhưng là RDP/remote-desktop, không phải web) | **5** (IEEE 2021, thu thập bằng JS app **trong trình duyệt**, có SapiAgent sinh bot) | **2** (2026, ~570 lượt tải, tác giả sinh viên; là game captcha; ToS cấm biometric profiling) | n/a |
| **Tổng /30** | **24** | **25** | **18** | **Chưa kiểm định** |

> [!NOTE]
> Cách chấm C3 là phán đoán dựa trên số liệu nhãn đo được (số session có nhãn, số lớp, tỷ lệ cân bằng). C6 là đánh giá định tính – nên coi là ý kiến, không phải số đo.

---

## 2. Phân tích chuyên sâu (kịch bản: có ≥ 2 dataset tiềm năng)

**Kết luận sơ bộ:** *Không* có `NO-GO`. Hai ứng viên đạt chuẩn ≥ 500K dòng: **SapiMouse (25/30)** và **Balabit (24/30)** – chênh lệch 1 điểm, nên quyết định phụ thuộc câu trả lời nghiệp vụ ở mục 4. CaptchaSolve30k (18/30) **loại** (sai ngữ cảnh, không nhãn, ToS hạn chế, nặng RAM). Kaggle: chờ token.

### 2.1 So sánh Lợi ích – Hạn chế – Rủi ro

| | **SapiMouse (+ SapiAgent)** | **Balabit** |
|---|---|---|
| **Lợi ích (Tech)** | Sạch nhất, nhẹ nhất (1 GB RAM, 12 s). Log do **JS thu trong trình duyệt**, event-driven – giống hệt thứ nhóm sẽ bắt ở bước demo web. Có Pressed/Released/Drag → đặc trưng click/drag. | Nhiều dòng nhất (4,6 M), **skew cực mạnh (70×)** → sinh job nhẹ/vừa/nặng cho DJSF *tự nhiên* chỉ bằng cách chọn tập session. Có nhãn `is_illegal` thật cho 816 session. |
| **Lợi ích (Nghiệp vụ)** | Câu chuyện "phân biệt người thật vs bot trên website" rất khớp; SapiAgent cho công thức sinh bot (Bézier/autoencoder). | Bài toán anomaly/chiếm tài khoản đã có benchmark và baseline AUC để so sánh. |
| **Hạn chế (Tech)** | 1,18 M dòng chỉ vừa đủ; skew yếu (CV 0,7) vì phiên cố định 1/3 phút → job-size đa dạng phải tạo bằng cách ghép/cắt session; ~2 session/user ⇒ chia train/test theo session rất mỏng, phải chia theo block (128 sự kiện). **Không có nhãn bot sẵn.** | Chất lượng dữ liệu thấp nhất: 15 % Δt≤0, ts outlier, tọa độ trần 65535 ⇒ cần bước làm sạch đáng kể. Chỉ 10 user. Session_id phải suy từ tên file. 1,8 GB RAM đỉnh (vẫn chạy được). |
| **Hạn chế (Nghiệp vụ)** | Nhãn bot là *do nhóm tự sinh* → kết quả "bot detection" phụ thuộc chất lượng bot giả (nguy cơ thiên lệch/tự thuyết phục). | "Illegal" = *user khác trộn vào*, **không phải bot**; README nói rõ attacker là giả lập, hành vi quản trị RDP ≠ duyệt web. |
| **Rủi ro** | Bot tự sinh quá dễ phân biệt → accuracy ảo ~100 %. Lỗi định dạng file (245 vs 240 session, nhóm "5min"). Điều khoản dữ liệu của trang tác giả cần xác nhận khi trích dẫn. | Mô hình học "chữ ký thiết bị/RDP" thay vì hành vi; heatmap vô nghĩa vì tọa độ RDP đa độ phân giải (0–65535). |
| **Tiềm năng mở rộng** | **Cao**: (a) SapiAgent sinh bot → có nhãn nhị phân (khả thi, code đã có; bản deep-learning cần TensorFlow – nên dùng bản Bézier trước); (b) JS logger `mousedynamicsdatalogger` do chính tác giả công bố → bắt log web thật cùng schema; (c) Structured Streaming chỉ cần ghi log vào thư mục và đọc stream. | **Trung bình**: ghép được bot giả nhưng schema/độ phân giải khác nhau; log web thật khó đồng nhất với tọa độ 0–65535 (phải chuẩn hoá). Streaming khả thi nhưng ít ý nghĩa nghiệp vụ. |

### 2.2 Khả năng ghép thêm ý tưởng mới

| Ý tưởng | Khả thi? | Điều kiện / nhận xét |
|---|---|---|
| Sinh bot bằng SapiAgent | ✅ cao (với SapiMouse) | Bắt đầu bằng Bézier + nhiễu (không cần GPU); tránh phụ thuộc TF. Cần dùng *split theo user* để bot/human không rò rỉ. |
| Tự bắt log chuột web bằng JS | ✅ trung bình–cao | Dùng đúng schema SapiMouse `timestamp,button,state,x,y`; cần ≥ ~20 người dùng thử để có dữ liệu ý nghĩa; rủi ro thời gian (tuần 3). |
| Spark Structured Streaming | ✅ nhưng là tuỳ chọn | Không có trong tài liệu môn (xem mục 3); dùng cho demo "near real-time" nên đặt ở mức *stretch goal*. |
| Job Trace cho DJSF | ✅ độc lập với dataset | Job nặng/nhẹ sinh bằng *kích thước dữ liệu + số phép Window/ML*; skew của dataset chỉ hỗ trợ, không quyết định. |

---

## 3. Bản đồ tài liệu tham khảo

### 3.1 Tài liệu đang có trong `MSA36HN/MSA36-BDA/` (đã đọc bằng trích xuất văn bản)

| Tài liệu | Dùng cho phần nào của hệ thống | Mức dùng được |
|---|---|---|
| **Hu & Li (2022)**, *Improved Heuristic Job Scheduling…* (Tsinghua Sci. & Tech. 27(2)) | **Trụ cột 3**: Alg.1 DJSF; Alg.2 k-means gom JCT (thang log₅); Alg.3 job packing; chỉ số *job completion efficiency* JCE = Nₘ/Tₘ; vector tài nguyên ⟨CPU,RAM,disk⟩; Tetris = tích vô hướng; thử nghiệm 1000 job; Table 4 (sai số dự đoán JCT) và Table 5 (số nhóm k) | ★★★ Cốt lõi. Lưu ý: paper là **mô phỏng trên Google trace**, JCT được *giả định biết/dự đoán* |
| `slide1_bigdata.pdf` (134 trang) + `Spark_Intro/chapter1` | Lý thuyết nền: 3V, cluster/parallel computing, YARN; mở đầu báo cáo | ★★ |
| `Spark_Intro/chapter2` (RDD) | Partition, transformation/action – giải thích tính song song | ★★ |
| `Spark_Intro/chapter3` (DataFrame) | Đọc CSV/JSON, `select/filter/groupBy` cho EDA/ETL | ★★★ |
| `Spark_Intro/chapter4` (MLlib, K-means) | K-means (phân cụm hành vi **và** gom JCT của DJSF) | ★★★ |
| `Spark_ML/chapter1–3` | Khái niệm ML, chuẩn bị dữ liệu, one-hot, tránh rò rỉ dữ liệu | ★★ |
| `Spark_ML/chapter4` | Pipeline, Random Forest, GBT, CrossValidator | ★★★ (Trụ cột 2) |
| `slide2_IntroSimpleWordCount.pdf` | MapReduce/WordCount – minh hoạ mô hình xử lý | ★ (chỉ dùng cho phần lý thuyết) |
| *Hadoop For Dummies* (411 tr.) | **YARN Capacity/Fair Scheduler** (chuẩn so sánh nền với DJSF), kiến trúc HDFS/YARN | ★★ (chương YARN/scheduler) |
| *Hadoop with Python* (71 tr.) | Python + Hadoop streaming/PySpark cơ bản; cache/persist/broadcast | ★ |

**Những thứ KHÔNG có trong tài liệu hiện có (đã tìm từ khoá):** Window Functions của Spark SQL (chỉ sách Hadoop nhắc "window" rời rạc), Structured Streaming, MLflow, Spark tuning/OOM, Mouse Dynamics. ⇒ các khối này phải dựa vào tài liệu bên ngoài.

### 3.2 Cần tìm thêm (đề xuất 3 tài liệu)

1. **Mouse dynamics (lý thuyết đặc trưng & bot):** Antal, Fejér, Buza (2021) *SapiMouse: Mouse Dynamics-based User Authentication Using Deep Feature Learning* (IEEE SACI) **và** Antal, Buza, Fejér (2021) *SapiAgent: A Bot Based on Deep Learning to Generate Human-Like Mouse Trajectories* (IEEE Access 9). → lấp lỗ hổng "vì sao vận tốc/gia tốc/góc rẽ phân biệt người–bot" + cách sinh bot. *(Cần tải bản PDF; chưa có trong thư mục.)*
2. **Spark scheduling & tuning:** Karau/Warren *High Performance Spark* (O'Reilly) hoặc tài liệu chính thức *Spark – Job Scheduling* & *Tuning Guide* (cấu hình `spark.scheduler.mode FAIR`, `spark.executor.cores`, `memoryOverhead`) → cần để **đo JCT/CPU/RAM thật** và chống OOM.
3. **Scheduling baseline nền tảng:** Grandl et al. (2014) *Multi-Resource Packing for Cluster Schedulers (Tetris)*, SIGCOMM — nguồn gốc Tetris mà paper DJSF chỉ mô tả ngắn; cần để cài đúng điểm packing. (Tuỳ chọn thay thế: Spark Structured Streaming Programming Guide nếu chọn stretch goal streaming.)

---

## 4. Phản biện `grill-me` – 8 câu hỏi (cần bạn trả lời trước khi chốt dataset)

Mỗi câu có **đề xuất mặc định** của tôi để bạn chỉ cần "đồng ý" hoặc sửa.

### Tech (4)

**T1 – Rủi ro OOM & giới hạn VM.** Số liệu trên cho thấy 4,6 M dòng đã tốn ~1,8 GB RSS với `local[2]`/2g. VM thật của nhóm có bao nhiêu RAM/core/đĩa? Bạn chấp nhận quy tắc: *mọi job ≤ 60 % RAM VM, dữ liệu lưu Parquet partition theo session, không `collect()` dữ liệu thô, bỏ `.cache()` trừ bảng feature*?
→ *Mặc định:* giả định VM 4 GB RAM / 2 core / 20 GB đĩa; Parquet + `repartition(session_id)`.

**T2 – Đo JCT/tài nguyên cho DJSF.** Paper *giả định biết JCT*. Bạn muốn (a) chạy từng job **một mình** để đo JCT thực + CPU/RAM (dùng `psutil`/Spark REST API/`SparkListener`) rồi mô phỏng lập lịch lại offline, hay (b) thực sự submit đồng thời lên Spark cluster với FAIR/FIFO? Và JCT dùng cho DJSF là *đã đo* hay *dự đoán* (có chấp nhận sai số như Table 4)?
→ *Mặc định:* (a) đo thật từng job, **mô phỏng** DJSF/SJF/Tetris trên trace (đúng cách paper làm), rồi (b) chạy 1 thử nghiệm cluster nhỏ nếu còn thời gian; ~100–200 job (paper dùng 1000).

**T3 – Edge case log chuột.** Đã đo: Balabit có 15 % Δt≤0, ts outlier ~2³² ms, tọa độ 65535; SapiMouse có 1,5 % trùng. Quy tắc làm sạch của nhóm là gì: bỏ dòng trùng? gộp event cùng timestamp? cắt session theo khoảng nghỉ (idle gap, ví dụ > 2 s)? cửa sổ cố định theo **số sự kiện** (128 như SapiMouse) hay theo **thời gian**? Xử lý Δt=0 bằng cách nào (loại bỏ / nội suy)?
→ *Mặc định:* dedup, loại Δt≤0 khi tính vận tốc, cửa sổ 128 sự kiện, idle gap 2 s, chuẩn hoá tọa độ theo độ phân giải.

**T4 – Chia luồng 5 người / 3 tuần.** Đề xuất: P1 ETL+làm sạch+Parquet; P2 EDA/Heatmap + đặc trưng (Window); P3 MLlib (RF/GBT/K-Means + MLflow); P4 sinh Job Trace + đo JCT/tài nguyên; P5 cài DJSF/SJF/Tetris + báo cáo. Hợp đồng giao tiếp giữa các luồng là gì (schema Parquet, tên cột, version)? Bạn có chấp nhận **chốt schema + dữ liệu mẫu cuối tuần 1**, và có ai trong nhóm bắt log web (JS) hay bỏ?
→ *Mặc định:* chấp nhận phân công trên; schema `session_id,user_id,ts,x,y,state,button,label` chốt ngày 3.

### Nghiệp vụ / BA (4)

**B1 – Định nghĩa Bot/Anomaly.** "Bot" là gì trong đề tài: (a) *script tuyến tính/Bézier*, (b) *bot mô phỏng giống người (SapiAgent)*, (c) *người dùng lạ chiếm tài khoản (kiểu Balabit)*, hay (d) cụm hành vi bất thường *không giám sát* (K-Means)? Chọn khác nhau ⇒ chọn dataset khác nhau. Ai gán nhãn và độ khó của bot ở mức nào?
→ *Mặc định:* (a)+(b) trên SapiMouse; K-Means chỉ để khám phá hành vi.

**B2 – KPI báo cáo.** Thành công đo bằng gì: Accuracy/F1/AUC của phân loại, độ trễ xử lý (JCT trung bình, throughput) của DJSF so với SJF/Tetris, hay cả hai? Ngưỡng "đạt" là bao nhiêu (ví dụ DJSF giảm JCT trung bình ≥ 10 % so với SJF — paper báo 23,19 %)? Có cần báo cáo ROC/PR cho lớp bot hiếm không?
→ *Mặc định:* F1 macro & AUC ≥ 0,85; DJSF thắng SJF về avg JCT hoặc throughput trên ≥ 1 cấu hình; mọi run ghi MLflow.

**B3 – Giá trị của Heatmap.** Heatmap để làm gì trong câu chuyện kinh doanh: phát hiện vùng chú ý trên trang (UX), hay phân biệt người/bot? Lưu ý: Balabit (tọa độ 0–65535, RDP) và Captcha (lưới 200×200) **không** gắn với bố cục trang web nào; SapiMouse có pixel màn hình nhưng *không có thông tin DOM/URL*. Heatmap chỉ ý nghĩa nếu có trang demo chung ⇒ bạn có chấp nhận heatmap chỉ ở mức *mô tả phân bố màn hình*?
→ *Mặc định:* heatmap 2D-histogram chuẩn hoá để so sánh người vs bot; heatmap theo trang thật chỉ khi có log web.

**B4 – Mức ưu tiên demo web thực tế.** Demo cuối kỳ cần **(P0)** notebook/dashboard chạy trên dữ liệu có sẵn, **(P1)** có trang web nhỏ + JS logger ghi log thật rồi chạy Spark batch, hay **(P2)** có Structured Streaming near-real-time? Với 3 tuần và 5 người, tôi khuyến nghị P0 chắc chắn + P1 như bonus; P2 bỏ.
→ *Mặc định:* P0 bắt buộc, P1 nếu xong trước tuần 3, P2 không làm.

---

## 5. Cách chốt (để chuyển sang `Archify`)

Vui lòng trả lời **8 câu trên** và chọn **1 dataset duy nhất**. Khuyến nghị hiện tại của tôi (dựa trên số đo + trả lời mặc định ở trên): **SapiMouse (raw) làm dataset chính**, bot tự sinh theo SapiAgent làm nhãn; Balabit chỉ giữ nếu bạn chọn B1(c) hoặc cần skew mạnh. Hoặc gửi Kaggle token nếu muốn đưa 2 bộ Kaggle vào so sánh trước khi chốt.

> [!WARNING]
> Theo ràng buộc của bạn, **chưa** xóa bất kỳ dataset nào trong `data/candidates/`, **chưa** viết code chính (chỉ script kiểm định), và **chưa** vẽ kiến trúc `Archify`. Hiện `data/candidates/` ≈ 420 MB (`balabit` 241 MB, `captchasolve30k` 100 MB, `sapimouse_raw` 40 MB, `sapimouse` 36 MB, `sapiagent` 1 MB) cộng `.venv`, `.tools/jdk-17` (không thuộc candidates).

*Tái lập:* `JAVA_HOME=.tools/jdk-17.0.21.1+2/Contents/Home .venv/bin/python scripts/discovery_profile.py sapimouse balabit captcha`
