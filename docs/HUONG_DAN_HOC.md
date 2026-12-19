# 📘 Học lại project "Student Warning" từ đầu

Tài liệu này dành cho chính anh: đọc theo thứ tự, mỗi phần gồm **khái niệm → code tương ứng → tự kiểm tra**. Mục tiêu là sau khi học xong, anh tự giải thích được 100% project khi phỏng vấn.

> Quy ước: mọi lệnh chạy trong thư mục `student-performance-lstm/`, đã kích hoạt `.venv`.

---

## Mục lục

0. [Bức tranh tổng thể](#0-bức-tranh-tổng-thể)
1. [Dữ liệu: OULAD và dạng "long"](#1-dữ-liệu-oulad-và-dạng-long)
2. [Đặt bài toán: dự báo kỳ tới và data leakage](#2-đặt-bài-toán-dự-báo-kỳ-tới-và-data-leakage)
3. [Tiền xử lý: encode, scale, padding](#3-tiền-xử-lý-encode-scale-padding)
4. [Mô hình: baseline, Logistic, Random Forest, LSTM](#4-mô-hình-baseline-logistic-random-forest-lstm)
5. [Đánh giá: vì sao PR-AUC, chia theo thời gian](#5-đánh-giá-vì-sao-pr-auc-chia-theo-thời-gian)
6. [Giải thích mô hình bằng SHAP](#6-giải-thích-mô-hình-bằng-shap)
7. [LLM: gợi ý cho cố vấn bằng Claude](#7-llm-gợi-ý-cho-cố-vấn-bằng-claude)
8. [Đưa vào sử dụng: Streamlit, FastAPI, Docker](#8-đưa-vào-sử-dụng-streamlit-fastapi-docker)
9. [Chất lượng: test, CI, MLflow](#9-chất-lượng-test-ci-mlflow)
10. [Hạn chế: nói thật khi phỏng vấn](#10-hạn-chế-nói-thật-khi-phỏng-vấn)
11. [Câu hỏi phỏng vấn và gợi ý trả lời](#11-câu-hỏi-phỏng-vấn-và-gợi-ý-trả-lời)
12. [Lộ trình 1 tháng](#12-lộ-trình-1-tháng)
13. [Bảng thuật ngữ](#13-bảng-thuật-ngữ)

---

## 0. Bức tranh tổng thể

```
OULAD (7 file CSV)
   │  prepare_oulad.py
   ▼
Bảng long: 1 dòng = 1 lượt ghi danh × 1 giai đoạn 4 tuần (+ nhãn cảnh báo của giai đoạn đó)
   │  next_semester.py  (build_samples)
   ▼
Mẫu huấn luyện: lịch sử [GĐ1..GĐt] → nhãn GĐ(t+1)
   │  train.py
   ▼
4 "mô hình": baseline, Logistic, Random Forest, LSTM  →  models/, outputs/, mlruns/
   │  predict_next.py → explain.py (SHAP) → advisor.py (Claude)
   ▼
app_next.py (Streamlit) · api.py (FastAPI) · Docker · pytest · CI
```

**Thứ tự đọc code:** `prepare_oulad.py` → `next_semester.py` → `train.py` (hàm `train_next_semester`) → `predict_next.py` → `explain.py` → `advisor.py` → `api.py` → `app_next.py` → `tests/`.

Các file `data_loader.py`, `predict_cli.py`, `train_all` là **chế độ cũ** (dự báo cùng kỳ, có leakage). Chỉ cần biết vì sao chúng bị thay thế, không cần học kỹ.

---

## 1. Dữ liệu: OULAD và dạng "long"

### Khái niệm
- **OULAD**: dữ liệu thật, công khai của Open University (Anh). Các file chính:
  - `studentInfo`: giới tính, tuổi, học vấn, kết quả cuối.
  - `studentVle`: số click mỗi ngày trên hệ thống học trực tuyến, 10 triệu dòng.
  - `assessments` / `studentAssessment`: bài tập, hạn nộp, điểm.
  - `studentRegistration`: ngày rút môn.
- **Dạng wide**: 1 dòng = 1 sinh viên, mỗi kỳ là một cột (`Điểm HK1`, `Điểm HK2`...). Dạng này khó dùng khi các sinh viên có số kỳ khác nhau.
- **Dạng long**: 1 dòng = 1 sinh viên × 1 kỳ. Sinh viên học bao nhiêu kỳ thì có bấy nhiêu dòng. Project dùng dạng này.

### Trong code: `src/prepare_oulad.py`
1. Tạo "khung": mỗi lượt ghi danh × mỗi giai đoạn 4 tuần, đến khi kết thúc môn hoặc rút môn. Dùng `enr.index.repeat(...)` rồi `cumcount()` để đánh số giai đoạn.
2. Gộp click theo giai đoạn bằng `groupby(...).agg(...)`. Đọc file 453MB với `usecols` và `dtype` để tiết kiệm RAM.
3. Tính bài nộp, điểm, nộp trễ, bỏ nộp (bài đến hạn mà không có bản nộp).
4. **Nhãn cảnh báo** của giai đoạn = rút môn **hoặc** điểm TB < 40 **hoặc** bỏ nộp bài.
5. Chia file **theo thời gian**: các đợt 2013B, 2013J, 2014B để train; 2014J để test.

### Tự kiểm tra
- [ ] Vì sao phải đọc `studentVle.csv` với `usecols` và `dtype`?
- [ ] Đặc trưng "Điểm TB tích lũy" được tính bằng hàm pandas nào? (`expanding().mean()`)
- [ ] **Bài tập:** mở `data/oulad_train.csv`, tính tỉ lệ cảnh báo theo `Mã môn` và theo `Giai đoạn`. Giai đoạn nào nhiều cảnh báo nhất, và vì sao?

---

## 2. Đặt bài toán: dự báo kỳ tới và data leakage

### Khái niệm
- **Data leakage (rò rỉ dữ liệu)**: mô hình được nhìn thấy thông tin mà lúc dùng thật chưa có. Kết quả trông rất đẹp nhưng vô dụng.
  - Phiên bản cũ của project dùng điểm **của chính kỳ** để đoán cảnh báo **của kỳ đó**. Khi đã có điểm cả kỳ thì nhà trường cũng đã biết sinh viên có bị cảnh báo hay không, nên dự báo không còn ý nghĩa.
- **Cách làm đúng**: chỉ dùng kỳ 1..t để dự đoán kỳ t+1. Một sinh viên có T kỳ tạo ra **T−1 mẫu**.
- **Đưa cảnh báo quá khứ vào làm đặc trưng**: cảnh báo các kỳ trước là thông tin đã biết, nên được phép dùng. Xem `seq_features = seq_cols + [label_col]`.

### Trong code: `src/next_semester.py`, hàm `build_samples`
```python
for t in range(1, e - s):           # t = số kỳ trong lịch sử
    hists.append(seq[:t])           # lịch sử: kỳ 1..t
    ys.append(int(labels[s + t]))   # nhãn: kỳ t+1
```
Test `test_target_is_the_next_semester_label` kiểm tra đúng điều này, nên nếu ai sửa code gây leakage thì test sẽ báo đỏ.

### Tự kiểm tra
- [ ] Sinh viên chỉ học 1 kỳ có tạo mẫu huấn luyện không? Có được dự báo không?
- [ ] Hãy nêu thêm một kiểu leakage khác. *Gợi ý: chuẩn hoá (scale) trên toàn bộ dữ liệu trước khi chia train/test.*

---

## 3. Tiền xử lý: encode, scale, padding

### Khái niệm
- **Cột theo kỳ** (thay đổi theo thời gian) và **cột cố định** (giới tính, học vấn...). `split_columns` tự nhận diện: cột nào không đổi trong một sinh viên thì là cột cố định.
- **Encode biến phân loại**: chuỗi được chuyển thành số thứ tự, giá trị lạ được gán −1. Đây là cách đơn giản; one-hot sẽ tốt hơn cho mô hình tuyến tính.
- **StandardScaler**: đưa mỗi cột về trung bình 0, độ lệch chuẩn 1. Scaler **chỉ được fit trên tập train** (`fit_preprocessing`) để tránh leakage.
- **Padding và Masking**: LSTM cần đầu vào cùng độ dài. Chuỗi ngắn được thêm giá trị `-99` vào **bên trái**, để bước cuối luôn là kỳ gần nhất. Lớp `Masking(mask_value=-99)` báo cho LSTM bỏ qua các bước đệm này.
- **X_flat** dành cho LR/RF, vốn không đọc được chuỗi. Nó gồm: kỳ gần nhất, trung bình các kỳ, các cột cố định và số kỳ đã học.

### Tự kiểm tra
- [ ] Shape của `X` là `(n, T, f)`. Mỗi chữ n, T, f nghĩa là gì?
- [ ] Vì sao pad bên trái mà không pad bên phải?
- [ ] **Bài tập:** bỏ lớp `Masking` trong `train.py`, train lại (thêm `--no-rf --no-lr` cho nhanh) và so sánh PR-AUC.

---

## 4. Mô hình: baseline, Logistic, Random Forest, LSTM

| Mô hình | Ý tưởng | Ưu | Nhược |
|---|---|---|---|
| **Persistence** (baseline) | Kỳ sau giống kỳ này | Mốc tối thiểu phải vượt | Rất yếu |
| **Logistic Regression** | Tổng có trọng số → sigmoid | Nhanh, dễ giải thích | Chỉ học quan hệ tuyến tính |
| **Random Forest** | Nhiều cây quyết định, lấy trung bình | Mạnh với dữ liệu bảng, ít cần tinh chỉnh | File lớn (đã giới hạn `max_depth` để còn 18MB) |
| **LSTM** | Mạng hồi quy có "bộ nhớ" | Học được xu hướng theo thời gian | Chậm, khó giải thích |

**Các chi tiết cần nhớ:**
- `class_weight='balanced'`: lớp hiếm (bị cảnh báo) được tăng trọng số, giúp tăng recall. Hệ quả là xác suất bị đẩy cao hơn thực tế.
- `EarlyStopping(patience=5, restore_best_weights=True)`: dừng khi `val_loss` không giảm thêm, tránh overfit.
- `Dropout(0.2)`: tắt ngẫu nhiên 20% nơ-ron khi train để giảm overfit.

### Tự kiểm tra
- [ ] Vì sao **luôn phải có baseline**?
- [ ] **Bài tập:** đổi `--hidden-units` (32, 64, 128) rồi xem kết quả trong `mlflow ui`.

---

## 5. Đánh giá: vì sao PR-AUC, chia theo thời gian

### Khái niệm
- **Precision** = trong số sinh viên bị báo nguy cơ, bao nhiêu % thật sự bị cảnh báo.
- **Recall** = trong số sinh viên thật sự bị cảnh báo, bao nhiêu % được phát hiện. Với bài toán cảnh báo sớm, **bỏ sót thường tệ hơn báo nhầm**, nên recall được ưu tiên.
- **ROC-AUC**: khả năng xếp sinh viên có nguy cơ cao hơn sinh viên an toàn. Chỉ số này dễ "đẹp" khi lớp dương hiếm.
- **PR-AUC**: tập trung vào lớp hiếm. Mức ngẫu nhiên bằng tỉ lệ dương, khoảng 0.16. Project đạt **0.56**.
- **Ngưỡng (threshold)**: hạ ngưỡng thì recall tăng, precision giảm. App có thanh trượt để chọn.
- **Chia theo thời gian**: train trên các khóa cũ, test trên khóa mới (2014J), giống hệt cách dùng thật. Nếu chia ngẫu nhiên, cùng một khóa sẽ có mặt ở cả train lẫn test, và kết quả bị lạc quan hơn thực tế.
- **Đánh giá theo độ dài lịch sử**: mô hình đạt ROC-AUC khoảng 0.80 khi mới có 1 giai đoạn, và khoảng 0.86–0.91 khi lịch sử dài hơn.

### Kết quả (tập test 2014J)

| | ROC-AUC | PR-AUC | Recall |
|---|---|---|---|
| Baseline | 0.587 | 0.186 | 0.287 |
| Logistic | 0.826 | 0.434 | 0.714 |
| Random Forest | 0.870 | 0.556 | 0.724 |
| LSTM | 0.860 | 0.562 | 0.730 |

### Tự kiểm tra
- [ ] Mô hình đoán "không ai bị cảnh báo" có accuracy khoảng 84%. Vì sao con số này vô nghĩa?
- [ ] LSTM không hơn RF nhiều. Vậy có nên dùng LSTM không? *Gợi ý: nêu chi phí, khả năng giải thích, và trường hợp có nhiều kỳ hơn.*

---

## 6. Giải thích mô hình bằng SHAP

### Khái niệm
- **SHAP** chia **một dự đoán** thành phần đóng góp của từng đặc trưng. Giá trị dương làm tăng nguy cơ, giá trị âm làm giảm nguy cơ. Cộng tất cả lại với giá trị nền (base value) sẽ ra dự đoán.
- **TreeExplainer** tính SHAP chính xác và nhanh cho mô hình cây, nên project giải thích bằng Random Forest.
- **Giải thích cục bộ** (1 sinh viên): biểu đồ cột trong app. **Giải thích toàn cục** (cả tập): `outputs/shap_summary_oulad.png`.

![Biểu đồ SHAP toàn cục trên tập test 2014J: mỗi chấm là một mẫu, màu đỏ là giá trị cao, nằm bên phải nghĩa là làm tăng nguy cơ](../student-performance-lstm/outputs/shap_summary_oulad.png)

### Trong code: `src/explain.py`
- `shap_matrix`: lấy SHAP của lớp 1. Kết quả có thể là list hoặc mảng 3 chiều tuỳ phiên bản thư viện, nên code xử lý cả hai trường hợp.
- `_raw_values`: lấy giá trị **gốc** (chưa scale) để hiển thị cho người đọc.

### Phát hiện thú vị
"Số giai đoạn đã học" đứng thứ 2. Lý do là nhãn phụ thuộc vào lịch nộp bài: giai đoạn nào có hạn nộp thì dễ bị cảnh báo hơn. **Đây là một phát hiện tốt để kể khi phỏng vấn**: SHAP giúp mình hiểu dữ liệu, không chỉ hiểu mô hình.

### Tự kiểm tra
- [ ] Chạy `python -m src.explain --model-name oulad --data data/oulad_test.csv` và đọc biểu đồ. Màu đỏ và xanh nghĩa là gì?
- [ ] SHAP cho biết **tương quan trong mô hình**, không cho biết **nhân quả**. Hãy cho một ví dụ.

---

## 7. LLM: gợi ý cho cố vấn bằng Claude

### Khái niệm
- Vai trò của LLM ở đây là **diễn giải và đề xuất**. LLM **không** dự đoán và không đọc dữ liệu thô. Mô hình ML cho con số, SHAP cho lý do, LLM viết lại thành lời khuyên dễ hiểu.
- **System prompt** đặt vai trò, định dạng 3 phần và quy tắc: không bịa số, không phán xét, không coi giới tính hay khuyết tật là nguyên nhân.
- **Fallback**: khi không có API key, mất mạng, hoặc model từ chối, app tự chuyển sang `advise_rules`. App không bao giờ bị hỏng vì LLM.
- **Chi phí**: dùng `effort: low` cho tác vụ ngắn. Có thể đổi model rẻ hơn bằng biến `ADVISOR_MODEL`.

### Trong code: `src/advisor.py`
```python
resp = client.beta.messages.create(
    model='claude-opus-5-5', max_tokens=4000, system=SYSTEM_PROMPT,
    output_config={'effort': 'low'},
    betas=['server-side-fallback-2026-07-01'], fallbacks='default',
    messages=[{'role': 'user', 'content': f'Dữ liệu dự báo:\n```json\n{facts}\n```'}],
)
```

### Bài tập mở rộng (tuần 4 của lộ trình)
- Bắt LLM trả về JSON có cấu trúc (mức độ, lý do, hành động) để lưu vào cơ sở dữ liệu.
- Tạo 20 tình huống mẫu rồi chấm chất lượng gợi ý (eval).
- Làm mini-RAG: đưa quy chế học vụ của trường vào, để gợi ý trích dẫn đúng điều khoản.

---

## 8. Đưa vào sử dụng: Streamlit, FastAPI, Docker

- **Streamlit** (`app.py`, `app_next.py`): UI viết hoàn toàn bằng Python. Lưu ý quan trọng:
  - Mỗi lần người dùng thao tác, **toàn bộ script chạy lại**, nên kết quả cần giữ qua `st.session_state`.
  - `@st.cache_resource` giúp chỉ load mô hình một lần.
- **FastAPI** (`api.py`): mỗi hàm Python trở thành một endpoint.
  - `pydantic.BaseModel` kiểm tra dữ liệu đầu vào và trả lỗi 422 khi sai.
  - Trang `/docs` được sinh tự động.
  - `lru_cache` giữ mô hình trong RAM.
- **Docker**: đóng gói code, thư viện và mô hình thành một image chạy được ở mọi nơi. `docker compose up` bật cả API lẫn UI.

![Giao diện Streamlit: danh sách sinh viên xếp theo nguy cơ](images/batch.png)

![Mục "Vì sao?": SHAP cho một sinh viên và gợi ý hành động cho cố vấn](images/explain.png)

### Tự kiểm tra
- [ ] Vì sao API cần mã lỗi 404 và 422 riêng biệt?
- [ ] **Bài tập:** deploy lên Render hoặc Hugging Face Spaces để có link demo cho CV.

---

## 9. Chất lượng: test, CI, MLflow

- **pytest** (`tests/`): 15 test kiểm tra không leakage, đúng số mẫu, padding, API, và fallback khi không có LLM.
  - `conftest.py` train một mô hình tí hon trên dữ liệu giả, mất khoảng 30 giây, nên test không cần dữ liệu thật.
- **GitHub Actions** (`.github/workflows/ci.yml`): mỗi lần push, GitHub tự cài môi trường và chạy test. Đặt `ADVISOR_LLM=off` để không tốn tiền API.
- **MLflow**: lưu tham số, metric và biểu đồ của mỗi lần train. Chạy `mlflow ui` để so sánh các lần train với nhau.

### Tự kiểm tra
- [ ] **Bài tập:** viết thêm 1 test kiểm tra `predict_next_df` báo lỗi khi thiếu cột.

---

## 10. Hạn chế: nói thật khi phỏng vấn

Nhà tuyển dụng đánh giá cao người **biết giới hạn của mô hình mình làm**:
1. OULAD khác bối cảnh Việt Nam: nhịp 4 tuần, đại học mở.
2. Nhãn cảnh báo do mình **tự định nghĩa** (rút môn, điểm < 40, bỏ nộp bài), không phải cảnh báo chính thức của trường.
3. Xác suất chưa được hiệu chỉnh (calibration).
4. Chưa kiểm tra công bằng giữa các nhóm.
5. Một sinh viên có thể học nhiều môn. Mô hình đang coi mỗi lượt ghi danh là độc lập.

---

## 11. Câu hỏi phỏng vấn và gợi ý trả lời

| Câu hỏi | Ý chính để trả lời |
|---|---|
| Kể về project | Vấn đề (cố vấn phát hiện quá muộn) → cách làm (lịch sử → kỳ tới, LSTM và baseline, SHAP, LLM) → kết quả (PR-AUC 0.56 so với 0.19 của baseline, test trên khóa sau) → phục vụ (API, UI, Docker, CI) |
| Khó khăn lớn nhất? | Phát hiện leakage ở phiên bản đầu và thiết kế lại bài toán |
| Vì sao dùng LSTM? | Dữ liệu có thứ tự thời gian, độ dài thay đổi. Nhưng **phải so với RF**: kết quả ngang nhau, nên trong thực tế có thể chọn RF vì nhanh và dễ giải thích |
| Xử lý dữ liệu lệch lớp? | Class weight, đánh giá bằng PR-AUC và recall, chỉnh ngưỡng |
| Làm sao biết mô hình không overfit? | Tập test là khóa sau, early stopping, validation riêng |
| Vì sao dùng LLM mà không viết luật? | LLM diễn giải linh hoạt hơn. Vẫn có luật dự phòng; LLM không ra quyết định |
| Đưa vào sản phẩm thật thì cần gì thêm? | Dữ liệu của trường, train lại định kỳ, theo dõi drift, hiệu chỉnh xác suất, đánh giá công bằng, bảo mật dữ liệu |
| Scale lên 1 triệu sinh viên? | Dự báo theo lô (batch) mỗi tuần, lưu kết quả vào DB, API chỉ đọc kết quả. Gọi LLM khi cần, có cache |

---

## 12. Lộ trình 1 tháng

Mỗi ngày khoảng 3–4 tiếng: 1h học, 2h code trên project, 30' ghi chép vào `NOTES.md`.

### Tuần 1: Dữ liệu và ML cổ điển (mục 1–3 của tài liệu)
| Ngày | Nội dung |
|---|---|
| 1 | Pandas: groupby, merge, cumsum. Chạy lại `prepare_oulad.py`, in dữ liệu sau từng bước |
| 2 | EDA: tỉ lệ nhãn, giá trị thiếu, tỉ lệ cảnh báo theo môn và theo giai đoạn |
| 3 | Data leakage, chia train/test theo nhóm và theo thời gian |
| 4 | Logistic Regression, scale, encode. Thử one-hot rồi so sánh kết quả |
| 5 | Cây quyết định, Random Forest, overfitting |
| 6 | Metric: precision, recall, ROC, PR, chọn ngưỡng |
| 7 | Ôn tập: tự viết lại `build_samples` mà không nhìn code |

### Tuần 2: Deep learning và giải thích (mục 4–6)
| Ngày | Nội dung |
|---|---|
| 8 | Mạng nơ-ron, backprop, optimizer |
| 9 | RNN/LSTM, shape `(n, T, f)` |
| 10 | Padding và Masking. Thử bỏ Masking |
| 11 | Dropout, early stopping, class weight |
| 12 | So với baseline: LSTM có thật sự tốt hơn không? |
| 13 | SHAP cục bộ và toàn cục |
| 14 | Ôn tập: viết 1 trang "model card" |

### Tuần 3: MLOps (mục 8–9)
| Ngày | Nội dung |
|---|---|
| 15 | Git: branch, PR |
| 16 | FastAPI: thử mọi endpoint ở `/docs` |
| 17 | Docker và compose: giải thích từng dòng `Dockerfile` |
| 18 | pytest: viết thêm 2 test |
| 19 | GitHub Actions: cố tình làm hỏng một test để xem CI báo đỏ |
| 20 | MLflow: so sánh 3 lần train |
| 21 | Deploy lên Render hoặc HF Spaces |

### Tuần 4: LLM và CV (mục 7, 10, 11)
| Ngày | Nội dung |
|---|---|
| 22 | Claude API: token, chi phí, gọi thử |
| 23 | Prompt engineering: sửa `SYSTEM_PROMPT` |
| 24 | Structured output (JSON) |
| 25 | RAG trên quy chế học vụ |
| 26 | Agent đơn giản: dự báo → giải thích → soạn email cho cố vấn |
| 27 | Đánh giá LLM (eval) trên 20 tình huống |
| 28 | Viết CV, README có ảnh và link demo |
| 29 | Tự phỏng vấn với bảng ở mục 11 |
| 30 | Quay video demo 2 phút, cập nhật GitHub và LinkedIn |

**Tài liệu tham khảo:**
- *Hands-On Machine Learning* (Géron), chương 2–3 và 6–7.
- [d2l.ai](https://d2l.ai), chương RNN.
- *Interpretable Machine Learning* (Molnar), chương SHAP.
- Tutorial của FastAPI.
- *Designing ML Systems* (Chip Huyen).
- Tài liệu Anthropic về prompt engineering và tool use.

---

## 13. Bảng thuật ngữ

| Thuật ngữ | Nghĩa ngắn gọn |
|---|---|
| Long / wide format | 1 dòng mỗi (sinh viên, kỳ) / 1 dòng mỗi sinh viên |
| Data leakage | Mô hình nhìn thấy thông tin của tương lai |
| Baseline | Mô hình đơn giản làm mốc để so sánh |
| Class imbalance | Một lớp hiếm hơn hẳn lớp còn lại |
| Padding / Masking | Đệm cho chuỗi bằng độ dài / bỏ qua phần đệm |
| Early stopping | Dừng train khi kết quả trên tập validation hết cải thiện |
| ROC-AUC / PR-AUC | Diện tích dưới đường ROC / đường Precision–Recall |
| Threshold | Ngưỡng xác suất để coi là "có nguy cơ" |
| SHAP | Phần đóng góp của mỗi đặc trưng vào một dự đoán |
| Calibration | Hiệu chỉnh để xác suất khớp với tỉ lệ thật |
| Fallback | Phương án dự phòng khi thành phần chính lỗi |
| CI | Tự động chạy test mỗi khi push code |
| Experiment tracking | Lưu lại thông tin của mọi lần train (MLflow) |
