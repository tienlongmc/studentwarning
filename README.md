<div align="center">

# 🎓 Student Warning: Cảnh báo học tập sớm

**Dự báo sinh viên có nguy cơ bị cảnh báo học tập ở _kỳ tới_, giải thích lý do bằng SHAP và gợi ý hành động cho cố vấn bằng LLM.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

![Danh sách sinh viên có nguy cơ](docs/images/batch.png)

</div>

---

## 📌 Mục lục

- [Bài toán](#-bài-toán)
- [Kết quả trên dữ liệu thật](#-kết-quả-trên-dữ-liệu-thật)
- [Kiến trúc](#-kiến-trúc)
- [Cài đặt & chạy nhanh](#-cài-đặt--chạy-nhanh)
- [Huấn luyện](#-huấn-luyện)
- [Giao diện web](#-giao-diện-web)
- [REST API](#-rest-api)
- [Docker, test, CI, MLflow](#-docker-test-ci-mlflow)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Hạn chế & hướng phát triển](#-hạn-chế--hướng-phát-triển)
- [Tài liệu học](#-tài-liệu-học)

---

## 💡 Bài toán

Cố vấn học tập thường chỉ biết sinh viên gặp khó khăn **sau khi** họ đã bị cảnh báo. Project này dự báo **trước một kỳ**: từ dữ liệu các kỳ sinh viên **đã học**, mô hình ước lượng xác suất họ bị cảnh báo ở **kỳ tiếp theo**. Ngoài con số, hệ thống còn cho biết:

1. **Vì sao** sinh viên có nguy cơ (SHAP: yếu tố nào làm tăng hoặc giảm nguy cơ).
2. **Nên làm gì** (Claude viết gợi ý hành động cho cố vấn. Không có API key thì dùng luật có sẵn).

```
Sinh viên A học 4 kỳ → 3 mẫu huấn luyện:
  [K1]           ──►  cảnh báo K2 ?
  [K1, K2]       ──►  cảnh báo K3 ?
  [K1, K2, K3]   ──►  cảnh báo K4 ?
Sinh viên mới học 1 kỳ vẫn được dự báo cho K2  →  một mô hình dùng cho mọi khóa.
```

---

## 📊 Kết quả trên dữ liệu thật

**Dữ liệu:** [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349), giấy phép CC BY 4.0. Gồm khoảng 30 nghìn lượt ghi danh, 7 môn, giai đoạn 2013–2014, có lượt click trên hệ thống học trực tuyến, điểm bài tập và thời điểm rút môn.

- **Mỗi "kỳ"** là một giai đoạn 4 tuần của môn học.
- **Cảnh báo** = trong giai đoạn đó sinh viên rút môn, có điểm TB bài nộp < 40, hoặc bỏ nộp bài.
- **Chia train/test theo thời gian:** train trên các đợt 2013B, 2013J, 2014B; test trên **2014J** là khóa sau, chưa từng thấy khi train. Có 138.754 mẫu train và 73.672 mẫu test, tỉ lệ cảnh báo khoảng 16–20%.

| Mô hình | ROC-AUC | **PR-AUC** | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Baseline "kỳ sau giống kỳ này" | 0.587 | 0.186 | 0.287 | 0.295 | 0.291 |
| Logistic Regression | 0.826 | 0.434 | 0.714 | 0.348 | 0.468 |
| Random Forest | **0.870** | 0.556 | 0.724 | 0.403 | 0.517 |
| **LSTM** | 0.860 | **0.562** | **0.730** | **0.404** | **0.520** |

**Nhận xét:**
- Cả ba mô hình đều vượt xa baseline ngây thơ. LSTM và RF ngang nhau và tốt hơn Logistic.
- Dữ liệu lệch lớp (ít ca cảnh báo), nên **PR-AUC** phản ánh đúng hơn accuracy. Ngẫu nhiên chỉ đạt PR-AUC khoảng 0.16.
- Dự báo ngay sau giai đoạn 1 đã đạt ROC-AUC khoảng 0.80, và tăng dần khi có thêm lịch sử. Xem `outputs/metrics_oulad.json`, mục `by_history_length`.
- Mô hình train với class weight cân bằng, nên **xác suất bị đẩy cao hơn tỉ lệ thật**. Hãy dùng thanh "ngưỡng" để chọn đánh đổi giữa recall và precision.

<p align="center"><img src="docs/images/explain.png" width="85%" alt="Giải thích SHAP và gợi ý cho cố vấn"></p>

Project vẫn giữ bộ **dữ liệu giả lập dạng học kỳ** (`make_demo_data.py`) để minh họa đúng bối cảnh trường đại học Việt Nam (điểm hệ 10/hệ 4, tín chỉ rớt...).

---

## 🏗 Kiến trúc

```
 CSV dạng long (1 dòng = 1 sinh viên × 1 kỳ)
        │
        ▼
 next_semester.py ── encode, scale, cắt chuỗi lịch sử → (X: chuỗi cho LSTM, X_flat: đặc trưng phẳng cho LR/RF)
        │
        ▼
 train.py ── LSTM (Masking, độ dài thay đổi) + Logistic + Random Forest + baseline
        │      → models/<tên>_*.keras|joblib, outputs/metrics_<tên>.json, MLflow
        ▼
 predict_next.py ──► explain.py (SHAP) ──► advisor.py (Claude / luật)
        │                    │                     │
        └──────── app_next.py (Streamlit) ─────────┘── api.py (FastAPI)
```

| Thành phần | Công nghệ |
|---|---|
| Mô hình chính | LSTM (Keras) với `Masking` cho chuỗi dài ngắn khác nhau |
| Baseline | Logistic Regression, Random Forest, "giữ nguyên trạng thái" |
| Giải thích | SHAP `TreeExplainer` trên Random Forest |
| Gợi ý tư vấn | Claude API (`anthropic` SDK), tự chuyển sang luật khi không có key |
| Phục vụ | Streamlit (UI), FastAPI (REST), Docker Compose |
| Chất lượng | pytest (15 test), GitHub Actions CI, MLflow theo dõi thí nghiệm |

---

## ⚙️ Cài đặt & chạy nhanh

Yêu cầu **Python 3.12**.

```powershell
git clone https://github.com/tienlongmc/studentwarning.git
cd studentwarning
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt
cd student-performance-lstm
streamlit run src\app.py          # mô hình đã train sẵn trong models/
```

Trong app, tải lên file mẫu `samples/oulad_dang_hoc.csv` (200 sinh viên vừa học xong 4 giai đoạn).

> Gợi ý bằng LLM là tuỳ chọn: đặt biến `ANTHROPIC_API_KEY` trước khi chạy. Có thể đổi model bằng `ADVISOR_MODEL`, tắt hẳn bằng `ADVISOR_LLM=off`.

---

## 🏋️ Huấn luyện

**Dữ liệu thật (OULAD):**

```powershell
# 1. Tải OULAD tại https://archive.ics.uci.edu/dataset/349, giải nén vào data\raw\oulad\
python -m src.prepare_oulad                    # -> data\oulad_train.csv, data\oulad_test.csv
python -m src.train --next-semester --data data\oulad_train.csv --test-data data\oulad_test.csv `
    --student-id "Mã ghi danh" --semester-col "Giai đoạn" --label "Cảnh báo (0/1)" `
    --model-name oulad --batch_size 256 --hidden-units 64
python -m src.explain --model-name oulad --data data\oulad_test.csv   # biểu đồ SHAP toàn cục
```

**Dữ liệu dạng học kỳ (giả lập hoặc dữ liệu của trường):**

```powershell
python -m src.make_demo_data
python -m src.train --next-semester --data data\demo_long.csv --student-id MSSV --semester-col "Học kỳ"
```

| Tham số | Ý nghĩa |
|---|---|
| `--next-semester` | Bật chế độ dự báo kỳ tới (dữ liệu dạng long) |
| `--student-id`, `--semester-col`, `--label` | Tên cột mã sinh viên, cột kỳ, cột cảnh báo |
| `--test-data` | File test riêng (khóa sau), để chia theo thời gian. Không có thì chia ngẫu nhiên theo sinh viên |
| `--feature-cols`, `--static-cols` | Cột theo kỳ và cột cố định. Mặc định tự nhận diện |
| `--model-name` | Tiền tố file mô hình (`oulad`, `next`...) |
| `--epochs`, `--batch_size`, `--hidden-units` | Siêu tham số LSTM |
| `--no-lstm` / `--no-lr` / `--no-rf` / `--no-mlflow` | Bỏ qua thành phần tương ứng |

**Định dạng dữ liệu:** mỗi dòng là 1 sinh viên × 1 kỳ đã hoàn thành, các sinh viên có số kỳ khác nhau. Cột cảnh báo là cảnh báo **của chính kỳ đó**. Khi dự báo, nếu thiếu cột này thì hệ thống coi như sinh viên chưa từng bị cảnh báo.

Dự báo bằng dòng lệnh: `python -m src.predict_next --model-name oulad --input samples\oulad_dang_hoc.csv --out outputs\du_bao.csv`

---

## 🖥 Giao diện web

```powershell
streamlit run src\app.py
```

| Tính năng | Mô tả |
|---|---|
| Chọn bộ mô hình | OULAD (dữ liệu thật) hoặc Demo học kỳ. Chọn LSTM / LR / RF / trung bình, chỉnh ngưỡng |
| Dự báo theo CSV | Số sinh viên theo 3 mức nguy cơ, bảng xếp hạng, tải kết quả, thống kê theo số kỳ đã học |
| Vì sao? | Biểu đồ SHAP cho từng sinh viên và nút **"Gợi ý hành động cho cố vấn"** |
| Backtest | Nếu file có nhãn: đo chất lượng trên các kỳ đã biết kết quả |
| Nhập 1 sinh viên | Nhập tay thông tin và bảng điểm từng kỳ (hệ 4 tự tính từ hệ 10) |

---

## 🔌 REST API

```powershell
uvicorn src.api:app --reload      # mở http://127.0.0.1:8000/docs để thử trực tiếp
```

| Endpoint | Mô tả |
|---|---|
| `GET /health` | Trạng thái và danh sách bộ mô hình |
| `GET /models` | Các cột bắt buộc và metric trên tập test của từng bộ |
| `POST /predict` | `{model_name, threshold, records}` → xác suất và mức độ của từng sinh viên |
| `POST /explain` | Thêm `student_id` → các yếu tố SHAP |
| `POST /advise` | Như `/explain`, kèm gợi ý hành động (`source`: `claude` hoặc `rules`) |

---

## 🐳 Docker, test, CI, MLflow

```powershell
docker compose up --build         # API: http://localhost:8000/docs · UI: http://localhost:8501
cd student-performance-lstm
pytest -q                         # 15 test: không leakage, đúng số mẫu, API, fallback khi không có LLM
mlflow ui                         # xem lại mọi lần train (tham số, metric, biểu đồ)
```

GitHub Actions (`.github/workflows/ci.yml`) chạy toàn bộ test mỗi khi push hoặc mở PR. CI không bao giờ gọi API trả phí.

---

## 📁 Cấu trúc thư mục

```
studentwarning/
├── Dockerfile · docker-compose.yml · requirements.txt
├── .github/workflows/ci.yml
├── docs/HUONG_DAN_HOC.md          # tài liệu học lại project từ đầu
└── student-performance-lstm/
    ├── samples/                    # file mẫu để thử app
    ├── models/  outputs/           # mô hình đã train, metric, biểu đồ
    ├── tests/                      # pytest
    └── src/
        ├── prepare_oulad.py        # OULAD → dữ liệu dạng long theo giai đoạn 4 tuần
        ├── make_demo_data.py       # dữ liệu giả lập dạng học kỳ
        ├── next_semester.py        # tạo mẫu (lịch sử → kỳ sau), encode, scale, padding
        ├── train.py                # train + đánh giá + MLflow
        ├── predict_next.py         # dự báo, mức nguy cơ
        ├── explain.py              # SHAP
        ├── advisor.py              # gợi ý tư vấn (Claude / luật)
        ├── api.py                  # FastAPI
        ├── app.py · app_next.py    # Streamlit
        └── (data_loader, utils, evaluate, predict_cli: chế độ cũ)
```

---

## 🚧 Hạn chế & hướng phát triển

- **Khác bối cảnh:** OULAD là đại học mở của Anh, nhịp 4 tuần, khác với học kỳ ở Việt Nam. Cần train lại trên dữ liệu của trường trước khi dùng thật.
- **Lịch nộp bài ảnh hưởng mạnh:** "Số giai đoạn đã học" đứng thứ 2 trong SHAP, vì nhãn phụ thuộc vào việc giai đoạn kế tiếp có hạn nộp bài hay không. Hướng cải thiện là thêm đặc trưng "số bài đến hạn ở giai đoạn tới".
- **Xác suất chưa được hiệu chỉnh** (do class weight). Có thể dùng `CalibratedClassifierCV` hoặc Platt scaling.
- **Công bằng:** chưa đo chênh lệch recall giữa các nhóm giới tính, khuyết tật, vùng miền. Bước này nên làm trước khi triển khai.
- Biến phân loại hiện mã hoá thành số thứ tự. Thử one-hot hoặc embedding có thể cải thiện LR và LSTM.

## ⚠️ Sử dụng có trách nhiệm

Kết quả chỉ để cố vấn **ưu tiên hỗ trợ** sinh viên, không dùng để gắn nhãn hay xử lý kỷ luật. Không commit dữ liệu sinh viên thật: thư mục `data/` nằm trong `.gitignore`.

---

## 📚 Tài liệu học

[`docs/HUONG_DAN_HOC.md`](docs/HUONG_DAN_HOC.md) giải thích từng khái niệm và từng file theo thứ tự nên đọc, kèm bài tập và câu hỏi phỏng vấn. Có bản Word để in hoặc đọc offline: [`docs/HUONG_DAN_HOC.docx`](docs/HUONG_DAN_HOC.docx).
