<div align="center">

# 🎓 Student Warning: Cảnh báo học tập sớm bằng LSTM

**Dự báo khả năng sinh viên bị cảnh báo học tập ở _học kỳ kế tiếp_ dựa trên kết quả các học kỳ đã học.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## 📌 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Cách mô hình hoạt động](#-cách-mô-hình-hoạt-động)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Cài đặt](#%EF%B8%8F-cài-đặt)
- [Định dạng dữ liệu](#-định-dạng-dữ-liệu)
- [Huấn luyện](#-huấn-luyện)
- [Dự báo](#-dự-báo)
- [Giao diện web (Streamlit)](#-giao-diện-web-streamlit)
- [Đánh giá mô hình](#-đánh-giá-mô-hình)
- [Chế độ cũ: cảnh báo cùng học kỳ](#-chế-độ-cũ-cảnh-báo-cùng-học-kỳ)
- [Lưu ý khi sử dụng](#%EF%B8%8F-lưu-ý-khi-sử-dụng)

---

## 💡 Giới thiệu

Project xây dựng hệ thống **cảnh báo học tập sớm**. Từ điểm số, tín chỉ, số môn rớt... của các học kỳ sinh viên **đã học**, mô hình dự báo xác suất sinh viên bị cảnh báo ở **học kỳ tiếp theo**. Nhờ vậy cố vấn học tập có thể can thiệp **trước** khi sự việc xảy ra.

Ba mô hình được huấn luyện và so sánh:

| Mô hình | Vai trò | Đầu vào |
|---|---|---|
| **LSTM** (Keras) | Mô hình chính, học xu hướng theo thời gian | Chuỗi các học kỳ (độ dài thay đổi, có masking) |
| **Logistic Regression** | Baseline tuyến tính | Kỳ gần nhất + trung bình các kỳ + thông tin cố định + số kỳ đã học |
| **Random Forest** | Baseline phi tuyến | Như trên |

✨ **Điểm nổi bật**

- 🔮 **Dự báo thật sự**: dùng kỳ 1..t để đoán kỳ t+1, không dùng thông tin của kỳ cần dự báo.
- 📚 **Một mô hình cho mọi khóa**: sinh viên năm 2, năm 3, năm 4... đều dùng chung một mô hình.
- 🧑‍🎓 **Chia train/test theo sinh viên**: không sinh viên nào xuất hiện ở cả hai tập.
- 📊 **Đánh giá theo số kỳ đã học**: biết mô hình tốt đến đâu với sinh viên mới (1 kỳ) so với sinh viên lâu năm.
- 🖥️ **Giao diện web**: tải file CSV hoặc nhập tay từng sinh viên, chỉnh ngưỡng cảnh báo, tải kết quả.

---

## 🧠 Cách mô hình hoạt động

Mỗi sinh viên học **T** kỳ tạo ra **T − 1** mẫu huấn luyện:

```
Sinh viên A học 4 kỳ:
  [HK1]               ──►  cảnh báo HK2 ?
  [HK1, HK2]          ──►  cảnh báo HK3 ?
  [HK1, HK2, HK3]     ──►  cảnh báo HK4 ?

Sinh viên B học 1 kỳ:  không có mẫu huấn luyện (chưa biết kết quả kỳ sau),
                       nhưng vẫn được DỰ BÁO cho HK2.
```

- **Đặc trưng theo kỳ** (điểm TB, tín chỉ rớt, số môn rớt...) cùng **tình trạng cảnh báo các kỳ trước** tạo thành chuỗi thời gian.
- **Đặc trưng cố định** (giới tính, điểm đầu vào, hoàn cảnh gia đình...) được gắn vào mọi bước thời gian.
- Chuỗi ngắn được **pad bên trái** và LSTM bỏ qua phần pad nhờ lớp `Masking`. Nếu sinh viên học nhiều hơn `max_timesteps` kỳ, mô hình giữ lại các kỳ gần nhất.

---

## 📁 Cấu trúc thư mục

```
studentwarning/
├── README.md
├── requirements.txt
└── student-performance-lstm/
    ├── run_demo.ps1
    ├── data/                   # dữ liệu CSV (bị .gitignore)
    ├── models/                 # mô hình đã huấn luyện
    ├── outputs/                # metrics, biểu đồ ROC / PR / confusion matrix
    └── src/
        ├── train.py            # huấn luyện (chế độ cũ + --next-semester)
        ├── next_semester.py    # tạo chuỗi độ dài thay đổi, encode & scale
        ├── predict_next.py     # dự báo kỳ tới (CLI + hàm dùng chung)
        ├── predict_cli.py      # dự báo chế độ cũ
        ├── app.py              # giao diện Streamlit
        ├── app_next.py         # màn hình "Dự báo cảnh báo kỳ tới"
        ├── data_loader.py      # đọc CSV, xử lý dữ liệu chế độ cũ
        ├── evaluate.py         # lưu metrics & biểu đồ
        └── utils.py            # hàm đánh giá, vẽ biểu đồ
```

---

## ⚙️ Cài đặt

Yêu cầu **Python 3.12**.

```powershell
git clone <repo-url> studentwarning
cd studentwarning
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt
```

> Các lệnh bên dưới đều chạy trong thư mục `student-performance-lstm/`:
> ```powershell
> cd student-performance-lstm
> ```

---

## 🗂 Định dạng dữ liệu

Dữ liệu ở dạng **long**: **mỗi dòng = 1 sinh viên × 1 học kỳ đã hoàn thành**. Số kỳ của mỗi sinh viên có thể khác nhau.

| MSSV | Học kỳ | Điểm TB (hệ 10) | Điểm TB (hệ 4) | Tín chỉ đăng ký | Tín chỉ rớt | Số môn rớt | Giới tính | Điểm đầu vào | Cảnh báo học tập (0/1) |
|---|---|---|---|---|---|---|---|---|---|
| SV001 | 1 | 6.2 | 2.48 | 20 | 3 | 1 | Nam | 22.5 | 0 |
| SV001 | 2 | 4.8 | 1.92 | 18 | 9 | 3 | Nam | 22.5 | 1 |
| SV002 | 1 | 7.9 | 3.16 | 22 | 0 | 0 | Nữ | 25.0 | 0 |

| Cột | Bắt buộc | Ghi chú |
|---|:---:|---|
| Mã sinh viên | ✅ | Tên cột tùy ý, truyền qua `--student-id` |
| Học kỳ | ✅ | Số thứ tự kỳ (1, 2, 3...), truyền qua `--semester-col` |
| `Cảnh báo học tập (0/1)` | ✅ khi train | Cảnh báo **của chính kỳ đó**. Đổi tên bằng `--label` |
| Cột theo kỳ | ✅ | Tự nhận diện (giá trị thay đổi giữa các kỳ), hoặc chỉ định bằng `--feature-cols` |
| Cột cố định | ⬜ | Tự nhận diện (không đổi trong 1 sinh viên), hoặc chỉ định bằng `--static-cols` |

> 💡 Số thập phân dùng dấu phẩy (`7,46`) được tự động chuyển thành dấu chấm.

---

## 🏋️ Huấn luyện

```powershell
python -m src.train --data data\long.csv --next-semester `
    --student-id MSSV --semester-col "Học kỳ" `
    --out models --outputs outputs --epochs 30
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--next-semester` | | Bật chế độ dự báo kỳ tới |
| `--student-id`, `--semester-col` | | Cột mã sinh viên và cột học kỳ |
| `--feature-cols` | tự nhận diện | Các cột theo kỳ, cách nhau dấu phẩy |
| `--static-cols` | tự nhận diện | Các cột cố định, cách nhau dấu phẩy |
| `--max-timesteps` | số kỳ dài nhất | Số kỳ gần nhất tối đa đưa vào LSTM |
| `--epochs`, `--batch_size`, `--hidden-units` | 30, 32, 32 | Siêu tham số LSTM |
| `--model-name` | `next` | Tiền tố tên file mô hình |
| `--no-lstm`, `--no-lr`, `--no-rf` | | Bỏ qua mô hình tương ứng |

**Kết quả sinh ra**

```
models/next_lstm.keras  models/next_logistic.joblib  models/next_rf.joblib  models/next_meta.joblib
outputs/metrics_next.json  outputs/*_next_*.png
```

---

## 🔮 Dự báo

File đầu vào là các kỳ **đã hoàn thành** của sinh viên đang học, cùng định dạng như lúc train. Cột cảnh báo các kỳ trước nên có; nếu không có, mô hình coi như sinh viên chưa từng bị cảnh báo.

```powershell
python -m src.predict_next --models models --input data\current_students.csv `
    --out outputs\next_predictions.csv --threshold 0.4
```

Kết quả: mỗi sinh viên một dòng, sắp theo nguy cơ giảm dần.

| MSSV | Số kỳ đã học | Kỳ gần nhất | proba_lstm | proba_logistic | proba_rf | proba_mean | Cảnh báo kỳ tới (dự đoán) |
|---|---|---|---|---|---|---|---|
| SV020 | 4 | 4 | 0.99 | 0.99 | 1.00 | 0.99 | 1 |

> 🎯 **Chọn ngưỡng**: hạ `--threshold` (ví dụ 0.3–0.4) để **bỏ sót ít sinh viên có nguy cơ hơn** (recall cao hơn), đổi lại có nhiều báo nhầm hơn. Với bài toán cảnh báo sớm, bỏ sót thường tốn kém hơn báo nhầm.

---

## 🖥 Giao diện web (Streamlit)

```powershell
streamlit run src\app.py
```

Chọn chế độ ở sidebar. **Dự báo cảnh báo kỳ tới** là mặc định.

| Tính năng | Mô tả |
|---|---|
| ⚙️ Sidebar | Chọn mô hình (LSTM / Logistic / RF / trung bình cả 3), chỉnh ngưỡng cảnh báo |
| 📄 Dự báo theo CSV | Tải file long, xem số sinh viên có nguy cơ (tổng và theo số kỳ đã học), tải kết quả CSV |
| 🧪 Backtest | Nếu file có nhãn các kỳ cũ: đo độ chính xác trên các kỳ đã biết kết quả, kèm ROC và confusion matrix |
| ✍️ Nhập 1 sinh viên | Nhập thông tin cố định và bảng điểm từng kỳ, nhận xác suất bị cảnh báo kỳ tới |

---

## 📊 Đánh giá mô hình

`outputs/metrics_next.json` gồm **accuracy, precision, recall, F1, ROC-AUC** cho từng mô hình, cả **tổng thể** lẫn **theo số kỳ đã học** (`1_semesters` = dự báo HK2, `2_semesters` = dự báo HK3, ...).

Kết quả chạy thử trên **dữ liệu giả lập** (1.500 sinh viên, 1–8 kỳ), chỉ để minh họa pipeline:

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LSTM | 0.781 | 0.582 | 0.750 | 0.656 | 0.868 |
| Logistic Regression | 0.786 | 0.588 | 0.771 | 0.667 | 0.870 |
| Random Forest | 0.833 | 0.758 | 0.589 | 0.663 | 0.863 |

> Hiệu năng thực tế phụ thuộc vào dữ liệu thật của trường. Cần đánh giá lại sau khi train trên dữ liệu thật.

---

## 🕰 Chế độ cũ: cảnh báo cùng học kỳ

Chế độ ban đầu dùng dữ liệu **dạng wide, 1 học kỳ** (`dataset_sinhvien_1HK.csv`) để phân loại cảnh báo **của chính học kỳ đó**.

```powershell
python -m src.train --data "data\dataset_sinhvien - dataset_sinhvien_1HK.csv" --out models --outputs outputs
python src\predict_cli.py --model models\lstm_model.keras --scaler models\scaler.joblib `
    --encoders models\encoders.joblib --input data\your_new.csv --out predictions.csv --model-type lstm
```

| Mô hình | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| LSTM | 0.982 | 0.987 | 0.999 |
| Logistic Regression | 0.922 | 0.946 | 0.980 |
| Random Forest | 0.986 | 0.990 | 0.998 |

> ⚠️ Các con số cao này **không phản ánh khả năng cảnh báo sớm**. Nhãn và các đặc trưng chính (điểm TB, số môn rớt, xếp loại) đều thuộc **cùng một học kỳ**. Chỉ một quy tắc đơn giản như "rớt ≥ 4 môn hoặc rớt > 10 tín chỉ" đã đạt ~97.8%. Nên dùng chế độ **dự báo kỳ tới** cho mục đích cảnh báo.

---

## ⚠️ Lưu ý khi sử dụng

- 🤝 **Hỗ trợ, không phán xét**: kết quả dùng để cố vấn học tập **ưu tiên liên hệ và hỗ trợ** sinh viên, không dùng để tự động gắn nhãn hay xử lý kỷ luật.
- 🔒 **Dữ liệu nhạy cảm**: các cột như trầm cảm, tăng giảm chú ý, hoàn cảnh gia đình cần được bảo mật. Nên kiểm tra mô hình có thiên lệch với các nhóm này không trước khi đưa vào sử dụng.
- 🔁 **Huấn luyện lại định kỳ**: cập nhật mô hình sau mỗi học kỳ khi có thêm dữ liệu.
- 📁 Thư mục `data/` nằm trong `.gitignore`, **không commit dữ liệu sinh viên thật** lên git.
