# Chạy nhanh toàn bộ project (PowerShell, từ thư mục student-performance-lstm)
# 1) Cài đặt
python -m venv ..\.venv; ..\.venv\Scripts\Activate; pip install -r ..\requirements.txt

# 2) (Tuỳ chọn) Train lại trên dữ liệu thật OULAD - cần tải OULAD vào data\raw\oulad\ trước
# python -m src.prepare_oulad
# python -m src.train --next-semester --data data\oulad_train.csv --test-data data\oulad_test.csv --student-id "Mã ghi danh" --semester-col "Giai đoạn" --label "Cảnh báo (0/1)" --model-name oulad --batch_size 256 --hidden-units 64

# 3) Kiểm thử
pytest -q

# 4) Mở giao diện (tải lên samples\oulad_dang_hoc.csv để thử)
streamlit run src\app.py
