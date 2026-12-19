# One image, two ways to run it:
#   API : docker run -p 8000:8000 studentwarning
#   UI  : docker run -p 8501:8501 studentwarning streamlit run src/app.py --server.address 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    MODELS_DIR=/app/models TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY student-performance-lstm/src ./src
COPY student-performance-lstm/models ./models

EXPOSE 8000 8501
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
