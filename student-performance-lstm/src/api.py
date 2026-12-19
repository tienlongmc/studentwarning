"""REST API for the next-period warning models (FastAPI).

Run (from student-performance-lstm/):
  uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""
import os
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict_next import load_next_models, predict_next_df, required_columns, list_model_sets, risk_level
from src.explain import explain_students
from src.advisor import advise

MODELS_DIR = os.environ.get('MODELS_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'))

app = FastAPI(title='Student Warning API', version='1.0',
              description='Dự báo nguy cơ bị cảnh báo học tập ở kỳ/giai đoạn tới, kèm giải thích (SHAP) và gợi ý tư vấn.')


@lru_cache(maxsize=4)
def _models(name):
    try:
        return load_next_models(MODELS_DIR, name)
    except FileNotFoundError:
        raise HTTPException(404, f'Model set "{name}" not found. Available: {list_model_sets(MODELS_DIR)}')


class Records(BaseModel):
    model_name: str = Field('oulad', description='Bộ mô hình, xem GET /models')
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    records: list[dict[str, Any]] = Field(..., description='Dữ liệu dạng long: mỗi phần tử = 1 sinh viên × 1 kỳ')


class OneStudent(Records):
    student_id: str


def _df(req):
    df = pd.DataFrame(req.records)
    if df.empty:
        raise HTTPException(422, 'records is empty')
    meta, _ = _models(req.model_name)
    missing = [c for c in required_columns(meta) if c not in df.columns]
    if missing:
        raise HTTPException(422, f'Missing columns: {missing}')
    df[meta['id_col']] = df[meta['id_col']].astype(str)
    return df


@app.get('/health')
def health():
    return {'status': 'ok', 'model_sets': list_model_sets(MODELS_DIR)}


@app.get('/models')
def models():
    out = {}
    for name in list_model_sets(MODELS_DIR):
        meta, m = _models(name)
        out[name] = {'models': list(m), 'required_columns': required_columns(meta), 'label_col': meta['label_col'],
                     'test_metrics': meta.get('metrics'), 'train_info': meta.get('train_info')}
    return out


@app.post('/predict')
def predict(req: Records):
    meta, models = _models(req.model_name)
    res = predict_next_df(_df(req), meta, models, req.threshold)
    res['level'] = res['proba_mean'].apply(lambda p: risk_level(p, req.threshold))
    return {'predictions': res.to_dict(orient='records')}


def _one(req):
    meta, models = _models(req.model_name)
    df = _df(req)
    df = df[df[meta['id_col']] == req.student_id]
    if df.empty:
        raise HTTPException(404, f'student_id {req.student_id} not in records')
    p = float(predict_next_df(df, meta, models, req.threshold)['proba_mean'].iloc[0])
    factors = explain_students(df, meta, models)[req.student_id]
    return meta, df, p, factors


@app.post('/explain')
def explain(req: OneStudent):
    _, _, p, factors = _one(req)
    return {'student_id': req.student_id, 'proba': p, 'level': risk_level(p, req.threshold), 'factors': factors}


@app.post('/advise')
def advise_endpoint(req: OneStudent):
    meta, df, p, factors = _one(req)
    history = df.sort_values(meta['sem_col']).tail(3).to_dict(orient='records')
    return {'student_id': req.student_id, 'proba': p, 'level': risk_level(p, req.threshold), 'factors': factors,
            **advise(req.student_id, p, risk_level(p, req.threshold), factors, history)}
