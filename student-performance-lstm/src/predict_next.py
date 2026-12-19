"""Forecast the academic warning of each student's NEXT semester.

Input: long-format CSV (one row per student per completed semester), same columns as training.
Output: one row per student with the probability of being warned next semester.

Example:
  python -m src.predict_next --models models --input data/current_students.csv --out outputs/next_predictions.csv
"""
import os
import argparse
import joblib
import pandas as pd

try:  # run as package (python -m src.predict_next)
    from src.data_loader import load_csv
    from src.next_semester import build_samples
except ImportError:  # run from inside src/ (streamlit run src/app.py)
    from data_loader import load_csv
    from next_semester import build_samples

MODEL_KEYS = ('lstm', 'logistic', 'rf')
LEVEL_HIGH, LEVEL_WATCH, LEVEL_LOW = '🔴 Nguy cơ cao', '🟠 Cần theo dõi', '🟢 Thấp'
WATCH_RATIO = 0.6  # "cần theo dõi" = từ 60% ngưỡng đến dưới ngưỡng


def risk_level(p, threshold=0.5):
    if p >= threshold:
        return LEVEL_HIGH
    return LEVEL_WATCH if p >= threshold * WATCH_RATIO else LEVEL_LOW


def list_model_sets(models_dir):
    """Names of trained next-period model sets, e.g. ['oulad', 'next'] (from <name>_meta.joblib)."""
    if not os.path.isdir(models_dir):
        return []
    names = [f[:-len('_meta.joblib')] for f in os.listdir(models_dir) if f.endswith('_meta.joblib')]
    return sorted(names, key=lambda n: (n != 'oulad', n))


def load_next_models(models_dir, model_name='next'):
    """Return (meta, {key: model}) for the next-semester models found in models_dir."""
    meta = joblib.load(os.path.join(models_dir, f'{model_name}_meta.joblib'))
    models = {}
    lstm_path = os.path.join(models_dir, f'{model_name}_lstm.keras')
    if os.path.exists(lstm_path):
        from tensorflow.keras.models import load_model
        models['lstm'] = load_model(lstm_path)
    for key in ('logistic', 'rf'):
        p = os.path.join(models_dir, f'{model_name}_{key}.joblib')
        if os.path.exists(p):
            models[key] = joblib.load(p)
    if not models:
        raise FileNotFoundError(f'No {model_name}_* models found in {models_dir}')
    return meta, models


def required_columns(meta):
    return [meta['id_col'], meta['sem_col']] + meta['seq_cols'] + meta['static_cols']


def _scores(models, samples):
    out = {}
    for key, m in models.items():
        if key == 'lstm':
            out[key] = m.predict(samples['X'], verbose=0).ravel()
        else:
            out[key] = m.predict_proba(samples['X_flat'])[:, 1]
    return out


def predict_next_df(df, meta, models, threshold=0.5):
    """Predict next-semester warning for every student in a long-format dataframe."""
    missing = [c for c in required_columns(meta) if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns in input: {missing}')
    df = df.copy()
    if meta['label_col'] not in df.columns:
        df[meta['label_col']] = 0  # past warnings unknown -> treated as "not warned"

    s = build_samples(df, meta, for_training=False, max_timesteps=meta['max_timesteps'])
    out = pd.DataFrame({meta['id_col']: s['ids'], 'Số kỳ đã học': s['lengths'], 'Kỳ gần nhất': s['last_sem']})
    for key, p in _scores(models, s).items():
        out[f'proba_{key}'] = p
    out['proba_mean'] = out[[f'proba_{k}' for k in models]].mean(axis=1)
    out['Cảnh báo kỳ tới (dự đoán)'] = (out['proba_mean'] >= threshold).astype(int)
    return out.sort_values('proba_mean', ascending=False).reset_index(drop=True)


def backtest_df(df, meta, models):
    """Score every (history -> next semester) pair that has a known label. Used to evaluate on labelled data."""
    s = build_samples(df, meta, for_training=True, max_timesteps=meta['max_timesteps'])
    if len(s['y']) == 0:
        return None
    return s['y'], s['lengths'], _scores(models, s)


def predict_next(models_dir, input_csv, out_csv=None, model_name='next', threshold=0.5):
    meta, models = load_next_models(models_dir, model_name)
    df = load_csv(input_csv, label_col=meta['label_col'])
    out = predict_next_df(df, meta, models, threshold)
    if out_csv:
        out.to_csv(out_csv, index=False, encoding='utf-8-sig')
        print('Saved predictions to', out_csv)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='models', help='Directory with next_* models and next_meta.joblib')
    ap.add_argument('--input', required=True, help='Long-format CSV of current students')
    ap.add_argument('--out', default=None, help='Output CSV path')
    ap.add_argument('--model-name', dest='model_name', default='next')
    ap.add_argument('--threshold', type=float, default=0.5, help='Lower it to catch more at-risk students (higher recall)')
    a = ap.parse_args()
    print(predict_next(a.models, a.input, a.out, a.model_name, a.threshold).head(20).to_string(index=False))
