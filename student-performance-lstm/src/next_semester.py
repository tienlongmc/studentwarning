"""Next-semester academic warning: build variable-length samples from long-format data.

Input: one row per (student, semester), with a per-semester warning label.
For a student with semesters 1..T, every prefix 1..t (t < T) becomes one training sample
whose target is the warning at semester t+1. So students with few or many semesters can be
mixed in one dataset, and at prediction time any student (year 2, year 3, ...) gets a
forecast for their next semester from all semesters seen so far.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PAD_VALUE = -99.0  # used by the LSTM Masking layer; scaled features never reach this value


def split_columns(df, id_col, sem_col, label_col, seq_cols=None, static_cols=None):
    """Split feature columns into per-semester (seq) and per-student (static) columns.

    If neither list is given, a column is static when it never changes within a student.
    """
    others = [c for c in df.columns if c not in (id_col, sem_col, label_col)]
    if seq_cols is None and static_cols is None:
        nunique = df.groupby(id_col)[others].nunique(dropna=False).max()
        static_cols = [c for c in others if nunique[c] <= 1]
        seq_cols = [c for c in others if nunique[c] > 1]
    elif seq_cols is None:
        seq_cols = [c for c in others if c not in static_cols]
    elif static_cols is None:
        static_cols = [c for c in others if c not in seq_cols]
    return list(seq_cols), list(static_cols)


def _encode(df, meta):
    """Map categorical columns to integer codes (unknown -> -1) and coerce everything to float."""
    df = df.copy()
    for c, cats in meta['categories'].items():
        mapping = {v: i for i, v in enumerate(cats)}
        df[c] = df[c].astype(str).map(mapping).fillna(-1)
    return df


def fit_preprocessing(df, id_col, sem_col, label_col, seq_cols, static_cols):
    """Fit encoders/scalers on TRAINING rows only and return a metadata dict."""
    cat_cols = [c for c in seq_cols + static_cols if not pd.api.types.is_numeric_dtype(df[c])]
    meta = {
        'id_col': id_col, 'sem_col': sem_col, 'label_col': label_col,
        'seq_cols': seq_cols, 'static_cols': static_cols,
        # the warning of past semesters is known history, so it is fed back as a sequence feature
        'seq_features': seq_cols + [label_col],
        'categories': {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols},
        # integer-valued numeric columns (used by the UI to show whole-number inputs)
        'int_cols': [c for c in seq_cols + static_cols if c not in cat_cols
                     and pd.api.types.is_numeric_dtype(df[c]) and (df[c].dropna() % 1 == 0).all()],
    }
    enc = _encode(df, meta)
    meta['seq_scaler'] = StandardScaler().fit(enc[meta['seq_features']].astype(float).fillna(0).to_numpy())
    if static_cols:
        per_student = enc.sort_values([id_col, sem_col]).groupby(id_col)[static_cols].first()
        meta['static_scaler'] = StandardScaler().fit(per_student.astype(float).fillna(0).to_numpy())
    else:
        meta['static_scaler'] = None
    return meta


def build_samples(df, meta, for_training=True, max_timesteps=None):
    """Turn long-format rows into padded sequences.

    for_training=True : one sample per (student, t) with target = warning at the student's next semester.
    for_training=False: one sample per student using ALL its semesters (forecast of the coming semester).

    Returns dict with X (n, T, f) for the LSTM, X_flat (n, k) for the baselines,
    y, student ids, history lengths and the last observed semester of each sample.
    """
    id_col, sem_col, label_col = meta['id_col'], meta['sem_col'], meta['label_col']
    enc = _encode(df, meta).sort_values([id_col, sem_col])
    seq_all = meta['seq_scaler'].transform(enc[meta['seq_features']].astype(float).fillna(0).to_numpy())
    static_all = (meta['static_scaler'].transform(enc[meta['static_cols']].astype(float).fillna(0).to_numpy())
                  if meta['static_cols'] else np.zeros((len(enc), 0)))
    labels = enc[label_col].to_numpy() if label_col in enc.columns else None
    ids = enc[id_col].to_numpy()
    sems = enc[sem_col].to_numpy()

    hists, statics, ys, out_ids, last_sems, last_labels = [], [], [], [], [], []
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    for s, e in zip(starts, ends):
        seq, st = seq_all[s:e], static_all[s]
        if for_training:
            for t in range(1, e - s):
                if pd.isna(labels[s + t]):
                    continue
                hists.append(seq[:t]); statics.append(st); ys.append(int(labels[s + t]))
                out_ids.append(ids[s]); last_sems.append(sems[s + t - 1])
                last_labels.append(labels[s + t - 1])
        else:
            hists.append(seq); statics.append(st)
            out_ids.append(ids[s]); last_sems.append(sems[e - 1])
            last_labels.append(labels[e - 1] if labels is not None else np.nan)

    if max_timesteps is None:
        max_timesteps = max(len(h) for h in hists)
    n, f_seq, f_st = len(hists), seq_all.shape[1], static_all.shape[1]
    X = np.full((n, max_timesteps, f_seq + f_st), PAD_VALUE, dtype='float32')
    X_flat = np.zeros((n, 2 * f_seq + f_st + 1), dtype='float32')
    lengths = np.zeros(n, dtype=int)
    for i, (h, st) in enumerate(zip(hists, statics)):
        h = h[-max_timesteps:]  # keep the most recent semesters
        L = len(h)
        X[i, -L:, :f_seq] = h          # left padding: last step = most recent semester
        X[i, -L:, f_seq:] = st
        # baselines: last semester + mean over history + static + history length
        X_flat[i] = np.concatenate([h[-1], h.mean(axis=0), st, [L]])
        lengths[i] = L

    return {
        'X': X, 'X_flat': X_flat, 'y': np.array(ys, dtype=int) if for_training else None,
        'ids': np.array(out_ids), 'lengths': lengths, 'last_sem': np.array(last_sems),
        # warning observed in the most recent period (used by the naive "persistence" baseline)
        'last_label': np.nan_to_num(np.array(last_labels, dtype=float)),
        'max_timesteps': max_timesteps,
    }


def flat_feature_names(meta):
    """Names of the X_flat columns (same order as build_samples), used for SHAP explanations."""
    seq = meta['seq_features']
    return ([f'{c} (gần nhất)' for c in seq] + [f'{c} (trung bình)' for c in seq]
            + list(meta['static_cols']) + [f"Số {meta['sem_col'].lower()} đã học"])
