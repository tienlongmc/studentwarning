"""Explain WHY a student is flagged, with SHAP values.

SHAP splits one prediction into the contribution of each feature: positive = pushes the risk up,
negative = pushes it down. We explain the Random Forest (exact & fast with TreeExplainer) on the
same flat features the baselines use; for a Logistic Regression we use coef * x.

  python -m src.explain --model-name oulad --data data/oulad_test.csv   -> outputs/shap_summary_oulad.png
"""
import os
import argparse
import numpy as np
import pandas as pd

try:
    from src.next_semester import build_samples, flat_feature_names
except ImportError:
    from next_semester import build_samples, flat_feature_names


def _explainer(models):
    if 'rf' in models:
        import shap
        return 'rf', shap.TreeExplainer(models['rf'])
    if 'logistic' in models:
        return 'logistic', None
    raise ValueError('SHAP explanation needs the rf or logistic model')


def shap_matrix(models, X_flat):
    """SHAP values (n_samples, n_features) for the positive class."""
    kind, ex = _explainer(models)
    if kind == 'logistic':
        return X_flat * models['logistic'].coef_[0]
    sv = ex.shap_values(X_flat, check_additivity=False)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    return sv[..., 1] if sv.ndim == 3 else sv


def _raw_values(df, meta, sid):
    """Human-readable value of each flat feature for one student (unscaled)."""
    g = df[df[meta['id_col']] == sid].sort_values(meta['sem_col'])
    vals = []
    for c in meta['seq_features']:
        vals.append(g[c].iloc[-1] if c in g else None)
    for c in meta['seq_features']:
        col = pd.to_numeric(g[c], errors='coerce') if c in g else pd.Series(dtype=float)
        vals.append(round(float(col.mean()), 2) if col.notna().any() else None)
    vals += [g[c].iloc[0] for c in meta['static_cols']]
    vals.append(len(g))
    return vals


def explain_students(df, meta, models, ids=None, top_k=6):
    """Return {student_id: [{'feature', 'value', 'impact'}, ...]} sorted by |impact|, largest first."""
    df = df.copy()
    if meta['label_col'] not in df.columns:
        df[meta['label_col']] = 0
    if ids is not None:
        df = df[df[meta['id_col']].isin(ids)]
    s = build_samples(df, meta, for_training=False, max_timesteps=meta['max_timesteps'])
    sv = shap_matrix(models, s['X_flat'])
    names = flat_feature_names(meta)
    out = {}
    for i, sid in enumerate(s['ids']):
        raw = _raw_values(df, meta, sid)
        order = np.argsort(-np.abs(sv[i]))[:top_k]
        out[sid] = [{'feature': names[j], 'value': _py(raw[j]), 'impact': round(float(sv[i, j]), 4)} for j in order]
    return out


def _py(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, 'item') else v


def save_summary_plot(df, meta, models, out_path, max_samples=1500, seed=0):
    """Global view: which features matter most across many students (beeswarm plot)."""
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # use every (history -> next period) pair, like the test set, not only the full histories
    s = build_samples(df, meta, for_training=meta['label_col'] in df.columns, max_timesteps=meta['max_timesteps'])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(s['ids']), size=min(max_samples, len(s['ids'])), replace=False)
    X = s['X_flat'][idx]
    sv = shap_matrix(models, X)
    plt.figure()
    shap.summary_plot(sv, X, feature_names=flat_feature_names(meta), show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close('all')
    imp = pd.Series(np.abs(sv).mean(axis=0), index=flat_feature_names(meta)).sort_values(ascending=False)
    return imp


if __name__ == '__main__':
    try:
        from src.predict_next import load_next_models
        from src.data_loader import load_csv
    except ImportError:
        from predict_next import load_next_models
        from data_loader import load_csv
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='models')
    ap.add_argument('--model-name', dest='model_name', default='next')
    ap.add_argument('--data', required=True, help='Long-format CSV to explain')
    ap.add_argument('--outputs', default='outputs')
    a = ap.parse_args()
    meta, models = load_next_models(a.models, a.model_name)
    df = load_csv(a.data, label_col=meta['label_col'])
    out = os.path.join(a.outputs, f'shap_summary_{a.model_name}.png')
    imp = save_summary_plot(df, meta, models, out)
    print('Saved', out)
    print('Top features (mean |SHAP|):')
    print(imp.head(10).round(4).to_string())
