from src.predict_next import load_next_models, predict_next_df, risk_level, LEVEL_HIGH, LEVEL_WATCH, LEVEL_LOW
from src.explain import explain_students
from src.advisor import advise
from tests.conftest import ID, LABEL


def test_predict_one_row_per_student(trained_dir, demo_df):
    meta, models = load_next_models(trained_dir, 'next')
    assert set(models) == {'lstm', 'logistic', 'rf'}
    out = predict_next_df(demo_df.drop(columns=[LABEL]), meta, models)  # label column is optional at inference
    assert len(out) == demo_df[ID].nunique()
    assert out['proba_mean'].between(0, 1).all()
    assert out['proba_mean'].is_monotonic_decreasing  # sorted: most at-risk first


def test_metrics_saved_in_meta(trained_dir):
    meta, _ = load_next_models(trained_dir, 'next')
    assert {'lstm', 'logistic', 'random_forest', 'persistence'} <= set(meta['metrics'])


def test_explain_returns_top_factors(trained_dir, demo_df):
    meta, models = load_next_models(trained_dir, 'next')
    sid = demo_df[ID].iloc[0]
    factors = explain_students(demo_df, meta, models, ids=[sid], top_k=4)[sid]
    assert len(factors) == 4
    assert abs(factors[0]['impact']) >= abs(factors[-1]['impact'])


def test_advice_falls_back_to_rules_without_llm():
    factors = [{'feature': 'Số môn rớt (gần nhất)', 'value': 3, 'impact': 0.2}]
    a = advise('SV1', 0.8, LEVEL_HIGH, factors)
    assert a['source'] == 'rules' and 'Gợi ý hành động' in a['text']


def test_risk_levels():
    assert risk_level(0.9, 0.5) == LEVEL_HIGH
    assert risk_level(0.35, 0.5) == LEVEL_WATCH
    assert risk_level(0.1, 0.5) == LEVEL_LOW
