"""Shared fixtures: a tiny synthetic dataset and models trained on it (fast, no real data needed)."""
import os
import pytest

from src.make_demo_data import make_demo

ID, SEM, LABEL = 'MSSV', 'Học kỳ', 'Cảnh báo học tập (0/1)'


@pytest.fixture(scope='session')
def demo_df():
    return make_demo(n_students=120, max_semesters=5, seed=1)


@pytest.fixture(scope='session')
def trained_dir(tmp_path_factory, demo_df):
    """Train LR + RF + a 1-epoch LSTM on the demo data into a temp folder."""
    from src.train import train_next_semester
    d = tmp_path_factory.mktemp('run')
    csv = d / 'demo.csv'
    demo_df.to_csv(csv, index=False, encoding='utf-8-sig')
    train_next_semester(str(csv), ID, SEM, out_dir=str(d / 'models'), outputs=str(d / 'outputs'), label_col=LABEL,
                        epochs=1, batch_size=64, hidden_units=8, model_name='next', use_mlflow=False)
    return str(d / 'models')


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests must never call a paid API."""
    monkeypatch.setenv('ADVISOR_LLM', 'off')
