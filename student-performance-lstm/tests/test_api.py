import importlib

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ID


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv('MODELS_DIR', trained_dir)
    import src.api
    importlib.reload(src.api)  # pick up MODELS_DIR
    return TestClient(src.api.app)


def _records(demo_df, n=3):
    ids = demo_df[ID].unique()[:n]
    return demo_df[demo_df[ID].isin(ids)].to_dict(orient='records')


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200 and r.json()['model_sets'] == ['next']


def test_predict(client, demo_df):
    r = client.post('/predict', json={'model_name': 'next', 'records': _records(demo_df)})
    assert r.status_code == 200
    preds = r.json()['predictions']
    assert len(preds) == 3 and all('level' in p for p in preds)


def test_explain_and_advise(client, demo_df):
    sid = str(demo_df[ID].iloc[0])
    body = {'model_name': 'next', 'student_id': sid, 'records': _records(demo_df)}
    r = client.post('/explain', json=body)
    assert r.status_code == 200 and len(r.json()['factors']) > 0
    r = client.post('/advise', json=body)
    assert r.status_code == 200 and r.json()['source'] == 'rules'


def test_missing_columns_is_422(client):
    r = client.post('/predict', json={'model_name': 'next', 'records': [{ID: 'X', 'Học kỳ': 1}]})
    assert r.status_code == 422


def test_unknown_model_is_404(client, demo_df):
    r = client.post('/predict', json={'model_name': 'nope', 'records': _records(demo_df)})
    assert r.status_code == 404
