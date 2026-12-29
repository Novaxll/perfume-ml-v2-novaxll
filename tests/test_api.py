import pytest

from app import app


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as test_client:
        yield test_client


def test_index_returns_html(client):
    resp = client.get('/')
    assert resp.status_code == 200
    assert b'predictForm' in resp.data


def test_health_reports_loaded_models(client):
    resp = client.get('/health')
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload['status'] == 'ok'
    for key in ('100', '50', '25', 'active'):
        assert key in payload['models_loaded']


@pytest.mark.parametrize('dataset', ['100', '50', '25'])
def test_predict_across_dataset_slices(client, dataset):
    resp = client.post(
        '/predict',
        json={
            'dataset': dataset,
            'brand': 'Dior',
            'type': 'EDP',
            'category': 'Floral',
            'target_audience': 'Women',
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['dataset_used'] == dataset
    assert 3.0 <= data['prediction'][0] <= 12.0
    assert data['mae'] is not None
    assert data['rows'] is not None


def test_score_alias_matches_prediction(client):
    resp = client.post(
        '/score',
        json={
            'dataset': '100',
            'brand': 'Dior',
            'type': 'EDP',
            'category': 'Floral',
            'target_audience': 'Women',
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['score'] == data['prediction'][0]


def test_predict_rejects_invalid_or_empty_payload(client):
    resp_empty = client.post('/predict', json={})
    assert resp_empty.status_code == 400
    assert 'error' in resp_empty.get_json()

    resp_bad = client.post('/predict', data='not-json', content_type='application/json')
    assert resp_bad.status_code == 400
    assert 'error' in resp_bad.get_json()


def test_retrain_validation(client, monkeypatch):
    monkeypatch.delenv('GITHUB_TOKEN', raising=False)
    resp_no_token = client.post('/retrain', json={'dataseturl': 'https://example.com/data.csv'})
    assert resp_no_token.status_code == 400
    assert 'error' in resp_no_token.get_json()

    resp_no_url = client.post('/retrain', json={'token': 'dummy-token'})
    assert resp_no_url.status_code == 400
    assert 'error' in resp_no_url.get_json()


def test_options_cors_headers(client):
    resp = client.options('/predict')
    assert resp.status_code == 200
    assert resp.headers.get('Access-Control-Allow-Origin') == '*'
