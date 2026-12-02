import json
from pathlib import Path
from fastapi.testclient import TestClient
from src.api import app
from src.common import predict_one, load_model
from src.train import load_split


def test_training_artifact():
    model=load_model()
    for lang in ('ind','eng','jav'):
        result=predict_one(model,'Produk sangat bagus',lang)
        assert result['sentiment'] in {'positive','neutral','negative'}
        assert 0 <= result['confidence'] <= 1
        assert abs(sum(result['probabilities'].values())-1) < 0.002


def test_api():
    c=TestClient(app)
    assert c.get('/health').status_code==200
    assert c.post('/predict',json={'language':'ind','text':'Produk bagus'}).status_code==200
    assert c.post('/predict',json={'language':'xyz','text':'Produk bagus'}).status_code==422
    assert c.post('/predict',json={'language':'eng','text':''}).status_code==422


def test_metrics():
    path=Path('reports/metrics.json')
    assert path.is_file()
    metrics=json.loads(path.read_text(encoding='utf-8'))
    assert set(metrics['per_language'])=={'ind','eng','jav'}
    assert metrics['label_order']==['negative','neutral','positive']
