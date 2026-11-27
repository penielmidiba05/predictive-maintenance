import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.schemas import CycleRecord
from src.data.load import FEATURE_SENSORS
from src.features.build import feature_columns


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API qui charge un faux modèle : probabilité de panne toujours égale à 0,25."""
    cols = feature_columns()
    X = pd.DataFrame(np.zeros((20, len(cols))), columns=cols)
    y = [0] * 15 + [1] * 5  # 25 % de positifs
    model = DummyClassifier(strategy="prior").fit(X, y)
    bundle = {
        "model": model,
        "model_name": "dummy",
        "params": {},
        "threshold": 0.2,
        "feature_columns": cols,
        "windows": [5, 10, 20],
        "horizon": 30,
    }
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setenv("MODEL_PATH", str(path))

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def make_cycles(n: int) -> list[dict]:
    return [{"cycle": i, **{s: 1.0 for s in FEATURE_SENSORS}} for i in range(1, n + 1)]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info(client):
    info = client.get("/model").json()
    assert info["model_name"] == "dummy"
    assert info["threshold"] == 0.2
    assert info["n_features"] == 112
    assert info["min_cycles"] == 20
    assert len(info["model_version"]) == 12


def test_predict_nominal(client):
    response = client.post("/predict", json={"unit_id": 7, "cycles": make_cycles(25)})
    assert response.status_code == 200
    body = response.json()
    assert body["unit_id"] == 7
    assert body["last_cycle"] == 25
    assert body["probability"] == pytest.approx(0.25)
    assert body["alert"] is True  # 0,25 >= seuil de 0,2
    assert body["horizon"] == 30


def test_too_few_cycles_returns_400(client):
    response = client.post("/predict", json={"unit_id": 7, "cycles": make_cycles(5)})
    assert response.status_code == 400
    assert "20 cycles" in response.json()["detail"]


def test_missing_sensor_returns_422(client):
    cycles = make_cycles(25)
    del cycles[0]["s_11"]
    response = client.post("/predict", json={"unit_id": 7, "cycles": cycles})
    assert response.status_code == 422


def test_duplicate_cycles_return_422(client):
    cycles = make_cycles(25)
    cycles[1]["cycle"] = 1  # le cycle 1 apparaît deux fois
    response = client.post("/predict", json={"unit_id": 7, "cycles": cycles})
    assert response.status_code == 422


def test_invalid_cycle_number_returns_422(client):
    cycles = make_cycles(25)
    cycles[0]["cycle"] = 0
    response = client.post("/predict", json={"unit_id": 7, "cycles": cycles})
    assert response.status_code == 422


def test_schema_matches_model_sensors():
    """Si la liste des capteurs du modèle change, le schéma de l'API doit suivre."""
    assert set(CycleRecord.model_fields) == {"cycle", *FEATURE_SENSORS}
