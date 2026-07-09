"""Unit tests for the FastAPI prediction endpoint."""
import os
import sys
import joblib
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


SAMPLE_PAYLOAD = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}


def _make_mock_model():
    """Return a simple sklearn pipeline trained on tiny synthetic data."""
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    from preprocess import build_preprocessor, NUMERIC_FEATURES, CATEGORICAL_FEATURES

    rng = np.random.default_rng(0)
    n = 40
    X = pd.DataFrame({
        **{c: rng.uniform(20, 80, n) for c in NUMERIC_FEATURES},
        **{c: rng.integers(0, 3, n) for c in CATEGORICAL_FEATURES},
    })
    y = rng.integers(0, 2, n)
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=5, random_state=0))
    ])
    pipe.fit(X, y)
    return pipe


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("model")
    model_path = str(model_dir / "model.joblib")
    joblib.dump(_make_mock_model(), model_path)

    os.environ["MODEL_PATH"] = model_path

    # Reset cached model
    import app as app_module
    app_module._model = None

    from fastapi.testclient import TestClient
    return TestClient(app_module.app)


class TestAPI:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_predict_valid(self, client):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["label"], str)

    def test_predict_missing_field(self, client):
        payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "age"}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_metrics_endpoint(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert b"api_requests_total" in resp.content
