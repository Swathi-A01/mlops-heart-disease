"""Extended API tests covering /info, /predict/batch, /explain, and error paths."""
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

LOW_RISK_PAYLOAD = {
    "age": 45, "sex": 0, "cp": 1, "trestbps": 120,
    "chol": 180, "fbs": 0, "restecg": 0, "thalach": 170,
    "exang": 0, "oldpeak": 0.2, "slope": 2, "ca": 0, "thal": 2
}


def _make_mock_model():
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

    import app as app_module
    app_module._model = None

    from fastapi.testclient import TestClient
    return TestClient(app_module.app)


class TestHealthAndInfo:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body

    def test_info_endpoint(self, client):
        resp = client.get("/info")
        assert resp.status_code == 200
        body = resp.json()
        assert "features" in body
        assert "endpoints" in body
        assert len(body["features"]) == 13

    def test_metrics_endpoint(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert b"api_requests_total" in resp.content


class TestPredict:
    def test_predict_valid(self, client):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["label"], str)
        assert body["risk_level"] in ("Low", "Moderate", "High", "Borderline")

    def test_predict_low_risk(self, client):
        resp = client.post("/predict", json=LOW_RISK_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] in (0, 1)
        assert body["risk_level"] in ("Low", "Moderate", "High", "Borderline")

    def test_predict_missing_field(self, client):
        payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "age"}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_returns_correct_labels(self, client):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        body = resp.json()
        if body["prediction"] == 1:
            assert body["label"] == "Heart Disease Detected"
        else:
            assert body["label"] == "No Heart Disease"

    def test_predict_confidence_matches_prediction(self, client):
        resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        body = resp.json()
        assert body["confidence"] > 0.5


class TestBatchPredict:
    def test_batch_single(self, client):
        resp = client.post("/predict/batch", json=[SAMPLE_PAYLOAD])
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert len(body["predictions"]) == 1
        assert body["disease_count"] + body["no_disease_count"] == 1

    def test_batch_multiple(self, client):
        resp = client.post("/predict/batch", json=[SAMPLE_PAYLOAD, LOW_RISK_PAYLOAD])
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 2
        assert len(body["predictions"]) == 2
        assert body["disease_count"] + body["no_disease_count"] == 2

    def test_batch_too_large(self, client):
        large_batch = [SAMPLE_PAYLOAD] * 101
        resp = client.post("/predict/batch", json=large_batch)
        assert resp.status_code == 400

    def test_batch_counts_correct(self, client):
        resp = client.post("/predict/batch", json=[SAMPLE_PAYLOAD, LOW_RISK_PAYLOAD])
        body = resp.json()
        preds = [p["prediction"] for p in body["predictions"]]
        assert body["disease_count"] == sum(preds)
        assert body["no_disease_count"] == len(preds) - sum(preds)


class TestExplain:
    def test_explain_valid(self, client):
        resp = client.post("/explain", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["confidence"] <= 1.0
        assert "top_risk_factors" in body
        assert len(body["top_risk_factors"]) >= 1

    def test_explain_factor_structure(self, client):
        resp = client.post("/explain", json=SAMPLE_PAYLOAD)
        body = resp.json()
        for factor in body["top_risk_factors"]:
            assert "feature" in factor
            assert "shap_value" in factor
            assert "impact" in factor

    def test_explain_missing_field(self, client):
        payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "thal"}
        resp = client.post("/explain", json=payload)
        assert resp.status_code == 422
