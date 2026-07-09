"""FastAPI model serving with Prometheus metrics and structured logging."""
import os
import time
import logging
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST  # noqa: E501
from starlette.responses import Response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("heart-api")

_default_model = os.path.join(os.path.dirname(__file__), "..", "model", "model.joblib")
MODEL_PATH = os.environ.get("MODEL_PATH", _default_model)

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

# Prometheus metrics
REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["endpoint"])
PREDICTION_DIST = Counter("prediction_distribution_total", "Prediction outcomes", ["result"])

_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


class PredictRequest(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
                "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
                "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
            }
        }
    }


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    label: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.time()
    try:
        from preprocess import validate_input
        df = validate_input(req.model_dump())
        model = get_model()
        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0][pred])

        label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
        PREDICTION_DIST.labels(result=label).inc()
        logger.info("prediction=%d confidence=%.4f age=%s sex=%s cp=%s",
                    pred, proba, req.age, req.sex, req.cp)
        REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()
        return PredictResponse(prediction=pred, confidence=round(proba, 4), label=label)
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", status="500").inc()
        logger.error("Prediction error: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
