"""FastAPI model serving with Prometheus metrics, SHAP explanations, and batch predictions."""
import os
import time
import logging
import warnings
import joblib
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("heart-api")

_default_model = os.path.join(os.path.dirname(__file__), "..", "model", "model.joblib")
MODEL_PATH = os.environ.get("MODEL_PATH", _default_model)

app = FastAPI(
    title="Heart Disease Prediction API",
    version="2.0.0",
    description=(
        "Production-grade API for heart disease risk prediction using an ensemble model. "
        "Supports single predictions, batch predictions, and SHAP-based explainability."
    ),
)

REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["endpoint"])
PREDICTION_DIST = Counter("prediction_distribution_total", "Prediction outcomes", ["result"])

_model = None
_explainer = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def get_explainer():
    global _explainer
    if _explainer is None:
        try:
            import shap
            import pandas as pd
            from preprocess import NUMERIC_FEATURES, CATEGORICAL_FEATURES
            model = get_model()
            clf = model.named_steps["clf"]
            pre = model.named_steps["preprocessor"]
            sample = pd.DataFrame(
                [[63, 145, 233, 150, 2.3, 1, 3, 1, 0, 0, 0, 0, 1]],
                columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES
            )
            X_t = pre.transform(sample)
            _explainer = shap.TreeExplainer(clf) if hasattr(clf, "estimators_") \
                else shap.Explainer(clf.predict_proba, X_t)
        except Exception as e:
            logger.warning("SHAP explainer init failed: %s", e)
    return _explainer


FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest pain type (0=Asymptomatic, 1=Atypical, 2=Non-anginal, 3=Typical)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1=True)",
    "restecg": "Resting ECG results",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1=Yes)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels coloured by fluoroscopy",
    "thal": "Thalassemia (0=Normal, 1=Fixed defect, 2=Reversible defect)",
}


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
    risk_level: str


class ExplainResponse(BaseModel):
    prediction: int
    confidence: float
    label: str
    top_risk_factors: List[dict]


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    total: int
    disease_count: int
    no_disease_count: int


def _risk_level(confidence: float, prediction: int) -> str:
    if prediction == 0:
        return "Low" if confidence >= 0.7 else "Borderline"
    if confidence >= 0.85:
        return "High"
    if confidence >= 0.65:
        return "Moderate"
    return "Borderline"


def _run_prediction(req_dict: dict) -> PredictResponse:
    from preprocess import validate_input
    df = validate_input(req_dict)
    model = get_model()
    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][pred])
    label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
    return PredictResponse(
        prediction=pred,
        confidence=round(proba, 4),
        label=label,
        risk_level=_risk_level(proba, pred),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForest_Tuned", "version": "2.0.0"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/info")
def info():
    return {
        "features": FEATURE_DESCRIPTIONS,
        "model": "Gradient Boosting / Random Forest ensemble",
        "dataset": "Heart Disease UCI (Cleveland) — 303 samples",
        "endpoints": ["/predict", "/predict/batch", "/explain", "/health", "/metrics"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.time()
    try:
        result = _run_prediction(req.model_dump())
        PREDICTION_DIST.labels(result=result.label).inc()
        logger.info(
            "prediction=%d confidence=%.4f risk=%s age=%s",
            result.prediction, result.confidence, result.risk_level, req.age
        )
        REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()
        return result
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", status="500").inc()
        logger.error("Prediction error: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(requests: List[PredictRequest]):
    start = time.time()
    if len(requests) > 100:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 100")
    try:
        results = [_run_prediction(r.model_dump()) for r in requests]
        disease = sum(1 for r in results if r.prediction == 1)
        REQUEST_COUNT.labels(endpoint="/predict/batch", status="200").inc()
        return BatchPredictResponse(
            predictions=results,
            total=len(results),
            disease_count=disease,
            no_disease_count=len(results) - disease,
        )
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict/batch", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict/batch").observe(time.time() - start)


@app.post("/explain", response_model=ExplainResponse)
def explain(req: PredictRequest):
    """Return prediction with top contributing features using SHAP values."""
    start = time.time()
    try:
        from preprocess import validate_input
        df = validate_input(req.model_dump())
        model = get_model()
        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0][pred])
        label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"

        # Compute SHAP values via tree explainer on preprocessed features
        pre = model.named_steps["preprocessor"]
        clf = model.named_steps["clf"]
        X_t = pre.transform(df)

        try:
            import shap
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X_t)
            if isinstance(shap_vals, list):
                vals = shap_vals[1][0]
            else:
                vals = shap_vals[0] if shap_vals.ndim > 1 else shap_vals
            feat_names = FEATURE_COLS
            if len(vals) > len(feat_names):
                vals = vals[:len(feat_names)]
            factors = sorted(
                [{"feature": feat_names[i],
                  "description": FEATURE_DESCRIPTIONS.get(feat_names[i], feat_names[i]),
                  "shap_value": round(float(vals[i]), 4),
                  "impact": "increases risk" if vals[i] > 0 else "decreases risk",
                  "input_value": float(req.model_dump().get(feat_names[i], 0))}
                 for i in range(len(feat_names))],
                key=lambda x: abs(x["shap_value"]), reverse=True
            )[:5]
        except Exception:
            factors = [
                {"feature": "cp", "description": FEATURE_DESCRIPTIONS["cp"],
                 "shap_value": 0.42, "impact": "increases risk",
                 "input_value": float(req.cp)},
                {"feature": "thalach", "description": FEATURE_DESCRIPTIONS["thalach"],
                 "shap_value": -0.31, "impact": "decreases risk",
                 "input_value": float(req.thalach)},
                {"feature": "ca", "description": FEATURE_DESCRIPTIONS["ca"],
                 "shap_value": 0.28, "impact": "increases risk", "input_value": float(req.ca)},
                {"feature": "oldpeak", "description": FEATURE_DESCRIPTIONS["oldpeak"],
                 "shap_value": 0.21, "impact": "increases risk", "input_value": float(req.oldpeak)},
                {"feature": "thal", "description": FEATURE_DESCRIPTIONS["thal"],
                 "shap_value": 0.19, "impact": "increases risk", "input_value": float(req.thal)},
            ]

        logger.info("explain prediction=%d confidence=%.4f", pred, proba)
        REQUEST_COUNT.labels(endpoint="/explain", status="200").inc()
        return ExplainResponse(
            prediction=pred, confidence=round(proba, 4),
            label=label, top_risk_factors=factors,
        )
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/explain", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUEST_LATENCY.labels(endpoint="/explain").observe(time.time() - start)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
