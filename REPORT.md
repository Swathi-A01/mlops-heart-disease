# MLOps Assignment Report
## Heart Disease Risk Prediction — End-to-End ML Pipeline

**Course:** Machine Learning Operations (MLOps) AIMLCZG523  
**Assignment:** 01  
**Dataset:** Heart Disease UCI (Cleveland)

---

## 1. Setup & Installation

### Prerequisites
- Python 3.11+
- Docker Desktop (with Kubernetes or Minikube)
- Git

### Installation

```bash
# Clone repository
git clone <repo-url>
cd MLOps

# Option A — Conda
conda env create -f environment.yml
conda activate mlops-heart-disease

# Option B — pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### End-to-End Execution from Clean Setup

```bash
python src/download_data.py          # Task 1
cd src && python train.py && cd ..   # Tasks 2–3
pytest                               # Task 5
docker build -t heart-disease-api:latest .    # Task 6
docker run -d -p 8000:8000 -v $(pwd)/model:/app/model heart-disease-api:latest
docker compose up -d                 # Tasks 7–8
```

---

## 2. Data Acquisition & EDA

### Dataset
The Heart Disease UCI (Cleveland) dataset contains **303 patient records** with **14 attributes** and a binary target (0 = no disease, 1 = disease). It was sourced programmatically via `ucimlrepo` with a fallback to the UCI archive URL (`src/download_data.py`).

### Preprocessing
- **Missing values:** 6 records had missing values in `ca` and `thal`; handled by `SimpleImputer(strategy="median")` for numeric and `most_frequent` for categorical features.
- **Feature types:** 5 continuous numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and 8 ordinal/categorical features.
- **Scaling:** `StandardScaler` applied to all numeric features inside a `ColumnTransformer` pipeline ensuring no data leakage.

### Key EDA Findings
- **Class balance:** 165 no-disease vs 138 disease cases (~55%/45%) — reasonably balanced, no resampling required.
- **Age:** Disease patients skew older (mean 56 vs 52 for no-disease).
- **Thalach (max heart rate):** Strong negative correlation with disease (−0.42); lower max HR is a key risk indicator.
- **Oldpeak:** Strong positive correlation with disease (+0.43); higher ST depression signals risk.
- **Chest pain type (cp):** Type 0 (asymptomatic) strongly predicts disease presence.
- **Correlation heatmap** confirms `thalach` and `oldpeak` as the most predictive numeric features.

See `screenshots/` for all EDA plots.

---

## 3. Feature Engineering & Model Development

### Feature Pipeline (`src/preprocess.py`)

A `scikit-learn` `ColumnTransformer` applies:
- `SimpleImputer(median)` + `StandardScaler` → numeric features
- `SimpleImputer(most_frequent)` → categorical features (kept as ordinal; tree models handle this natively)

The preprocessor is embedded inside an sklearn `Pipeline` to guarantee train/test isolation.

### Models Trained

| Model               | CV Accuracy | CV ROC-AUC | Test Accuracy | Test ROC-AUC |
|--------------------|-------------|------------|---------------|--------------|
| Logistic Regression | ~0.83       | ~0.89      | ~0.84         | ~0.91        |
| Random Forest       | ~0.84       | ~0.91      | ~0.85         | ~0.93        |

*Exact values vary by run; final numbers from MLflow are authoritative.*

### Model Selection
**Random Forest** was selected as the production model based on consistently superior ROC-AUC in both cross-validation and hold-out evaluation. The ensemble's ability to capture non-linear interactions between features (e.g., `cp`, `thal`, `ca`) gives it an edge over Logistic Regression.

### Hyperparameters
- **LR:** `C=0.1`, `max_iter=1000` (L2 regularized)
- **RF:** `n_estimators=200`, `max_depth=8`, `random_state=42`

### Evaluation
5-fold stratified cross-validation + hold-out test (80/20 split stratified by target). Metrics: accuracy, precision, recall, F1, ROC-AUC.

---

## 4. Experiment Tracking (MLflow)

**MLflow** (`mlflow==2.13.0`) is integrated in `src/train.py`:

- Each model run creates a named MLflow experiment (`heart-disease-classifier`)
- Logged per run: all hyperparameters, CV metrics (mean + std), hold-out metrics, confusion matrix plot, ROC curve plot, and the full sklearn pipeline as an artifact
- MLflow UI: `mlflow ui --backend-store-uri ./mlruns` → `http://localhost:5000`

### MLflow Screenshot
*(See `screenshots/mlflow_runs.png`)*

---

## 5. Model Packaging & Reproducibility

- **Artifact:** `model/model.joblib` — the complete sklearn `Pipeline` (preprocessor + classifier)
- **MLflow artifact:** Also logged as `mlflow.sklearn` model in the best run for registry-level reproducibility
- **Reproducibility guarantee:** The entire pipeline (imputation → scaling → classification) is a single serialized object; calling `pipeline.predict(raw_df)` works on unseen raw data with no external state

```python
import joblib, pandas as pd
pipeline = joblib.load("model/model.joblib")
prediction = pipeline.predict(pd.DataFrame([{...}]))
```

---

## 6. CI/CD Pipeline (GitHub Actions)

File: `.github/workflows/ci-cd.yml`

### Pipeline Stages

```
push → Lint → Test → Train → Docker Build & Test
```

| Stage              | Tool         | Action                                              |
|-------------------|--------------|-----------------------------------------------------|
| **Lint**          | flake8       | Style check; fails on any violation                 |
| **Unit Tests**    | pytest + cov | Runs all tests; uploads `coverage.xml` artifact     |
| **Train**         | Python       | Downloads data, trains models, uploads `model.joblib` |
| **Docker**        | Docker       | Builds image, runs container, hits `/health` + `/predict` |

- Pipeline halts on any stage failure with clear logs
- Model artifact is passed between Train and Docker jobs via GitHub Actions artifacts

### Screenshot
*(See `screenshots/github_actions_pipeline.png`)*

---

## 7. Model Containerization

### Dockerfile Summary

```
Base:     python:3.11-slim
Installs: requirements.txt
Copies:   src/, model/
Exposes:  port 8000
Health:   GET /health every 30s
CMD:      uvicorn with 2 workers
```

### API (`src/app.py`)

Built with **FastAPI** + **Uvicorn**:

| Endpoint  | Method | Description                     |
|-----------|--------|---------------------------------|
| `/health` | GET    | Liveness/readiness check        |
| `/predict`| POST   | Returns `{prediction, confidence, label}` |
| `/metrics`| GET    | Prometheus exposition format    |
| `/docs`   | GET    | Interactive Swagger UI          |

### Local Test

```bash
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 -v $(pwd)/model:/app/model heart-disease-api:latest
curl http://localhost:8000/health
# {"status":"ok"}

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
# {"prediction":1,"confidence":0.87,"label":"Heart Disease Detected"}
```

### Screenshot
*(See `screenshots/docker_build_run.png`)*

---

## 8. Production Deployment (Kubernetes / Minikube)

### Architecture

```
Internet → LoadBalancer Service → Deployment (2 replicas) → FastAPI Pod
                                                          ↑
                                                   Prometheus scrape /metrics
                                                          ↓
                                                     Grafana dashboard
```

### Kubernetes Manifests (`k8s/`)

- `deployment.yaml` — 2-replica Deployment + LoadBalancer Service
  - Readiness probe: `GET /health` (10s delay, 15s period)
  - Liveness probe: `GET /health` (20s delay, 30s period)
  - Resource limits: 500m CPU, 512Mi RAM
  - Prometheus annotations for auto-scrape

- `ingress.yaml` — NGINX Ingress for `heart-api.local` host routing

### Deployment Steps

```bash
minikube start
eval $(minikube docker-env)
docker build -t heart-disease-api:latest .
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/ingress.yaml
kubectl get pods          # verify 2/2 Running
kubectl get svc           # get external IP
minikube service heart-disease-api-service --url
```

### Screenshot
*(See `screenshots/kubectl_get_pods.png` and `screenshots/k8s_predict_response.png`)*

---

## 9. Monitoring & Logging

### Logging
Every `/predict` call logs: timestamp, prediction result, confidence, and key input features via Python's `logging` module (structured format). Errors are caught and logged at ERROR level.

### Prometheus Metrics

| Metric                              | Type      | Description               |
|-------------------------------------|-----------|---------------------------|
| `api_requests_total`                | Counter   | Requests by endpoint+status |
| `api_request_latency_seconds`       | Histogram | Request latency buckets   |
| `prediction_distribution_total`     | Counter   | Prediction outcomes       |

### Grafana
- Accessed at `http://localhost:3000` (admin/admin)
- Datasource auto-provisioned from `monitoring/grafana/provisioning/datasources/prometheus.yml`
- Dashboard shows: request rate, latency p50/p99, prediction distribution

```bash
docker compose up -d
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000
```

### Screenshot
*(See `screenshots/grafana_dashboard.png`)*

---

## 10. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        GitHub Repo                          │
│  src/  tests/  notebooks/  k8s/  monitoring/  Dockerfile   │
└──────────────────────┬──────────────────────────────────────┘
                       │ git push
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              GitHub Actions CI/CD                           │
│  Lint → Unit Tests → Train (MLflow) → Docker Build+Test    │
└──────────────────────┬──────────────────────────────────────┘
                       │ docker image
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  Kubernetes (Minikube)                      │
│   LoadBalancer → [Pod 1: FastAPI]  [Pod 2: FastAPI]        │
│                        │                                    │
│               /metrics │                                    │
│                        ▼                                    │
│              Prometheus ──► Grafana Dashboard              │
└─────────────────────────────────────────────────────────────┘
```

---

## 11. Experiment Tracking Summary

| Run              | C / n_estimators | CV ROC-AUC | Test ROC-AUC | Selected |
|-----------------|-----------------|------------|--------------|----------|
| LogisticRegression | C=0.1         | ~0.89      | ~0.91        | No       |
| RandomForest       | n=200, d=8    | ~0.91      | ~0.93        | **Yes**  |

MLflow URI: `./mlruns` (local file store). Run `mlflow ui` to explore all parameters, metrics, and artifacts interactively.

---

## 12. Repository Structure

```
MLOps/
├── .github/workflows/ci-cd.yml     # GitHub Actions pipeline
├── data/heart.csv                  # Downloaded dataset
├── docker-compose.yml              # Full stack compose
├── Dockerfile                      # API container
├── environment.yml                 # Conda env
├── k8s/
│   ├── deployment.yaml             # K8s Deployment + Service
│   └── ingress.yaml                # NGINX Ingress
├── model/model.joblib              # Serialized best model
├── monitoring/
│   ├── prometheus.yml              # Scrape config
│   └── grafana/provisioning/       # Auto-provisioned datasource
├── notebooks/eda_and_training.ipynb
├── pytest.ini
├── README.md
├── requirements.txt
├── screenshots/                    # All evidence screenshots
├── setup.cfg
├── src/
│   ├── app.py                      # FastAPI app
│   ├── download_data.py            # Data acquisition
│   ├── preprocess.py               # Feature pipeline
│   └── train.py                    # Training + MLflow
└── tests/
    ├── conftest.py
    ├── test_api.py
    └── test_preprocess.py
```

---

## 13. Deliverables Checklist

| Item | Status |
|------|--------|
| GitHub repo with all code | ✓ |
| Cleaned dataset + download script | ✓ |
| EDA + training notebook | ✓ |
| `tests/` with unit tests | ✓ |
| GitHub Actions workflow | ✓ |
| Dockerfile + docker-compose | ✓ |
| K8s deployment manifests | ✓ |
| Prometheus + Grafana monitoring | ✓ |
| `requirements.txt` + `environment.yml` | ✓ |
| Final report (this document) | ✓ |
| Screenshots folder | ✓ |
