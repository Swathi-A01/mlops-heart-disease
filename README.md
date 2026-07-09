# Heart Disease MLOps Pipeline

End-to-end MLOps solution for the Heart Disease UCI dataset — covering EDA, model training, experiment tracking, containerized API, CI/CD, Kubernetes deployment, and monitoring.

## Quick Start

```bash
# 1. Create and activate environment
conda env create -f environment.yml
conda activate mlops-heart-disease

# OR using pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download dataset
python src/download_data.py

# 3. Train models (logs to MLflow)
cd src && python train.py --data ../data/heart.csv && cd ..

# 4. Launch MLflow UI
mlflow ui --backend-store-uri ./mlruns

# 5. Run tests
pytest

# 6. Build and run Docker container
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 -v $(pwd)/model:/app/model heart-disease-api:latest

# 7. Test prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'

# 8. Full stack (API + Prometheus + Grafana)
docker compose up -d
```

## Project Structure

```
.
├── src/
│   ├── download_data.py      # Dataset download script
│   ├── preprocess.py         # Feature pipeline
│   ├── train.py              # Model training + MLflow tracking
│   └── app.py                # FastAPI serving app
├── tests/
│   ├── conftest.py
│   ├── test_preprocess.py    # Preprocessing unit tests
│   └── test_api.py           # API endpoint tests
├── notebooks/
│   └── eda_and_training.ipynb
├── data/                     # Downloaded dataset (git-ignored)
├── model/                    # Saved model artifact
├── k8s/
│   ├── deployment.yaml
│   └── ingress.yaml
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
├── .github/workflows/
│   └── ci-cd.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── environment.yml
```

## API Endpoints

| Method | Path             | Description                               |
|--------|------------------|-------------------------------------------|
| GET    | /health          | Health check + version                    |
| POST   | /predict         | Single patient prediction                 |
| POST   | /predict/batch   | Batch predictions (up to 100 patients)    |
| POST   | /explain         | Prediction + top 5 SHAP risk factors      |
| GET    | /info            | Feature descriptions + endpoint catalogue |
| GET    | /metrics         | Prometheus metrics                        |
| GET    | /docs            | Interactive Swagger UI                    |

### Prediction Request Schema

```json
{
  "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
  "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
  "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
}
```

### Prediction Response Schema

```json
{
  "prediction": 1,
  "confidence": 0.8734,
  "label": "Heart Disease Detected"
}
```

## Kubernetes Deployment (Minikube)

```bash
# Start Minikube
minikube start

# Build image inside Minikube
eval $(minikube docker-env)
docker build -t heart-disease-api:latest .

# Apply manifests
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/ingress.yaml

# Get service URL
minikube service heart-disease-api-service --url
```

## CI/CD Pipeline (GitHub Actions)

Four jobs run on every push to `main`:

1. **Lint** — `flake8` style checks
2. **Test** — `pytest` with coverage report
3. **Train** — Dataset download + model training, artifacts uploaded
4. **Docker Build & Test** — Container build, health check, `/predict` smoke test

## Monitoring

- **Prometheus** scrapes `/metrics` every 15s
- **Grafana** (port 3000, admin/admin) — import dashboard using Prometheus datasource
- Key metrics: `api_requests_total`, `api_request_latency_seconds`, `prediction_distribution_total`

## Feature Columns

| Feature   | Type        | Description                          |
|-----------|-------------|--------------------------------------|
| age       | numeric     | Age in years                         |
| sex       | categorical | 1=male, 0=female                     |
| cp        | categorical | Chest pain type (0–3)                |
| trestbps  | numeric     | Resting blood pressure (mm Hg)       |
| chol      | numeric     | Serum cholesterol (mg/dl)            |
| fbs       | categorical | Fasting blood sugar > 120 mg/dl      |
| restecg   | categorical | Resting ECG results                  |
| thalach   | numeric     | Max heart rate achieved              |
| exang     | categorical | Exercise-induced angina              |
| oldpeak   | numeric     | ST depression from exercise          |
| slope     | categorical | Slope of peak exercise ST segment    |
| ca        | categorical | Number of major vessels (0–3)        |
| thal      | categorical | Thalassemia (0–3)                    |
