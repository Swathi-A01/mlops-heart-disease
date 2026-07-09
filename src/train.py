"""Train three classifiers with hyperparameter tuning, track with MLflow, save best model."""
import os
import argparse
import warnings
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_validate, train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay, f1_score
)
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
from preprocess import load_data, preprocess, build_preprocessor  # noqa: E402

_default_data = os.path.join(os.path.dirname(__file__), "..", "data", "heart.csv")
DATA_PATH = os.environ.get("DATA_PATH", _default_data)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
_default_mlflow = "file:" + os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "mlruns")
)
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", _default_mlflow)
EXPERIMENT = "heart-disease-classifier"


def evaluate(pipeline, X_test, y_test, name: str, run_id: str):  # noqa: ARG001
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0])
    axes[0].set_title(f"{name} - Confusion Matrix")
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
    axes[1].set_title(f"{name} - ROC Curve")
    fig.tight_layout()
    plot_path = f"/tmp/{name.replace(' ', '_')}_eval.png"
    fig.savefig(plot_path)
    plt.close(fig)
    mlflow.log_artifact(plot_path)
    return metrics


def train_model(name: str, clf, X_train, X_test, y_train, y_test):
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    preprocessor = build_preprocessor()
    pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf)])
    cv = cross_validate(
        pipeline, X_train, y_train, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring=["accuracy", "roc_auc", "f1"], return_train_score=False
    )

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_param("model_type", name)
        if hasattr(clf, "get_params"):
            for k, v in clf.get_params().items():
                mlflow.log_param(k, v)
        mlflow.log_metric("cv_accuracy_mean", cv["test_accuracy"].mean())
        mlflow.log_metric("cv_accuracy_std", cv["test_accuracy"].std())
        mlflow.log_metric("cv_roc_auc_mean", cv["test_roc_auc"].mean())
        mlflow.log_metric("cv_roc_auc_std", cv["test_roc_auc"].std())
        mlflow.log_metric("cv_f1_mean", cv["test_f1"].mean())

        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test, name, run.info.run_id)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        mlflow.sklearn.log_model(pipeline, artifact_path="model")
        print(f"[{name}] {metrics}")
        return run.info.run_id, metrics["roc_auc"], pipeline


def tune_random_forest(X_train, y_train):
    """Grid search over RF hyperparameters, return best estimator."""
    preprocessor = build_preprocessor()
    pipeline = Pipeline([("preprocessor", preprocessor),
                         ("clf", RandomForestClassifier(random_state=42))])
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [4, 6, 8, None],
        "clf__min_samples_split": [2, 5],
    }
    gs = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc",
                      n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"  Best RF params: {gs.best_params_}  CV AUC: {gs.best_score_:.4f}")
    return gs.best_estimator_.named_steps["clf"], gs.best_params_, gs.best_score_


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    args = parser.parse_args()

    df = load_data(args.data)
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Tune Random Forest
    print("\nTuning Random Forest...")
    best_rf_clf, best_params, best_cv = tune_random_forest(X_train, y_train)

    models = [
        ("LogisticRegression",
         LogisticRegression(C=0.1, max_iter=1000, random_state=42)),
        ("RandomForest_Tuned",
         best_rf_clf),
        ("GradientBoosting",
         GradientBoostingClassifier(
             n_estimators=200, learning_rate=0.05, max_depth=4,
             subsample=0.8, random_state=42
         )),
    ]

    best_run_id, best_auc, best_pipeline = None, -1, None
    for model_name, clf in models:
        run_id, auc, pipeline = train_model(
            model_name, clf, X_train, X_test, y_train, y_test
        )
        if auc > best_auc:
            best_auc, best_run_id, best_pipeline = auc, run_id, pipeline

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "model.joblib"))
    print(f"\nBest model (ROC-AUC={best_auc:.4f}) saved to {MODEL_DIR}/model.joblib")
    print(f"Best MLflow run_id: {best_run_id}")


if __name__ == "__main__":
    main()
