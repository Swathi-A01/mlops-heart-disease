"""Data preprocessing pipeline for Heart Disease dataset."""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer


NUMERIC_FEATURES = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]
CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
]
TARGET = "target"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def get_feature_names() -> list:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def preprocess(df: pd.DataFrame):
    """Return X (numpy array) and y (Series) ready for training."""
    df = df.copy()
    # Coerce numeric columns; non-numeric become NaN
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return X, y


def validate_input(data: dict) -> pd.DataFrame:
    """Convert a prediction request dict to a single-row DataFrame."""
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    row = {col: [data.get(col)] for col in cols}
    return pd.DataFrame(row)
