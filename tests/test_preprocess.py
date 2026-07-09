"""Unit tests for preprocessing and model pipeline."""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import (  # noqa: E402
    preprocess, build_preprocessor,
    validate_input, NUMERIC_FEATURES, CATEGORICAL_FEATURES
)


SAMPLE_ROW = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
    "target": 1
}


def make_df(n=50):
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(n):
        r = SAMPLE_ROW.copy()
        r["age"] += rng.integers(-10, 10)
        r["chol"] += rng.integers(-50, 50)
        r["target"] = rng.integers(0, 2)
        rows.append(r)
    return pd.DataFrame(rows)


class TestPreprocess:
    def test_preprocess_shapes(self):
        df = make_df(50)
        X, y = preprocess(df)
        assert X.shape == (50, len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
        assert len(y) == 50

    def test_preprocess_target_binary(self):
        df = make_df(50)
        _, y = preprocess(df)
        assert set(y.unique()).issubset({0, 1})

    def test_preprocess_handles_missing(self):
        df = make_df(20)
        df.loc[0, "chol"] = float("nan")
        df.loc[1, "ca"] = float("nan")
        X, y = preprocess(df)
        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X, y)
        assert not np.isnan(X_transformed).any()

    def test_preprocessor_output_shape(self):
        df = make_df(30)
        X, y = preprocess(df)
        preprocessor = build_preprocessor()
        out = preprocessor.fit_transform(X)
        assert out.shape[0] == 30

    def test_validate_input_returns_dataframe(self):
        df = validate_input(SAMPLE_ROW)
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 1

    def test_validate_input_columns(self):
        df = validate_input(SAMPLE_ROW)
        expected = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        for col in expected:
            assert col in df.columns

    def test_validate_input_missing_key(self):
        partial = {k: v for k, v in SAMPLE_ROW.items() if k != "age"}
        df = validate_input(partial)
        assert "age" in df.columns
        assert pd.isna(df["age"].iloc[0])
