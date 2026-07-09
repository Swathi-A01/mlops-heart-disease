#!/usr/bin/env python3
"""Download Heart Disease UCI dataset and save to data/heart.csv."""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def download_dataset() -> pd.DataFrame:
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=45)
        df = dataset.data.features.copy()
        df["target"] = (dataset.data.targets.values.ravel() > 0).astype(int)
    except Exception:
        # Fallback: Cleveland Heart Disease CSV from a stable mirror
        url = (
            "https://archive.ics.uci.edu/ml/machine-learning-databases"
            "/heart-disease/processed.cleveland.data"
        )
        cols = [
            "age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak", "slope",
            "ca", "thal", "target",
        ]
        df = pd.read_csv(url, header=None, names=cols, na_values="?")
        df["target"] = (df["target"] > 0).astype(int)

    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, "heart.csv")
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    return df


if __name__ == "__main__":
    download_dataset()
