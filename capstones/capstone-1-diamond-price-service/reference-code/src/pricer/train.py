"""Train the diamond price model and save it with its metadata.

Usage:
    python -m pricer.train --data data/diamonds.csv --out model
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CATEGORIES = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": ["J", "I", "H", "G", "F", "E", "D"],
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
FEATURES = NUMERIC + list(CATEGORIES)
TARGET = "price"


def build_pipeline(seed: int = 42) -> Pipeline:
    encoder = OrdinalEncoder(categories=list(CATEGORIES.values()),
                             handle_unknown="use_encoded_value", unknown_value=np.nan)
    prep = ColumnTransformer([("cat", encoder, list(CATEGORIES)), ("num", "passthrough", NUMERIC)])
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True,
                                          validation_fraction=0.1, random_state=seed)
    return Pipeline([("prep", prep), ("model", model)])


def reference_profile(df: pd.DataFrame, n_bins: int = 10) -> dict:
    """Summaries of the training inputs, used later to detect drift in live traffic."""
    profile = {"numeric": {}, "categorical": {}}
    for col in NUMERIC:
        edges = np.unique(np.quantile(df[col], np.linspace(0, 1, n_bins + 1)))
        counts, _ = np.histogram(df[col].clip(edges[0], edges[-1]), bins=edges)
        profile["numeric"][col] = {"edges": edges.round(4).tolist(),
                                   "shares": (counts / counts.sum()).round(6).tolist()}
    for col in CATEGORIES:
        profile["categorical"][col] = df[col].value_counts(normalize=True).round(6).to_dict()
    return profile


def train(data_path: str, out_dir: str, seed: int = 42) -> dict:
    df = pd.read_csv(data_path)
    df = df[(df[["x", "y", "z"]] > 0).all(axis=1)]            # drop rows with impossible zero dimensions
    X, y = df[FEATURES], np.log(df[TARGET])                    # model log price: errors become relative
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    pipe = build_pipeline(seed).fit(X_train, y_train)
    pred = np.exp(pipe.predict(X_test))
    actual = np.exp(y_test)
    metrics = {
        "mae_dollars": round(float(mean_absolute_error(actual, pred)), 2),
        "mape_pct": round(float(np.mean(np.abs(pred - actual) / actual) * 100), 2),
        "r2_log": round(float(r2_score(y_test, np.log(pred))), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    joblib.dump(pipe, out / "model.joblib")
    metadata = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "target": "log(price)",
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "reference_profile": reference_profile(X_train),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the diamond price model.")
    parser.add_argument("--data", default="data/diamonds.csv")
    parser.add_argument("--out", default="model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = train(args.data, args.out, args.seed)
    print(json.dumps({"model_version": meta["model_version"], **meta["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
