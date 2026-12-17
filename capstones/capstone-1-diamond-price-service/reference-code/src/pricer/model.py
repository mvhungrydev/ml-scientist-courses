"""Load the trained model once and make predictions."""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[2] / "model"))


class PriceModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.pipeline = joblib.load(model_dir / "model.joblib")
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        self.features = self.metadata["features"]
        self.version = self.metadata["model_version"]

    def predict(self, rows: list[dict]) -> list[float]:
        frame = pd.DataFrame(rows, columns=self.features)
        log_prices = self.pipeline.predict(frame)
        return np.round(np.exp(log_prices), 2).tolist()


@lru_cache(maxsize=1)
def get_model() -> PriceModel:
    """Load on first use, then reuse: a warm Lambda keeps it in memory between requests."""
    return PriceModel()
