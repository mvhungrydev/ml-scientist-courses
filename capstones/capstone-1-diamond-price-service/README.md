# Capstone 1 — Prediction Service in Production

*After Courses 1–12 · Take a model from a notebook to a live, monitored API on AWS*

| | |
|---|---|
| Time | 15–20 hours over 1–2 weeks |
| You need | Courses 1–12 (especially 4, 5, 8, 11), basic AWS (IAM, ECR, Lambda, CloudWatch), Terraform basics |
| You'll use | scikit-learn, pandas, FastAPI, Pydantic, pytest, Mangum, Docker, Terraform, AWS Lambda + API Gateway, CloudWatch |
| You'll finish with | A public HTTPS endpoint that prices diamonds, with tests, CI, structured logs and a drift check — in its own Git repo |
| Cost | Under \$1 a month at demo traffic (Lambda and API Gateway free tiers; about 400 MB of ECR storage) |

---

## How this capstone works

The courses ended at "the model scores well on the test set". In a job, that's the halfway point. A model only creates value when something calls it: a website, another service, a batch job. This capstone takes you the rest of the way.

It's organized as **10 milestones**. Each one has:

- **Why** — what the step is for in a real system.
- **Your turn** — a starter file with `TODO`s, and hints.
- **Reference solution** — the complete, working file, with notes on the design choices.
- **Checkpoint** — a command that proves the milestone works before you move on.

Try each "Your turn" before reading the solution. The reference code was run end to end while writing this guide: training, the API, all tests, the Lambda adapter and the drift check. The Docker image and the AWS deployment need your machine and account; the commands for them are standard, and the Troubleshooting section covers the errors people usually hit.

### What you're building

```
                     ┌───────────────── your laptop / GitHub Actions ─────────────────┐
                     │  train.py ──► model/model.joblib + metadata.json               │
                     │  pytest ──► docker build ──► push to ECR ──► terraform apply   │
                     └────────────────────────────────────────────────────────────────┘
                                                    │
 caller ──HTTPS──► API Gateway (HTTP API) ──► Lambda (container image) ──► CloudWatch Logs
                    throttling                FastAPI + Mangum               │
                                              model loaded once              ▼
                                                                    drift.py: compare live
                                                                    inputs with training data
```

**The model:** predict a diamond's price from its carat, cut, color, clarity and dimensions — the `diamonds` dataset from Courses 1, 4, 5 and 10. It's a good serving example: numeric and categorical inputs, input rules that are easy to state, and a price anyone can sanity-check.

**Why Lambda with a container image?** No servers to manage, you pay per request, it scales to zero, and the container image format allows up to 10 GB — plenty for scikit-learn. You've already run Lambda containers at work, so the infrastructure side will feel familiar; the new part is putting a model behind it properly. ECS Fargate or SageMaker endpoints are the alternatives when you need always-warm instances or GPUs (see Stretch goals).

### Prerequisites

- Python 3.12, Git, and a GitHub account.
- **Docker** with `buildx` (Docker Desktop includes it).
- **AWS CLI v2** configured with credentials for a **personal or sandbox account** (not work), and **Terraform ≥ 1.6**.
- About 1 GB of free disk space.

### Final repository layout

```
diamond-price-service/
├── pyproject.toml            # package definition and dependencies
├── Dockerfile
├── .dockerignore
├── src/pricer/
│   ├── __init__.py
│   ├── train.py              # M2: training script
│   ├── schemas.py            # M3: request/response contract
│   ├── model.py              # M3: model loading and prediction
│   ├── app.py                # M4: FastAPI app
│   ├── handler.py            # M6: Lambda entry point
│   └── drift.py              # M9: drift check
├── tests/                    # M5, M6
├── scripts/
│   ├── get_data.py
│   ├── simulate_traffic.py   # M9
│   └── deploy.sh             # M8
├── infra/                    # M8: Terraform
│   ├── main.tf
│   ├── variables.tf
│   └── outputs.tf
├── .github/workflows/ci.yml  # M10
├── model/                    # created by training (git-ignored)
└── README.md
```

---

## Milestone 1 — Project setup and packaging

### Why

Course code lived in single scripts. A service needs code that can be **imported** the same way on your laptop, in tests, in CI and inside a container. The standard way is a **package**: a folder of modules plus a `pyproject.toml` that declares its name and dependencies. Then `pip install -e .` makes `import pricer` work everywhere, and the Dockerfile installs the same thing with `pip install .`.

The **`src/` layout** (code in `src/pricer/` rather than `pricer/` at the top) prevents a classic mistake: tests accidentally importing your local folder instead of the installed package, which hides packaging bugs until deployment.

**Pinning versions matters more for ML than for most code.** A model saved with scikit-learn 1.9 may fail to load — or silently behave differently — under another version. So `scikit-learn==1.9.*` is pinned, and the training metadata records the version (Milestone 2).

### Your turn

1. Create a GitHub repo `diamond-price-service`, clone it, and create the folders from the layout above.
2. Write `pyproject.toml`. Declare the runtime dependencies (scikit-learn, pandas, numpy, joblib, fastapi, pydantic, mangum) and a `dev` group for tools only needed while developing (pytest, httpx, uvicorn, seaborn, boto3).
3. Write `scripts/get_data.py` to save the seaborn `diamonds` dataset to `data/diamonds.csv`.
4. Add a `.gitignore` with `data/`, `model/`, `logs/`, `__pycache__/`, `*.egg-info/`, `.venv/`, `.terraform/`, `*.tfstate*`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/get_data.py
```

> Hints: the `[tool.setuptools.packages.find]` section with `where = ["src"]` tells setuptools where the package lives. `[tool.pytest.ini_options] pythonpath = ["src"]` lets pytest import it even without installing.

### Reference solution

`pyproject.toml`:

```toml
[project]
name = "pricer"
version = "0.1.0"
description = "Diamond price prediction service"
requires-python = ">=3.11"
dependencies = [
    "scikit-learn==1.9.*",
    "pandas>=2.2",
    "numpy>=1.26",
    "joblib>=1.3",
    "fastapi>=0.110",
    "pydantic>=2.6",
    "mangum>=0.17",
]

[project.optional-dependencies]
dev = ["pytest>=8", "httpx>=0.27", "uvicorn>=0.29", "seaborn>=0.13", "boto3>=1.34"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
```

`scripts/get_data.py`:

```python
"""Download the diamonds dataset (via seaborn) into data/diamonds.csv."""
from pathlib import Path

import seaborn as sns

Path("data").mkdir(exist_ok=True)
df = sns.load_dataset("diamonds")
df.to_csv("data/diamonds.csv", index=False)
print(df.shape, "→ data/diamonds.csv")
```

Notes:

- `-e` (editable) installs a link to your source folder, so code changes take effect without reinstalling.
- Dependencies use minimum versions (`>=`) except scikit-learn, which is pinned to a minor version because the saved model depends on it. For full reproducibility you'd also generate a lock file (`pip freeze > requirements.lock` or a tool like `uv`) — a stretch goal.
- `.terraform/` and `*.tfstate` must never be committed: state files can contain secrets. For a solo project, local state is fine; teams use an S3 backend with locking.

### Checkpoint

```bash
python -c "import pricer; print('package OK')"
wc -l data/diamonds.csv        # 53,941 lines (header + 53,940 diamonds)
```

---

## Milestone 2 — A reproducible training script

### Why

A notebook is a record of what you did once. A **training script** is a repeatable recipe: same data and seed in, same model out, runnable by CI or a scheduler (Capstone 3 builds on exactly this). It should save three things:

1. **The fitted pipeline** — preprocessing *and* model together (Course 8), so the service can't apply different preprocessing than training did.
2. **Metadata** — a version, when it was trained, metrics, and library versions. When someone asks "which model gave this price?", the answer is in the logs and the metadata.
3. **A reference profile of the training inputs** — the distribution of each feature, so Milestone 9 can detect when live traffic stops looking like training data.

### Design decisions

- **Model log(price).** Prices run from \$300 to \$19,000. On the log scale, errors are relative (Course 21's RMSLE idea): being \$300 off matters on a \$1,000 stone, not on a \$15,000 one. Predictions are converted back with `exp`.
- **`HistGradientBoostingRegressor`** from scikit-learn, not XGBoost: similar accuracy on this data (Course 5), built-in early stopping, and one fewer large dependency in the container.
- **`OrdinalEncoder` with explicit category order** (Course 8): cut, color and clarity are genuinely ordered, and stating the categories means a typo in live data becomes "unknown" (NaN, which the model handles) instead of a crash.
- **Drop impossible rows**: about 20 diamonds have a dimension of 0 mm — data errors (Course 10).

### Your turn

Complete the `TODO`s in `src/pricer/train.py`:

```python
"""Train the diamond price model and save it with its metadata."""
import argparse, json, platform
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


def build_pipeline(seed=42):
    # TODO: OrdinalEncoder for the three categorical columns, in the order given in CATEGORIES,
    #       unknown categories → NaN; numeric columns passed through unchanged;
    #       then a HistGradientBoostingRegressor with early stopping
    ...


def reference_profile(df, n_bins=10):
    # TODO: for each numeric column: decile bin edges and the share of rows in each bin;
    #       for each categorical column: the share of each category.
    #       Return plain Python lists/dicts so it can be saved as JSON.
    ...


def train(data_path, out_dir, seed=42):
    df = pd.read_csv(data_path)
    # TODO: drop rows where x, y or z is 0
    # TODO: X = FEATURES, y = log(price); 80/20 split with the seed
    # TODO: fit; predict the test set; convert back with exp
    # TODO: metrics: MAE in dollars, MAPE %, R² on the log scale, row counts
    # TODO: save model.joblib and metadata.json (version = UTC timestamp, trained_at, features,
    #       metrics, sklearn and Python versions, reference profile)
    ...


def main():
    # TODO: argparse with --data, --out, --seed; print the version and metrics as JSON
    ...


if __name__ == "__main__":
    main()
```

> Hints:
> - `OrdinalEncoder(categories=list(CATEGORIES.values()), handle_unknown="use_encoded_value", unknown_value=np.nan)`.
> - `ColumnTransformer([("cat", encoder, list(CATEGORIES)), ("num", "passthrough", NUMERIC)])`.
> - Decile edges: `np.quantile(col, np.linspace(0, 1, 11))`; wrap in `np.unique` because a column with many repeated values (like `table`) can produce duplicate edges.
> - JSON can't store NumPy types: use `.tolist()`, `float(...)`, `int(...)`.

### Reference solution

`src/pricer/train.py`:

```python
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
```

Notes:

- `python -m pricer.train` runs the module inside the installed package, so imports work the same as everywhere else.
- **The version is a UTC timestamp** — sortable, unique enough for one person, and it becomes the Docker image tag in Milestone 8. Teams often use the Git commit hash instead, or both.
- **`reference_profile` uses the training rows only**, matching what the model actually learned from.
- The test split here is random, which is right for this data: there's no time order, and the service will see diamonds like those in the dataset (Course 11).

### Checkpoint

```bash
python -m pricer.train
```

Expected (the version will differ):

```
{
  "model_version": "20261215041918",
  "mae_dollars": 263.41,
  "mape_pct": 6.32,
  "r2_log": 0.9926,
  "n_train": 43136,
  "n_test": 10784
}
```

An average error of about 6% of the price. `model/` now holds `model.joblib` (about 1.8 MB) and `metadata.json`. Open the metadata and look at the reference profile.

---

## Milestone 3 — The contract: schemas and model loading

### Why

An API is a **contract**: what callers must send and what they get back. **Pydantic** models state that contract in code, and FastAPI enforces it on every request — before your model sees anything:

- **Types and allowed values**: `cut` must be one of five strings; a typo is rejected with a clear message instead of becoming a silent NaN.
- **Ranges**: a negative carat or a 900-carat stone is rejected. Models extrapolate badly and confidently (Course 4), so refuse inputs far outside the training data.
- **No unknown fields** (`extra="forbid"`): a caller sending `colour` instead of `color` gets an error, not a prediction made with a default.
- **Free documentation**: FastAPI turns the schemas into an OpenAPI spec and interactive docs at `/docs`.

Model loading has its own rule: **load once, reuse many times.** Loading a model takes far longer than one prediction. On Lambda, code at module level runs once per container ("cold start"), then the container serves many requests while warm.

### Your turn

`src/pricer/schemas.py` — complete the field definitions:

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Cut = Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
# TODO: Color and Clarity literals


class Diamond(BaseModel):
    model_config = ConfigDict(extra="forbid")
    carat: float = Field(gt=0, le=6)
    # TODO: cut, color, clarity, depth (40–80), table (40–100), x, y, z (positive, sensible maximums)


class Prediction(BaseModel):
    price: float
    model_version: str

# TODO: BatchRequest (1 to 1,000 diamonds) and BatchPrediction (prices + model_version)
```

`src/pricer/model.py` — a class that loads `model.joblib` and `metadata.json` from a folder set by the `MODEL_DIR` environment variable, with a `predict(rows: list[dict]) -> list[float]` method that returns prices in dollars, and a cached `get_model()` function.

> Hints:
> - Check the data's real ranges to pick limits: `df.describe()`. The largest diamond in the data is 5.01 carats; `y` and `z` have a few extreme errors (58.9 mm, 31.8 mm).
> - `pd.DataFrame(rows, columns=features)` builds a frame in the exact column order the pipeline was trained with.
> - `functools.lru_cache(maxsize=1)` on a no-argument function is a simple, thread-safe "load once".

### Reference solution

`src/pricer/schemas.py`:

```python
"""Request and response models: the service's contract with its callers."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Cut = Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
Color = Literal["D", "E", "F", "G", "H", "I", "J"]
Clarity = Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


class Diamond(BaseModel):
    model_config = ConfigDict(extra="forbid",
                              json_schema_extra={"example": {
                                  "carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2",
                                  "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}})

    carat: float = Field(gt=0, le=6, description="Weight in carats")
    cut: Cut
    color: Color
    clarity: Clarity
    depth: float = Field(ge=40, le=80, description="Total depth percentage")
    table: float = Field(ge=40, le=100, description="Width of top relative to widest point, %")
    x: float = Field(gt=0, le=15, description="Length in mm")
    y: float = Field(gt=0, le=60, description="Width in mm")
    z: float = Field(gt=0, le=35, description="Depth in mm")


class Prediction(BaseModel):
    price: float = Field(description="Predicted price in US dollars")
    model_version: str


class BatchRequest(BaseModel):
    diamonds: list[Diamond] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    prices: list[float]
    model_version: str
```

`src/pricer/model.py`:

```python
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
```

Notes:

- **The limits are a judgment call.** They're slightly wider than the training data, so legitimate edge cases pass, but nonsense doesn't. Document them in the README — they're part of the contract.
- `MODEL_DIR` comes from the environment so the same code finds the model in your repo (default) and inside the container (set by the Dockerfile). This is the twelve-factor "config in the environment" rule.
- Rounding to cents happens in one place, so single and batch predictions always agree.

### Checkpoint

```python
from pricer.model import get_model
from pricer.schemas import Diamond
d = Diamond(carat=0.7, cut="Ideal", color="G", clarity="VS2", depth=61.8, table=56, x=5.7, y=5.73, z=3.53)
print(get_model().predict([d.model_dump()]))      # [2993.78]
Diamond(carat=-1, cut="Ideal", color="G", clarity="VS2", depth=61.8, table=56, x=5.7, y=5.73, z=3.53)  # ValidationError
```

The 44 diamonds in the data closest to this one (0.68–0.72 ct, Ideal, G, VS2) sold for \$2,371–3,547, median \$2,760 — a prediction of about \$2,994 is believable.

---

## Milestone 4 — The API

### Why

**FastAPI** turns typed Python functions into HTTP endpoints. You'll add four:

| Endpoint | Purpose |
|---|---|
| `GET /health` | "Am I alive?" — used by load balancers and monitoring. Must be cheap. |
| `GET /model-info` | Which model is live, its metrics and when it was trained. Invaluable when debugging. |
| `POST /predict` | One diamond in, one price out. |
| `POST /predict/batch` | Up to 1,000 at once — far cheaper per prediction than 1,000 calls. |

And **structured logging**: every request and every prediction written as one JSON object per line. On Lambda, anything printed to stdout goes to CloudWatch Logs, and CloudWatch Logs Insights can query JSON fields directly (`filter event = "prediction" | stats avg(price)`). Logging the **inputs** of each prediction is what makes drift monitoring possible in Milestone 9.

> **Privacy note:** diamond features are harmless. When a model's inputs are personal data, logging them needs a decision about retention, access and masking. Here, log retention is set to 30 days in Milestone 8.

### Your turn

Complete `src/pricer/app.py`:

```python
import json, logging, sys, time, uuid
from fastapi import Depends, FastAPI, Request
from pricer.model import PriceModel, get_model
from pricer.schemas import BatchPrediction, BatchRequest, Diamond, Prediction

logger = logging.getLogger("pricer")
# TODO: INFO level, a stdout handler whose format is just the message, no propagation

app = FastAPI(title="Diamond Price Service", version="0.1.0")


def log_event(event: str, **fields) -> None:
    # TODO: log one JSON object: {"event": event, **fields}
    ...


@app.middleware("http")
async def request_log(request: Request, call_next):
    # TODO: use the caller's x-request-id header or a new UUID; time the request;
    #       log method, path, status and latency in ms; return the request id in a response header
    ...


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

# TODO: GET /model-info

@app.post("/predict", response_model=Prediction)
def predict(diamond: Diamond, model: PriceModel = Depends(get_model)) -> Prediction:
    # TODO: predict, log a "prediction" event with the model version, features and price, return
    ...

# TODO: POST /predict/batch
```

Run it:

```bash
uvicorn pricer.app:app --reload
```

Open http://127.0.0.1:8000/docs, try `/predict` with the example, then try a bad input.

> Hints:
> - `Depends(get_model)` asks FastAPI to call `get_model()` and pass the result in. In tests you can swap it for a fake with `app.dependency_overrides`.
> - Use `time.perf_counter()` for timing; `json.dumps(..., default=str)` stops odd types from crashing the logger.
> - Without `logger.propagate = False`, messages can be printed twice (once by your handler, once by the root logger).

### Reference solution

`src/pricer/app.py`:

```python
"""HTTP API for the diamond price model."""
import json
import logging
import sys
import time
import uuid

from fastapi import Depends, FastAPI, Request

from pricer.model import PriceModel, get_model
from pricer.schemas import BatchPrediction, BatchRequest, Diamond, Prediction

logger = logging.getLogger("pricer")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)            # Lambda sends stdout to CloudWatch Logs
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.propagate = False

app = FastAPI(title="Diamond Price Service", version="0.1.0")


def log_event(event: str, **fields) -> None:
    """One JSON object per line: easy to query in CloudWatch Logs Insights."""
    logger.info(json.dumps({"event": event, **fields}, default=str))


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    log_event("request", request_id=request_id, method=request.method, path=request.url.path,
              status=response.status_code, latency_ms=round((time.perf_counter() - start) * 1000, 2))
    response.headers["x-request-id"] = request_id
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info(model: PriceModel = Depends(get_model)) -> dict:
    meta = model.metadata
    return {"model_version": meta["model_version"], "trained_at": meta["trained_at"],
            "metrics": meta["metrics"], "features": meta["features"]}


@app.post("/predict", response_model=Prediction)
def predict(diamond: Diamond, model: PriceModel = Depends(get_model)) -> Prediction:
    features = diamond.model_dump()
    price = model.predict([features])[0]
    log_event("prediction", model_version=model.version, features=features, price=price)
    return Prediction(price=price, model_version=model.version)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: BatchRequest, model: PriceModel = Depends(get_model)) -> BatchPrediction:
    rows = [d.model_dump() for d in batch.diamonds]
    prices = model.predict(rows)
    for features, price in zip(rows, prices):
        log_event("prediction", model_version=model.version, features=features, price=price)
    return BatchPrediction(prices=prices, model_version=model.version)
```

Notes:

- **Request ids** connect everything: a caller can pass `x-request-id`, it appears in your logs, and it comes back in the response. When someone reports a bad price, you can find exactly that request.
- The endpoints are plain `def`, not `async def`: prediction is CPU work, and FastAPI runs plain functions in a thread pool so they don't block the event loop.
- **What's deliberately missing:** authentication. Milestone 8 adds throttling at API Gateway; an API key or IAM auth is a stretch goal. Don't put anything behind this API that you wouldn't want public.

### Checkpoint

```bash
curl -s localhost:8000/health
# {"status":"ok"}
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2", "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}'
# {"price":2993.78,"model_version":"20261215041918"}
```

The terminal running uvicorn shows a `prediction` and a `request` log line per call.

---

## Milestone 5 — Tests

### Why

Tests are what let you change things — retrain the model, upgrade a library, refactor — without fear. For an ML service, test four kinds of thing:

1. **Plumbing**: endpoints exist and return the right shapes and status codes.
2. **The contract**: bad inputs are rejected (422), unknown fields too, batch limits hold.
3. **Model sanity ("behavioral") tests**: properties any good price model must have — a 1.5-carat stone costs much more than a 0.7-carat one of the same grade; a typical diamond gets a price in a believable range. These catch a broken model that still returns numbers.
4. **Consistency**: batch and single predictions agree.

Don't test exact predicted prices: they change with every retrain. Test properties and ranges.

### Your turn

FastAPI's `TestClient` calls your app in-process — no server needed. Write `tests/conftest.py` with a `client` fixture and a `diamond` fixture (the example stone), then `tests/test_app.py`:

```python
def test_health(client):
    # TODO
    ...

def test_predict_returns_plausible_price(client, diamond):
    # TODO: status 200; price between $1,000 and $5,000; a model_version; an x-request-id header
    ...

def test_bigger_diamond_costs_more(client, diamond):
    # TODO: 1.5 ct (with matching dimensions ~7.3 × 7.35 × 4.5 mm) costs more than twice the 0.7 ct
    ...

def test_rejects_invalid_input(client, diamond):
    # TODO: negative carat, unknown cut, unknown field, missing field → 422
    ...

# TODO: batch equals single; empty batch and 1,001-item batch → 422; /model-info has metrics
```

> Hint: `{**diamond, "carat": -1}` makes a modified copy of a dict — handy for "one thing wrong" tests.

### Reference solution

`tests/conftest.py`:

```python
import pytest
from fastapi.testclient import TestClient

from pricer.app import app


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture
def diamond():
    return {"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2",
            "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}
```

`tests/test_app.py`:

```python
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["metrics"]["mape_pct"] < 10
    assert "carat" in body["features"]


def test_predict_returns_plausible_price(client, diamond):
    r = client.post("/predict", json=diamond)
    assert r.status_code == 200
    body = r.json()
    assert 1_000 < body["price"] < 5_000          # a 0.7 ct Ideal G VS2 sells for roughly $2,000–3,500
    assert body["model_version"]
    assert "x-request-id" in r.headers


def test_bigger_diamond_costs_more(client, diamond):
    small = client.post("/predict", json=diamond).json()["price"]
    big = client.post("/predict", json={**diamond, "carat": 1.5, "x": 7.3, "y": 7.35, "z": 4.5}).json()["price"]
    assert big > 2 * small


def test_rejects_invalid_input(client, diamond):
    assert client.post("/predict", json={**diamond, "carat": -1}).status_code == 422
    assert client.post("/predict", json={**diamond, "cut": "Amazing"}).status_code == 422
    assert client.post("/predict", json={**diamond, "colour": "G"}).status_code == 422   # unknown field
    missing = {k: v for k, v in diamond.items() if k != "clarity"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_matches_single(client, diamond):
    single = client.post("/predict", json=diamond).json()["price"]
    batch = client.post("/predict/batch", json={"diamonds": [diamond, diamond]}).json()
    assert batch["prices"] == [single, single]


def test_batch_limits(client, diamond):
    assert client.post("/predict/batch", json={"diamonds": []}).status_code == 422
    assert client.post("/predict/batch", json={"diamonds": [diamond] * 1001}).status_code == 422
```

Notes:

- `scope="session"` creates the client once for all tests.
- `test_model_info` checks the saved MAPE is under 10% — a cheap **quality gate**: if a retrain produces a bad model, the test suite fails and CI blocks the deploy.
- The tests need a trained model in `model/`. CI trains one first (Milestone 10). For a bigger model, you'd download a known version from S3 instead.

### Checkpoint

```bash
pytest -q
# 7 passed
```

Then break something on purpose — change `le=6` to `le=0.5` for carat — and watch the right test fail. A test you've never seen fail might not be testing anything.

---

## Milestone 6 — The Lambda adapter

### Why

Lambda doesn't speak HTTP. API Gateway turns each HTTP request into a JSON **event**, calls your function with it, and turns your returned dict back into an HTTP response. FastAPI expects real HTTP (the ASGI standard). **Mangum** is a small adapter between the two: give it your app, and it becomes a Lambda handler.

This means the same app runs under uvicorn on your laptop and on Lambda, unchanged — and you can test the Lambda path locally by feeding the handler a sample event.

### Your turn

1. Write `src/pricer/handler.py`: wrap `app` in `Mangum`, and load the model at import time so it happens during the cold start.
2. Write `tests/test_handler.py` with a function that builds a minimal **API Gateway HTTP API (payload 2.0)** event, and two tests: `GET /health` and `POST /predict` through the handler.

> Hints:
> - `Mangum(app, lifespan="off")` — the app has no startup/shutdown events to run.
> - A 2.0 event needs at least: `version`, `routeKey`, `rawPath`, `rawQueryString`, `headers`, `requestContext.http` (`method`, `path`, `protocol`, `sourceIp`), `body` (a JSON **string**) and `isBase64Encoded`.
> - The handler returns a dict with `statusCode`, `headers` and `body` (a string — parse it with `json.loads`).

### Reference solution

`src/pricer/handler.py`:

```python
"""AWS Lambda entry point: Mangum translates API Gateway events into ASGI requests for FastAPI."""
from mangum import Mangum

from pricer.app import app
from pricer.model import get_model

get_model()                     # load during the cold start (init phase), not on the first request
handler = Mangum(app, lifespan="off")
```

`tests/test_handler.py`:

```python
import json

from pricer.handler import handler


def http_api_event(method: str, path: str, body: dict | None = None) -> dict:
    """A minimal API Gateway HTTP API (payload format 2.0) event."""
    return {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": {"content-type": "application/json", "host": "example.execute-api.us-east-1.amazonaws.com"},
        "requestContext": {"http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "1.2.3.4",
                                    "userAgent": "pytest"}, "stage": "$default", "requestId": "test"},
        "body": json.dumps(body) if body is not None else None, "isBase64Encoded": False,
    }


class FakeContext:
    function_name = "pricer"
    aws_request_id = "test-request"


def test_lambda_health():
    resp = handler(http_api_event("GET", "/health"), FakeContext())
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == {"status": "ok"}


def test_lambda_predict(diamond):
    resp = handler(http_api_event("POST", "/predict", diamond), FakeContext())
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["price"] > 0
```

Notes:

- **Why load at import time?** Lambda gives the init phase (module import) a burst of CPU, and the work happens once per container. It isn't free — init time is billed (always for container images, and for every Lambda since August 2025) — but loading there means the first real request isn't the slow one. More importantly, warm requests never reload.
- The fake context object only needs the attributes Mangum reads.

### Checkpoint

```bash
pytest -q
# 9 passed
```

---

## Milestone 7 — The container image

### Why

The image is the **unit of deployment**: code, dependencies, Python itself and the model, frozen together. What you test locally is byte-for-byte what runs in AWS. Tag each image with the model version and you can always say exactly what was live, and roll back by pointing Lambda at an older tag.

AWS's Lambda base image (`public.ecr.aws/lambda/python:3.12`) includes the Lambda runtime **and the Runtime Interface Emulator**, so you can run the real Lambda environment locally.

### Your turn

Write a `Dockerfile` that:

1. Starts from the Lambda Python 3.12 base image.
2. Copies `pyproject.toml` and `src/`, then installs the package (`${LAMBDA_TASK_ROOT}` is Lambda's code folder).
3. Copies `model/` and sets `MODEL_DIR`.
4. Sets the handler: `CMD ["pricer.handler.handler"]`.

And a `.dockerignore` that keeps data, logs, tests and infrastructure out of the image.

Build and run locally:

```bash
docker build -t pricer:local .
docker run --rm -p 9000:8080 pricer:local
```

In another terminal, send it an API Gateway event (save the event from `tests/test_handler.py` as `events/predict.json`, or generate it):

```bash
python -c "
import json, sys; sys.path.insert(0, 'tests')
from test_handler import http_api_event
d = {'carat': 0.7, 'cut': 'Ideal', 'color': 'G', 'clarity': 'VS2', 'depth': 61.8, 'table': 56.0, 'x': 5.7, 'y': 5.73, 'z': 3.53}
json.dump(http_api_event('POST', '/predict', d), open('predict_event.json', 'w'))"
curl -s -X POST localhost:9000/2015-03-31/functions/function/invocations -d @predict_event.json
```

> Hints:
> - Order layers from least to most frequently changed: dependencies first, model last. Retraining then rebuilds only the last layer.
> - The emulator's URL path (`/2015-03-31/functions/function/invocations`) is fixed — it's the Lambda Invoke API.

### Reference solution

`Dockerfile`:

```dockerfile
# AWS's Lambda base image: includes the Lambda runtime and the Runtime Interface Emulator for local tests
FROM public.ecr.aws/lambda/python:3.12

# Install dependencies first so Docker caches this layer when only code changes
COPY pyproject.toml ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/
RUN pip install --no-cache-dir ${LAMBDA_TASK_ROOT}

# The trained model travels inside the image: the image *is* the deployable version
COPY model/ ${LAMBDA_TASK_ROOT}/model/
ENV MODEL_DIR=${LAMBDA_TASK_ROOT}/model

CMD ["pricer.handler.handler"]
```

`.dockerignore`:

```
data/
logs/
tests/
infra/
.git/
**/__pycache__/
*.egg-info/
```

Notes:

- `pip install ${LAMBDA_TASK_ROOT}` installs the package (not in editable mode) into the image's site-packages — exactly as a user of your package would get it.
- **Train where you serve.** The model was saved with your laptop's scikit-learn; the image installs `scikit-learn==1.9.*` too, so they match. If you ever see `InconsistentVersionWarning` in the logs, the versions differ — fix it before trusting predictions. A stricter setup trains *inside* the same image (stretch goal).
- Expect an image of roughly 400–500 MB, mostly NumPy, SciPy, pandas and scikit-learn.

### Checkpoint

The `curl` returns:

```json
{"statusCode": 200, "headers": {...}, "body": "{\"price\":2993.78,\"model_version\":\"...\"}", "isBase64Encoded": false}
```

and `docker run` prints the JSON log lines plus Lambda's `START`, `END` and `REPORT` lines (`REPORT` shows duration and memory used — note the first, cold, invocation is slower).

---

## Milestone 8 — Infrastructure as code and deployment

### Why

Clicking through the console is fine once; **Terraform** makes the setup repeatable, reviewable and destroyable. Six pieces:

| Resource | Role |
|---|---|
| ECR repository | Stores the images; immutable tags; keeps the last 10 |
| IAM role | Lets Lambda write logs — nothing else (least privilege) |
| CloudWatch log group | Created explicitly so retention is 30 days, not "forever" |
| Lambda function | Runs the image; arm64 (Graviton), 1,024 MB |
| HTTP API (API Gateway v2) | Public HTTPS endpoint, all paths sent to Lambda, with throttling |
| Lambda permission | Allows API Gateway to invoke the function |

**Bootstrapping:** Lambda can't be created until its image exists in ECR, and ECR doesn't exist until Terraform creates it. The deploy script handles this by applying the repository first (`-target`), pushing, then applying everything.

### Your turn

Write `infra/variables.tf` (`name`, `region`, `image_tag`), `infra/outputs.tf` (`api_url`, `ecr_repository_url`, `log_group`) and `infra/main.tf`. Start from this skeleton:

```hcl
resource "aws_ecr_repository" "this" { ... }          # TODO: immutable tags, scan on push
resource "aws_iam_role" "lambda" { ... }               # TODO: trust policy for lambda.amazonaws.com
resource "aws_iam_role_policy_attachment" "logs" { ... }   # TODO: AWSLambdaBasicExecutionRole
resource "aws_cloudwatch_log_group" "lambda" { ... }   # TODO: /aws/lambda/<name>, 30 days
resource "aws_lambda_function" "this" { ... }          # TODO: package_type Image, image_uri, arm64
resource "aws_apigatewayv2_api" "this" { ... }         # TODO: HTTP
resource "aws_apigatewayv2_integration" "lambda" { ... }   # TODO: AWS_PROXY, payload 2.0
resource "aws_apigatewayv2_route" "default" { ... }    # TODO: $default route
resource "aws_apigatewayv2_stage" "default" { ... }    # TODO: auto-deploy, throttling
resource "aws_lambda_permission" "api" { ... }         # TODO: allow apigateway.amazonaws.com
```

Then write `scripts/deploy.sh`: read the model version, create the repository, log Docker in to ECR, build for `linux/arm64` and push, apply everything.

> Hints:
> - `image_uri = "${aws_ecr_repository.this.repository_url}:${var.image_tag}"`.
> - The `$default` route and stage send every path to FastAPI, which does the routing — so you don't define routes twice.
> - The ECR registry host for `docker login` is the repository URL up to the first `/`: `${REPO%%/*}` in bash.

### Reference solution

`infra/main.tf`:

```hcl
terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { project = var.name, managed_by = "terraform" } }
}

# --- Container registry ------------------------------------------------------
resource "aws_ecr_repository" "this" {
  name                 = var.name
  image_tag_mutability = "IMMUTABLE"            # a tag always means the same image
  image_scanning_configuration { scan_on_push = true }
  force_delete         = true                  # lets `terraform destroy` clean up a learning project
}

resource "aws_ecr_lifecycle_policy" "this" {
  repository = aws_ecr_repository.this.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1, description = "keep the last 10 images",
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 },
      action       = { type = "expire" }
    }]
  })
}

# --- Lambda function ----------------------------------------------------------
resource "aws_iam_role" "lambda" {
  name = "${var.name}-lambda"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "logs" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.name}"
  retention_in_days = 30
}

resource "aws_lambda_function" "this" {
  function_name = var.name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.this.repository_url}:${var.image_tag}"
  architectures = ["arm64"]                     # Graviton: cheaper per GB-second
  memory_size   = 1024                          # more memory also means more CPU
  timeout       = 15
  depends_on    = [aws_iam_role_policy_attachment.logs, aws_cloudwatch_log_group.lambda]
}

# --- HTTP API -----------------------------------------------------------------
resource "aws_apigatewayv2_api" "this" {
  name          = var.name
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "lambda" {
  api_id                 = aws_apigatewayv2_api.this.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.this.invoke_arn
  payload_format_version = "2.0"
}

resource "aws_apigatewayv2_route" "default" {
  api_id    = aws_apigatewayv2_api.this.id
  route_key = "$default"                         # every path goes to FastAPI, which does the routing
  target    = "integrations/${aws_apigatewayv2_integration.lambda.id}"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.this.id
  name        = "$default"
  auto_deploy = true
  default_route_settings {
    throttling_burst_limit = 20                  # a public demo shouldn't be able to run up your bill
    throttling_rate_limit  = 10
  }
}

resource "aws_lambda_permission" "api" {
  statement_id  = "AllowApiGatewayInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.this.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.this.execution_arn}/*/*"
}
```

`infra/variables.tf`:

```hcl
variable "name" {
  description = "Name used for the function, repository, API and log group"
  type        = string
  default     = "diamond-pricer"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image_tag" {
  description = "Tag of the image in ECR to deploy (the model version)"
  type        = string
}
```

`infra/outputs.tf`:

```hcl
output "api_url" {
  value = aws_apigatewayv2_api.this.api_endpoint
}

output "ecr_repository_url" {
  value = aws_ecr_repository.this.repository_url
}

output "log_group" {
  value = aws_cloudwatch_log_group.lambda.name
}
```

`scripts/deploy.sh`:

```bash
#!/usr/bin/env bash
# Build the image, push it to ECR, and point the Lambda function at it.
# Usage: scripts/deploy.sh            (tag = model version from model/metadata.json)
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
TAG="$(python -c 'import json; print(json.load(open("model/metadata.json"))["model_version"])')"

cd infra
terraform init -input=false
# First deploy: the repository must exist before an image can be pushed to it
terraform apply -input=false -auto-approve -target=aws_ecr_repository.this -var "image_tag=${TAG}"
REPO="$(terraform output -raw ecr_repository_url)"
cd ..

aws ecr get-login-password --region "${REGION}" | docker login --username AWS --password-stdin "${REPO%%/*}"
# --provenance=false: Lambda rejects the multi-manifest images buildx creates by default
docker buildx build --platform linux/arm64 --provenance=false -t "${REPO}:${TAG}" --push .

cd infra
terraform apply -input=false -auto-approve -var "image_tag=${TAG}"
echo "Deployed model ${TAG} → $(terraform output -raw api_url)"
```

Notes:

- **`--provenance=false`** — Docker buildx adds a provenance attestation that turns the image into a multi-manifest "image index", which Lambda rejects ("image manifest media type not supported"). This flag is the usual fix.
- **arm64 everywhere**: build with `--platform linux/arm64` *and* set `architectures = ["arm64"]`. A mismatch gives `exec format error` at startup. On an Apple Silicon Mac, arm64 builds natively; on Intel/AMD, buildx emulates it (slower builds, same result).
- **Throttling** (10 requests/second, bursts of 20) caps how much a public URL can cost you if someone hammers it.
- `-auto-approve` is for the script's convenience. Run `terraform plan` yourself before the first deploy and review what it creates.
- Deploying a new model = retrain → new version → `deploy.sh` builds a new tag → Terraform updates the function's `image_uri`. Rolling back = `terraform apply -var image_tag=<old version>`.

### Checkpoint

```bash
scripts/deploy.sh
# ... Deployed model 20261215041918 → https://abc123.execute-api.us-east-1.amazonaws.com
API=$(cd infra && terraform output -raw api_url)
curl -s $API/health
curl -s $API/model-info
curl -s -X POST $API/predict -H 'content-type: application/json' \
  -d '{"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "VS2", "depth": 61.8, "table": 56.0, "x": 5.7, "y": 5.73, "z": 3.53}'
```

Also open `$API/docs` in a browser — your interactive documentation is live too. Time a few calls (`curl -w "%{time_total}\n"`): the first after a while idle is the cold start (a few seconds — importing scikit-learn and loading the model), the rest are fast.

---

## Milestone 9 — Monitoring: logs, metrics and drift

### Why

A deployed model fails in two ways:

1. **Loudly** — errors, timeouts, slowness. Standard service monitoring catches these: error rate and latency from the request logs.
2. **Silently** — the service works perfectly, but the world changed. A jeweler starts sending mostly large luxury stones; the model was trained on a market dominated by small ones. Prices still come back, and nothing errors. This is **data drift**, and only comparing live inputs with the training data catches it.

**Population Stability Index (PSI)** is a standard drift measure. Split a feature into bins (here, the training deciles saved in Milestone 2), compare the share of training rows and live rows in each bin:

PSI = Σ (live share − training share) × ln(live share / training share)

Common rule of thumb: under 0.1 no real change, 0.1–0.25 worth a look, over 0.25 significant shift. For categories, each category is a bin.

Drift doesn't mean the model is wrong — but it means its test-set accuracy no longer tells you how it's doing. Drift is the signal to check performance on fresh labeled data and possibly retrain (Capstone 3 automates that).

### Part A — Query the logs

In the CloudWatch console → Logs Insights, choose the `/aws/lambda/diamond-pricer` log group and run:

```
fields @timestamp, path, status, latency_ms
| filter event = "request"
| stats count(*) as requests, avg(latency_ms) as avg_ms, pct(latency_ms, 95) as p95_ms,
        sum(status >= 500) as server_errors by bin(1h)
```

```
filter event = "prediction"
| stats count(*) as predictions, avg(price) as avg_price, avg(features.carat) as avg_carat by model_version
```

Lambda's own `REPORT` lines give cold starts and memory:

```
filter @type = "REPORT"
| stats count(*) as invocations, sum(ispresent(@initDuration)) as cold_starts,
        avg(@duration) as avg_ms, max(@maxMemoryUsed / 1000000) as max_mb
```

If `max_mb` sits far below 1,024, you can try less memory — but on Lambda, less memory also means less CPU, so check latency before and after.

### Part B — The drift check

### Your turn

Complete `src/pricer/drift.py`:

```python
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(expected, actual) -> float:
    # TODO: clip both share arrays to at least EPS, then sum((a - e) * ln(a / e))
    ...


def drift_report(live: pd.DataFrame, profile: dict) -> pd.DataFrame:
    # TODO: numeric features: bin live values with the saved edges (clip to the outer edges first);
    #       categorical: live share of each training category (0 if absent);
    #       return feature, psi, status (ok / warn / ALERT), worst first
    ...


def parse_prediction_lines(lines) -> pd.DataFrame:
    # TODO: keep lines whose JSON has event == "prediction"; return their features (+ price) as a DataFrame
    ...

# TODO: read_cloudwatch(log_group, hours) with boto3 filter_log_events and a JSON filter pattern
# TODO: main(): --logs FILE or --log-group NAME; exit code 2 if any feature is in ALERT
```

Then generate traffic to test it. `scripts/simulate_traffic.py` sends diamonds from the dataset through the app and captures the log lines — normal traffic, or with `--shift`, a new business mix: only stones of 1 carat and up, in Premium and Ideal cuts.

> Hints:
> - Clipping live values to the outer training edges puts out-of-range values in the end bins instead of dropping them — exactly where you want to see them.
> - CloudWatch filter pattern for JSON logs: `'{ $.event = "prediction" }'`.
> - A non-zero exit code lets anything that runs the script (cron, GitHub Actions, an EventBridge-scheduled task) raise an alarm.

### Reference solution

`src/pricer/drift.py`:

```python
"""Compare live prediction inputs with the training data and flag drift.

Usage:
    python -m pricer.drift --logs logs/predictions.jsonl              # local file of log lines
    python -m pricer.drift --log-group /aws/lambda/pricer --hours 24   # straight from CloudWatch Logs
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from pricer.model import MODEL_DIR

EPS = 1e-4                       # avoids log(0) when a bin is empty
PSI_WARN, PSI_ALERT = 0.1, 0.25  # common rule of thumb


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two sets of bin shares."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_shares(values: pd.Series, edges: list[float]) -> np.ndarray:
    counts, _ = np.histogram(values.clip(edges[0], edges[-1]), bins=edges)
    return counts / max(counts.sum(), 1)


def drift_report(live: pd.DataFrame, profile: dict) -> pd.DataFrame:
    rows = []
    for col, ref in profile["numeric"].items():
        rows.append((col, psi(ref["shares"], numeric_shares(live[col], ref["edges"]))))
    for col, ref in profile["categorical"].items():
        cats = list(ref)
        live_share = live[col].value_counts(normalize=True).reindex(cats, fill_value=0)
        rows.append((col, psi([ref[c] for c in cats], live_share.to_numpy())))
    report = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    report["status"] = np.select([report["psi"] >= PSI_ALERT, report["psi"] >= PSI_WARN],
                                 ["ALERT", "warn"], default="ok")
    return report.reset_index(drop=True)


def parse_prediction_lines(lines) -> pd.DataFrame:
    records = []
    for line in lines:
        line = line.strip()
        start = line.find("{")                 # CloudWatch may prefix lines; keep the JSON part
        if start < 0:
            continue
        try:
            event = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if event.get("event") == "prediction":
            records.append({**event["features"], "price": event["price"]})
    return pd.DataFrame(records)


def read_cloudwatch(log_group: str, hours: float) -> list[str]:
    import boto3                               # only needed for this path
    logs = boto3.client("logs")
    kwargs = {"logGroupName": log_group, "startTime": int((time.time() - hours * 3600) * 1000),
              "filterPattern": '{ $.event = "prediction" }'}
    lines = []
    for page in logs.get_paginator("filter_log_events").paginate(**kwargs):
        lines.extend(e["message"] for e in page["events"])
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Input drift check for the price service.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--logs", help="file of JSON log lines")
    src.add_argument("--log-group", help="CloudWatch log group name")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--min-rows", type=int, default=200)
    args = parser.parse_args()

    profile = json.loads((MODEL_DIR / "metadata.json").read_text())["reference_profile"]
    lines = open(args.logs).readlines() if args.logs else read_cloudwatch(args.log_group, args.hours)
    live = parse_prediction_lines(lines)
    if len(live) < args.min_rows:
        print(f"Only {len(live)} predictions — too few for a reliable check (need {args.min_rows}).")
        return 0
    report = drift_report(live, profile)
    print(f"Predictions checked: {len(live)}   median predicted price: ${live['price'].median():,.0f}")
    print(report.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 2 if (report["status"] == "ALERT").any() else 0      # non-zero exit lets a scheduler raise an alarm


if __name__ == "__main__":
    sys.exit(main())
```

`scripts/simulate_traffic.py`:

```python
"""Send realistic requests to the app and capture its logs, with or without drift.

    python scripts/simulate_traffic.py --n 1000 --out logs/normal.jsonl
    python scripts/simulate_traffic.py --n 1000 --shift --out logs/shifted.jsonl
"""
import argparse
import io
import logging
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from pricer.app import app, logger

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000)
parser.add_argument("--shift", action="store_true", help="simulate a business change: mostly large stones")
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_csv("data/diamonds.csv")
df = df[(df[["x", "y", "z"]] > 0).all(axis=1)]
if args.shift:
    df = df[(df["carat"] >= 1.0) & df["cut"].isin(["Premium", "Ideal"])]   # a new luxury product line
sample = df.sample(args.n, random_state=1).drop(columns="price")

buffer = io.StringIO()
capture = logging.StreamHandler(buffer)
capture.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(capture)

client = TestClient(app)
for start in range(0, len(sample), 100):
    rows = sample.iloc[start:start + 100].to_dict(orient="records")
    client.post("/predict/batch", json={"diamonds": rows}).raise_for_status()

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(buffer.getvalue())
print(f"{args.n} requests → {args.out}")
```

### Checkpoint

```bash
python scripts/simulate_traffic.py --n 1000 --out logs/normal.jsonl
python scripts/simulate_traffic.py --n 1000 --shift --out logs/shifted.jsonl
python -m pricer.drift --logs logs/normal.jsonl;  echo "exit $?"
python -m pricer.drift --logs logs/shifted.jsonl; echo "exit $?"
```

Normal traffic (a random sample of the same population):

```
Predictions checked: 1000   median predicted price: $2,581
feature   psi status
  table 0.017     ok
  depth 0.012     ok
      z 0.010     ok
      x 0.010     ok
  color 0.007     ok
  carat 0.007     ok
clarity 0.006     ok
      y 0.005     ok
    cut 0.004     ok
exit 0
```

Shifted traffic:

```
Predictions checked: 1000   median predicted price: $7,035
feature   psi status
      x 4.861  ALERT
  carat 4.816  ALERT
      y 4.811  ALERT
      z 4.749  ALERT
    cut 2.716  ALERT
  depth 0.298  ALERT
clarity 0.159   warn
  color 0.140   warn
  table 0.023     ok
exit 2
```

Reading the shifted report: carat and the three dimensions move together (they measure size), cut shifts because only two cuts remain, and clarity and color shift a little as a side effect — large stones come in a different mix of grades. `table` barely moves. A good drift report tells you **what** changed, not just **that** something did.

Once deployed, point it at the real logs:

```bash
python -m pricer.drift --log-group /aws/lambda/diamond-pricer --hours 24
```

---

## Milestone 10 — CI and the README

### Why

**Continuous integration** runs your tests on every push and pull request, so a broken change never reaches `main` unnoticed. Here the CI job also trains the model from scratch — proving the training script works on a clean machine, and enforcing the quality gate from Milestone 5.

The **README** is what an interviewer reads. It should let someone understand the project in two minutes and run it in ten.

### Your turn

1. Write `.github/workflows/ci.yml`: on pushes to `main` and on pull requests, set up Python 3.12, install the package with dev dependencies, download the data, train, and run pytest.
2. Write `README.md` with:
   - One paragraph: what it does, with the live URL and a `curl` example.
   - The architecture diagram (copy the one at the top of this guide and adapt it).
   - Model card: data, features, target, metrics (MAE, MAPE), input limits, known limitations (trained on one historical dataset; no prices above the data's range; no notion of market changes over time).
   - How to run locally, test, build, deploy and roll back.
   - Monitoring: the Logs Insights queries and the drift check, with your shifted-traffic report as an example.
   - Cost and teardown.

### Reference solution

`.github/workflows/ci.yml`:

```yaml
name: ci
on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e ".[dev]"
      - run: python scripts/get_data.py
      - run: python -m pricer.train
      - run: pytest -q
```

Notes:

- Deployment is left out of CI on purpose for now: it needs AWS credentials in GitHub. The right way is **OIDC** — GitHub Actions assumes an IAM role directly, with no long-lived access keys stored anywhere. That's the first stretch goal.
- `pip install -e ".[dev]"` in CI installs exactly what your laptop has, so "works on my machine" and "works in CI" mean the same thing.

### Checkpoint

Push to GitHub. The Actions tab shows a green run. Open a pull request that breaks a test, and watch it go red.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Lambda: `exec format error` | Image built for amd64, function is arm64 (or the reverse) | Match `--platform` and `architectures` |
| Terraform/Lambda: image manifest media type not supported | buildx provenance created an image index | `--provenance=false` |
| API returns `{"message":"Internal Server Error"}` | The function crashed — usually an import error or a missing model | Read the log group; run the image locally with the emulator |
| `Task timed out after 3.00 seconds` | Default timeout too short for the cold start | `timeout = 15` (already in `main.tf`) |
| `InconsistentVersionWarning` in logs | Model saved with a different scikit-learn than the image runs | Pin the same version in both; retrain and redeploy |
| 422 responses for valid-looking requests | Field names, types or ranges don't match the schema | Read the `detail` array; check `/docs` |
| `terraform apply` fails creating Lambda: image doesn't exist | The image wasn't pushed before the function was created | Use `deploy.sh`, which applies ECR first |
| Very slow first request | Cold start: importing scikit-learn and loading the model | Expected; see the provisioned-concurrency stretch goal |

## Teardown

```bash
cd infra && terraform destroy -var image_tag=unused
```

`force_delete = true` on the repository lets Terraform delete it even with images inside. Check the console afterwards that the function, API and repository are gone.

---

## What "done" looks like

| Area | Done when… |
|---|---|
| Training | `python -m pricer.train` produces the model, metrics and reference profile reproducibly |
| Contract | Bad inputs, unknown fields and oversized batches are rejected with 422 |
| Tests | Plumbing, contract, behavioral and consistency tests pass in CI |
| Packaging | One image per model version, tagged with the version |
| Infrastructure | Everything created and destroyed by Terraform; logs kept 30 days; throttling on |
| Live | Public `/predict`, `/model-info` and `/docs` work |
| Monitoring | Logs Insights queries for traffic, errors, latency and cold starts; drift check runs against CloudWatch |
| README | Model card, architecture, run/deploy/rollback steps, cost and teardown |

## Stretch goals

1. **Deploy from CI with OIDC**: an IAM role that trusts GitHub's OIDC provider for your repo's `main` branch; a deploy job that runs `deploy.sh` after tests pass. No AWS keys in GitHub secrets.
2. **Remote Terraform state**: an S3 backend with locking, as you'd use at work.
3. **Authentication**: an API key via a Lambda authorizer, or IAM auth with signed requests.
4. **Scheduled drift check**: run `pricer.drift` daily — a GitHub Actions `schedule`, or an EventBridge rule triggering a small Lambda — and alarm (SNS email) on exit code 2.
5. **Cold starts**: measure them from the `REPORT` lines; try provisioned concurrency on a Lambda alias, and compare cost; or try a smaller dependency set (drop pandas from serving).
6. **Safer releases**: publish Lambda versions and an alias; shift 10% of traffic to the new model first (weighted alias), compare logged prices, then go to 100%.
7. **Compare platforms**: deploy the same image to ECS Fargate behind an Application Load Balancer, or to a SageMaker serverless endpoint. Write up latency, cold starts and cost.
8. **Your own model**: swap in a model from one of your course projects. If the service code needs more than the schema, training script and tests changed, refactor until it doesn't.

---

## Cheat sheet

```bash
pip install -e ".[dev]"                          # install the package for development
python -m pricer.train                           # train → model/
uvicorn pricer.app:app --reload                  # run locally → http://127.0.0.1:8000/docs
pytest -q                                        # tests
docker build -t pricer:local . && docker run --rm -p 9000:8080 pricer:local   # Lambda locally
curl -X POST localhost:9000/2015-03-31/functions/function/invocations -d @predict_event.json
scripts/deploy.sh                                # build, push, terraform apply
terraform -chdir=infra apply -var image_tag=<old version>    # roll back
python -m pricer.drift --log-group /aws/lambda/diamond-pricer --hours 24
terraform -chdir=infra destroy -var image_tag=unused         # tear down
```

| Concern | Where it's handled |
|---|---|
| Same preprocessing in training and serving | One saved scikit-learn `Pipeline` |
| Which model made this prediction? | `model_version` in every response and log line |
| Bad inputs | Pydantic schema → 422 before the model runs |
| Slow first request | Model loaded during Lambda init; reused while warm |
| Reproducible deploys | Immutable image tags = model versions; Terraform |
| Runaway cost | API Gateway throttling; log retention; ECR lifecycle policy |
| Silent model decay | Logged inputs + PSI drift check against the training profile |

## Glossary

- **Serving / inference:** using a trained model to make predictions for real requests.
- **Contract (API):** the agreed inputs and outputs of a service; here, Pydantic schemas and the OpenAPI spec generated from them.
- **ASGI / Mangum:** the Python standard interface for async web apps / an adapter that runs ASGI apps on Lambda.
- **Cold start:** the extra time for a new Lambda container to start, import code and load the model.
- **Container image / ECR:** a packaged filesystem with everything needed to run / AWS's image registry.
- **Infrastructure as code / Terraform:** defining cloud resources in versioned files / the tool that creates them.
- **Structured logging:** log lines as machine-readable JSON objects.
- **Behavioral test:** a test of properties a model must have (bigger diamond → higher price), not of exact outputs.
- **Quality gate:** an automated check that blocks deployment of a model below a performance bar.
- **Data drift:** live inputs whose distribution differs from the training data.
- **PSI:** population stability index, a measure of how much a distribution has shifted between two samples.
- **OIDC (for CI):** letting a CI system assume a cloud role with short-lived tokens instead of stored keys.

**Next:** Capstone 2 — Document Q&A Assistant.
