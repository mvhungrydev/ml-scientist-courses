# Capstone 3 — Self-Retraining Pipeline

*After Courses 16–21 · A forecaster that retrains every week and only replaces the live model when the new one is better*

| | |
|---|---|
| Time | 20–25 hours over 2 weeks |
| You need | Course 21 (validation, forecasting features), Courses 4–5 and 12 (boosted trees, tuning); Capstone 1 (packaging, tests, CI) |
| You'll use | pandas, scikit-learn, MLflow (tracking and model registry), pytest, GitHub Actions, AWS S3 + IAM (OIDC) |
| You'll finish with | A weekly pipeline that pulls new data, validates it, trains a challenger, compares it with the live champion, promotes only if it's clearly better, forecasts next week, and scores last week's forecast — plus a replay of 30 weeks that shows what each retraining policy would have cost you |
| Cost | Free locally; pennies a month on S3 if you schedule it with GitHub Actions |

---

## How this capstone works

Models decay. Customers change, competitors open, promotions start working differently. A model trained in January quietly gets worse by June — no error, no crash, just worse numbers. The fix is **MLOps**: treat training as a repeatable, automated, measured process instead of a one-off.

But "retrain every week and deploy" isn't the answer either. A retrained model can be **worse**: a bad data batch, an unlucky week, a bug. So production systems use a **champion/challenger** pattern:

- The **champion** is the model serving forecasts now.
- Each run trains a **challenger** on fresh data.
- Both are scored on the same recent, unseen data. The challenger replaces the champion only if it wins by a margin **and** passes guardrails.
- Every model ever trained is kept and versioned, so you can explain or roll back any forecast.

The same structure as before: **9 milestones**, each with **Why**, **Your turn** (starter code with `TODO`s and hints), **Reference solution** and **Checkpoint**.

### What was tested while writing this

Everything runs locally and was run end to end: 13 unit and integration tests pass (including a full pipeline test against a real MLflow registry), and the 30-week replay in Milestone 8 ran under four policies. The two GitHub Actions workflows in Milestone 9 were checked for valid syntax but need your GitHub repository and AWS account to run.

### The scenario

You forecast **daily unit sales for 100 products (5 stores × 20 items), 7 days ahead**, every Monday. The stores use the forecasts to order stock. The data:

- Comes from a **simulated sales system** (Milestone 1) — the same idea as Course 21's competition data, but revealed one week at a time, as reality would.
- Has a **market change on 1 March 2025**: a competitor opens next to store 3 (−35% demand), and a new loyalty app makes promotions far more effective (sales lift 1.5× → 2.2×). The pipeline isn't told. Will it notice?
- Has **one corrupt delivery**: on 14 April 2025, a day is loaded twice upstream. The pipeline must refuse it.

### What you're building

```
 every Monday (as-of date D; sales known up to D−1)
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │ 1 pull new days ─► 2 validate ──fail──► keep champion, forecast anyway, raise alarm  │
 │                        │ pass                                                         │
 │                        ▼                                                              │
 │ 3 append to lake ─► 4 features ─► 5 train challenger (MLflow run, registered version)│
 │                                        │                                              │
 │ 6 score challenger AND champion on the last 7 days (neither trained on them)          │
 │ 7 promotion rule: ≥1% better overall, no store >10% worse ─► move "champion" alias    │
 │ 8 forecast D … D+6 with the champion ─► forecasts/                                    │
 │ 9 score LAST week's forecast against the sales that just arrived ─► alert if bad      │
 └──────────────────────────────────────────────────────────────────────────────────────┘
        state: data lake (Parquet) + MLflow (runs, metrics, model registry, artifacts)
```

### Final repository layout

```
retrain-pipeline/
├── pyproject.toml
├── src/retrain/
│   ├── world.py        # M1: simulated sales system
│   ├── validate.py     # M2: data checks
│   ├── features.py     # M3: forecasting features
│   ├── train.py        # M4: model and scoring
│   ├── registry.py     # M5: MLflow setup, aliases, promotion rule
│   ├── pipeline.py     # M6–M7: the weekly run
│   ├── simulate.py     # M8: replay many weeks under each policy
│   └── cli.py          # `retrain run | simulate | status`
├── tests/              # 13 tests
└── .github/workflows/  # M9: CI and the weekly schedule
```

---

## Milestone 1 — A source system that only reveals the past

### Why

The most dangerous bug in a forecasting pipeline is **using the future** — a feature, a scaling statistic or a validation split that peeks past the moment the forecast is made (Course 21's horizon trap). The best defense is structural: give the pipeline a data source that *cannot* return anything on or after its as-of date.

You'll simulate the company's sales database. A simulation also lets you plant events (the market change, the corrupt delivery) and check the pipeline reacts correctly — something real data rarely lets you do on demand.

### Your turn

Write `src/retrain/world.py`:

```python
START, END = "2023-01-01", "2025-08-31"
CHANGE_DATE = pd.Timestamp("2025-03-01")
N_STORES, N_ITEMS = 5, 20

def generate(seed=7) -> pd.DataFrame:
    # TODO: one row per (date, store, item) with onpromotion (8% of days) and Poisson sales whose mean is:
    #   base × store level × item level × weekday effect × item-specific yearly season × slow growth
    #   × promotion lift (1.5 before CHANGE_DATE, 2.2 after) × 0.65 for store 3 after CHANGE_DATE
    #   × exp(slow AR(1) drift per series)
    ...

class SalesSource:
    def fetch(self, start, end) -> pd.DataFrame: ...       # TODO: rows with start <= date < end
    def promotions(self, start, end) -> pd.DataFrame: ...  # TODO: same rows WITHOUT sales: the promo calendar is planned ahead
```

> Hint: Course 21's generator is a good starting point. Rows ordered date → store → item let you build the AR(1) drift as a (days × series) array and `.ravel()` it onto the grid.

### Reference solution

`src/retrain/world.py`:

```python
"""A simulated source system: daily unit sales for 5 stores x 20 items.

It plays the role of the company's sales database. The pipeline may only see days before its
as-of date, exactly as a real weekly job only sees data that has already happened.

Built in: weekly and yearly seasonality, promotions, slow local drift, and on 2025-03-01 a
market change — a competitor opens next to store 3 (-35% demand) and promotions become much
more effective (lift 1.5x -> 2.2x) after a loyalty-app launch."""
from pathlib import Path

import numpy as np
import pandas as pd

START, END = "2023-01-01", "2025-08-31"
CHANGE_DATE = pd.Timestamp("2025-03-01")
N_STORES, N_ITEMS = 5, 20


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END, freq="D")
    grid = pd.MultiIndex.from_product([dates, range(1, N_STORES + 1), range(1, N_ITEMS + 1)],
                                      names=["date", "store", "item"]).to_frame(index=False)
    d = grid["date"]
    s, i = grid["store"].to_numpy() - 1, grid["item"].to_numpy() - 1
    after = (d >= CHANGE_DATE).to_numpy()

    store_level = rng.uniform(0.7, 1.4, N_STORES)
    item_level = rng.lognormal(0, 0.5, N_ITEMS)
    item_season = rng.uniform(0, 0.4, N_ITEMS)
    item_peak = rng.uniform(0, 2 * np.pi, N_ITEMS)
    weekday = np.array([0.85, 0.8, 0.85, 0.9, 1.05, 1.3, 1.25])
    doy = d.dt.dayofyear.to_numpy()
    years = ((d - d.min()).dt.days / 365.25).to_numpy()

    grid["onpromotion"] = (rng.random(len(grid)) < 0.08).astype(int)
    lift = np.where(after, 2.2, 1.5)
    competitor = np.where(after & (s == 2), 0.65, 1.0)

    n_days, n_series = len(dates), N_STORES * N_ITEMS
    drift = np.zeros((n_days, n_series))
    eps = rng.normal(0, 0.015, drift.shape)
    for t in range(1, n_days):
        drift[t] = 0.985 * drift[t - 1] + eps[t]

    mean = (15 * store_level[s] * item_level[i] * weekday[d.dt.dayofweek.to_numpy()]
            * (1 + item_season[i] * np.sin(2 * np.pi * doy / 365 + item_peak[i]))
            * (1 + 0.08 * years)
            * np.where(grid["onpromotion"] == 1, lift, 1.0)
            * competitor
            * np.exp(drift.ravel()))
    grid["sales"] = rng.poisson(mean)
    return grid


def ensure_world(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate().to_parquet(path, index=False)
    return path


class SalesSource:
    """Read-only access to the simulated sales database."""

    def __init__(self, path: Path):
        self.df = pd.read_parquet(ensure_world(path))

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Rows with start <= date < end."""
        m = (self.df["date"] >= start) & (self.df["date"] < end)
        return self.df[m].reset_index(drop=True)

    def promotions(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """The promotion calendar is planned ahead, so future promotions are known — but not future sales."""
        return self.fetch(start, end).drop(columns="sales")
```

### Checkpoint

```python
from retrain.world import generate
df = generate()
print(df.shape)                                   # (97400, 5): 974 days × 100 series
before = df[(df.date >= "2025-01-01") & (df.date < "2025-03-01")]
after = df[(df.date >= "2025-03-01") & (df.date < "2025-05-01")]
print(before[before.store == 3].sales.mean(), after[after.store == 3].sales.mean())   # about 19.4 → 13.0
```

---

## Milestone 2 — Ingestion and data validation

### Why

Every week the pipeline pulls the days it hasn't seen yet and appends them to its own store of history, the **lake** (one Parquet file per run). Before anything touches that data, it's **validated**. Bad data is the most common cause of bad models, and a model trained on a corrupt batch can beat the champion on equally corrupt holdout data — so the check has to come first.

Checks that catch real-world failures:

| Check | Catches |
|---|---|
| Required columns and types | Schema changes upstream |
| No nulls | Broken joins, partial exports |
| No duplicate (date, store, item) | Reruns that load a day twice |
| Sales ≥ 0 | Returns or corrections leaking in |
| Exactly 100 rows per day, no date gaps | Missing stores, missing days |
| Starts the day after the lake ends | Skipped or overlapping pulls |
| Daily volume within 0.5–2× the last 28 days | Unit changes, test data, half-loaded days |

When validation fails, the run **does not** add the batch, train or promote. It still forecasts with the existing champion (stores still need orders) and records the problems. The next week's pull starts from the last good day, so the missed days are picked up once the source is fixed.

### Your turn

```python
def validate_batch(batch: pd.DataFrame, lake: pd.DataFrame | None, n_series: int) -> list[str]:
    # TODO: return a list of human-readable problems (empty = OK) for every check in the table above
    ...
```

Write tests for each failure: build a small clean batch (2 stores × 3 items × 7 days) and break it one way at a time.

> Hint: return problems as a list rather than raising on the first one: whoever debugs a failed run wants every problem at once.

### Reference solution

`src/retrain/validate.py`:

```python
"""Data checks that run before anything is trained. A failed check stops the run; the live model stays."""
import pandas as pd

REQUIRED = {"date": "datetime64", "store": "int", "item": "int", "onpromotion": "int", "sales": "int"}


def validate_batch(batch: pd.DataFrame, lake: pd.DataFrame | None, n_series: int) -> list[str]:
    """Return a list of problems; an empty list means the batch is fit to use."""
    problems = []
    missing = [c for c in REQUIRED if c not in batch.columns]
    if missing:
        return [f"missing columns: {missing}"]
    for col, kind in REQUIRED.items():
        if kind not in str(batch[col].dtype):
            problems.append(f"{col} has dtype {batch[col].dtype}, expected {kind}")
    if batch.empty:
        return problems + ["batch is empty"]
    if batch.isna().any().any():
        problems.append(f"null values in: {batch.columns[batch.isna().any()].tolist()}")
    dupes = batch.duplicated(["date", "store", "item"]).sum()
    if dupes:
        problems.append(f"{dupes} duplicate (date, store, item) rows")
    if (batch["sales"] < 0).any():
        problems.append(f"{int((batch['sales'] < 0).sum())} negative sales values")
    per_day = batch.groupby("date").size()
    if (per_day != n_series).any():
        problems.append(f"{int((per_day != n_series).sum())} days without exactly {n_series} rows")
    days = pd.date_range(batch["date"].min(), batch["date"].max(), freq="D")
    if len(days) != batch["date"].nunique():
        problems.append("gaps in the batch's dates")
    if lake is not None and not lake.empty:
        expected_start = lake["date"].max() + pd.Timedelta(days=1)
        if batch["date"].min() != expected_start:
            problems.append(f"batch starts {batch['date'].min().date()}, expected {expected_start.date()}")
        recent = lake[lake["date"] > lake["date"].max() - pd.Timedelta(days=28)]
        ratio = batch.groupby("date")["sales"].sum().mean() / recent.groupby("date")["sales"].sum().mean()
        if not 0.5 <= ratio <= 2.0:
            problems.append(f"daily volume is {ratio:.2f}x the last 28 days")
    return problems
```

`tests/test_validate.py`:

```python
import pandas as pd

from retrain.validate import validate_batch


def make_batch(start="2025-01-06", days=7, n_stores=2, n_items=3, sales=10):
    idx = pd.MultiIndex.from_product([pd.date_range(start, periods=days), range(1, n_stores + 1), range(1, n_items + 1)],
                                     names=["date", "store", "item"]).to_frame(index=False)
    return idx.assign(onpromotion=0, sales=sales)


def test_clean_batch_passes():
    lake = make_batch("2024-12-01", days=36)
    assert validate_batch(make_batch(), lake, n_series=6) == []


def test_duplicates_and_negatives_fail():
    b = make_batch()
    b = pd.concat([b, b.head(2)], ignore_index=True)
    b.loc[0, "sales"] = -5
    problems = " | ".join(validate_batch(b, None, n_series=6))
    assert "duplicate" in problems and "negative" in problems and "exactly 6 rows" in problems


def test_gap_after_lake_fails():
    lake = make_batch("2024-12-01", days=30)                 # ends 2024-12-30
    problems = validate_batch(make_batch("2025-01-06"), lake, n_series=6)
    assert any("expected 2024-12-31" in p for p in problems)


def test_volume_jump_fails():
    lake = make_batch("2024-12-01", days=36, sales=10)
    problems = validate_batch(make_batch(sales=100), lake, n_series=6)
    assert any("daily volume" in p for p in problems)


def test_missing_column_fails_fast():
    assert validate_batch(make_batch().drop(columns="sales"), None, 6) == ["missing columns: ['sales']"]
```

### Checkpoint

```bash
pytest tests/test_validate.py -q      # 5 passed
```

---

## Milestone 3 — Features for a 7-day horizon

### Why

Each Monday you forecast Monday to Sunday with sales known up to the day before. So for the furthest day (Sunday, 6 days ahead), the most recent known sale is 7 days earlier. **Every lag must be at least 7 days** — then every feature exists for every forecast day, and training rows are built exactly the way forecast rows are.

Unlike Course 21 (a 90-day horizon, where only stale lags were legal), a 7-day horizon allows recent lags — and they're powerful: they let the model follow level changes, such as store 3's drop, **without retraining**. Keep that in mind when you read the results in Milestone 8.

Features:

- Calendar: day of week, day of year as sine/cosine.
- Lags: sales 7, 14 and 28 days earlier.
- Recent level: mean of the 7 and 28 days ending 7 days ago.
- Recent promotion response: mean sales on promotion days over the same window — so the model can notice if promotions start working differently.
- Identity: store and item, as categorical features.
- Known future: `onpromotion` (the promotion calendar is planned ahead).

### Your turn

```python
HORIZON = 7
FEATURES = ["store", "item", "onpromotion", "dayofweek", "doy_sin", "doy_cos",
            "lag_7", "lag_14", "lag_28", "mean_7_lag7", "mean_28_lag7", "promo_mean_28_lag7"]

def build_features(df):
    # TODO: df has one row per (date, store, item); sales is NaN for future days.
    #       Sort by series and date; add the features above using groupby(...).shift(...) and rolling means
    #       of the series shifted by HORIZON. Where a series had no promotion days in the window,
    #       fill promo_mean_28_lag7 with mean_28_lag7.
    ...
```

Then the most important test in the project: on a series where sales equal the day index (0, 1, 2…), check that each lag has exactly the expected value — which proves nothing comes from the future — and that the 7 future rows (sales unknown) still get every lag.

### Reference solution

`src/retrain/features.py`:

```python
"""Features for a 7-day-ahead forecast. Every lag is at least 7 days, so each feature is known
when the forecast is made (Monday morning, with sales up to Sunday)."""
import numpy as np
import pandas as pd

FEATURES = ["store", "item", "onpromotion", "dayofweek", "doy_sin", "doy_cos",
            "lag_7", "lag_14", "lag_28", "mean_7_lag7", "mean_28_lag7", "promo_mean_28_lag7"]
CATEGORICAL = ["store", "item"]
HORIZON = 7


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: one row per (date, store, item) with sales (NaN for future days) and onpromotion."""
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
    df["dayofweek"] = df["date"].dt.dayofweek
    doy = df["date"].dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    g = df.groupby(["store", "item"])["sales"]
    for lag in (7, 14, 28):
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    key = [df["store"], df["item"]]
    df["mean_7_lag7"] = shifted.groupby(key).transform(lambda s: s.rolling(7, min_periods=4).mean())
    df["mean_28_lag7"] = shifted.groupby(key).transform(lambda s: s.rolling(28, min_periods=14).mean())
    # recent sales on promotion days: lets the model notice if promotions start working differently
    promo_sales = df["sales"].where(df["onpromotion"] == 1).groupby(key).shift(HORIZON)
    df["promo_mean_28_lag7"] = promo_sales.groupby(key).transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["promo_mean_28_lag7"] = df["promo_mean_28_lag7"].fillna(df["mean_28_lag7"])   # no recent promotion days
    return df


def rmsle(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log1p(np.clip(y_pred, 0, None)) - np.log1p(y_true)) ** 2)))
```

`tests/test_features.py`:

```python
import numpy as np
import pandas as pd

from retrain.features import FEATURES, HORIZON, build_features


def series(days=60):
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.DataFrame({"date": dates, "store": 1, "item": 1, "onpromotion": 0, "sales": np.arange(days, dtype=float)})


def test_lags_use_only_the_past():
    f = build_features(series())
    row = f[f["date"] == "2025-02-15"].iloc[0]               # day index 45
    assert row["lag_7"] == 38 and row["lag_28"] == 17
    assert row["mean_7_lag7"] == np.mean(range(32, 39))     # days 32..38: all at least 7 days before


def test_future_rows_get_features_without_sales():
    hist = series(60)
    future = series(67).iloc[60:].assign(sales=np.nan)       # next 7 days, sales unknown
    f = build_features(pd.concat([hist, future]))
    fut = f[f["date"] > hist["date"].max()]
    assert len(fut) == HORIZON
    assert fut[["lag_7", "mean_7_lag7", "mean_28_lag7"]].notna().all().all()   # every lag ≥ 7 days exists


def test_feature_list_is_complete():
    f = build_features(series())
    assert set(FEATURES) <= set(f.columns)
```

### Checkpoint

```bash
pytest tests/test_features.py -q      # 3 passed
```

---

## Milestone 4 — Training and experiment tracking

### Why

A pipeline that trains every week produces dozens of models. Months later someone asks: "Why did the forecast for store 3 jump in April? Which model was that? What data was it trained on? How good was it?" **MLflow tracking** answers that. Each run records:

- **Parameters**: training window, row counts, data dates, policy.
- **Metrics**: holdout scores for the challenger and the champion; last week's live error.
- **Tags**: as-of date, whether validation passed, the promotion decision and its reason.
- **Artifacts**: the model itself, its input signature and an input example — and validation problems when a run fails.

The model is a plain scikit-learn **pipeline** (column selection → gradient boosting on log1p(sales), converted back to units), so MLflow can save and load it natively. Training on log1p optimizes RMSLE directly (Course 21) and keeps errors relative.

### Your turn

```python
def make_model(seed=0) -> Pipeline:
    # TODO: ColumnTransformer that passes through FEATURES (pandas output, so names survive)
    #       → TransformedTargetRegressor(HistGradientBoostingRegressor(categorical_features=["store", "item"], ...),
    #                                    func=np.log1p, inverse_func=np.expm1)
    ...

def train_challenger(feats, train_end, train_days, seed=0):
    # TODO: rows in [train_end - train_days, train_end) with no missing features; fit; return (model, rows)
    ...

def score(model, holdout) -> dict:
    # TODO: {"rmsle": overall, "rmsle_store_1": ..., ...}; clip predictions at 0
    ...
```

Then try MLflow by hand before automating it:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///data/mlflow.db")
mlflow.set_experiment("scratch")
with mlflow.start_run():
    mlflow.log_param("train_days", 365)
    mlflow.log_metric("rmsle", 0.29)
```

```bash
mlflow ui --backend-store-uri sqlite:///data/mlflow.db      # http://127.0.0.1:5000
```

> Hints:
> - Hold out the **last 7 days** of the lake for scoring and train on everything before them — the challenger must not see the days it's judged on.
> - `HistGradientBoostingRegressor` accepts categorical feature *names* only when it receives a DataFrame — hence `set_output(transform="pandas")`.

### Reference solution

`src/retrain/train.py`:

```python
"""Train a challenger model and score models on a holdout week."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from retrain.features import CATEGORICAL, FEATURES, rmsle


def make_model(seed: int = 0) -> Pipeline:
    """A plain scikit-learn pipeline, so MLflow can save and load it natively:
    pick the feature columns → gradient boosting on log1p(sales), predictions converted back to units."""
    select = ColumnTransformer([("features", "passthrough", FEATURES)], verbose_feature_names_out=False)
    select.set_output(transform="pandas")              # keep column names, so categorical features work by name
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                                        l2_regularization=1.0, categorical_features=CATEGORICAL, random_state=seed)
    return Pipeline([("select", select),
                     ("model", TransformedTargetRegressor(regressor=gbm, func=np.log1p, inverse_func=np.expm1))])


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(df), 0, None)


def training_rows(feats: pd.DataFrame, train_end: pd.Timestamp, train_days: int) -> pd.DataFrame:
    start = train_end - pd.Timedelta(days=train_days)
    return feats[(feats["date"] >= start) & (feats["date"] < train_end)].dropna(subset=FEATURES + ["sales"])


def train_challenger(feats: pd.DataFrame, train_end: pd.Timestamp, train_days: int, seed: int = 0):
    rows = training_rows(feats, train_end, train_days)
    return make_model(seed).fit(rows, rows["sales"]), rows


def score(model, holdout: pd.DataFrame) -> dict:
    pred = predict(model, holdout)
    out = {"rmsle": rmsle(holdout["sales"], pred)}
    for store, g in holdout.assign(pred=pred).groupby("store"):
        out[f"rmsle_store_{store}"] = rmsle(g["sales"], g["pred"])
    return out
```

Notes:

- Use a **database backend** (`sqlite:///…`) for MLflow, not the plain folder store: the model registry needs a database, and newer MLflow versions are retiring the file store.
- **Security default you'll meet:** MLflow 3 saves scikit-learn models with *skops*, which refuses to save or load object types it can't prove safe — because loading a model file runs code, and a tampered file could be malicious. Since you train these models yourself, `registry.py` lists the three specific types this model uses as trusted. Don't "fix" this by trusting everything, and never load model files from sources you don't control.

### Checkpoint

On the simulated data, a challenger trained up to the first week of January 2025 on 365 days scored a holdout RMSLE of about 0.286, with stores ranging from about 0.23 to 0.33. Training takes about half a second; logging the model to MLflow takes longer than training it.

---

## Milestone 5 — The registry, aliases and the promotion rule

### Why

The **model registry** gives every trained model a name and a version number (`demand-forecaster-gated`, versions 1, 2, 3…). **Aliases** are movable labels on versions: `champion` points at the version that serves forecasts; `challenger` at the latest candidate. Promotion = moving the `champion` alias. Rollback = moving it back. The forecasting code never changes — it always loads `champion`.

The **promotion rule** is the heart of the pipeline. Two parts:

1. **A margin**: the challenger must beat the champion by at least 1% on the holdout week. Without a margin, noise decides: two nearly identical models swap places every week, and every swap is a change someone may have to explain.
2. **Guardrails**: no store may get more than 10% worse. An average improvement can hide a model that badly fails one store — and that store's manager won't care about the average.

### Your turn

```python
def setup_mlflow(data_dir: Path, experiment: str) -> None: ...          # TODO: sqlite tracking URI, experiment
def get_alias_version(model_name: str, alias: str): ...                 # TODO: None if the alias doesn't exist yet
def set_alias(model_name: str, alias: str, version: str) -> None: ...

def decide_promotion(challenger: dict, champion: dict | None, margin: float, store_tolerance: float) -> tuple[bool, str]:
    # TODO: (promote?, human-readable reason). No champion → promote.
    ...
```

Test the rule on hand-made score dictionaries: first model, small improvement, clear improvement, and a better average that hides a store getting much worse.

### Reference solution

`src/retrain/registry.py`:

```python
"""MLflow tracking and the model registry: every model version is kept; aliases say which is live."""
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


# MLflow saves scikit-learn models with skops, which refuses types it can't prove safe to load.
# We train these models ourselves, so we trust exactly the types our pipeline uses — and no others.
TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]


def setup_mlflow(data_dir: Path, experiment: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(data_dir / 'mlflow.db').resolve()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(data_dir / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)


def get_alias_version(model_name: str, alias: str):
    try:
        return MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None                                   # no model has this alias yet


_cache = {}


def load_version(model_name: str, version: str):
    key = (mlflow.get_tracking_uri(), model_name, version)
    if key not in _cache:
        _cache[key] = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")
    return _cache[key]


def set_alias(model_name: str, alias: str, version: str) -> None:
    MlflowClient().set_registered_model_alias(model_name, alias, version)


def decide_promotion(challenger: dict, champion: dict | None, margin: float, store_tolerance: float) -> tuple[bool, str]:
    """The promotion rule. Promote only if the challenger is clearly better overall AND no store
    gets much worse — an average can hide a store that the new model handles badly."""
    if champion is None:
        return True, "no champion yet"
    if challenger["rmsle"] > champion["rmsle"] * (1 - margin):
        return False, f"not better by {margin:.0%} ({challenger['rmsle']:.4f} vs {champion['rmsle']:.4f})"
    worse = [k for k in challenger if k.startswith("rmsle_store_")
             and challenger[k] > champion.get(k, float("inf")) * (1 + store_tolerance)]
    if worse:
        return False, f"better overall but worse for {', '.join(worse)}"
    return True, f"better: {challenger['rmsle']:.4f} vs {champion['rmsle']:.4f}"
```

`tests/test_registry.py`:

```python
from retrain.registry import decide_promotion


def scores(overall, **stores):
    return {"rmsle": overall, **{f"rmsle_store_{k[1:]}": v for k, v in stores.items()}}


def test_first_model_is_promoted():
    assert decide_promotion(scores(0.30), None, 0.01, 0.10)[0]


def test_small_improvement_is_not_enough():
    ok, reason = decide_promotion(scores(0.298, s1=0.3), scores(0.300, s1=0.3), 0.01, 0.10)
    assert not ok and "not better" in reason


def test_clear_improvement_is_promoted():
    assert decide_promotion(scores(0.28, s1=0.28, s2=0.28), scores(0.30, s1=0.30, s2=0.30), 0.01, 0.10)[0]


def test_store_guardrail_blocks_hidden_regression():
    ok, reason = decide_promotion(scores(0.27, s1=0.20, s2=0.40), scores(0.30, s1=0.30, s2=0.30), 0.01, 0.10)
    assert not ok and "rmsle_store_2" in reason
```

Notes:

- The reason string is logged as a tag on every run. When someone asks "why didn't last week's model go live?", the answer is one click away in the MLflow UI.
- Writing this guide's tests caught a boundary case: with a champion at 0.300 and a 1% margin, is 0.297 "1% better"? In floating point, 0.300 × 0.99 is 0.29700000000000004 — so 0.297 counts as better. Rules near a threshold need tests at the threshold, and the test now uses a value clearly inside it.

### Checkpoint

```bash
pytest tests/test_registry.py -q      # 4 passed
```

---

## Milestone 6 — Forecasting and monitoring

### Why

Two jobs after the decision:

1. **Forecast** the coming week with the champion, saved with the model version that made it. Future rows are built from the promotion calendar (known) with sales left empty; the features from Milestone 3 fill in from history.
2. **Monitor**: last week's forecast can now be checked against the sales that just arrived. This is the **live error** — the number that matters, because it's what the stores experienced. Compare it with the error the champion showed on its holdout week when it was promoted; if live error is more than 1.25× that, raise an alert.

Holdout scores answer "which model is better?"; live error answers "is the live model still as good as we thought?" You need both.

### Your turn

In `pipeline.py`, write:

```python
def forecast(cfg, source, lake, as_of, version) -> pd.DataFrame:
    # TODO: promotion calendar for [as_of, as_of + 7) with NaN sales; features on lake + future;
    #       predict with that model version; save forecasts/forecast_{as_of}.parquet with model_version
    ...

def monitor(cfg, lake, as_of) -> dict | None:
    # TODO: load forecasts/forecast_{as_of - 7}.parquet; join to actual sales in the lake; return live RMSLE
    ...
```

### Reference solution

Both functions are in `pipeline.py`, shown in full in Milestone 7.

---

## Milestone 7 — The weekly run, end to end

### Why

Now the orchestration: one function, `run_week(cfg, as_of, source)`, that does the nine steps in order, records everything in one MLflow run, and appends a one-line JSON report to `runs.jsonl`. Properties that make it safe to schedule:

- **Idempotent pulls**: each run writes its batch to one file named after the as-of date; the next pull starts after the last date in the lake. Rerunning a failed week can't create duplicates.
- **Failure isolation**: a validation failure skips training but still forecasts and monitors.
- **Policies** as configuration, so you can replay history under different strategies (Milestone 8):
  - `never` — train once, never retrain (the "notebook model" baseline).
  - `always` — retrain and deploy every week, no checks.
  - `gated` — champion/challenger with the margin and guardrails.
  - `adaptive` — like `gated`, but each week trains two challengers with different training windows (365 and 120 days) and keeps the better one. Milestone 8 explains why.

### Your turn

Write `run_week` following the diagram at the top of this guide, then an integration test that runs three weeks against a temporary MLflow database: a good week, a week with an injected fault, and another good week. Assert that the bad batch never reaches the lake, the old champion keeps forecasting during the bad week, and the third week picks up the missed days.

> Hints:
> - `mlflow.sklearn.log_model(model, name="model", registered_model_name=..., input_example=..., skops_trusted_types=...)` logs *and* registers a new version in one call; its return value has `registered_model_version`.
> - Score the **champion** on the same holdout as the challenger. It was trained a week or more ago, so it hasn't seen those days either.

### Reference solution

`src/retrain/pipeline.py`:

```python
"""One weekly run: pull → validate → features → train → compare → promote → forecast → monitor."""
import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd

from retrain import registry
from retrain.features import FEATURES, HORIZON, build_features, rmsle
from retrain.train import predict, score, train_challenger
from retrain.validate import validate_batch
from retrain.world import N_ITEMS, N_STORES, START, SalesSource


@dataclass
class Config:
    data_dir: Path = Path("data")
    source_path: Path = Path("source/world.parquet")
    policy: str = "gated"            # gated | adaptive | always | never
    train_days: int = 365            # rolling training window
    candidate_windows: tuple = (365, 120)   # "adaptive": train one challenger per window, keep the best
    margin: float = 0.01             # challenger must be at least 1% better...
    store_tolerance: float = 0.10    # ...and no store more than 10% worse
    alert_ratio: float = 1.25        # alert if live error > 1.25 x the champion's holdout error

    @property
    def model_name(self) -> str:
        return f"demand-forecaster-{self.policy}"

    @property
    def run_dir(self) -> Path:
        return self.data_dir / self.policy


# --- Steps -------------------------------------------------------------------------
def read_lake(cfg: Config) -> pd.DataFrame | None:
    files = sorted((cfg.run_dir / "lake").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def pull(cfg: Config, source: SalesSource, as_of: pd.Timestamp, lake: pd.DataFrame | None) -> pd.DataFrame:
    start = lake["date"].max() + pd.Timedelta(days=1) if lake is not None else pd.Timestamp(START)
    return source.fetch(start, as_of)


def write_batch(cfg: Config, batch: pd.DataFrame, as_of: pd.Timestamp) -> None:
    path = cfg.run_dir / "lake" / f"sales_{as_of.date()}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_parquet(path, index=False)          # one file per run: re-running a week overwrites, never duplicates


def forecast(cfg: Config, source: SalesSource, lake: pd.DataFrame, as_of: pd.Timestamp, version) -> pd.DataFrame:
    future = source.promotions(as_of, as_of + pd.Timedelta(days=HORIZON)).assign(sales=float("nan"))
    feats = build_features(pd.concat([lake, future], ignore_index=True))
    rows = feats[feats["date"] >= as_of]
    model = registry.load_version(cfg.model_name, version.version)
    out = rows[["date", "store", "item"]].assign(forecast=predict(model, rows), model_version=version.version)
    path = cfg.run_dir / "forecasts" / f"forecast_{as_of.date()}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def monitor(cfg: Config, lake: pd.DataFrame, as_of: pd.Timestamp) -> dict | None:
    """Score last week's forecast now that its actual sales have arrived."""
    prev = as_of - pd.Timedelta(days=HORIZON)
    path = cfg.run_dir / "forecasts" / f"forecast_{prev.date()}.parquet"
    if not path.exists():
        return None
    fc = pd.read_parquet(path).merge(lake, on=["date", "store", "item"])
    if fc.empty:
        return None
    return {"week": str(prev.date()), "live_rmsle": rmsle(fc["sales"], fc["forecast"]),
            "model_version": str(fc["model_version"].iloc[0]), "rows": len(fc)}


# --- The weekly run -----------------------------------------------------------------
def run_week(cfg: Config, as_of: str | pd.Timestamp, source: SalesSource, inject_fault: bool = False) -> dict:
    as_of = pd.Timestamp(as_of)
    registry.setup_mlflow(cfg.data_dir, f"weekly-retrain-{cfg.policy}")
    report = {"as_of": str(as_of.date()), "policy": cfg.policy}

    with mlflow.start_run(run_name=f"week-{as_of.date()}"):
        mlflow.set_tags({"as_of": str(as_of.date()), "policy": cfg.policy})
        lake = read_lake(cfg)
        batch = pull(cfg, source, as_of, lake)
        if inject_fault:                                    # simulate an upstream bug: a day loaded twice
            batch = pd.concat([batch, batch[batch["date"] == batch["date"].max()]], ignore_index=True)
        problems = validate_batch(batch, lake, N_STORES * N_ITEMS)
        mlflow.log_metric("batch_rows", len(batch))
        if problems:
            mlflow.set_tag("data_validation", "failed")
            mlflow.log_text("\n".join(problems), "validation_problems.txt")
            report.update(status="data_validation_failed", problems=problems)
        else:
            mlflow.set_tag("data_validation", "passed")
            write_batch(cfg, batch, as_of)
            lake = read_lake(cfg)
            report.update(status="ok", data_through=str(lake["date"].max().date()))

        champion = registry.get_alias_version(cfg.model_name, "champion")
        if report["status"] == "ok" and not (cfg.policy == "never" and champion is not None):
            feats = build_features(lake)
            holdout_start = lake["date"].max() - pd.Timedelta(days=HORIZON - 1)
            holdout = feats[feats["date"] >= holdout_start].dropna(subset=FEATURES)

            windows = cfg.candidate_windows if cfg.policy == "adaptive" else (cfg.train_days,)
            candidates = []
            for days in windows:
                m, r = train_challenger(feats, holdout_start, days)
                candidates.append((score(m, holdout), days, m, r))
                mlflow.log_metric(f"candidate_{days}d_rmsle", candidates[-1][0]["rmsle"])
            chal, best_days, model, rows = min(candidates, key=lambda c: c[0]["rmsle"])
            champ = score(registry.load_version(cfg.model_name, champion.version), holdout) if champion else None
            mlflow.log_params({"train_days": best_days, "train_rows": len(rows), "policy": cfg.policy,
                               "train_start": str(rows["date"].min().date()), "train_end": str(rows["date"].max().date())})
            mlflow.log_metrics({f"challenger_{k}": v for k, v in chal.items()})
            if champ:
                mlflow.log_metrics({f"champion_{k}": v for k, v in champ.items()})

            info = mlflow.sklearn.log_model(model, name="model", registered_model_name=cfg.model_name,
                                            input_example=holdout[FEATURES].head(3).astype("float64"),
                                            skops_trusted_types=registry.TRUSTED_TYPES)
            version = info.registered_model_version
            registry.set_alias(cfg.model_name, "challenger", version)

            if cfg.policy == "always":
                promote, reason = True, "policy: always promote"
            elif cfg.policy == "never":
                promote, reason = True, "policy: first model only"
            else:                                       # gated and adaptive
                promote, reason = registry.decide_promotion(chal, champ, cfg.margin, cfg.store_tolerance)
            mlflow.set_tags({"promoted": str(promote), "decision": reason, "model_version": version})
            if promote:
                registry.set_alias(cfg.model_name, "champion", version)
                mlflow.MlflowClient().set_model_version_tag(cfg.model_name, version, "holdout_rmsle", f"{chal['rmsle']:.5f}")
            report.update(challenger_version=version, train_days=best_days, challenger_rmsle=round(chal["rmsle"], 4),
                          champion_rmsle=round(champ["rmsle"], 4) if champ else None, promoted=promote, decision=reason)

        champion = registry.get_alias_version(cfg.model_name, "champion")
        if champion is None:
            report["forecast"] = "skipped: no champion model"
        else:
            # forecast with whatever data we trust; after a failed validation that's the previous lake
            fc = forecast(cfg, source, lake, as_of, champion)
            report.update(forecast_version=champion.version, forecast_rows=len(fc))

        live = monitor(cfg, lake, as_of)
        if live:
            report["live"] = live
            mlflow.log_metric("live_rmsle_last_week", live["live_rmsle"])
            baseline = champion.tags.get("holdout_rmsle") if champion else None
            if baseline and live["live_rmsle"] > cfg.alert_ratio * float(baseline):
                report["alert"] = f"live RMSLE {live['live_rmsle']:.3f} > {cfg.alert_ratio} x holdout {float(baseline):.3f}"
                mlflow.set_tag("alert", report["alert"])

        log_path = cfg.run_dir / "runs.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as f:
            f.write(json.dumps(report, default=str) + "\n")
    return report
```

`tests/test_pipeline.py`:

```python
"""End to end on a small window: two weekly runs against a real (temporary) MLflow registry."""
import pandas as pd

from retrain.pipeline import Config, run_week
from retrain.world import SalesSource


def test_two_weeks_and_a_bad_batch(tmp_path):
    cfg = Config(data_dir=tmp_path / "data", source_path=tmp_path / "source" / "world.parquet",
                 policy="gated", train_days=120)
    source = SalesSource(cfg.source_path)

    first = run_week(cfg, "2025-01-06", source)
    assert first["status"] == "ok" and first["promoted"] and first["forecast_rows"] == 700

    bad = run_week(cfg, "2025-01-13", source, inject_fault=True)
    assert bad["status"] == "data_validation_failed" and "challenger_version" not in bad
    assert bad["forecast_version"] == first["forecast_version"]       # the old champion keeps forecasting

    good = run_week(cfg, "2025-01-20", source)                         # next week re-pulls the missed days
    assert good["status"] == "ok" and good["data_through"] == "2025-01-19"
    assert good["champion_rmsle"] is not None and "decision" in good
    lake_files = sorted((cfg.run_dir / "lake").glob("*.parquet"))
    assert len(lake_files) == 2                                         # the bad batch never reached the lake
    lake = pd.concat(pd.read_parquet(f) for f in lake_files)
    assert not lake.duplicated(["date", "store", "item"]).any()
```

`src/retrain/__init__.py` (silences MLflow's telemetry ping — scheduled jobs shouldn't call out to third parties):

```python
"""Self-retraining demand forecasting pipeline."""
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")     # no usage pings from scheduled jobs
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
```

`src/retrain/cli.py`:

```python
"""retrain run --as-of DATE | retrain simulate | retrain status"""
import argparse
import json
from pathlib import Path

from retrain.pipeline import Config


def main() -> None:
    p = argparse.ArgumentParser(prog="retrain")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--source", default="source/world.parquet")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline for one week")
    r.add_argument("--as-of", required=True); r.add_argument("--policy", default="gated")
    s = sub.add_parser("simulate", help="replay many weeks under each policy")
    s.add_argument("--start", default="2025-01-06"); s.add_argument("--weeks", type=int, default=30)
    s.add_argument("--fault-week", default="2025-04-14")
    s.add_argument("--policies", default="never,always,gated,adaptive")
    st = sub.add_parser("status"); st.add_argument("--policy", default="gated")
    args = p.parse_args()

    if args.cmd == "run":
        from retrain.pipeline import run_week
        from retrain.world import SalesSource
        cfg = Config(Path(args.data_dir), Path(args.source), args.policy)
        print(json.dumps(run_week(cfg, args.as_of, SalesSource(cfg.source_path)), indent=2, default=str))
    elif args.cmd == "simulate":
        from retrain.simulate import plot, simulate, summarize
        df = simulate(Path(args.data_dir), Path(args.source), args.start, args.weeks, args.fault_week or None,
                      tuple(args.policies.split(",")))
        df.to_csv(Path(args.data_dir) / "simulation.csv", index=False)
        print(summarize(df).to_string())
        plot(df, Path(args.data_dir) / "live_error_by_policy.png")
    elif args.cmd == "status":
        from retrain import registry
        cfg = Config(Path(args.data_dir), Path(args.source), args.policy)
        registry.setup_mlflow(cfg.data_dir, f"weekly-retrain-{cfg.policy}")
        for alias in ("champion", "challenger"):
            v = registry.get_alias_version(cfg.model_name, alias)
            print(f"{alias:>10}: " + (f"version {v.version}, holdout RMSLE {v.tags.get('holdout_rmsle', '-')}" if v else "none"))


if __name__ == "__main__":
    main()
```

### Checkpoint

```bash
pip install -e ".[dev]"
pytest -q                             # 13 passed, in about 15 seconds
retrain run --as-of 2025-01-06        # first run: trains, promotes version 1, forecasts
retrain run --as-of 2025-01-13
retrain status
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

The second run, as it printed while this guide was written:

```json
{
  "as_of": "2025-01-13",
  "policy": "gated",
  "status": "ok",
  "data_through": "2025-01-12",
  "challenger_version": 2,
  "challenger_rmsle": 0.2896,
  "champion_rmsle": 0.289,
  "promoted": false,
  "decision": "not better by 1% (0.2896 vs 0.2890)",
  "forecast_version": 1,
  "forecast_rows": 700,
  "live": {"week": "2025-01-06", "live_rmsle": 0.289, "model_version": "1", "rows": 700}
}
```

One extra week of data didn't produce a better model, so version 1 stays champion — exactly the behavior the margin is for. In the MLflow UI, open the experiment, add the `promoted` and `decision` tags as columns, and look at the registered model's versions and aliases.

---

## Milestone 8 — Replay history: what does retraining actually buy?

### Why

"Retrain weekly" costs compute, adds moving parts and needs monitoring. Is it worth it? **Replay** answers that: run the real pipeline week by week over past data under each policy, and compare the live errors the business would have experienced. This is the evidence you'd put in front of a manager — and it's a far stronger portfolio piece than "I set up MLflow".

### Your turn

Write `simulate.py`: for each policy, run 30 weeks from 2025-01-06 (with the fault on 2025-04-14), collect each week's report, then produce:

1. A table of mean live RMSLE **before** and **after** the market change, with the number of trainings, promotions and alerts per policy.
2. A chart of weekly live error per policy, with the change date marked.

```bash
retrain simulate --weeks 30           # about 15 minutes for the four policies
```

Then dig deeper than the averages: join the saved forecasts with actual sales and compare **promotion days** and **store 3** after the change, using RMSLE and **bias** (total forecast ÷ total actual).

### Reference solution

`src/retrain/simulate.py`:

```python
"""Replay many weeks under each policy and compare what the business would have experienced."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from retrain.pipeline import Config, run_week
from retrain.world import CHANGE_DATE, SalesSource


def simulate(data_dir: Path, source_path: Path, start: str, weeks: int, fault_week: str | None,
             policies=("never", "always", "gated", "adaptive")) -> pd.DataFrame:
    source = SalesSource(source_path)
    rows = []
    for policy in policies:
        cfg = Config(data_dir=data_dir, source_path=source_path, policy=policy)
        for as_of in pd.date_range(start, periods=weeks, freq="7D"):
            rep = run_week(cfg, as_of, source, inject_fault=(fault_week is not None and as_of == pd.Timestamp(fault_week)))
            print(json.dumps({k: rep.get(k) for k in ("policy", "as_of", "status", "train_days", "promoted", "decision", "forecast_version")}))
            live = rep.get("live") or {}
            rows.append({"policy": policy, "as_of": as_of, "status": rep["status"], "trained": "challenger_version" in rep,
                         "train_days": rep.get("train_days"),
                         "promoted": bool(rep.get("promoted")), "live_week": live.get("week"),
                         "live_rmsle": live.get("live_rmsle"), "alert": rep.get("alert")})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    live = df.dropna(subset=["live_rmsle"]).copy()
    live["period"] = (pd.to_datetime(live["live_week"]) >= CHANGE_DATE).map({False: "before change", True: "after change"})
    table = live.pivot_table(index="policy", columns="period", values="live_rmsle", aggfunc="mean").round(4)
    counts = df.groupby("policy").agg(trainings=("trained", "sum"), promotions=("promoted", "sum"),
                                      alerts=("alert", lambda s: s.notna().sum()))
    return table.join(counts)


def plot(df: pd.DataFrame, path: Path) -> None:
    live = df.dropna(subset=["live_rmsle"])
    fig, ax = plt.subplots(figsize=(10, 4))
    for policy, g in live.groupby("policy"):
        ax.plot(pd.to_datetime(g["live_week"]), g["live_rmsle"], marker="o", ms=3, label=policy)
    ax.axvline(CHANGE_DATE, color="grey", ls="--"); ax.text(CHANGE_DATE, ax.get_ylim()[1], " market change", va="top")
    ax.set_ylabel("live RMSLE (lower is better)"); ax.set_title("Forecast error each week, by retraining policy")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120)
```

### Checkpoint: the results

The replay as it ran while this guide was written (30 weeks × 4 policies; live RMSLE averaged over the weeks before and after the market change):

| Policy | Before change | After change | Trainings | Promotions | Alerts |
|---|---|---|---|---|---|
| never | 0.2798 | 0.3079 | 1 | 1 | 0 |
| always | 0.2797 | 0.3037 | 29 | 29 | 0 |
| gated | 0.2798 | 0.3040 | 29 | 15 | 0 |
| adaptive | 0.2805 | **0.2944** | 29 | 15 | 0 |

(29 trainings, not 30: every policy rejected the corrupt delivery on 14 April, kept forecasting with its champion, and picked up the missed days the following week.)

The chart (`data/live_error_by_policy.png` — put it in your README) shows all four policies identical until March, a jump in error for everyone in the week of the change, then `adaptive` pulling clearly below the others within two weeks and staying there; `never` is highest in most weeks.

The segments tell the real story. After the change, on promotion days and for store 3:

| Policy | Promo-day RMSLE | Promo-day bias | Store 3 RMSLE | Store 3 bias |
|---|---|---|---|---|
| never | 0.396 | 0.70 | 0.358 | 1.07 |
| always | 0.381 | 0.72 | 0.349 | 1.03 |
| gated | 0.384 | 0.71 | 0.350 | 1.04 |
| adaptive | **0.260** | **0.88** | **0.334** | **0.98** |

What to take from it — this is the "conclusions" section of your README:

1. **Lag features already adapt to level changes.** Store 3's 35% drop was mostly absorbed without retraining: a week later, its lags reflected the new level. Even the never-retrained model ended up only 7% too high on store 3 (bias 1.07). Good features are the first line of defense against drift.
2. **Retraining alone barely helped** — `always` and `gated` beat `never` by about 1.3% after the change — because **the 365-day training window diluted the new behavior**. Months after the change, every retrained model still under-forecast promotion days by about 30% (bias 0.70–0.72): most of its training data came from the old 1.5× lift. Retraining on mostly-old data teaches mostly the old world.
3. **The training window is the lever.** With a 120-day window available, the `adaptive` policy mostly picked the 365-day model in stable weeks (when more data wins) and switched to 120 days from the 10 March run onward (the 3 March run had only two days of post-change data), cutting promotion-day error by a third and the overall after-change error by 4.4%. A one-off experiment on seven forecast dates confirmed the trade-off: the long window was about 1.5% better before the change, and the short one about 3% better after it.
4. **Gating cost nothing here and halved the deployments.** `gated` matched `always` with 15 promotions instead of 29 — 14 fewer model changes to explain, with the same accuracy. In a stable world the margin mainly filters noise; its real value is the cases it blocks (a bad batch that slips past validation, a bugged training run).
5. **The alert never fired — and it should have.** Live error rose by up to about 17% over the champion's holdout error after the change, below the 1.25× threshold. Overall error is a blunt instrument: the promotion-day bias of 0.70 was screaming. Better monitoring watches segments (promotion days, each store) and bias, not just one average. That's your first improvement to make (stretch goal 3).
6. **The adaptive policy has a small cost too:** choosing between two challengers on one holdout week is itself a little noisy, so it was slightly worse before the change (0.2805 vs 0.2797). Fine here; worth knowing.

Your exact numbers will match if you use the same seed and package versions; the conclusions should hold either way.

---

## Milestone 9 — Scheduling it for real

### Why

A pipeline that you run by hand isn't automated. Scheduling needs three things: a **trigger** (every Monday), a **place to run** (a container or CI runner), and **durable state** (the lake and MLflow must survive between runs, because each run starts on a fresh machine).

The simplest robust setup for a portfolio project uses **GitHub Actions** for the trigger and compute, and **S3** for state:

- A `schedule` trigger (cron, in UTC) plus a manual "Run workflow" button for reruns and backfills.
- **OIDC**: the workflow assumes an IAM role in your AWS account with short-lived credentials. No access keys stored in GitHub. The role's trust policy allows only your repository's default branch; its permissions allow only your state bucket.
- `concurrency` so two runs can never race on the registry.
- State synced down from S3 before the run and back up after — even after a failed run (`if: always()`), so the failed run's MLflow record survives.
- The job **fails** (and GitHub emails you) when validation fails or the monitoring alert fires.

### Your turn

1. Create an S3 bucket for state (versioning on, public access blocked) and an IAM role trusted by GitHub's OIDC provider (`token.actions.githubusercontent.com`) for `repo:<you>/retrain-pipeline:ref:refs/heads/main`, with `s3:ListBucket`, `s3:GetObject` and `s3:PutObject` on that bucket only. You've written IAM like this at work; Terraform it if you like.
2. In the GitHub repository settings, add variables `STATE_BUCKET` and `AWS_ROLE_ARN`.
3. Write `.github/workflows/ci.yml` (tests on every push) and `.github/workflows/weekly.yml` (the schedule).
4. Trigger the weekly workflow manually with an as-of date, then check the bucket and the run log.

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
      - run: pytest -q
```

`.github/workflows/weekly.yml`:

```yaml
name: weekly-retrain
on:
  schedule:
    - cron: "17 6 * * 1"          # Mondays 06:17 UTC: after the weekend's sales have landed
  workflow_dispatch:               # plus a manual "Run workflow" button
    inputs:
      as_of:
        description: "As-of date (YYYY-MM-DD); default today"
        required: false

concurrency: weekly-retrain        # never two runs at once: they would race on the registry

permissions:
  id-token: write                  # for OIDC: GitHub assumes an AWS role, no stored keys
  contents: read

jobs:
  retrain:
    runs-on: ubuntu-latest
    env:
      STATE: s3://${{ vars.STATE_BUCKET }}/retrain
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e .
      - uses: aws-actions/configure-aws-credentials@v4
        with:
          role-to-assume: ${{ vars.AWS_ROLE_ARN }}
          aws-region: us-east-1
      - name: Restore state (lake, MLflow database and artifacts, source)
        run: aws s3 sync "$STATE" . --only-show-errors
      - name: Run the pipeline
        run: |
          AS_OF="${{ inputs.as_of }}"
          retrain run --as-of "${AS_OF:-$(date -u +%F)}" | tee report.json
      - name: Save state
        if: always()
        run: aws s3 sync . "$STATE" --exclude "*" --include "data/*" --include "source/*" --only-show-errors
      - name: Fail on data problems or alerts
        run: |
          python - <<'PY'
          import json, sys
          r = json.load(open("report.json"))
          if r["status"] != "ok" or r.get("alert"):
              print("::error::", r.get("problems") or r.get("alert")); sys.exit(1)
          PY
```

`pyproject.toml`:

```toml
[project]
name = "retrain"
version = "0.1.0"
description = "A demand forecaster that retrains weekly and promotes a new model only when it is better"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "pandas>=2.2",
    "pyarrow>=15",
    "scikit-learn>=1.5",
    "mlflow==3.18.*",
    "matplotlib>=3.8",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[project.scripts]
retrain = "retrain.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
```

Notes:

- **Why the odd minute (06:17)?** Scheduled GitHub workflows can be delayed at busy times, and the top of the hour is the busiest. Any minute other than :00 helps.
- **Simulated "today":** the simulated source ends on 31 August 2025, so for this project trigger runs manually with an `as_of` date inside the data. With a real source, the default (today's date) is right.
- **The SQLite-on-S3 shortcut** works because only one run at a time touches it (`concurrency`). It also stores absolute artifact paths, which stay valid because GitHub-hosted runners always check out to the same path. At work, you'd run an **MLflow tracking server** with a real database and S3 artifacts — Amazon SageMaker offers managed MLflow — so several people and jobs can share it.
- **AWS-native alternative:** an Amazon EventBridge Scheduler rule starting an ECS Fargate task (the same container on a schedule), or AWS Step Functions if you want each step visible and retryable separately. Same pipeline code; only the trigger and the state location change.

### Checkpoint

The manual run succeeds, the bucket contains `data/gated/lake/…`, `data/mlflow.db` and `data/artifacts/…`, and a second manual run a week later finds the champion from the first.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `MlflowException: ... untrusted types` when logging | MLflow 3's skops safety check | List the specific types your model uses in `skops_trusted_types` — never "trust everything" |
| `RESOURCE_DOES_NOT_EXIST` for an alias | First run: no champion yet | `get_alias_version` returns `None`; the rule promotes the first model |
| Validation fails every week after one bad batch | The lake has a gap or a duplicate from a manual fix | Inspect the lake files; delete the bad run's file and rerun that week |
| Live error looks great, then terrible | Forecasts joined to the wrong week | Check `monitor` uses `as_of − 7` and joins on date, store and item |
| Workflow can't assume the role | OIDC trust policy `sub` doesn't match | Match `repo:<owner>/<repo>:ref:refs/heads/main` exactly |
| A slow first MLflow call | MLflow sends usage telemetry | `MLFLOW_DISABLE_TELEMETRY=true` (set in `retrain/__init__.py`) |

---

## What "done" looks like

| Area | Done when… |
|---|---|
| No leakage | The source can't return the future; a test proves every lag is ≥ 7 days old |
| Data quality | Bad batches are rejected with readable reasons and never reach the lake |
| Tracking | Every run in MLflow: parameters, metrics, decision, model, validation problems |
| Registry | Versions for every model; `champion` alias drives forecasting; rollback = move the alias |
| Promotion | Margin plus per-store guardrail, tested at the boundaries |
| Monitoring | Live error each week, compared with the promotion-time holdout error, with alerts |
| Evidence | A 30-week replay comparing policies, with a chart and a written conclusion |
| Automation | CI on every push; a scheduled weekly run with OIDC and S3 state |

## Stretch goals

1. **Spark features**: rewrite `build_features` in PySpark with window functions (Course 19) and train with Spark ML (Course 20) — the pipeline structure doesn't change. Check both versions produce the same features with a test.
2. **Recency weighting** instead of window choice: train on two years with sample weights that decay with age (`sample_weight` in `fit`). Compare with the adaptive policy.
3. **Drift-triggered retraining**: instead of every week, retrain only when Capstone 1's PSI check or the live-error alert fires. Replay it: how much compute does it save, and what does it cost in accuracy?
4. **Shadow mode**: forecast with both champion and challenger every week, but only serve the champion's; promote after a challenger has won live for two weeks running. Live wins are better evidence than one holdout week.
5. **Rollback command**: `retrain rollback --to-version N` that moves the alias and records who did it and why.
6. **Serve it**: put the champion behind Capstone 1's API, loading `models:/demand-forecaster-gated@champion` at cold start — the API updates itself whenever the pipeline promotes.
7. **Managed MLflow**: move tracking to Amazon SageMaker's managed MLflow and the lake to S3; run the weekly job as an ECS Fargate task from EventBridge Scheduler, all in Terraform.

---

## Cheat sheet

```bash
pip install -e ".[dev]"
retrain run --as-of 2025-03-10 [--policy gated|adaptive|always|never]
retrain status [--policy gated]
retrain simulate --weeks 30 [--policies never,gated] [--fault-week 2025-04-14]
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
pytest -q
```

```python
mlflow.set_tracking_uri("sqlite:///data/mlflow.db"); mlflow.set_experiment("name")
with mlflow.start_run(run_name="week-2025-03-10"):
    mlflow.log_params({...}); mlflow.log_metrics({...}); mlflow.set_tags({...})
    info = mlflow.sklearn.log_model(model, name="model", registered_model_name="demand-forecaster",
                                    input_example=X.head(3), skops_trusted_types=[...])
client = mlflow.MlflowClient()
client.set_registered_model_alias("demand-forecaster", "champion", info.registered_model_version)
model = mlflow.sklearn.load_model("models:/demand-forecaster@champion")
```

| Question | Where the answer lives |
|---|---|
| Which model made this forecast? | `model_version` column in every forecast file |
| Why wasn't the new model promoted? | `decision` tag on that week's MLflow run |
| What data trained version 17? | `train_start` / `train_end` / `train_rows` parameters on its run |
| Is the live model still good? | `live_rmsle_last_week` metric; alert tag |
| What went wrong with that data delivery? | `validation_problems.txt` artifact on the failed run |

## Glossary

- **MLOps:** practices for running ML in production — automation, versioning, testing, monitoring.
- **As-of date:** the moment a run pretends to be "now"; it may only use data from before it.
- **Data lake (here):** the pipeline's own append-only store of validated history, one Parquet file per run.
- **Data validation:** automated checks on incoming data before it's used.
- **Experiment tracking:** recording each training run's parameters, metrics, tags and artifacts (MLflow).
- **Model registry / version / alias:** a catalog of named models / one trained instance / a movable label such as `champion`.
- **Champion / challenger:** the live model / a newly trained candidate that must beat it to replace it.
- **Promotion rule / margin / guardrail:** the decision logic / required improvement / a check that no segment gets much worse.
- **Holdout error vs. live error:** error on the most recent known week when a model is compared / error on its real forecasts once actuals arrive.
- **Concept drift:** the relationship between inputs and target changes (here, the promotion lift).
- **Replay (backtesting a pipeline):** running the real pipeline week by week over past data to evaluate a policy.
- **Idempotent:** running it twice has the same effect as running it once.
- **OIDC (CI → cloud):** short-lived cloud credentials for a CI job, with no stored secrets.

---

**You've finished the track.** Three capstones, 21 course projects, and the evidence to talk about any of them in an interview: what you built, how you measured it, and what you'd do next.
