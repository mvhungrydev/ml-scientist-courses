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
