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
