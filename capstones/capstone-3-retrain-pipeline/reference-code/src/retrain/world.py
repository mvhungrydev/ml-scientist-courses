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
