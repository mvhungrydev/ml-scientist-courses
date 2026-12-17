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
