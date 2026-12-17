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
