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
