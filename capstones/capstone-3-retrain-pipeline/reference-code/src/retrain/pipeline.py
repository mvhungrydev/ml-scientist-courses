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
