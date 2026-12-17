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
