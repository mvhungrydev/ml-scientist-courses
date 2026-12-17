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
