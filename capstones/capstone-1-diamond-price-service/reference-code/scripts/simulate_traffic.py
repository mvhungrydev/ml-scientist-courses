"""Send realistic requests to the app and capture its logs, with or without drift.

    python scripts/simulate_traffic.py --n 1000 --out logs/normal.jsonl
    python scripts/simulate_traffic.py --n 1000 --shift --out logs/shifted.jsonl
"""
import argparse
import io
import logging
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from pricer.app import app, logger

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000)
parser.add_argument("--shift", action="store_true", help="simulate a business change: mostly large stones")
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_csv("data/diamonds.csv")
df = df[(df[["x", "y", "z"]] > 0).all(axis=1)]
if args.shift:
    df = df[(df["carat"] >= 1.0) & df["cut"].isin(["Premium", "Ideal"])]   # a new luxury product line
sample = df.sample(args.n, random_state=1).drop(columns="price")

buffer = io.StringIO()
capture = logging.StreamHandler(buffer)
capture.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(capture)

client = TestClient(app)
for start in range(0, len(sample), 100):
    rows = sample.iloc[start:start + 100].to_dict(orient="records")
    client.post("/predict/batch", json={"diamonds": rows}).raise_for_status()

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(buffer.getvalue())
print(f"{args.n} requests → {args.out}")
