"""retrain run --as-of DATE | retrain simulate | retrain status"""
import argparse
import json
from pathlib import Path

from retrain.pipeline import Config


def main() -> None:
    p = argparse.ArgumentParser(prog="retrain")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--source", default="source/world.parquet")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pipeline for one week")
    r.add_argument("--as-of", required=True); r.add_argument("--policy", default="gated")
    s = sub.add_parser("simulate", help="replay many weeks under each policy")
    s.add_argument("--start", default="2025-01-06"); s.add_argument("--weeks", type=int, default=30)
    s.add_argument("--fault-week", default="2025-04-14")
    s.add_argument("--policies", default="never,always,gated,adaptive")
    st = sub.add_parser("status"); st.add_argument("--policy", default="gated")
    args = p.parse_args()

    if args.cmd == "run":
        from retrain.pipeline import run_week
        from retrain.world import SalesSource
        cfg = Config(Path(args.data_dir), Path(args.source), args.policy)
        print(json.dumps(run_week(cfg, args.as_of, SalesSource(cfg.source_path)), indent=2, default=str))
    elif args.cmd == "simulate":
        from retrain.simulate import plot, simulate, summarize
        df = simulate(Path(args.data_dir), Path(args.source), args.start, args.weeks, args.fault_week or None,
                      tuple(args.policies.split(",")))
        df.to_csv(Path(args.data_dir) / "simulation.csv", index=False)
        print(summarize(df).to_string())
        plot(df, Path(args.data_dir) / "live_error_by_policy.png")
    elif args.cmd == "status":
        from retrain import registry
        cfg = Config(Path(args.data_dir), Path(args.source), args.policy)
        registry.setup_mlflow(cfg.data_dir, f"weekly-retrain-{cfg.policy}")
        for alias in ("champion", "challenger"):
            v = registry.get_alias_version(cfg.model_name, alias)
            print(f"{alias:>10}: " + (f"version {v.version}, holdout RMSLE {v.tags.get('holdout_rmsle', '-')}" if v else "none"))


if __name__ == "__main__":
    main()
