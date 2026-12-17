"""Self-retraining demand forecasting pipeline."""
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")     # no usage pings from scheduled jobs
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
