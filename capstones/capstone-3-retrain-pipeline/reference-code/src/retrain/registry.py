"""MLflow tracking and the model registry: every model version is kept; aliases say which is live."""
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


# MLflow saves scikit-learn models with skops, which refuses types it can't prove safe to load.
# We train these models ourselves, so we trust exactly the types our pipeline uses — and no others.
TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]


def setup_mlflow(data_dir: Path, experiment: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(data_dir / 'mlflow.db').resolve()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(data_dir / "artifacts").resolve().as_uri())
    mlflow.set_experiment(experiment)


def get_alias_version(model_name: str, alias: str):
    try:
        return MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None                                   # no model has this alias yet


_cache = {}


def load_version(model_name: str, version: str):
    key = (mlflow.get_tracking_uri(), model_name, version)
    if key not in _cache:
        _cache[key] = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")
    return _cache[key]


def set_alias(model_name: str, alias: str, version: str) -> None:
    MlflowClient().set_registered_model_alias(model_name, alias, version)


def decide_promotion(challenger: dict, champion: dict | None, margin: float, store_tolerance: float) -> tuple[bool, str]:
    """The promotion rule. Promote only if the challenger is clearly better overall AND no store
    gets much worse — an average can hide a store that the new model handles badly."""
    if champion is None:
        return True, "no champion yet"
    if challenger["rmsle"] > champion["rmsle"] * (1 - margin):
        return False, f"not better by {margin:.0%} ({challenger['rmsle']:.4f} vs {champion['rmsle']:.4f})"
    worse = [k for k in challenger if k.startswith("rmsle_store_")
             and challenger[k] > champion.get(k, float("inf")) * (1 + store_tolerance)]
    if worse:
        return False, f"better overall but worse for {', '.join(worse)}"
    return True, f"better: {challenger['rmsle']:.4f} vs {champion['rmsle']:.4f}"
