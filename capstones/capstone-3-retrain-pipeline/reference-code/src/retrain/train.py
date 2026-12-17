"""Train a challenger model and score models on a holdout week."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from retrain.features import CATEGORICAL, FEATURES, rmsle


def make_model(seed: int = 0) -> Pipeline:
    """A plain scikit-learn pipeline, so MLflow can save and load it natively:
    pick the feature columns → gradient boosting on log1p(sales), predictions converted back to units."""
    select = ColumnTransformer([("features", "passthrough", FEATURES)], verbose_feature_names_out=False)
    select.set_output(transform="pandas")              # keep column names, so categorical features work by name
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                                        l2_regularization=1.0, categorical_features=CATEGORICAL, random_state=seed)
    return Pipeline([("select", select),
                     ("model", TransformedTargetRegressor(regressor=gbm, func=np.log1p, inverse_func=np.expm1))])


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(df), 0, None)


def training_rows(feats: pd.DataFrame, train_end: pd.Timestamp, train_days: int) -> pd.DataFrame:
    start = train_end - pd.Timedelta(days=train_days)
    return feats[(feats["date"] >= start) & (feats["date"] < train_end)].dropna(subset=FEATURES + ["sales"])


def train_challenger(feats: pd.DataFrame, train_end: pd.Timestamp, train_days: int, seed: int = 0):
    rows = training_rows(feats, train_end, train_days)
    return make_model(seed).fit(rows, rows["sales"]), rows


def score(model, holdout: pd.DataFrame) -> dict:
    pred = predict(model, holdout)
    out = {"rmsle": rmsle(holdout["sales"], pred)}
    for store, g in holdout.assign(pred=pred).groupby("store"):
        out[f"rmsle_store_{store}"] = rmsle(g["sales"], g["pred"])
    return out
