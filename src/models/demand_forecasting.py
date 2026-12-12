"""Demand forecasting models: baselines, linear model and XGBoost."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import RANDOM_STATE, TARGET
from src.features.feature_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# ---------------------------------------------------------------- baselines


def naive_forecast(df: pd.DataFrame) -> np.ndarray:
    """Tomorrow = today (last observed demand)."""
    return df[f"{TARGET}_lag_1"].to_numpy()


def seasonal_naive_forecast(df: pd.DataFrame) -> np.ndarray:
    """Same weekday last week."""
    return df[f"{TARGET}_lag_7"].to_numpy()


def moving_average_forecast(df: pd.DataFrame, window: int = 28) -> np.ndarray:
    return df[f"{TARGET}_roll_mean_{window}"].to_numpy()


def baseline_predictions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "naive (lag 1)": naive_forecast(df),
        "seasonal naive (lag 7)": seasonal_naive_forecast(df),
        "moving average (28d)": moving_average_forecast(df, 28),
    }


# ---------------------------------------------------------------- ML models


def _preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_linear_model(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("prep", _preprocessor(scale=True)), ("model", Ridge(alpha=alpha))])


def build_xgb_model(**params) -> Pipeline:
    defaults = dict(
        n_estimators=5000, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
        objective="reg:squarederror", early_stopping_rounds=100,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    defaults.update(params)
    return Pipeline([("prep", _preprocessor(scale=False)), ("model", XGBRegressor(**defaults))])


def fit_linear(train: pd.DataFrame, alpha: float = 1.0) -> Pipeline:
    model = build_linear_model(alpha)
    model.fit(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train[TARGET])
    return model


def fit_xgb(train: pd.DataFrame, val: pd.DataFrame, **params) -> Pipeline:
    """Fit XGBoost with early stopping on the validation split."""
    model = build_xgb_model(**params)
    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    prep = model.named_steps["prep"].fit(train[cols])
    model.named_steps["model"].fit(
        prep.transform(train[cols]), train[TARGET],
        eval_set=[(prep.transform(val[cols]), val[TARGET])], verbose=False,
    )
    return model


def predict(model, df: pd.DataFrame) -> np.ndarray:
    """Predict demand; works for sklearn pipelines and the BlendedForecaster."""
    if hasattr(model, "predict_frame"):
        return np.clip(model.predict_frame(df), 0, None)
    pred = model.predict(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    return np.clip(pred, 0, None)


def feature_importance(model: Pipeline, top: int = 20) -> pd.DataFrame:
    names = model.named_steps["prep"].get_feature_names_out()
    est = model.named_steps["model"]
    values = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_)
    return (
        pd.DataFrame({"feature": names, "importance": values})
        .sort_values("importance", ascending=False).head(top).reset_index(drop=True)
    )


def refit_xgb(train_val: pd.DataFrame, n_estimators: int, **params) -> Pipeline:
    """Refit XGBoost on train + validation with a fixed number of trees (no early stopping)."""
    model = build_xgb_model(n_estimators=n_estimators, early_stopping_rounds=None, **params)
    model.fit(train_val[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train_val[TARGET])
    return model


def save_model(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str | Path):
    return joblib.load(path)
