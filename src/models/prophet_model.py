"""Prophet models: one per store x product series.

Prophet models trend + weekly seasonality and takes the features that are
known on the forecast day as extra regressors. It does not use lagged demand,
so it forecasts the whole horizon in one go (multi-step), while XGBoost
forecasts one day ahead using recent demand. Fitting one model per series
lets every product have its own promotion / discount / weather response.

Yearly seasonality is off by default: with < 2 years of history it scored
worse on the validation split (see notebook 03).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import SERIES_KEYS, TARGET

REGRESSORS = ["promotion", "discount", "price", "competitor_pricing", "epidemic",
              "weather_Rainy", "weather_Snowy", "weather_Sunny"]
DEFAULT_PARAMS = dict(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False)

for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).setLevel(logging.ERROR)


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={"date": "ds"}).copy()
    if TARGET in out.columns:
        out["y"] = out[TARGET]
    for w in ["Rainy", "Snowy", "Sunny"]:
        out[f"weather_{w}"] = (out["weather_condition"] == w).astype(int)
    return out


def fit_series(train: pd.DataFrame, **params):
    from prophet import Prophet

    m = Prophet(**{**DEFAULT_PARAMS, **params})
    for r in REGRESSORS:
        m.add_regressor(r)
    m.fit(_prepare(train)[["ds", "y"] + REGRESSORS])
    return m


def fit_prophet_models(train: pd.DataFrame, **params) -> dict:
    """{(store_id, product_id): fitted Prophet} for every series in `train`."""
    return {key: fit_series(g.sort_values("date"), **params) for key, g in train.groupby(SERIES_KEYS)}


def predict_prophet(models: dict, df: pd.DataFrame) -> np.ndarray:
    """Forecasts aligned with the row order of `df`; NaN for series without a model."""
    pred = pd.Series(np.nan, index=df.index)
    for key, g in df.groupby(SERIES_KEYS):
        if key in models:
            yhat = models[key].predict(_prepare(g)[["ds"] + REGRESSORS])["yhat"].to_numpy()
            pred.loc[g.index] = np.clip(yhat, 0, None)
    return pred.to_numpy()


def prophet_predictions(train: pd.DataFrame, test: pd.DataFrame, **params) -> np.ndarray:
    return predict_prophet(fit_prophet_models(train, **params), test)
