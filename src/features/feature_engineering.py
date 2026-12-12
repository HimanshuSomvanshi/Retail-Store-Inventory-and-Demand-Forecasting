"""Feature engineering for daily store x product demand forecasting.

Leakage rule: columns observed on the same day as the target
(`units_sold`, `units_ordered`, `inventory_level`, and `demand` itself)
are only used through *lagged* versions (shift >= 1 within each series).
Price, discount, promotion, competitor price, weather, season and epidemic
are treated as known/planned for the forecast day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SERIES_KEYS, TARGET

# Same-day columns that must never be model inputs
LEAKY_COLUMNS = ["demand", "units_sold", "units_ordered", "inventory_level"]

DEMAND_LAGS = [1, 7, 14, 28]
OTHER_LAGS = {"units_sold": [1, 7], "units_ordered": [1], "inventory_level": [1]}
ROLLING_WINDOWS = [7, 14, 28]

CATEGORICAL_FEATURES = ["store_id", "product_id", "category", "region", "weather_condition", "season"]
KNOWN_NUMERIC_FEATURES = ["price", "discount", "promotion", "competitor_pricing", "epidemic"]
DATE_FEATURES = [
    "month", "day_of_week", "day_of_month", "day_of_year", "week_of_year", "is_weekend",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
]
PRICE_FEATURES = ["effective_price", "price_competitor_diff", "price_competitor_ratio"]


def lag_feature_names() -> list[str]:
    names = [f"{TARGET}_lag_{k}" for k in DEMAND_LAGS]
    names += [f"{c}_lag_{k}" for c, lags in OTHER_LAGS.items() for k in lags]
    names += [f"{TARGET}_roll_mean_{w}" for w in ROLLING_WINDOWS]
    names += [f"{TARGET}_roll_std_7"]
    return names


NUMERIC_FEATURES = KNOWN_NUMERIC_FEATURES + DATE_FEATURES + PRICE_FEATURES + lag_feature_names()
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["month"] = d.dt.month
    df["day_of_week"] = d.dt.dayofweek
    df["day_of_month"] = d.dt.day
    df["day_of_year"] = d.dt.dayofyear
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["weekday_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["effective_price"] = df["price"] * (1 - df["discount"] / 100)
    df["price_competitor_diff"] = df["price"] - df["competitor_pricing"]
    df["price_competitor_ratio"] = df["price"] / df["competitor_pricing"].replace(0, np.nan)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lags and rolling stats computed per series using past values only."""
    df = df.sort_values(SERIES_KEYS + ["date"]).copy()
    g = df.groupby(SERIES_KEYS, sort=False)
    for k in DEMAND_LAGS:
        df[f"{TARGET}_lag_{k}"] = g[TARGET].shift(k)
    for col, lags in OTHER_LAGS.items():
        for k in lags:
            df[f"{col}_lag_{k}"] = g[col].shift(k)
    past = g[TARGET].shift(1)
    pg = past.groupby([df[k] for k in SERIES_KEYS], sort=False)
    for w in ROLLING_WINDOWS:
        df[f"{TARGET}_roll_mean_{w}"] = pg.transform(lambda s: s.rolling(w, min_periods=w).mean())
    df[f"{TARGET}_roll_std_7"] = pg.transform(lambda s: s.rolling(7, min_periods=7).std())
    return df


def build_features(df: pd.DataFrame, drop_incomplete: bool = True) -> pd.DataFrame:
    """Full feature pipeline. Rows without complete history are dropped."""
    out = add_lag_features(add_price_features(add_date_features(df)))
    if drop_incomplete:
        out = out.dropna(subset=lag_feature_names())
    return out.sort_values(["date"] + SERIES_KEYS).reset_index(drop=True)


def feature_dictionary() -> pd.DataFrame:
    rows = [(f, "known on forecast day") for f in KNOWN_NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    rows += [(f, "calendar") for f in DATE_FEATURES]
    rows += [(f, "price vs competitor / discount") for f in PRICE_FEATURES]
    rows += [(f, "lagged / rolling (past only)") for f in lag_feature_names()]
    rows += [(f, "EXCLUDED: same-day, leaks target") for f in LEAKY_COLUMNS]
    return pd.DataFrame(rows, columns=["feature", "group"])
