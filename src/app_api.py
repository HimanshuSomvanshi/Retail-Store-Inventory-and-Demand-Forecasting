"""High-level functions for the Streamlit dashboard.

    from src.app_api import load_default_data, run_recommendations

    df = load_default_data()                       # or: df, errors = validate_upload(pd.read_csv(file))
    result = run_recommendations(df, lead_time_days=3)
    result["inventory"]   # risk, order qty, explanation per store x product
    result["promotions"]  # best promotion / discount, explanation
    result["settings"]    # recommended service levels & overstock thresholds

Everything is computed for the latest date in the data (= "today"):
the forecast is for that day using only information available before it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.business_assumptions import CATEGORY_ASSUMPTIONS, DEFAULT_LEAD_TIME_DAYS
from src.config import MODELS_DIR, REPORTS_DIR
from src.data.ingestion import load_clean, validate_upload  # noqa: F401  (re-exported for the app)
from src.features.feature_engineering import build_features
from src.models.demand_forecasting import load_model, predict
from src.pricing.promotion_recommendations import recommend_promotions
from src.recommendations.explanations import add_explanations
from src.recommendations.inventory_recommendations import in_transit, load_settings, reorder_table

MODEL_FILE = MODELS_DIR / "demand_model.joblib"  # blended Prophet + XGBoost
SIGMA_FILE = REPORTS_DIR / "lead_time_sigma.csv"


def load_default_data() -> pd.DataFrame:
    return load_clean()


def future_lead_time_demand(model, latest: pd.DataFrame, lead_time: int, future_plan: pd.DataFrame | None = None) -> pd.Series:
    """Prophet's forecast summed over the next `lead_time` days, per row of `latest`.

    Future promotion / discount / price / weather come from `future_plan`
    (columns: date, store_id, product_id + Prophet regressors) when given;
    otherwise today's values are assumed to continue. NaN if no Prophet model.
    """
    from src.models.prophet_model import predict_prophet

    prophet_models = getattr(model, "prophet_models", None)
    if not prophet_models:
        return pd.Series(np.nan, index=latest.index)
    keys = ["store_id", "product_id"]
    rows = []
    for k in range(1, lead_time + 1):
        day = latest.assign(date=latest["date"] + pd.Timedelta(days=k), row=latest.index)
        if future_plan is not None:
            plan = future_plan.drop_duplicates(keys + ["date"]).set_index(keys + ["date"])
            day = day.set_index(keys + ["date"])
            day.update(plan)
            day = day.reset_index()
        rows.append(day)
    future = pd.concat(rows, ignore_index=True)
    future["yhat"] = predict_prophet(prophet_models, future)
    return future.groupby("row")["yhat"].sum(min_count=1).reindex(latest.index)


def _sigma_lt(latest: pd.DataFrame, lead_time: int) -> pd.Series:
    """Lead-time error std from the backtest; fallback for unknown series."""
    fallback = latest["demand_roll_std_7"] * np.sqrt(lead_time + 1) * 1.5
    if not SIGMA_FILE.exists():
        return fallback
    s = pd.read_csv(SIGMA_FILE)
    s = s.iloc[(s["lead_time"] - lead_time).abs().argsort()]
    s = s[s["lead_time"] == s["lead_time"].iloc[0]]
    merged = latest[["store_id", "product_id"]].merge(s, on=["store_id", "product_id"], how="left")
    return merged["sigma_lt"].fillna(fallback.reset_index(drop=True)).to_numpy()


def latest_forecast(df_clean: pd.DataFrame, model=None) -> pd.DataFrame:
    """Feature rows for the latest date with the model forecast attached."""
    model = model or load_model(MODEL_FILE)
    feats = build_features(df_clean)
    latest = feats[feats["date"] == feats["date"].max()].reset_index(drop=True)
    latest["forecast"] = predict(model, latest)
    return latest


def run_recommendations(df_clean: pd.DataFrame, lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
                        service_level: float | None = None, overstock_days: int | None = None,
                        future_plan: pd.DataFrame | None = None) -> dict:
    """`future_plan` (optional): planned promotion/discount/price per store, product
    and date for the coming days. Without it, today's plan is assumed to continue."""
    model = load_model(MODEL_FILE)
    latest = latest_forecast(df_clean, model)
    latest["future_lt_demand"] = future_lead_time_demand(model, latest, lead_time_days, future_plan).to_numpy()
    latest["sigma_lt"] = _sigma_lt(latest, lead_time_days)
    latest = latest.merge(in_transit(df_clean, latest["date"].max(), lead_time_days), on=["store_id", "product_id"], how="left")
    latest["in_transit"] = latest["in_transit"].fillna(0)
    settings = load_settings()
    inv = reorder_table(latest, lead_time_days, settings, service_level, overstock_days)
    promo = recommend_promotions(model, latest)
    inv, promo = add_explanations(inv, promo)
    return {
        "date": latest["date"].max(),
        "inventory": inv,
        "promotions": promo,
        "settings": settings,
        "assumptions": pd.DataFrame(CATEGORY_ASSUMPTIONS).T,
    }
