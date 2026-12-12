"""Inventory risk flags and reorder suggestions from demand forecasts.

Same policy as the backtest in `inventory_simulation.py`:
    mu            = forecast(today) + future_lt_demand
                    future_lt_demand = Prophet forecasts for the next lead_time days
                    (fallback if missing: lead_time * recent 7-day mean demand)
    safety_stock  = z(service_level) * sigma_LT
    order_up_to   = mu + safety_stock

Inventory position = on hand + orders in transit (orders of the last
lead_time - 1 days, see `in_transit`).

Risk per store x product:
    stockout risk  : position < mu (expected demand before a new order can arrive)
    reorder now    : mu <= position < order_up_to
    overstock risk : days of cover > overstock threshold
    ok             : otherwise

Service level and overstock threshold come from the backtest
(`reports/inventory_settings.csv`) per category and lead time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.business_assumptions import DEFAULT_LEAD_TIME_DAYS
from src.config import REPORTS_DIR

SETTINGS_FILE = REPORTS_DIR / "inventory_settings.csv"
FALLBACK_SERVICE_LEVEL = 0.95
FALLBACK_OVERSTOCK_DAYS = 14


def load_settings(path: str | Path = SETTINGS_FILE) -> pd.DataFrame | None:
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def settings_for(settings: pd.DataFrame | None, lead_time: int) -> pd.DataFrame | None:
    """Per-category recommended settings for the lead time closest to `lead_time`."""
    if settings is None or settings.empty:
        return None
    if "method" in settings.columns:
        settings = settings[settings["method"] == "prophet"]
    nearest = settings["lead_time"].iloc[(settings["lead_time"] - lead_time).abs().argsort()].iloc[0]
    return settings[settings["lead_time"] == nearest][["category", "service_level", "overstock_days"]]


def reorder_table(
    df: pd.DataFrame,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    settings: pd.DataFrame | None = None,
    service_level: float | None = None,
    overstock_days: int | None = None,
) -> pd.DataFrame:
    """One row per store x product with risk flag and suggested order quantity.

    `df` needs: category, inventory_level, forecast, demand_roll_mean_7, sigma_lt;
    optional `in_transit` (units ordered but not yet received, default 0) and
    `future_lt_demand` (forecast demand for the next lead_time days).
    Explicit `service_level` / `overstock_days` override the backtested settings.
    """
    out = df.copy()
    per_cat = settings_for(settings, lead_time_days)
    if per_cat is not None:
        out = out.drop(columns=["service_level", "overstock_days"], errors="ignore").merge(per_cat, on="category", how="left")
    else:
        out["service_level"], out["overstock_days"] = np.nan, np.nan
    out["service_level"] = out["service_level"].fillna(FALLBACK_SERVICE_LEVEL)
    out["overstock_days"] = out["overstock_days"].fillna(FALLBACK_OVERSTOCK_DAYS)
    if service_level is not None:
        out["service_level"] = service_level
    if overstock_days is not None:
        out["overstock_days"] = overstock_days

    out["lead_time_days"] = lead_time_days
    if "in_transit" not in out.columns:
        out["in_transit"] = 0.0
    out["inventory_position"] = out["inventory_level"] + out["in_transit"]
    fallback = lead_time_days * out["demand_roll_mean_7"]
    future = out["future_lt_demand"].fillna(fallback) if "future_lt_demand" in out.columns else fallback
    out["expected_lt_demand"] = out["forecast"] + future
    out["safety_stock"] = norm.ppf(out["service_level"]) * out["sigma_lt"]
    out["order_up_to"] = out["expected_lt_demand"] + out["safety_stock"]
    out["days_of_cover"] = out["inventory_level"] / out["demand_roll_mean_7"].clip(lower=1e-6)
    out["risk"] = np.select(
        [
            out["inventory_position"] < out["expected_lt_demand"],
            out["inventory_position"] < out["order_up_to"],
            out["days_of_cover"] > out["overstock_days"],
        ],
        ["stockout risk", "reorder now", "overstock risk"],
        "ok",
    )
    out["suggested_order_qty"] = np.ceil((out["order_up_to"] - out["inventory_position"]).clip(lower=0)).astype(int)
    out.loc[out["risk"] == "overstock risk", "suggested_order_qty"] = 0
    num = out.select_dtypes("number").columns.difference(["service_level"])
    out[num] = out[num].round(2)
    return out


def in_transit(df_clean: pd.DataFrame, as_of, lead_time_days: int) -> pd.DataFrame:
    """Units ordered in the last `lead_time_days - 1` days before `as_of` (not yet delivered)."""
    as_of = pd.Timestamp(as_of)
    start = as_of - pd.Timedelta(days=lead_time_days - 1)
    recent = df_clean[(df_clean["date"] >= start) & (df_clean["date"] < as_of)]
    return recent.groupby(["store_id", "product_id"], as_index=False)["units_ordered"].sum().rename(
        columns={"units_ordered": "in_transit"})
