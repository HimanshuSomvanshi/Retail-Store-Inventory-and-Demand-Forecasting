"""Backtest of the reorder policy to find good inventory settings.

Policy (daily review, order-up-to):
    lead-time demand mu   = forecast(today) + sum of Prophet forecasts for the next
                            lead_time days            (method="prophet", default)
                          = forecast(today) + lead_time * recent 7-day mean
                                                      (method="rolling", old rule)
    safety_stock          = z(service_level) * sigma_LT
    order-up-to level S   = mu + safety_stock
    each day: if inventory position (on hand + in transit) < S, order S - position;
    the order arrives `lead_time` days later. Unmet demand is lost.

sigma_LT is the standard deviation of the error of mu against the actual
demand over the protection period (lead_time + 1 days). It is measured on the
validation split and the policy is evaluated on the test split, so the
settings are never tuned on the data used to score them.

Daily cost:
    holding  = unit_cost * (holding_rate_year / 365 + spoilage_per_day) per unit left at end of day
    shortage = lost gross margin (price - unit_cost) per unit of unmet demand
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.business_assumptions import assumptions_for

KEYS = ["store_id", "product_id"]
LEVEL_COL = "demand_roll_mean_7"
FUTURE_COL = "prophet_forecast"  # Prophet's forecast for each day (known future inputs)
METHODS = ("prophet", "rolling")


def _pivot(df: pd.DataFrame, col: str) -> np.ndarray:
    return df.pivot_table(index=KEYS, columns="date", values=col).to_numpy()


def lead_time_mu(forecast, level, lead_time: int, future=None):
    """Expected demand over the protection period (today + lead_time days).

    `future` (series x days) holds Prophet's daily forecasts. Day t uses
    future[:, t+1 .. t+lead_time]; days beyond the data fall back to `level`.
    """
    if future is None:
        return forecast + lead_time * level
    n_days = future.shape[1]
    total = forecast.copy()
    for k in range(1, lead_time + 1):
        shifted = np.full(future.shape, np.nan)
        shifted[:, : n_days - k] = future[:, k:]
        total = total + np.where(np.isnan(shifted), level, shifted)
    return total


def _mu(df: pd.DataFrame, lead_time: int, method: str):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    future = _pivot(df, FUTURE_COL) if method == "prophet" else None
    return lead_time_mu(_pivot(df, "forecast"), _pivot(df, LEVEL_COL), lead_time, future)


def _future_sum(demand: np.ndarray, horizon: int) -> np.ndarray:
    """Actual demand summed over days t .. t+horizon-1 (NaN where incomplete)."""
    n_days = demand.shape[1]
    out = np.full(demand.shape, np.nan)
    c = np.concatenate([np.zeros((demand.shape[0], 1)), np.cumsum(demand, axis=1)], axis=1)
    out[:, : n_days - horizon + 1] = c[:, horizon:] - c[:, : n_days - horizon + 1]
    return out


def lead_time_sigma(df: pd.DataFrame, lead_time: int, method: str = "prophet") -> pd.Series:
    """Per-series std of lead-time demand error (compute on the validation split)."""
    df = df.sort_values(KEYS + ["date"])
    idx = df.groupby(KEYS, sort=True).size().index
    mu = _mu(df, lead_time, method)
    err = _future_sum(_pivot(df, "demand"), lead_time + 1) - mu
    return pd.Series(np.nanstd(err, axis=1), index=idx, name="sigma_lt")


def simulate(df: pd.DataFrame, sigma_lt: pd.Series, lead_time: int, service_level: float,
             method: str = "prophet") -> pd.DataFrame:
    """Simulate the policy on `df` (test split); one result row per series.

    `df` needs: date, store_id, product_id, category, price, inventory_level,
    demand, forecast, demand_roll_mean_7 (+ prophet_forecast for method="prophet").
    """
    df = df.sort_values(KEYS + ["date"])
    keys = df.groupby(KEYS, sort=True).agg(
        category=("category", "first"), price=("price", "mean"), start_inventory=("inventory_level", "first")
    )
    demand = _pivot(df, "demand")
    daily_level = _pivot(df, LEVEL_COL)
    mu = _mu(df, lead_time, method)
    n_series, n_days = demand.shape

    a = pd.DataFrame([assumptions_for(c) for c in keys["category"]], index=keys.index)
    price = keys["price"].to_numpy()
    unit_cost = price * (1 - a["gross_margin"].to_numpy())
    margin = price - unit_cost
    hold_cost = unit_cost * (a["holding_rate_year"].to_numpy() / 365 + a["spoilage_per_day"].to_numpy())
    safety = norm.ppf(service_level) * sigma_lt.reindex(keys.index).to_numpy()

    on_hand = keys["start_inventory"].to_numpy().astype(float)
    # Steady-state start: orders for the next `lead_time` days are already in transit
    pipeline = np.repeat(daily_level[:, [0]], lead_time, axis=1)  # [:, k] arrives in k days
    warmup = lead_time + 1  # days excluded from the metrics while the policy settles

    sold, lost, held, holding, shortage, n_orders = (np.zeros(n_series) for _ in range(6))
    cover_days = []
    for t in range(n_days):
        on_hand += pipeline[:, 0]                              # receive today's delivery
        pipeline = np.roll(pipeline, -1, axis=1)
        pipeline[:, -1] = 0
        position = on_hand + pipeline.sum(axis=1)
        order = np.clip(mu[:, t] + safety - position, 0, None)
        pipeline[:, -1] += order                               # arrives on day t + lead_time
        s = np.minimum(on_hand, demand[:, t])                  # serve demand; rest is lost
        on_hand -= s
        if t < warmup:
            continue
        n_orders += order > 0
        sold += s
        lost += demand[:, t] - s
        held += on_hand
        holding += on_hand * hold_cost
        shortage += (demand[:, t] - s) * margin
        # target stock level expressed in days of demand (for the overstock threshold)
        cover_days.append((mu[:, t] + safety) / np.clip(daily_level[:, t], 1e-6, None))

    out = keys[["category"]].copy()
    out["method"], out["lead_time"], out["service_level"] = method, lead_time, service_level
    out["fill_rate"] = sold / (sold + lost)
    out["avg_inventory"] = held / (n_days - warmup)
    out["holding_cost"], out["shortage_cost"] = holding, shortage
    out["total_cost"] = holding + shortage
    out["p95_target_days"] = np.percentile(np.array(cover_days), 95, axis=0)
    return out.reset_index()


def grid_search(val_df: pd.DataFrame, test_df: pd.DataFrame, lead_times, service_levels,
                methods=("prophet",)) -> pd.DataFrame:
    """sigma from validation, simulation on test; aggregated per method / category / lead time / service level."""
    runs = []
    for m in methods:
        for L in lead_times:
            sigma = lead_time_sigma(val_df, L, m)
            runs += [simulate(test_df, sigma, L, sl, m) for sl in service_levels]
    return (
        pd.concat(runs)
        .groupby(["method", "category", "lead_time", "service_level"])
        .agg(fill_rate=("fill_rate", "mean"), avg_inventory=("avg_inventory", "mean"),
             holding_cost=("holding_cost", "sum"), shortage_cost=("shortage_cost", "sum"),
             total_cost=("total_cost", "sum"), p95_target_days=("p95_target_days", "median"))
        .reset_index()
    )


def recommended_settings(grid: pd.DataFrame) -> pd.DataFrame:
    """Lowest-cost service level per category and lead time, plus overstock threshold.

    The overstock threshold is the 95th percentile of the policy's target stock
    level, in days of demand (rounded up). Stock on hand above it is more than
    the policy would aim to hold even on busy days.
    """
    best = grid.loc[grid.groupby(["method", "category", "lead_time"])["total_cost"].idxmin()].copy()
    best["overstock_days"] = np.ceil(best["p95_target_days"]).astype(int)
    return best.round(4).reset_index(drop=True)


def critical_ratio(category: str) -> float:
    """Newsvendor optimal service level Cu / (Cu + Co) per day, theory cross-check."""
    a = assumptions_for(category)
    cu = a["gross_margin"]
    co = (1 - a["gross_margin"]) * (a["holding_rate_year"] / 365 + a["spoilage_per_day"])
    return cu / (cu + co)
