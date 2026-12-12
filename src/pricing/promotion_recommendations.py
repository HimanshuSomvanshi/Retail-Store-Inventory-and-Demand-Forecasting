"""Promotion and discount recommendations (scope B).

For each store x product row, the demand model is asked "what if": it predicts
demand for every combination of promotion (0/1) and discount level, with all
other features unchanged. Expected profit for each option:

    expected_sales = min(predicted demand, available inventory)
    net_price      = price * (1 - discount)
    profit         = expected_sales * (net_price - unit_cost
                                       - promotion * PROMOTION_COST_SHARE * net_price)

The option with the highest expected profit is recommended if it beats the
currently planned option by at least `min_gain_pct`.

Caveat: the model learned promotion/discount effects from observational,
synthetic data. Results show associations the model has learned, not
proven causal effects. List price changes are deliberately not recommended
(price moves with demand in this data; see README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.business_assumptions import PROMOTION_COST_SHARE, assumptions_for
from src.features.feature_engineering import add_price_features
from src.models.demand_forecasting import predict

DISCOUNT_LEVELS = [0, 5, 10, 15, 20, 25]


def _option_rows(df: pd.DataFrame) -> pd.DataFrame:
    base = df.reset_index(drop=True).assign(row_id=lambda d: np.arange(len(d)))
    opts = pd.MultiIndex.from_product([[0, 1], DISCOUNT_LEVELS], names=["opt_promotion", "opt_discount"]).to_frame(index=False)
    grid = base.merge(opts, how="cross")
    grid["current_promotion"], grid["current_discount"] = grid["promotion"], grid["discount"]
    grid["promotion"], grid["discount"] = grid["opt_promotion"], grid["opt_discount"]
    return add_price_features(grid)


def evaluate_options(model, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted demand and expected profit for every promotion x discount option."""
    grid = _option_rows(df)
    grid["predicted_demand"] = predict(model, grid)
    margin = grid["category"].map(lambda c: assumptions_for(c)["gross_margin"])
    grid["unit_cost"] = grid["price"] * (1 - margin)
    grid["expected_sales"] = np.minimum(grid["predicted_demand"], grid["inventory_level"])
    net_price = grid["price"] * (1 - grid["discount"] / 100)
    grid["unit_profit"] = net_price - grid["unit_cost"] - grid["promotion"] * PROMOTION_COST_SHARE * net_price
    grid["expected_profit"] = grid["expected_sales"] * grid["unit_profit"]
    grid["is_current"] = (grid["promotion"] == grid["current_promotion"]) & (grid["discount"] == grid["current_discount"])
    return grid


def recommend_promotions(model, df: pd.DataFrame, min_gain_pct: float = 2.0) -> pd.DataFrame:
    """Best promotion/discount option per row versus the currently planned one."""
    grid = evaluate_options(model, df)
    best = grid.loc[grid.groupby("row_id")["expected_profit"].idxmax()].set_index("row_id")
    cur = grid[grid["is_current"]].set_index("row_id")
    out = cur[["date", "store_id", "product_id", "category", "price", "inventory_level"]].copy()
    out["current_promotion"], out["current_discount"] = cur["promotion"], cur["discount"]
    out["current_demand"], out["current_profit"] = cur["predicted_demand"], cur["expected_profit"]
    out["best_promotion"], out["best_discount"] = best["promotion"], best["discount"]
    out["best_demand"], out["best_profit"] = best["predicted_demand"], best["expected_profit"]
    out["profit_gain_pct"] = (out["best_profit"] / out["current_profit"].replace(0, np.nan) - 1) * 100
    change = out["profit_gain_pct"] > min_gain_pct
    out["action"] = np.where(change, "change", "keep current plan")
    out.loc[~change, ["best_promotion", "best_discount", "best_demand", "best_profit"]] = (
        out.loc[~change, ["current_promotion", "current_discount", "current_demand", "current_profit"]].to_numpy()
    )
    out.loc[~change, "profit_gain_pct"] = 0.0
    out["inventory_limited"] = out["best_demand"] > out["inventory_level"]
    return out.reset_index(drop=True).round(2)


def promotion_effect_summary(model, df: pd.DataFrame) -> pd.DataFrame:
    """Model-predicted demand lift (%) of each promotion x discount option vs no promotion / no discount, per category."""
    grid = evaluate_options(model, df)
    avg = grid.pivot_table(index="category", columns=["promotion", "discount"], values="predicted_demand", aggfunc="mean")
    return ((avg.div(avg[(0, 0)], axis=0) - 1) * 100).astype(float).round(1)
