"""Plain-language explanations of the recommendations (rule-based decision support).

Each function returns one short paragraph per store x product that the
Streamlit app can show next to the numbers.
"""
from __future__ import annotations

import pandas as pd


def explain_inventory(row: pd.Series) -> str:
    base = (
        f"{row['store_id']}/{row['product_id']} ({row['category']}): {row['inventory_level']:.0f} units on hand "
        f"and {row['in_transit']:.0f} in transit, "
        f"about {row['days_of_cover']:.1f} days of cover. Expected demand over the {row['lead_time_days']}-day lead time "
        f"plus one day: {row['expected_lt_demand']:.0f} units."
    )
    if row["risk"] == "stockout risk":
        return (f"{base} Stock will likely run out before a new delivery can arrive. "
                f"Order {row['suggested_order_qty']} units now (includes {row['safety_stock']:.0f} units of safety stock "
                f"for a {row['service_level']:.1%} service level).")
    if row["risk"] == "reorder now":
        return (f"{base} Stock covers the lead time but is below the target of {row['order_up_to']:.0f} units. "
                f"Order {row['suggested_order_qty']} units to keep a {row['service_level']:.1%} service level.")
    if row["risk"] == "overstock risk":
        return (f"{base} This is more than the {row['overstock_days']:.0f}-day limit for this category. "
                "Pause replenishment, and consider a promotion or moving stock to another store.")
    return f"{base} Stock is within the target range. No action needed."


def explain_promotion(row: pd.Series) -> str:
    name = f"{row['store_id']}/{row['product_id']} ({row['category']})"
    if row["action"] != "change":
        return f"{name}: the planned promotion/discount is already the most profitable option tested. Keep the plan."
    def option(promo, disc):
        p = "promotion" if promo == 1 else "no promotion"
        d = f"{disc:.0f}% discount" if disc > 0 else "no discount"
        return f"{p}, {d}"

    text = (
        f"{name}: switch to {option(row['best_promotion'], row['best_discount'])} "
        f"(planned: {option(row['current_promotion'], row['current_discount'])}). "
        f"Predicted demand changes from {row['current_demand']:.0f} to {row['best_demand']:.0f} units, "
        f"and expected profit rises by {row['profit_gain_pct']:.1f}%."
    )
    if row.get("inventory_limited", False):
        text += " Note: demand would exceed stock on hand, so replenish first."
    return text


def add_explanations(inventory: pd.DataFrame | None = None, promotions: pd.DataFrame | None = None):
    """Return copies of the tables with an `explanation` column."""
    res = []
    for df, fn in ((inventory, explain_inventory), (promotions, explain_promotion)):
        res.append(None if df is None else df.assign(explanation=df.apply(fn, axis=1)))
    return tuple(res)
