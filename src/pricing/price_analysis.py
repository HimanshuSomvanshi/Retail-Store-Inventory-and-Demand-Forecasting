"""Price intelligence: discount/promotion effects and price elasticity.

Elasticity is estimated with a log-log regression per group:
    log(demand) = a + e * log(effective_price) + controls
`e` is the (observational) price elasticity. On observational data it is an
association, not a proven causal effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CONTROLS = ["promotion", "epidemic"]


def discount_effect(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("discount")
        .agg(avg_demand=("demand", "mean"), avg_units_sold=("units_sold", "mean"), records=("demand", "size"))
        .round(2).reset_index()
    )


def promotion_uplift(df: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    t = df.pivot_table(index=by, columns="promotion", values="demand", aggfunc="mean")
    t.columns = ["no_promo", "promo"]
    t["uplift_%"] = (t["promo"] / t["no_promo"] - 1) * 100
    return t.round(2).reset_index()


def price_elasticity(df: pd.DataFrame, by: str = "category", min_rows: int = 200) -> pd.DataFrame:
    """Log-log elasticity of demand w.r.t. effective price, per group."""
    data = df[(df["demand"] > 0) & (df["price"] > 0)].copy()
    data["eff_price"] = data["price"] * (1 - data["discount"] / 100)
    rows = []
    for key, g in data.groupby(by):
        if len(g) < min_rows:
            continue
        X = np.column_stack([np.log(g["eff_price"])] + [g[c] for c in CONTROLS])
        reg = LinearRegression().fit(X, np.log(g["demand"]))
        rows.append({by: key, "elasticity": reg.coef_[0], "r2": reg.score(X, np.log(g["demand"])), "rows": len(g)})
    out = pd.DataFrame(rows)
    out["interpretation"] = np.select(
        [out["elasticity"] < -1, out["elasticity"] < 0], ["elastic", "inelastic"], "no negative price response"
    )
    return out.round(3)


def competitor_position(df: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    d = df.assign(ratio=df["price"] / df["competitor_pricing"])
    d["position"] = pd.cut(d["ratio"], [0, 0.95, 1.05, np.inf], labels=["cheaper", "parity", "more expensive"])
    return d.pivot_table(index=by, columns="position", values="demand", aggfunc="mean", observed=False).round(2)
