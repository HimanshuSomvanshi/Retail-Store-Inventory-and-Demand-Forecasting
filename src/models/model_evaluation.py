"""Forecast accuracy metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    """Mean absolute percentage error in %, ignoring zero actuals."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


def wape(y, p):
    """Weighted APE in %: sum|err| / sum|actual|. Robust to small actuals."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / np.abs(y).sum() * 100)


def evaluate(y, p, name: str = "") -> dict:
    return {"model": name, "MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE_%": mape(y, p), "WAPE_%": wape(y, p)}


def compare(y, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = [evaluate(y, p, n) for n, p in predictions.items()]
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True).round(3)
