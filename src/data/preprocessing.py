"""Chronological train/validation/test split and leakage-safe encoding."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TRAIN_RATIO, VAL_RATIO


def chronological_split(df: pd.DataFrame, train_ratio: float = TRAIN_RATIO, val_ratio: float = VAL_RATIO):
    """Split on unique dates so one day never lands in two splits."""
    dates = np.sort(df["date"].unique())
    train_end = dates[int(len(dates) * train_ratio) - 1]
    val_end = dates[int(len(dates) * (train_ratio + val_ratio)) - 1]
    train = df[df["date"] <= train_end].copy()
    val = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
    test = df[df["date"] > val_end].copy()
    return train, val, test


def fit_encoders(train: pd.DataFrame, columns: list[str]) -> dict[str, list[str]]:
    """Category order learned from the training split only (sorted for stability)."""
    return {c: sorted(train[c].dropna().astype(str).unique().tolist()) for c in columns}


def apply_encoders(df: pd.DataFrame, encoders: dict[str, list[str]]) -> pd.DataFrame:
    """Add `<col>_enc` integer codes; unseen categories become -1."""
    df = df.copy()
    for col, cats in encoders.items():
        df[f"{col}_enc"] = df[col].astype(str).astype(pd.CategoricalDtype(cats)).cat.codes
    return df


def save_encoders(encoders: dict[str, list[str]], path: str | Path) -> None:
    mapping = {c: {i: v for i, v in enumerate(cats)} for c, cats in encoders.items()}
    Path(path).write_text(json.dumps(mapping, indent=2))


def split_summary(train, val, test) -> pd.DataFrame:
    total = len(train) + len(val) + len(test)
    return pd.DataFrame(
        [
            (name, len(d), round(len(d) / total * 100, 2), d["date"].min().date(), d["date"].max().date())
            for name, d in [("train", train), ("validation", val), ("test", test)]
        ],
        columns=["split", "rows", "pct", "start", "end"],
    )
