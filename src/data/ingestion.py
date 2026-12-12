"""Loading, cleaning and validating the raw retail dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CLEAN_DATA_FILE, RAW_DATA_FILE

STRING_COLUMNS = ["store_id", "product_id", "category", "region", "weather_condition", "season"]
BINARY_COLUMNS = ["promotion", "epidemic"]
NON_NEGATIVE_COLUMNS = ["inventory_level", "units_sold", "units_ordered", "discount", "demand"]
POSITIVE_COLUMNS = ["price", "competitor_pricing"]
BUSINESS_KEY = ["date", "store_id", "product_id"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, snake_case column names; rename `seasonality` to `season`."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df.rename(columns={"seasonality": "season"})


def cast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates and set string dtypes for categorical columns."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    for col in STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    return df


def load_raw(path: str | Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Read the raw CSV exactly as delivered."""
    return pd.read_csv(path, encoding="ISO-8859-1", skipinitialspace=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize names and dtypes, drop exact duplicates, sort by key."""
    df = cast_dtypes(normalize_columns(df))
    df = df.drop_duplicates().sort_values(BUSINESS_KEY).reset_index(drop=True)
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of data-quality checks (check, failed_records)."""
    checks = {
        "invalid_or_missing_date": df["date"].isna().sum(),
        "missing_values_any_column": df.isna().any(axis=1).sum(),
        "duplicate_business_key": df.duplicated(BUSINESS_KEY).sum(),
    }
    for col in NON_NEGATIVE_COLUMNS:
        checks[f"{col}_negative"] = (df[col] < 0).sum()
    for col in POSITIVE_COLUMNS:
        checks[f"{col}_not_positive"] = (df[col] <= 0).sum()
    for col in BINARY_COLUMNS:
        checks[f"{col}_not_binary"] = (~df[col].isin([0, 1])).sum()
    return pd.DataFrame({"check": checks.keys(), "failed_records": checks.values()})


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Load the cleaned dataset; falls back to cleaning the raw file."""
    path = Path(path) if path else CLEAN_DATA_FILE
    if path.exists():
        return cast_dtypes(pd.read_csv(path))
    return clean(load_raw())


def save_clean(df: pd.DataFrame, path: str | Path = CLEAN_DATA_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return path


# ------------------------------------------------------------ user uploads
REQUIRED_COLUMNS = [
    "date", "store_id", "product_id", "category", "region", "inventory_level", "units_sold",
    "units_ordered", "price", "discount", "weather_condition", "promotion", "competitor_pricing",
    "season", "epidemic", "demand",
]
MIN_HISTORY_DAYS = 29  # longest lag (28) + 1 day to forecast


def validate_upload(df_raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Check a user-uploaded CSV. Returns (cleaned df or None, list of error messages).

    Column names are matched after normalization, so "Store ID" and "store_id"
    both work. Errors are written for business users.
    """
    errors: list[str] = []
    df = normalize_columns(df_raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Missing columns: {', '.join(missing)}"]
    try:
        df = clean(df)
    except Exception as exc:  # unparseable values
        return None, [f"Could not read the data: {exc}"]
    report = validate(df)
    for _, r in report[report["failed_records"] > 0].iterrows():
        errors.append(f"{r['failed_records']} rows fail check '{r['check']}'")
    days = df.groupby(["store_id", "product_id"])["date"].nunique()
    short = days[days < MIN_HISTORY_DAYS]
    if len(short) == len(days):
        errors.append(f"Every store/product needs at least {MIN_HISTORY_DAYS} days of history to forecast.")
    elif len(short):
        errors.append(f"{len(short)} store/product series have fewer than {MIN_HISTORY_DAYS} days and will be skipped.")
    fatal = df["date"].isna().any() or len(short) == len(days)
    return (None if fatal else df), errors
