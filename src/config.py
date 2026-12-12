"""Central project configuration: paths, target and split settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_FILE = DATA_DIR / "raw" / "sales_data.csv"
PROCESSED_DIR = DATA_DIR / "processed"
CLEAN_DATA_FILE = PROCESSED_DIR / "sales_data_processed.csv"
FEATURES_FILE = PROCESSED_DIR / "features.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
ENCODING_MAP_FILE = PROCESSED_DIR / "encoding_map.json"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Forecasting target (decided by the team)
TARGET = "demand"

# Keys identifying one time series
SERIES_KEYS = ["store_id", "product_id"]

# Chronological split ratios (applied to unique dates, not rows)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15  # test = remainder

RANDOM_STATE = 42
