# Streamlit Integration Guide

For the teammate building the dashboard. All analytics live in `src/`. The app should call these functions rather than re-implement the logic.

## Setup

```bash
pip install -r requirements.txt
```

The app needs `models/demand_model.joblib` (Prophet + XGBoost blend) and `reports/*.csv`. Both are included in the repo, so no training is needed. Only re-run `python run_pipeline.py` (about 5 min) after changing the data or model code.

## One call for all recommendations

```python
import pandas as pd
import streamlit as st
from src.app_api import load_default_data, run_recommendations, validate_upload

uploaded = st.file_uploader("Upload sales CSV", type="csv")
if uploaded:
    df, errors = validate_upload(pd.read_csv(uploaded))
    for e in errors:
        st.warning(e)
    if df is None:
        st.stop()
else:
    df = load_default_data()

lead_time = st.number_input("Supplier lead time (days)", 1, 14, value=3)
result = run_recommendations(df, lead_time_days=lead_time)
# Optional overrides: run_recommendations(df, lead_time, service_level=0.98, overstock_days=10)
# Optional promotion calendar for the coming days (improves order quantities):
#   future_plan = DataFrame[date, store_id, product_id, promotion, discount, price, ...]
#   run_recommendations(df, lead_time, future_plan=future_plan)
```

`result` contains:

| Key | Content |
|---|---|
| `date` | the day the recommendations are for (latest date in the data) |
| `inventory` | one row per store × product: `risk` (stockout risk / reorder now / overstock risk / ok), `suggested_order_qty`, `inventory_level`, `in_transit`, `expected_lt_demand`, `safety_stock`, `order_up_to`, `days_of_cover`, `service_level`, `overstock_days`, `explanation` |
| `promotions` | one row per store × product: `action` (change / keep current plan), planned vs. best `promotion` and `discount`, predicted demand, `profit_gain_pct`, `inventory_limited`, `explanation` |
| `settings` | recommended service level and overstock threshold per category and lead time |
| `assumptions` | margin, holding cost and spoilage per category |

Show the `explanation` column as the plain-language "decision support" text.

## Precomputed files in `reports/` (for charts)

| File | Use |
|---|---|
| `model_metrics.csv` | model comparison table (MAE, RMSE, MAPE, WAPE) |
| `test_forecasts.csv` / `val_forecasts.csv` | actual vs. forecast charts per store × product |
| `inventory_settings.csv` | recommended settings table |
| `inventory_backtest_grid.csv` | cost and fill rate vs. service level charts |
| `inventory_recommendations.csv` / `promotion_recommendations.csv` | latest-day tables |

## Other useful functions

```python
from src.pricing.price_analysis import promotion_uplift, discount_effect, price_elasticity, competitor_position
from src.pricing.promotion_recommendations import promotion_effect_summary  # (model, df) -> lift % table
from src.business_assumptions import CATEGORY_ASSUMPTIONS, DEFAULT_LEAD_TIME_DAYS
```

Text for the inventory settings page: [inventory_settings.md](inventory_settings.md).

## Notes for the UI

- `run_recommendations` takes about 15 s, mostly Prophet's "what if" predictions. Wrap it in `@st.cache_data` (keyed on the data and lead time) so it doesn't rerun on every widget change.

- Uploaded CSVs need the same 16 columns as `data/raw/sales_data.csv`. Names are matched loosely ("Store ID" = `store_id`). Each store × product needs at least 29 days of history.
- Pricing: show elasticity and price-position charts as **descriptive only**. The app should not suggest list-price changes, because price rises with demand in this data. Promotion and discount suggestions come from `promotions`.
- Label the data as synthetic.
