# Encoding Explanation for `02_preprocessing.ipynb`

This document explains:
- the encoding rule used in preprocessing,
- what each encoded value means,
- how to interpret encoded columns while building KPIs.

## 1. Encoding Rule Used

Implemented in `src/data/preprocessing.py` (`fit_encoders` / `apply_encoders`) and run from `02_preprocessing.ipynb`.

1. Features are built first (`src/features/feature_engineering.py`), then data is split chronologically on **unique dates**: 70% train, 15% validation, 15% test, so a day never appears in two splits.
2. For each categorical column, **only train split categories** define the codes.
3. Categories are **sorted alphabetically**, so codes are stable between runs: first gets `0`, second `1`, and so on.
4. A validation/test category not seen in train gets code `-1`.
5. The mapping is saved to `data/processed/encoding_map.json`.

Note: the models themselves use one-hot encoding inside their sklearn pipeline; the `_enc` columns are for analysis and lightweight models.

## 2. Meaning of Encoded Values

### `store_id_enc`
- `0` = `S001`
- `1` = `S002`
- `2` = `S003`
- `3` = `S004`
- `4` = `S005`

### `product_id_enc`
- `0` = `P0001`
- `1` = `P0002`
- `2` = `P0003`
- `3` = `P0004`
- `4` = `P0005`
- `5` = `P0006`
- `6` = `P0007`
- `7` = `P0008`
- `8` = `P0009`
- `9` = `P0010`
- `10` = `P0011`
- `11` = `P0012`
- `12` = `P0013`
- `13` = `P0014`
- `14` = `P0015`
- `15` = `P0016`
- `16` = `P0017`
- `17` = `P0018`
- `18` = `P0019`
- `19` = `P0020`

### `category_enc`
- `0` = `Clothing`
- `1` = `Electronics`
- `2` = `Furniture`
- `3` = `Groceries`
- `4` = `Toys`

### `region_enc`
- `0` = `East`
- `1` = `North`
- `2` = `South`
- `3` = `West`

### `weather_condition_enc`
- `0` = `Cloudy`
- `1` = `Rainy`
- `2` = `Snowy`
- `3` = `Sunny`

### `season_enc`
- `0` = `Autumn`
- `1` = `Spring`
- `2` = `Summer`
- `3` = `Winter`

## 3. Significance for KPI Interpretation

Important: encoded values are **labels, not magnitudes**.
- Example: `region_enc = 3` does **not** mean region 3 is "higher" than region 1.
- Treat them as category IDs.

Recommended KPI practice:
1. Use original columns (`region`, `category`, `season`, etc.) for dashboard labels.
2. Use encoded columns mainly for model input.
3. If you must report by encoded value, join with this mapping to show human-readable labels.

## 4. Unseen Category Check (Current Data)

Validation/test unseen categories (`-1` code) count:
- `category_enc`: val 0, test 0
- `region_enc`: val 0, test 0
- `season_enc`: val 0, test 0
- `store_id_enc`: val 0, test 0
- `product_id_enc`: val 0, test 0
- `weather_condition_enc`: val 0, test 0

So currently, no unseen categories appeared after chronological split.

## 5. Practical Note

If new stores/products/labels appear in future live data, encoded value may become `-1` unless encoder categories are updated.
