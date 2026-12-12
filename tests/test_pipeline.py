import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import clean, validate
from src.data.preprocessing import apply_encoders, chronological_split, fit_encoders
from src.features.feature_engineering import LEAKY_COLUMNS, MODEL_FEATURES, build_features
from src.models.model_evaluation import mae, mape, rmse
from src.recommendations.inventory_recommendations import reorder_table


@pytest.fixture
def raw():
    dates = pd.date_range("2023-01-01", periods=60).strftime("%Y-%m-%d")
    rows = []
    for store in ["S001", "S002"]:
        for i, d in enumerate(dates):
            rows.append({
                "Date": d, "Store ID": store, "Product ID": "P0001", "Category": "Toys", "Region": "North",
                "Inventory Level": 100 + i, "Units Sold": 50 + i, "Units Ordered": 60, "Price": 10.0,
                "Discount": 10, "Weather Condition": "Sunny", "Promotion": i % 2, "Competitor Pricing": 11.0,
                "Seasonality": "Winter", "Epidemic": 0, "Demand": 55 + i,
            })
    return pd.DataFrame(rows)


def test_clean_and_validate(raw):
    df = clean(raw)
    assert "season" in df.columns and "store_id" in df.columns
    assert validate(df)["failed_records"].sum() == 0


def test_no_leaky_features():
    assert not set(LEAKY_COLUMNS) & set(MODEL_FEATURES)


def test_lags_use_only_past(raw):
    f = build_features(clean(raw))
    s = f[f.store_id == "S001"].sort_values("date")
    # demand = 55 + i, so lag_1 must be exactly demand - 1 within a series
    assert (s["demand"] - s["demand_lag_1"]).eq(1).all()
    assert np.allclose(s["demand"] - s["demand_roll_mean_7"], 4)  # mean of previous 7 values


def test_split_is_chronological_and_disjoint(raw):
    f = build_features(clean(raw))
    tr, va, te = chronological_split(f)
    assert tr.date.max() < va.date.min() <= va.date.max() < te.date.min()
    assert len(tr) + len(va) + len(te) == len(f)


def test_unseen_category_encoded_minus_one():
    enc = fit_encoders(pd.DataFrame({"c": ["a", "b"]}), ["c"])
    out = apply_encoders(pd.DataFrame({"c": ["b", "z"]}), enc)
    assert out["c_enc"].tolist() == [1, -1]


def test_metrics():
    y, p = np.array([10, 20, 0]), np.array([12, 18, 1])
    assert mae(y, p) == pytest.approx(5 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(9 / 3))
    assert mape(y, p) == pytest.approx(15.0)  # zero actual ignored


def test_reorder_flags():
    df = pd.DataFrame({"category": ["Toys"] * 4, "inventory_level": [50, 450, 1000, 300],
                       "forecast": [100.0] * 4, "demand_roll_mean_7": [100.0] * 4, "sigma_lt": [20.0] * 4})
    out = reorder_table(df, lead_time_days=3, service_level=0.95, overstock_days=8)
    # expected LT demand = 400, order-up-to = 400 + 1.645*20 = 432.9
    assert out["risk"].tolist() == ["stockout risk", "ok", "overstock risk", "stockout risk"]
    assert out.loc[0, "suggested_order_qty"] == 383 and out.loc[2, "suggested_order_qty"] == 0


# ------------------------------------------------------------ scope B modules
from src.data.ingestion import validate_upload
from src.recommendations.explanations import add_explanations
from src.recommendations.inventory_simulation import lead_time_sigma, simulate


def _series_frame(days=40, demand=100.0, inventory=500.0):
    dates = pd.date_range("2024-01-01", periods=days)
    return pd.DataFrame({
        "date": dates, "store_id": "S001", "product_id": "P0001", "category": "Toys", "price": 20.0,
        "inventory_level": inventory, "demand": demand, "forecast": demand, "demand_roll_mean_7": demand,
        "prophet_forecast": demand,
    })


def test_simulation_perfect_forecast_has_full_fill_rate():
    df = _series_frame()
    sigma = lead_time_sigma(df, 3)
    assert sigma.iloc[0] == pytest.approx(0)
    res = simulate(df, sigma, lead_time=3, service_level=0.95)
    assert res.loc[0, "fill_rate"] == pytest.approx(1.0)


def test_higher_service_level_never_lowers_fill_rate():
    rng = np.random.default_rng(0)
    df = _series_frame(days=120)
    df["demand"] = rng.poisson(100, len(df)).astype(float)
    sigma = lead_time_sigma(df, 3)
    low, high = (simulate(df, sigma, 3, sl).loc[0, "fill_rate"] for sl in (0.8, 0.99))
    assert high >= low


def test_in_transit_counts_toward_position():
    base = pd.DataFrame({"store_id": ["S001"], "product_id": ["P0001"], "category": ["Toys"], "inventory_level": [100], "forecast": [100.0],
                         "demand_roll_mean_7": [100.0], "sigma_lt": [10.0]})
    no_pipe = reorder_table(base, lead_time_days=3)
    with_pipe = reorder_table(base.assign(in_transit=300), lead_time_days=3)
    assert no_pipe.loc[0, "risk"] == "stockout risk"
    assert with_pipe.loc[0, "suggested_order_qty"] < no_pipe.loc[0, "suggested_order_qty"]
    inv, _ = add_explanations(no_pipe, None)
    assert "Order" in inv.loc[0, "explanation"]


def test_validate_upload_reports_missing_columns(raw):
    df, errors = validate_upload(raw.drop(columns=["Demand"]))
    assert df is None and "demand" in errors[0]
    df, errors = validate_upload(raw)
    assert df is not None and errors == []


def test_blended_forecaster_weights_and_fallback(raw):
    from src.models.ensemble import BlendedForecaster
    from src.models.demand_forecasting import predict

    class ConstModel:  # stands in for the XGBoost pipeline
        def predict(self, X):
            return np.full(len(X), 100.0)

    class ConstProphet:
        def predict(self, df):
            return pd.DataFrame({"yhat": np.full(len(df), 50.0)})

    df = build_features(clean(raw))
    model = BlendedForecaster(ConstModel(), {("S001", "P0001"): ConstProphet()}, prophet_weight=0.7)
    pred = predict(model, df)
    s1 = (df.store_id == "S001").to_numpy()
    assert np.allclose(pred[s1], 0.7 * 50 + 0.3 * 100)   # blended
    assert np.allclose(pred[~s1], 100)                     # no Prophet model -> XGBoost only


def test_future_lt_demand_replaces_rolling_rule():
    base = pd.DataFrame({"store_id": ["S001"], "product_id": ["P0001"], "category": ["Toys"], "inventory_level": [100],
                         "forecast": [100.0], "demand_roll_mean_7": [100.0], "sigma_lt": [0.0]})
    rolling = reorder_table(base, lead_time_days=3)
    prophet = reorder_table(base.assign(future_lt_demand=150.0), lead_time_days=3)
    assert rolling.loc[0, "expected_lt_demand"] == 400 and prophet.loc[0, "expected_lt_demand"] == 250
