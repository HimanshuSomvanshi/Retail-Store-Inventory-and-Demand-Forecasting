"""Blended demand model: weight * Prophet + (1 - weight) * XGBoost.

The weight is chosen on the validation split. Series without a Prophet model
(e.g. new products in an uploaded CSV) fall back to XGBoost alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.feature_engineering import MODEL_FEATURES
from src.models.prophet_model import predict_prophet


class BlendedForecaster:
    def __init__(self, xgb_model, prophet_models: dict, prophet_weight: float):
        self.xgb_model = xgb_model
        self.prophet_models = prophet_models
        self.prophet_weight = prophet_weight

    def predict_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Needs the feature columns plus `date` and `weather_condition`."""
        x = np.clip(self.xgb_model.predict(df[MODEL_FEATURES]), 0, None)
        p = predict_prophet(self.prophet_models, df)
        blend = self.prophet_weight * p + (1 - self.prophet_weight) * x
        return np.where(np.isnan(p), x, blend)

    @property
    def named_steps(self):  # lets feature_importance() inspect the XGBoost part
        return self.xgb_model.named_steps
