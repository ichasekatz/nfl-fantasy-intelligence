"""Forecasting module: baseline models, LightGBM, XGBoost, CatBoost."""

from __future__ import annotations

from nfl_intelligence.forecasting.baselines import (
    ExponentiallyWeightedBaseline,
    HistoricalMeanBaseline,
    LastGameBaseline,
    PositionMeanBaseline,
    RollingMeanBaseline,
)
from nfl_intelligence.forecasting.catboost_forecaster import CatBoostForecaster
from nfl_intelligence.forecasting.xgboost_forecaster import XGBoostForecaster

__all__ = [
    "CatBoostForecaster",
    "ExponentiallyWeightedBaseline",
    "HistoricalMeanBaseline",
    "LastGameBaseline",
    "PositionMeanBaseline",
    "RollingMeanBaseline",
    "XGBoostForecaster",
]
