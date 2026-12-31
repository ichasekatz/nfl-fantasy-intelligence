"""Forecasting module: baseline models, LightGBM, XGBoost, CatBoost, quantile, confidence."""

from __future__ import annotations

from nfl_intelligence.forecasting.availability import (
    AdjustedProbability,
    AvailabilityEstimate,
    adjust_multiple,
    adjust_threshold_probability,
)
from nfl_intelligence.forecasting.baselines import (
    ExponentiallyWeightedBaseline,
    HistoricalMeanBaseline,
    LastGameBaseline,
    PositionMeanBaseline,
    RollingMeanBaseline,
)
from nfl_intelligence.forecasting.catboost_forecaster import CatBoostForecaster
from nfl_intelligence.forecasting.model_confidence import (
    ConfidenceReport,
    ModelConfidenceAssessor,
)
from nfl_intelligence.forecasting.quantile_forecaster import (
    PredictiveDistribution,
    QuantileForecaster,
)
from nfl_intelligence.forecasting.context_pipeline import (
    AdjustedProjection,
    ContextAdjustmentPipeline,
    GameContext,
    WeatherContext,
)
from nfl_intelligence.forecasting.xgboost_forecaster import XGBoostForecaster

__all__ = [
    "AdjustedProbability",
    "AvailabilityEstimate",
    "adjust_multiple",
    "adjust_threshold_probability",
    "CatBoostForecaster",
    "ConfidenceReport",
    "ExponentiallyWeightedBaseline",
    "HistoricalMeanBaseline",
    "LastGameBaseline",
    "ModelConfidenceAssessor",
    "PositionMeanBaseline",
    "PredictiveDistribution",
    "QuantileForecaster",
    "RollingMeanBaseline",
    "AdjustedProjection",
    "ContextAdjustmentPipeline",
    "GameContext",
    "WeatherContext",
    "XGBoostForecaster",
]
