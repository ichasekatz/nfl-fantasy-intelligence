"""Prediction explainability and feature importance tools."""

from nfl_intelligence.explainability.feature_importance import (
    FeatureContribution,
    PredictionExplanation,
    context_multiplier_attribution,
    linear_attribution,
    permutation_importance,
    rank_features_by_variance,
)

__all__ = [
    "FeatureContribution",
    "PredictionExplanation",
    "context_multiplier_attribution",
    "linear_attribution",
    "permutation_importance",
    "rank_features_by_variance",
]
