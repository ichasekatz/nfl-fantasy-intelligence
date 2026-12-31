"""Simple baseline projection models for NFL fantasy performance.

These baselines serve two purposes:
1. Provide a performance floor — any advanced model that fails to beat
   these baselines is not worth deploying.
2. Provide fast, interpretable projections for model comparison.

All baselines share the same scikit-learn-compatible interface (fit/predict).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin


class HistoricalMeanBaseline(BaseEstimator, RegressorMixin):
    """Project every player as the grand mean of the training set.

    The simplest possible baseline. Any model that fails to beat this
    is capturing noise, not signal.

    Args:
        position (str | None): If set, fit only on this position's data.
    """

    def __init__(self, position: str | None = None) -> None:
        """Initialize with optional position filter."""
        self.position = position
        self._mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> HistoricalMeanBaseline:
        """Fit by computing the training set mean.

        Args:
            X (np.ndarray): Feature matrix (unused, but required for API).
            y (np.ndarray): Target fantasy point values.

        Returns:
            Self, for method chaining.
        """
        self._mean = float(np.mean(y))
        logger.debug("HistoricalMeanBaseline fitted: mean={:.2f}", self._mean)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the training mean for all observations.

        Args:
            X (np.ndarray): Feature matrix (shape determines output shape).

        Returns:
            Array of repeated mean values, shape (n_samples,).
        """
        return np.full(len(X), self._mean)


class LastGameBaseline(BaseEstimator, RegressorMixin):
    """Project using each player's most recent game score.

    Requires a 'last_game_pts' feature in X (column index provided at init).
    Falls back to the training mean when last-game data is missing (NaN).

    Args:
        last_game_col_idx (int): Column index of the last-game feature in X.
    """

    def __init__(self, last_game_col_idx: int = 0) -> None:
        """Initialize with the feature column index for last-game points."""
        self.last_game_col_idx = last_game_col_idx
        self._fallback_mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LastGameBaseline:
        """Fit by storing the training mean as a NaN fallback.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target values.

        Returns:
            Self.
        """
        self._fallback_mean = float(np.nanmean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return last-game points, falling back to training mean for NaN rows.

        Args:
            X (np.ndarray): Feature matrix with last-game column.

        Returns:
            Predictions of shape (n_samples,).
        """
        preds = X[:, self.last_game_col_idx].copy().astype(float)
        nan_mask = np.isnan(preds)
        preds[nan_mask] = self._fallback_mean
        return preds


class RollingMeanBaseline(BaseEstimator, RegressorMixin):
    """Project using an N-game rolling mean of prior fantasy points.

    Requires the rolling mean column to be pre-computed in X.

    Args:
        rolling_col_idx (int): Column index of the rolling mean feature.
    """

    def __init__(self, rolling_col_idx: int = 0) -> None:
        """Initialize with the column index of the rolling mean feature."""
        self.rolling_col_idx = rolling_col_idx
        self._fallback_mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> RollingMeanBaseline:
        """Fit by storing a fallback mean for missing rolling values.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target values.

        Returns:
            Self.
        """
        self._fallback_mean = float(np.nanmean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return rolling mean, falling back to training mean for NaN rows.

        Args:
            X (np.ndarray): Feature matrix with rolling mean column.

        Returns:
            Predictions of shape (n_samples,).
        """
        preds = X[:, self.rolling_col_idx].copy().astype(float)
        nan_mask = np.isnan(preds)
        preds[nan_mask] = self._fallback_mean
        return preds


class ExponentiallyWeightedBaseline(BaseEstimator, RegressorMixin):
    """Project using an exponentially weighted mean of prior fantasy points.

    Requires the EWM column to be pre-computed in X.

    Args:
        ewm_col_idx (int): Column index of the EWM feature.
    """

    def __init__(self, ewm_col_idx: int = 0) -> None:
        """Initialize with the column index of the EWM feature."""
        self.ewm_col_idx = ewm_col_idx
        self._fallback_mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ExponentiallyWeightedBaseline:
        """Fit by storing a fallback mean for missing values.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target values.

        Returns:
            Self.
        """
        self._fallback_mean = float(np.nanmean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return EWM projection with NaN fallback.

        Args:
            X (np.ndarray): Feature matrix with EWM column.

        Returns:
            Predictions of shape (n_samples,).
        """
        preds = X[:, self.ewm_col_idx].copy().astype(float)
        nan_mask = np.isnan(preds)
        preds[nan_mask] = self._fallback_mean
        return preds


class PositionMeanBaseline(BaseEstimator, RegressorMixin):
    """Project each player as the position-specific training mean.

    Requires a 'position_encoded' feature column (integer-encoded position).
    Slightly better than the grand mean since QB and TE have very different
    scoring distributions.

    Args:
        position_col_idx (int): Column index of integer-encoded position.
    """

    def __init__(self, position_col_idx: int = 0) -> None:
        """Initialize with the position encoding column index."""
        self.position_col_idx = position_col_idx
        self._position_means: dict[int, float] = {}
        self._fallback_mean: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> PositionMeanBaseline:
        """Fit position-specific means from training data.

        Args:
            X (np.ndarray): Feature matrix with integer position column.
            y (np.ndarray): Target values.

        Returns:
            Self.
        """
        self._fallback_mean = float(np.nanmean(y))
        positions = X[:, self.position_col_idx].astype(int)
        for pos in np.unique(positions):
            mask = positions == pos
            self._position_means[int(pos)] = float(np.nanmean(y[mask]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return position-specific mean for each observation.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            Predictions of shape (n_samples,).
        """
        positions = X[:, self.position_col_idx].astype(int)
        return np.array([
            self._position_means.get(int(p), self._fallback_mean)
            for p in positions
        ])
