"""Simple weighted average ensemble of multiple forecasters.

Combines predictions from several models with configurable weights.
Can be tuned on the validation set or use equal weights as a default.

A weighted average ensemble of EWM + LightGBM often outperforms either
individually by reducing variance (LightGBM) while keeping EWM's
excellent mean calibration.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin


class WeightedAverageEnsemble(BaseEstimator, RegressorMixin):
    """Ensemble that averages predictions from multiple models with weights.

    Weights can be provided explicitly or optimized on a validation set
    using non-negative least squares.

    Args:
        models (list): List of fitted or unfitted sklearn-compatible models.
        weights (list[float] | None): Weights for each model. If None,
            uses equal weights. Weights do not need to sum to 1 (they are
            normalized internally).
        optimize_weights (bool): If True, fit() will optimize weights on
            the training set using the residuals. For walk-forward evaluation
            pass X_val/y_val to fit() and weights will be tuned on the val set.
    """

    def __init__(
        self,
        models: list,
        weights: list[float] | None = None,
        optimize_weights: bool = False,
    ) -> None:
        """Initialize ensemble with model list and optional weights."""
        self.models = models
        self.weights = weights
        self.optimize_weights = optimize_weights
        self._fitted_weights: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> WeightedAverageEnsemble:
        """Fit all base models.

        Args:
            X (np.ndarray): Training feature matrix.
            y (np.ndarray): Training targets.
            X_val (np.ndarray | None): Validation features for weight optimization.
            y_val (np.ndarray | None): Validation targets for weight optimization.
            feature_names (list[str] | None): Feature names for models that accept them.

        Returns:
            Self.
        """
        import inspect

        for model in self.models:
            sig = inspect.signature(model.fit)
            fit_kwargs: dict = {}
            if "X_val" in sig.parameters and X_val is not None:
                fit_kwargs["X_val"] = X_val
                fit_kwargs["y_val"] = y_val
            if "feature_names" in sig.parameters and feature_names is not None:
                fit_kwargs["feature_names"] = feature_names
            model.fit(X, y, **fit_kwargs)

        if self.optimize_weights and X_val is not None and y_val is not None:
            self._fitted_weights = self._optimize(X_val, y_val)
            logger.info("Ensemble weights optimized: {}", list(self._fitted_weights.round(3)))
        elif self.weights is not None:
            w = np.array(self.weights, dtype=float)
            self._fitted_weights = w / w.sum()
        else:
            n = len(self.models)
            self._fitted_weights = np.full(n, 1.0 / n)

        return self

    def _optimize(self, X_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
        """Optimize weights using non-negative least squares on the val set.

        Args:
            X_val (np.ndarray): Validation feature matrix.
            y_val (np.ndarray): Validation targets.

        Returns:
            Normalized weight array.
        """
        from scipy.optimize import nnls  # type: ignore[import]

        preds = np.column_stack([m.predict(X_val) for m in self.models])
        weights, _ = nnls(preds, y_val)
        if weights.sum() < 1e-9:
            weights = np.ones(len(self.models))
        return weights / weights.sum()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict weighted average of base model outputs.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            Weighted average predictions.
        """
        preds = np.column_stack([m.predict(X) for m in self.models])
        weights = self._fitted_weights if self._fitted_weights is not None else np.ones(len(self.models)) / len(self.models)
        return preds @ weights
