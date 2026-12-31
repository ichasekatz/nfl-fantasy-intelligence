"""LightGBM-based fantasy point prediction model.

Wraps LightGBM in a scikit-learn-compatible interface with:
- Native handling of missing values (no imputation needed)
- Early stopping on validation loss
- Feature importance tracking
- Quantile regression for prediction intervals (p10, p90)

The LightGBM model is typically the strongest tree-based baseline and
serves as the main comparison point for more complex architectures.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin


# LightGBM is an optional heavy dependency — imported lazily.
def _import_lgbm():
    """Lazily import lightgbm; raises with a helpful message if missing.

    Returns:
        The lightgbm module.

    Raises:
        ImportError: If lightgbm is not installed.
    """
    try:
        import lightgbm as lgb

        return lgb
    except ImportError as e:
        raise ImportError(
            "lightgbm is required for LightGBMForecaster. "
            "Install it with: uv add lightgbm"
        ) from e


class LightGBMForecaster(BaseEstimator, RegressorMixin):
    """LightGBM fantasy point forecaster with optional quantile outputs.

    Trains three models by default:
    - A mean (regression) model for point predictions
    - A p10 (10th-percentile) model for floor estimates
    - A p90 (90th-percentile) model for ceiling estimates

    Args:
        n_estimators (int): Maximum number of boosting rounds.
        learning_rate (float): Gradient boosting learning rate.
        num_leaves (int): Maximum number of leaves per tree.
        min_child_samples (int): Minimum samples per leaf.
        colsample_bytree (float): Fraction of features used per tree.
        subsample (float): Fraction of training samples per tree.
        reg_alpha (float): L1 regularization term.
        reg_lambda (float): L2 regularization term.
        early_stopping_rounds (int | None): Stop after N rounds without improvement.
        random_state (int): Random seed for reproducibility.
        verbose (int): LightGBM verbosity (-1 = silent).
        fit_quantile_models (bool): Whether to also fit p10/p90 models.
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        colsample_bytree: float = 0.8,
        subsample: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int | None = 50,
        random_state: int = 42,
        verbose: int = -1,
        fit_quantile_models: bool = True,
    ) -> None:
        """Initialize LightGBM forecaster with training hyperparameters."""
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.verbose = verbose
        self.fit_quantile_models = fit_quantile_models
        self._model = None
        self._model_p10 = None
        self._model_p90 = None
        self._feature_importances: dict[str, float] = {}

    def _base_params(self) -> dict:
        """Return shared LightGBM hyperparameters excluding objective.

        Returns:
            Dict of LightGBM parameters.
        """
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "colsample_bytree": self.colsample_bytree,
            "subsample": self.subsample,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "verbose": self.verbose,
            "n_jobs": -1,
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> LightGBMForecaster:
        """Fit the mean model (and optionally quantile models).

        Args:
            X (np.ndarray): Training feature matrix.
            y (np.ndarray): Training target values (fantasy points).
            X_val (np.ndarray | None): Validation features for early stopping.
            y_val (np.ndarray | None): Validation targets for early stopping.
            feature_names (list[str] | None): Column names for importance tracking.

        Returns:
            Self.
        """
        lgb = _import_lgbm()

        callbacks = []
        if self.early_stopping_rounds and X_val is not None:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
            callbacks.append(lgb.log_evaluation(period=0))

        eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None

        # Mean model
        self._model = lgb.LGBMRegressor(**self._base_params(), objective="regression")
        fit_kwargs: dict = {"callbacks": callbacks}
        if eval_set:
            fit_kwargs["eval_set"] = eval_set
        self._model.fit(X, y, **fit_kwargs)

        if feature_names and hasattr(self._model, "feature_importances_"):
            self._feature_importances = dict(
                zip(feature_names, self._model.feature_importances_.tolist(), strict=True)
            )

        if self.fit_quantile_models:
            self._model_p10 = lgb.LGBMRegressor(
                **self._base_params(), objective="quantile", alpha=0.10
            )
            self._model_p90 = lgb.LGBMRegressor(
                **self._base_params(), objective="quantile", alpha=0.90
            )
            self._model_p10.fit(X, y)
            self._model_p90.fit(X, y)
            logger.debug("Fitted p10 and p90 quantile models.")

        logger.info(
            "LightGBMForecaster fitted: {} samples, {} features",
            len(X),
            X.shape[1],
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict mean fantasy points.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            Mean predictions of shape (n_samples,).
        """
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self._model.predict(X)

    def predict_quantiles(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict mean, p10, and p90 fantasy points.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            Tuple of (mean_pred, p10_pred, p90_pred), each shape (n_samples,).

        Raises:
            RuntimeError: If quantile models weren't fitted.
        """
        if self._model_p10 is None or self._model_p90 is None:
            raise RuntimeError(
                "Quantile models not fitted. Set fit_quantile_models=True."
            )
        mean_pred = self.predict(X)
        p10 = self._model_p10.predict(X)
        p90 = self._model_p90.predict(X)
        # Clip to non-negative (can't score below 0 in most formats)
        return (
            np.clip(mean_pred, 0.0, None),
            np.clip(p10, 0.0, None),
            np.clip(p90, 0.0, None),
        )

    @property
    def feature_importances(self) -> dict[str, float]:
        """Return feature importance scores from the mean model.

        Returns:
            Dict mapping feature name -> gain-based importance.
        """
        return dict(self._feature_importances)
