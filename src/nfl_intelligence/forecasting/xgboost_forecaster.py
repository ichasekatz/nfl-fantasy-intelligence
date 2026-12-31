"""XGBoost-based NFL stat forecaster.

Wraps XGBoost in the same scikit-learn-compatible interface as LightGBMForecaster:
  fit(X, y, X_val, y_val, feature_names) → self
  predict(X) → np.ndarray

XGBoost typically performs similarly to LightGBM for tabular data with:
  - Slightly slower training (histogram method comparable to LGBM now)
  - GPU acceleration available via device='cuda'
  - Native SHAP value support
  - Better-tuned regularization defaults for smaller datasets

Include in ensemble for model diversity; uses different base learner
initialization, regularization, and split-finding algorithm.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin


def _import_xgb():
    try:
        import xgboost as xgb  # type: ignore[import]
        return xgb
    except ImportError as exc:
        raise ImportError("pip install xgboost") from exc


class XGBoostForecaster(BaseEstimator, RegressorMixin):
    """XGBoost regressor with early stopping and feature importance.

    Args:
        n_estimators (int): Maximum trees.
        learning_rate (float): Step size per tree.
        max_depth (int): Maximum tree depth.
        subsample (float): Row subsampling fraction.
        colsample_bytree (float): Column subsampling per tree.
        min_child_weight (int): Minimum samples in a leaf.
        reg_alpha (float): L1 regularization.
        reg_lambda (float): L2 regularization.
        early_stopping_rounds (int): Stop if val doesn't improve.
        random_state (int): Seed.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 10,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 20,
        random_state: int = 42,
    ) -> None:
        """Initialize XGBoost forecaster."""
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self._model = None
        self.feature_importances_: np.ndarray | None = None
        self.feature_names_: list[str] | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> "XGBoostForecaster":
        """Fit XGBoost on training data with optional early stopping.

        Args:
            X (np.ndarray): Training features.
            y (np.ndarray): Training targets.
            X_val (np.ndarray | None): Validation features for early stopping.
            y_val (np.ndarray | None): Validation targets.
            feature_names (list[str] | None): Feature names for importance.

        Returns:
            Fitted forecaster.
        """
        xgb = _import_xgb()
        self.feature_names_ = feature_names

        params = dict(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            objective="reg:squarederror",
            eval_metric="mae",
            verbosity=0,
        )

        # Early stopping goes in constructor for xgboost >= 2.0
        if X_val is not None and y_val is not None and len(X_val) > 0:
            params["early_stopping_rounds"] = self.early_stopping_rounds

        self._model = xgb.XGBRegressor(**params)

        fit_kwargs: dict = {}
        if X_val is not None and y_val is not None and len(X_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self._model.fit(X, y, **fit_kwargs)
        self.feature_importances_ = self._model.feature_importances_
        n_trees = getattr(self._model, "best_iteration", self.n_estimators)
        logger.info("XGBoostForecaster: fitted with {} trees, {} features", n_trees, X.shape[1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with fitted model.

        Args:
            X (np.ndarray): Feature matrix.

        Returns:
            np.ndarray of predictions.
        """
        if self._model is None:
            raise RuntimeError("Call fit() before predict()")
        return self._model.predict(X)

    def feature_importance_df(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Return feature importances as a DataFrame.

        Returns:
            pandas DataFrame with feature and importance columns.
        """
        import pandas as pd
        if self.feature_importances_ is None:
            raise RuntimeError("Not fitted yet")
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.feature_importances_))]
        return pd.DataFrame({"feature": names, "importance": self.feature_importances_}).sort_values(
            "importance", ascending=False
        )
