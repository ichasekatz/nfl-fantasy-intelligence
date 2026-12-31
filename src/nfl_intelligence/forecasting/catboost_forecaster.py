"""CatBoost-based NFL stat forecaster.

CatBoost is especially effective for small-to-medium tabular datasets:
  - Ordered boosting reduces overfitting on training data
  - Symmetric trees (oblivious trees) for fast inference
  - Native handling of missing values
  - Strong default hyperparameters — often competitive without tuning

Comparative to LightGBM/XGBoost:
  - Better out-of-the-box on small datasets
  - Slower training but fast inference
  - Ordered target statistics prevent target leakage in feature encoding

Include in ensemble for model diversity; CatBoost's ordered boosting
typically produces different error patterns than gradient-boosted GBDT.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin


def _import_catboost():
    try:
        from catboost import CatBoostRegressor, Pool  # type: ignore[import]
        return CatBoostRegressor, Pool
    except ImportError as exc:
        raise ImportError("pip install catboost") from exc


class CatBoostForecaster(BaseEstimator, RegressorMixin):
    """CatBoost regressor with early stopping.

    Args:
        n_estimators (int): Maximum trees.
        learning_rate (float): Step size per tree.
        depth (int): Tree depth (symmetric trees).
        l2_leaf_reg (float): L2 regularization.
        early_stopping_rounds (int): Stop if val doesn't improve.
        random_state (int): Seed.
        verbose (bool): Print training progress.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        early_stopping_rounds: int = 20,
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        """Initialize CatBoost forecaster."""
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.verbose = verbose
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
    ) -> "CatBoostForecaster":
        """Fit CatBoost on training data with optional early stopping.

        Args:
            X (np.ndarray): Training features.
            y (np.ndarray): Training targets.
            X_val (np.ndarray | None): Validation features.
            y_val (np.ndarray | None): Validation targets.
            feature_names (list[str] | None): Feature names.

        Returns:
            Fitted forecaster.
        """
        CatBoostRegressor, Pool = _import_catboost()
        self.feature_names_ = feature_names

        self._model = CatBoostRegressor(
            iterations=self.n_estimators,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_seed=self.random_state,
            loss_function="MAE",
            eval_metric="MAE",
            verbose=self.verbose,
            early_stopping_rounds=self.early_stopping_rounds if X_val is not None else None,
            allow_writing_files=False,
        )

        train_pool = Pool(X, label=y, feature_names=feature_names)
        eval_pool = None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            eval_pool = Pool(X_val, label=y_val, feature_names=feature_names)

        self._model.fit(train_pool, eval_set=eval_pool, verbose=self.verbose)
        self.feature_importances_ = self._model.get_feature_importance()
        n_trees = self._model.get_best_iteration() or self.n_estimators
        logger.info("CatBoostForecaster: fitted with {} trees, {} features", n_trees, X.shape[1])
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
        """Return feature importances as DataFrame.

        Returns:
            pandas DataFrame sorted by importance descending.
        """
        import pandas as pd
        if self.feature_importances_ is None:
            raise RuntimeError("Not fitted yet")
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.feature_importances_))]
        return pd.DataFrame({"feature": names, "importance": self.feature_importances_}).sort_values(
            "importance", ascending=False
        )
