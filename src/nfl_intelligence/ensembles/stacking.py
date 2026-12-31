"""Stacking ensemble: train a meta-learner on out-of-fold base model predictions.

Stacking workflow:
  1. Split training data into K folds.
  2. For each fold k:
     a. Train each base model on all folds except k.
     b. Predict on fold k → out-of-fold (OOF) predictions.
  3. Stack OOF predictions as features for the meta-learner.
  4. Train meta-learner on stacked OOF features and targets.
  5. At test time:
     a. Train each base model on ALL training data.
     b. Predict on test set.
     c. Stack test predictions as meta-features.
     d. Meta-learner predicts final output.

This avoids target leakage (meta-learner never sees in-fold predictions
from base models that trained on the same data).

No look-ahead bias for time-series: use TimeSeriesStackingEnsemble with
walk-forward fold splitting.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


class StackingEnsemble(BaseEstimator, RegressorMixin):
    """K-fold stacking ensemble with configurable meta-learner.

    Args:
        base_models (list): Unfitted sklearn-compatible regressors.
        meta_learner: Meta-learner regressor (default: Ridge(alpha=1.0)).
        n_folds (int): Number of folds for OOF generation.
        use_base_preds_as_features (bool): If True, meta-features = base preds only.
            If False, also appends original X features to meta-features.
        random_state (int): Fold seed.
    """

    def __init__(
        self,
        base_models: list,
        meta_learner=None,
        n_folds: int = 5,
        use_base_preds_as_features: bool = True,
        random_state: int = 42,
    ) -> None:
        self.base_models = base_models
        self.meta_learner = meta_learner or Ridge(alpha=1.0)
        self.n_folds = n_folds
        self.use_base_preds_as_features = use_base_preds_as_features
        self.random_state = random_state

        self._fitted_base_models: list | None = None
        self._fitted_meta: BaseEstimator | None = None
        self.oof_preds_: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> "StackingEnsemble":
        """Train base models OOF and fit meta-learner.

        Args:
            X: Training feature matrix, shape (n_samples, n_features).
            y: Training targets, shape (n_samples,).
            feature_names: Optional names for logging.

        Returns:
            self
        """
        n = len(X)
        n_base = len(self.base_models)
        oof = np.zeros((n, n_base))

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr = y[train_idx]
            for model_idx, model in enumerate(self.base_models):
                m = clone(model)
                m.fit(X_tr, y_tr)
                oof[val_idx, model_idx] = m.predict(X_val)
            logger.debug(f"Stacking fold {fold_idx + 1}/{self.n_folds} done")

        self.oof_preds_ = oof

        # Build meta-features
        if self.use_base_preds_as_features:
            meta_X = oof
        else:
            meta_X = np.hstack([oof, X])

        # Fit meta-learner on OOF predictions
        meta = clone(self.meta_learner)
        meta.fit(meta_X, y)
        self._fitted_meta = meta

        # Refit all base models on full training set for test-time prediction
        self._fitted_base_models = []
        for model in self.base_models:
            m = clone(model)
            m.fit(X, y)
            self._fitted_base_models.append(m)

        logger.info(f"Stacking ensemble fitted: {n_base} base models, {self.n_folds} folds")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using base models → meta-learner pipeline.

        Args:
            X: Feature matrix, shape (n_test, n_features).

        Returns:
            Predictions, shape (n_test,).

        Raises:
            RuntimeError: If fit() was not called.
        """
        if self._fitted_base_models is None or self._fitted_meta is None:
            raise RuntimeError("Call fit() before predict().")
        base_preds = np.column_stack([m.predict(X) for m in self._fitted_base_models])
        if self.use_base_preds_as_features:
            meta_X = base_preds
        else:
            meta_X = np.hstack([base_preds, X])
        return self._fitted_meta.predict(meta_X)

    def base_predict(self, X: np.ndarray) -> np.ndarray:
        """Return individual base model predictions as a matrix.

        Args:
            X: Feature matrix.

        Returns:
            Array of shape (n_test, n_base_models).
        """
        if self._fitted_base_models is None:
            raise RuntimeError("Call fit() before base_predict().")
        return np.column_stack([m.predict(X) for m in self._fitted_base_models])


class TimeSeriesStackingEnsemble(BaseEstimator, RegressorMixin):
    """Stacking ensemble using walk-forward (time-series) fold splitting.

    Respects temporal order: OOF predictions use only past data to train base models.
    Avoids look-ahead bias for time-indexed data.

    Args:
        base_models (list): Unfitted base regressors.
        meta_learner: Meta-learner (default: Ridge).
        n_splits (int): Number of walk-forward splits.
        min_train_size (int | None): Minimum initial training window. If None,
            uses len(X) // (n_splits + 1).
    """

    def __init__(
        self,
        base_models: list,
        meta_learner=None,
        n_splits: int = 5,
        min_train_size: int | None = None,
    ) -> None:
        self.base_models = base_models
        self.meta_learner = meta_learner or Ridge(alpha=1.0)
        self.n_splits = n_splits
        self.min_train_size = min_train_size

        self._fitted_base_models: list | None = None
        self._fitted_meta: BaseEstimator | None = None

    def _walk_forward_splits(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        min_tr = self.min_train_size or n // (self.n_splits + 1)
        step = (n - min_tr) // self.n_splits
        splits = []
        for i in range(self.n_splits):
            train_end = min_tr + i * step
            val_end = min(train_end + step, n)
            if val_end <= train_end:
                break
            splits.append((np.arange(train_end), np.arange(train_end, val_end)))
        return splits

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "TimeSeriesStackingEnsemble":
        """Train OOF base predictions over walk-forward windows, then fit meta-learner.

        Args:
            X: Feature matrix (sorted by time).
            y: Targets (sorted by time).

        Returns:
            self
        """
        n = len(X)
        n_base = len(self.base_models)
        splits = self._walk_forward_splits(n)

        # Collect OOF rows where we have all base model predictions
        oof_rows = []
        y_oof = []
        for train_idx, val_idx in splits:
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr = y[train_idx]
            preds_row = np.zeros((len(val_idx), n_base))
            for mi, model in enumerate(self.base_models):
                m = clone(model)
                m.fit(X_tr, y_tr)
                preds_row[:, mi] = m.predict(X_val)
            oof_rows.append(preds_row)
            y_oof.extend(y[val_idx].tolist())

        oof = np.vstack(oof_rows)
        y_oof_arr = np.array(y_oof)

        meta = clone(self.meta_learner)
        meta.fit(oof, y_oof_arr)
        self._fitted_meta = meta

        # Refit on full training data
        self._fitted_base_models = []
        for model in self.base_models:
            m = clone(model)
            m.fit(X, y)
            self._fitted_base_models.append(m)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with time-series stacking ensemble.

        Args:
            X: Feature matrix.

        Returns:
            Predictions, shape (n_test,).
        """
        if self._fitted_base_models is None or self._fitted_meta is None:
            raise RuntimeError("Call fit() before predict().")
        base_preds = np.column_stack([m.predict(X) for m in self._fitted_base_models])
        return self._fitted_meta.predict(base_preds)
