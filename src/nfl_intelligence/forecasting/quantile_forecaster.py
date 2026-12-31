"""Quantile regression forecaster for distributional NFL predictions.

Produces calibrated prediction intervals and full CDF approximations via
gradient-boosted quantile regression. Each quantile is a separate model
using LightGBM's native quantile objective.

Usage:
    qf = QuantileForecaster(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    qf.fit(X_train, y_train, X_val, y_val)
    dist = qf.predict_distribution(X_new)
    # dist["q50"] -> median, dist["mean"] -> Gaussian-fitted mean
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

DEFAULT_QUANTILES = [0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50,
                     0.60, 0.70, 0.75, 0.80, 0.90, 0.95]

DEFAULT_LGBM_PARAMS: dict = {
    "objective": "quantile",
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "verbose": -1,
}


@dataclass
class PredictiveDistribution:
    """Full distributional prediction for one or more observations.

    Attributes:
        quantiles: Quantile levels (e.g. [0.1, 0.5, 0.9]).
        quantile_values: Array of shape (n_obs, n_quantiles).
        mean: Gaussian-fitted mean (average of q40/q50/q60).
        sigma: Gaussian-fitted std (IQR / 1.35 for 25th-75th).
    """

    quantiles: list[float]
    quantile_values: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray

    def to_dataframe(self) -> pd.DataFrame:
        """Return quantile predictions as a DataFrame."""
        cols = {f"q{int(q * 100):02d}": self.quantile_values[:, i]
                for i, q in enumerate(self.quantiles)}
        cols["mean"] = self.mean
        cols["sigma"] = self.sigma
        return pd.DataFrame(cols)

    def prob_exceed(self, threshold: float) -> np.ndarray:
        """P(Y > threshold) via linear interpolation on CDF.

        Args:
            threshold: The value to compute exceedance probability for.

        Returns:
            Array of probabilities, one per observation.
        """
        n_obs = self.quantile_values.shape[0]
        probs = np.zeros(n_obs)
        qs = np.array(self.quantiles)
        for i in range(n_obs):
            vals = self.quantile_values[i]
            if threshold <= vals[0]:
                probs[i] = 1.0 - qs[0]
            elif threshold >= vals[-1]:
                probs[i] = 1.0 - qs[-1]
            else:
                idx = np.searchsorted(vals, threshold)
                # Linear interpolation between adjacent quantiles
                lo_q, hi_q = qs[idx - 1], qs[idx]
                lo_v, hi_v = vals[idx - 1], vals[idx]
                frac = (threshold - lo_v) / max(hi_v - lo_v, 1e-9)
                q_at_threshold = lo_q + frac * (hi_q - lo_q)
                probs[i] = 1.0 - q_at_threshold
        return probs

    def coverage(self, y_true: np.ndarray, lo_q: float = 0.10, hi_q: float = 0.90) -> float:
        """Empirical interval coverage for a given quantile pair.

        Args:
            y_true: True observed values.
            lo_q: Lower quantile (e.g. 0.10 for 80% interval).
            hi_q: Upper quantile (e.g. 0.90 for 80% interval).

        Returns:
            Fraction of observations within the interval.
        """
        lo_idx = self.quantiles.index(lo_q) if lo_q in self.quantiles else None
        hi_idx = self.quantiles.index(hi_q) if hi_q in self.quantiles else None
        if lo_idx is None or hi_idx is None:
            raise ValueError(f"Quantiles {lo_q} and {hi_q} must be in model's quantile list.")
        lo_vals = self.quantile_values[:, lo_idx]
        hi_vals = self.quantile_values[:, hi_idx]
        return float(np.mean((y_true >= lo_vals) & (y_true <= hi_vals)))


class QuantileForecaster(BaseEstimator, RegressorMixin):
    """LightGBM-based quantile regression forecaster.

    Fits one LightGBM model per quantile. Provides distributional predictions
    including exceedance probabilities and calibration diagnostics.

    Args:
        quantiles: Quantile levels to estimate.
        lgbm_params: Base LightGBM parameters (objective is overridden per quantile).
        early_stopping_rounds: Early stopping patience on validation set.
    """

    def __init__(
        self,
        quantiles: list[float] | None = None,
        lgbm_params: dict | None = None,
        early_stopping_rounds: int = 50,
    ) -> None:
        self.quantiles = quantiles or DEFAULT_QUANTILES
        self.lgbm_params = lgbm_params or DEFAULT_LGBM_PARAMS
        self.early_stopping_rounds = early_stopping_rounds

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> "QuantileForecaster":
        """Fit one LightGBM model per quantile.

        Args:
            X: Training features.
            y: Training targets.
            X_val: Optional validation features for early stopping.
            y_val: Optional validation targets for early stopping.
            feature_names: Optional feature names for importance attribution.

        Returns:
            Self.
        """
        import lightgbm as lgb

        self.feature_names_ = feature_names or (
            list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
        )

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        self.models_: dict[float, lgb.LGBMRegressor] = {}

        for q in self.quantiles:
            params = {**self.lgbm_params, "objective": "quantile", "alpha": q}
            model = lgb.LGBMRegressor(**params)

            if X_val is not None and y_val is not None:
                X_val_arr = np.asarray(X_val, dtype=np.float64)
                y_val_arr = np.asarray(y_val, dtype=np.float64)
                model.fit(
                    X_arr, y_arr,
                    eval_X=X_val_arr,
                    eval_y=y_val_arr,
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
            else:
                model.fit(X_arr, y_arr)

            self.models_[q] = model

        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return median (q50) predictions.

        Args:
            X: Feature matrix.

        Returns:
            Median predictions array.
        """
        check_is_fitted(self, "models_")
        q50 = min(self.quantiles, key=lambda q: abs(q - 0.5))
        return np.asarray(self.models_[q50].predict(np.asarray(X, dtype=np.float64)))

    def predict_distribution(self, X: np.ndarray | pd.DataFrame) -> PredictiveDistribution:
        """Return full distributional predictions for all quantiles.

        Args:
            X: Feature matrix.

        Returns:
            PredictiveDistribution with quantile values, mean, and sigma.
        """
        check_is_fitted(self, "models_")
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        vals = np.zeros((n, len(self.quantiles)))

        for j, q in enumerate(self.quantiles):
            raw = np.asarray(self.models_[q].predict(X_arr))
            vals[:, j] = np.maximum(raw, 0.0)  # non-negative stats

        # Enforce monotonicity across quantiles (pool adjacent violations)
        for i in range(n):
            for j in range(1, len(self.quantiles)):
                if vals[i, j] < vals[i, j - 1]:
                    vals[i, j] = vals[i, j - 1]

        # Gaussian fit: mean from central quantiles, sigma from IQR
        qs = np.array(self.quantiles)
        mid_mask = (qs >= 0.40) & (qs <= 0.60)
        mean = vals[:, mid_mask].mean(axis=1) if mid_mask.any() else vals[:, len(qs) // 2]

        q25_idx = np.argmin(np.abs(qs - 0.25))
        q75_idx = np.argmin(np.abs(qs - 0.75))
        iqr = vals[:, q75_idx] - vals[:, q25_idx]
        sigma = np.maximum(iqr / 1.3489795, 1e-6)

        return PredictiveDistribution(
            quantiles=self.quantiles,
            quantile_values=vals,
            mean=mean,
            sigma=sigma,
        )

    def feature_importance_df(self) -> pd.DataFrame:
        """Return average feature importance across all quantile models.

        Returns:
            DataFrame sorted by mean importance descending.
        """
        check_is_fitted(self, "models_")
        importances = np.array([
            m.feature_importances_ for m in self.models_.values()
        ])
        mean_imp = importances.mean(axis=0)
        return pd.DataFrame({
            "feature": self.feature_names_,
            "importance": mean_imp,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def calibration_report(
        self,
        X: np.ndarray | pd.DataFrame,
        y_true: np.ndarray,
    ) -> pd.DataFrame:
        """Empirical coverage vs. expected coverage per quantile pair.

        Args:
            X: Feature matrix.
            y_true: True observed values.

        Returns:
            DataFrame with columns: quantile, expected_coverage, empirical_coverage, error.
        """
        dist = self.predict_distribution(X)
        y = np.asarray(y_true)
        rows = []
        preds = dist.quantile_values
        for j, q in enumerate(self.quantiles):
            below = np.mean(y <= preds[:, j])
            rows.append({"quantile": q, "expected": q, "empirical": below, "error": below - q})
        return pd.DataFrame(rows)
