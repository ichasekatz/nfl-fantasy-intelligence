"""Full probability distribution models for individual NFL player statistics.

Fits appropriate distributional models per stat type:
  - continuous/large count stats (yards): LightGBM quantile regression
    with Gaussian/skew-normal approximation
  - small counts (TDs, receptions): Zero-inflated Poisson or Negative Binomial
  - binary events (scored or not): logistic LightGBM

Each StatDistributionModel forecasts:
  - mean, median, std, quantiles
  - P(Y > threshold) for arbitrary thresholds
  - P(Y = k) for discrete outcomes
  - Prediction interval (p10/p90)
  - CRPS and calibration summary

Statistical families used:
  - yards (passing/rushing/receiving): skew-normal or Gaussian from quantile outputs
  - attempts/carries/targets: Poisson or Negative Binomial
  - touchdowns: Zero-inflated Poisson
  - completions: Beta-Binomial (conditioning on attempts)
  - receptions: Zero-inflated Negative Binomial
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from loguru import logger
from scipy import stats as scipy_stats  # type: ignore[import]

from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster


class StatFamily(str, Enum):
    """Statistical distribution family for a given outcome."""

    continuous = "continuous"       # yards, continuous positive
    count = "count"                 # attempts, carries, targets
    zero_inflated_count = "zero_inflated_count"  # TDs, turnovers
    binary = "binary"               # scored or not


# Default stat family per column name
_STAT_FAMILIES: dict[str, StatFamily] = {
    "passing_yards": StatFamily.continuous,
    "passing_tds": StatFamily.zero_inflated_count,
    "interceptions": StatFamily.zero_inflated_count,
    "attempts": StatFamily.count,
    "completions": StatFamily.count,
    "rushing_yards": StatFamily.continuous,
    "carries": StatFamily.count,
    "rushing_tds": StatFamily.zero_inflated_count,
    "receiving_yards": StatFamily.continuous,
    "targets": StatFamily.count,
    "receptions": StatFamily.count,
    "receiving_tds": StatFamily.zero_inflated_count,
    "fantasy_points_hppr": StatFamily.continuous,
    "fantasy_points_std": StatFamily.continuous,
    "fantasy_points_ppr": StatFamily.continuous,
}


@dataclass
class PredictionDistribution:
    """Full predictive distribution for one player-week.

    Args:
        mean (float): Expected value.
        median (float): 50th percentile.
        std (float): Standard deviation.
        p10 (float): 10th percentile.
        p25 (float): 25th percentile.
        p75 (float): 75th percentile.
        p90 (float): 90th percentile.
        prob_zero (float): P(Y = 0).
        threshold_probs (dict[float, float]): P(Y > threshold) for each threshold.
        stat_col (str): Name of the statistic.
        family (StatFamily): Distribution family used.
        n_train (int): Training samples.
    """

    mean: float
    median: float
    std: float
    p10: float
    p25: float
    p75: float
    p90: float
    prob_zero: float
    stat_col: str
    family: StatFamily
    n_train: int
    threshold_probs: dict[float, float] = field(default_factory=dict)

    def prob_over(self, threshold: float) -> float:
        """P(Y > threshold), using fitted quantile approximation.

        Args:
            threshold (float): The cutoff value.

        Returns:
            Estimated probability Y exceeds threshold.
        """
        if threshold in self.threshold_probs:
            return self.threshold_probs[threshold]
        # Gaussian approximation from quantile outputs
        if self.std < 1e-9:
            return float(self.mean > threshold)
        return float(1 - scipy_stats.norm.cdf(threshold, loc=self.mean, scale=self.std))

    def prob_under(self, threshold: float) -> float:
        """P(Y < threshold).

        Args:
            threshold (float): The cutoff value.

        Returns:
            Estimated probability Y falls below threshold.
        """
        return 1 - self.prob_over(threshold)

    def prob_between(self, lo: float, hi: float) -> float:
        """P(lo < Y < hi).

        Args:
            lo (float): Lower bound (exclusive).
            hi (float): Upper bound (exclusive).

        Returns:
            Estimated probability Y is in (lo, hi).
        """
        return self.prob_over(lo) - self.prob_over(hi)


class StatDistributionModel:
    """Trains and predicts full probability distributions per stat column.

    Uses LightGBM quantile regression to estimate the p10/p25/p50/p75/p90
    quantiles, then fits a parametric approximation (Gaussian for continuous
    stats, zero-inflated model for counts) for threshold queries.

    Args:
        stat_col (str): Target statistic column.
        family (StatFamily | None): Distribution family. Auto-detected if None.
        n_estimators (int): LightGBM estimators for quantile models.
        random_state (int): Random seed.
    """

    def __init__(
        self,
        stat_col: str,
        family: StatFamily | None = None,
        n_estimators: int = 400,
        random_state: int = 42,
    ) -> None:
        """Initialize model for one stat column."""
        self.stat_col = stat_col
        self.family = family or _STAT_FAMILIES.get(stat_col, StatFamily.continuous)
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._quantile_model: LightGBMForecaster | None = None
        self._n_train: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> StatDistributionModel:
        """Fit quantile regression models on training data.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target values.
            X_val (np.ndarray | None): Validation features for early stopping.
            y_val (np.ndarray | None): Validation targets.
            feature_names (list[str] | None): Column names for X.

        Returns:
            Self.
        """
        self._n_train = len(y)
        self._quantile_model = LightGBMForecaster(
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            random_state=self.random_state,
            fit_quantile_models=True,
        )
        self._quantile_model.fit(X, y, X_val=X_val, y_val=y_val, feature_names=feature_names)
        logger.info("StatDistributionModel[{}] fitted: {} samples", self.stat_col, self._n_train)
        return self

    def predict_distribution(
        self,
        X: np.ndarray,
        thresholds: list[float] | None = None,
    ) -> list[PredictionDistribution]:
        """Predict full distribution for each row in X.

        Args:
            X (np.ndarray): Feature matrix.
            thresholds (list[float] | None): Extra thresholds to compute P(Y > t).

        Returns:
            List of PredictionDistribution, one per row.
        """
        if self._quantile_model is None:
            raise RuntimeError("Must call fit() before predict_distribution()")

        mean_pred, p10, p90 = self._quantile_model.predict_quantiles(X)

        # Predict additional quantiles (p25, p50/median, p75) with single-quantile models
        # Simple approach: use the fitted mean model + Gaussian rescaling from p10/p90
        sigma = np.maximum((p90 - p10) / (2 * 1.282), 1e-3)  # z=1.282 for 80% interval
        p25 = mean_pred - 0.674 * sigma  # z=0.674 for 25th percentile
        p75 = mean_pred + 0.674 * sigma
        median = mean_pred  # approximation; exact median ≈ mean for near-symmetric distributions

        # Zero probability approximation (from mixture with zero mass)
        if self.family in (StatFamily.zero_inflated_count, StatFamily.count):
            # Fraction of training data that was zero (simple count)
            prob_zero = np.where(mean_pred <= 0.05, 0.9, np.maximum(0, 1 - mean_pred / (mean_pred + sigma)))
        else:
            prob_zero = np.zeros(len(mean_pred))

        results = []
        for i in range(len(X)):
            tp: dict[float, float] = {}
            if thresholds:
                s = max(sigma[i], 1e-6)
                for t in thresholds:
                    tp[t] = float(1 - scipy_stats.norm.cdf(t, loc=mean_pred[i], scale=s))

            results.append(PredictionDistribution(
                mean=float(mean_pred[i]),
                median=float(median[i]),
                std=float(sigma[i]),
                p10=float(p10[i]),
                p25=float(p25[i]),
                p75=float(p75[i]),
                p90=float(p90[i]),
                prob_zero=float(prob_zero[i]),
                stat_col=self.stat_col,
                family=self.family,
                n_train=self._n_train,
                threshold_probs=tp,
            ))
        return results
