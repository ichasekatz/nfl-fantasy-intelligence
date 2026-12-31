"""Post-hoc prediction interval recalibration.

Fits a conformalization scalar on a validation set so that the held-out
test set achieves the target nominal coverage.

The key insight is that quantile regression outputs are often too narrow
(especially with zero-inflated distributions like fantasy points). A simple
scalar stretch factor fitted on the validation residuals brings coverage
close to the nominal level without retraining the base model.

Conformalized Quantile Regression (CQR):
  Given quantile model outputs (q_lo, q_hi) and validation residuals,
  compute the (1 - alpha) quantile of the conformity scores:
      s_i = max(q_lo_i - y_i, y_i - q_hi_i)
  Then inflate the test intervals:
      adjusted_lo = q_lo - q_hat
      adjusted_hi = q_hi + q_hat
  where q_hat is the (ceil((n+1)(1-alpha))/n) quantile of validation scores.
"""

from __future__ import annotations

import numpy as np
from loguru import logger


class ConformalQuantileCalibrator:
    """Calibrates prediction intervals using conformal prediction.

    After fitting on a validation set, inflates held-out intervals by a
    scalar `q_hat` chosen to achieve the desired nominal coverage.

    Args:
        nominal_coverage (float): Target coverage level (e.g., 0.80 for 80%).
    """

    def __init__(self, nominal_coverage: float = 0.80) -> None:
        """Initialize with desired coverage."""
        self.nominal_coverage = nominal_coverage
        self._q_hat: float | None = None

    def fit(
        self,
        y_val: np.ndarray,
        q_lo_val: np.ndarray,
        q_hi_val: np.ndarray,
    ) -> ConformalQuantileCalibrator:
        """Fit the conformity score threshold on a validation set.

        Args:
            y_val (np.ndarray): Actual validation targets.
            q_lo_val (np.ndarray): Lower quantile predictions on validation set.
            q_hi_val (np.ndarray): Upper quantile predictions on validation set.

        Returns:
            Self.
        """
        alpha = 1.0 - self.nominal_coverage
        n = len(y_val)
        # Conformity score: how much the interval misses by
        scores = np.maximum(q_lo_val - y_val, y_val - q_hi_val)
        # CQR correction: (1-alpha)(1 + 1/n) quantile
        quantile_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        self._q_hat = float(np.quantile(scores, quantile_level))
        logger.info(
            "CQR q_hat={:.3f} for {:.0%} coverage target (n_val={})",
            self._q_hat,
            self.nominal_coverage,
            n,
        )
        return self

    def predict(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply conformalization to test-set intervals.

        Args:
            q_lo (np.ndarray): Lower quantile predictions.
            q_hi (np.ndarray): Upper quantile predictions.

        Returns:
            Tuple of (calibrated_lo, calibrated_hi) with wider intervals.
        """
        if self._q_hat is None:
            raise RuntimeError("Must call fit() before predict()")
        return q_lo - self._q_hat, q_hi + self._q_hat

    @property
    def q_hat(self) -> float:
        """Conformity score threshold (amount intervals are inflated)."""
        if self._q_hat is None:
            raise RuntimeError("Not fitted yet")
        return self._q_hat
