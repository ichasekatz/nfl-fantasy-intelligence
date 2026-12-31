"""Split conformal prediction for guaranteed marginal coverage.

Implements the standard split-conformal (inductive conformal prediction)
method. Given a calibration set of residuals, computes the smallest
quantile q_hat such that a future prediction interval [y_hat - q, y_hat + q]
contains the true value with at least (1 - alpha) probability under the
exchangeability assumption.

No look-ahead bias: q_hat is estimated on a held-out calibration set,
not on the same data used for model training.

References:
  Venn, A., Shafer, G., Papadopoulos, H. (2008) — conformal prediction framework.
  Angelopoulos & Bates (2021) — "A Gentle Introduction to Conformal Prediction".
"""

from __future__ import annotations

import math

import numpy as np


def compute_nonconformity_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Absolute residuals as non-conformity scores for regression.

    Args:
        y_true: Calibration true values, shape (n,).
        y_pred: Calibration predicted values, shape (n,).

    Returns:
        Non-conformity scores, shape (n,).
    """
    return np.abs(y_true - y_pred)


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Compute the (ceil((n+1)(1-alpha))/n)-th empirical quantile.

    The inflation by 1/(n+1) corrects for finite-sample coverage.

    Args:
        scores: Non-conformity scores from calibration set, shape (n,).
        alpha: Miscoverage level. alpha=0.10 targets 90% coverage.

    Returns:
        q_hat — the conformal quantile to add/subtract from point pred.
    """
    n = len(scores)
    level = math.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level))


def conformal_intervals(
    y_pred: np.ndarray,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply conformal quantile to produce symmetric intervals.

    Args:
        y_pred: Point predictions, shape (n,).
        q_hat: Conformal quantile (from :func:`conformal_quantile`).

    Returns:
        Tuple (lower, upper), each shape (n,).
    """
    return y_pred - q_hat, y_pred + q_hat


class SplitConformalPredictor:
    """Split-conformal wrapper for any point-prediction model.

    Workflow:
      1. Train a base model on the training set.
      2. Collect predictions on a held-out calibration set → fit().
      3. Call predict_interval() on new test points.

    Args:
        alpha (float): Miscoverage level (default 0.10 → 90% coverage).
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.q_hat_: float | None = None
        self.n_calib_: int = 0

    def fit(self, y_calib: np.ndarray, y_pred_calib: np.ndarray) -> "SplitConformalPredictor":
        """Fit conformal predictor on calibration residuals.

        Args:
            y_calib: Calibration true values.
            y_pred_calib: Calibration point predictions.

        Returns:
            self
        """
        scores = compute_nonconformity_scores(y_calib, y_pred_calib)
        self.q_hat_ = conformal_quantile(scores, self.alpha)
        self.n_calib_ = len(scores)
        return self

    def predict_interval(
        self, y_pred: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute conformal prediction intervals.

        Args:
            y_pred: Point predictions on test set.

        Returns:
            Tuple (lower, upper), each shape (n,).

        Raises:
            RuntimeError: If fit() was not called.
        """
        if self.q_hat_ is None:
            raise RuntimeError("Call fit() before predict_interval().")
        return conformal_intervals(y_pred, self.q_hat_)

    @property
    def coverage_target(self) -> float:
        """Nominal coverage (1 - alpha)."""
        return 1.0 - self.alpha

    @property
    def q_hat(self) -> float | None:
        """Fitted conformal quantile."""
        return self.q_hat_


def evaluate_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    nominal_coverage: float = 0.90,
) -> dict[str, float]:
    """Compute empirical coverage and interval statistics.

    Args:
        y_true: True values.
        y_lower: Lower bounds.
        y_upper: Upper bounds.
        nominal_coverage: Claimed coverage (for calibration error).

    Returns:
        Dict with keys: empirical_coverage, avg_width, coverage_error,
        undercoverage_rate, overcoverage_rate.
    """
    contained = (y_true >= y_lower) & (y_true <= y_upper)
    empirical = float(contained.mean())
    width = float((y_upper - y_lower).mean())
    return {
        "empirical_coverage": empirical,
        "avg_width": width,
        "coverage_error": empirical - nominal_coverage,
        "undercoverage_rate": float((~contained).mean()),
        "overcoverage_rate": float(contained.mean()),
    }


def multi_level_conformal(
    y_calib: np.ndarray,
    y_pred_calib: np.ndarray,
    y_test: np.ndarray,
    alphas: tuple[float, ...] = (0.10, 0.20, 0.50),
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Compute conformal intervals at multiple coverage levels.

    Args:
        y_calib: Calibration true values.
        y_pred_calib: Calibration predicted values.
        y_test: Test point predictions.
        alphas: Miscoverage levels. (0.10 → 90%, 0.20 → 80%, 0.50 → 50%).

    Returns:
        Dict mapping alpha → (lower, upper) arrays.
    """
    scores = compute_nonconformity_scores(y_calib, y_pred_calib)
    result = {}
    for alpha in alphas:
        q = conformal_quantile(scores, alpha)
        result[alpha] = conformal_intervals(y_test, q)
    return result
