"""Regression, probabilistic, and fantasy-specific evaluation metrics.

Implements the full suite of metrics required for rigorous model evaluation:
standard regression metrics, probabilistic calibration diagnostics, and
fantasy-domain-specific ranking accuracy measures.
"""

from __future__ import annotations

import numpy as np
from loguru import logger


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute error between predictions and actuals.

    Args:
        y_true (np.ndarray): Actual fantasy point totals.
        y_pred (np.ndarray): Predicted fantasy point totals.

    Returns:
        MAE in fantasy points.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared error.

    Args:
        y_true (np.ndarray): Actual values.
        y_pred (np.ndarray): Predicted values.

    Returns:
        RMSE in fantasy points.
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_bias_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean bias (signed error), positive = over-projection.

    Args:
        y_true (np.ndarray): Actual values.
        y_pred (np.ndarray): Predicted values.

    Returns:
        Mean signed error in fantasy points.
    """
    return float(np.mean(y_pred - y_true))


def spearman_rank_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation between predictions and actuals.

    Args:
        y_true (np.ndarray): Actual values.
        y_pred (np.ndarray): Predicted values.

    Returns:
        Spearman rho in [-1, 1]. Closer to 1 means better ranking.
    """
    from scipy.stats import spearmanr

    rho, _ = spearmanr(y_true, y_pred)
    return float(rho)


def quantile_pinball_loss(
    y_true: np.ndarray, y_pred: np.ndarray, quantile: float
) -> float:
    """Compute pinball (quantile) loss for a specific quantile prediction.

    Args:
        y_true (np.ndarray): Actual values.
        y_pred (np.ndarray): Predicted quantile values.
        quantile (float): The quantile being evaluated, in (0, 1).

    Returns:
        Average pinball loss. Lower is better.
    """
    errors = y_true - y_pred
    return float(np.mean(np.maximum(quantile * errors, (quantile - 1) * errors)))


def prediction_interval_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    nominal_coverage: float,
) -> dict[str, float]:
    """Assess whether prediction intervals achieve claimed coverage.

    Args:
        y_true (np.ndarray): Actual values.
        y_lower (np.ndarray): Lower bound of prediction interval.
        y_upper (np.ndarray): Upper bound of prediction interval.
        nominal_coverage (float): Claimed coverage (e.g., 0.90 for 90% PI).

    Returns:
        Dict with 'empirical_coverage', 'mean_width', 'coverage_gap'.
        A well-calibrated interval has empirical_coverage ≈ nominal_coverage.
    """
    covered = (y_true >= y_lower) & (y_true <= y_upper)
    empirical_coverage = float(np.mean(covered))
    mean_width = float(np.mean(y_upper - y_lower))
    return {
        "empirical_coverage": empirical_coverage,
        "nominal_coverage": nominal_coverage,
        "coverage_gap": empirical_coverage - nominal_coverage,
        "mean_width": mean_width,
    }


def top_n_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int,
) -> float:
    """Compute the fraction of actual top-N players that were predicted top-N.

    Fantasy relevance: for lineup decisions, correctly identifying the
    top-12 at a position matters more than absolute error.

    Args:
        y_true (np.ndarray): Actual fantasy point totals.
        y_pred (np.ndarray): Predicted fantasy point totals.
        n (int): Number of top players to evaluate.

    Returns:
        Fraction of actual top-N players appearing in predicted top-N.
    """
    if len(y_true) < n:
        logger.warning("Fewer than {} observations; top-N accuracy may be noisy.", n)
        n = len(y_true)

    actual_top_n = set(np.argsort(y_true)[-n:])
    predicted_top_n = set(np.argsort(y_pred)[-n:])
    overlap = len(actual_top_n & predicted_top_n)
    return float(overlap / n)


def pairwise_ranking_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """Fraction of player pairs correctly ordered by the model.

    Equivalent to the area under the ROC curve for pairwise classification.
    1.0 = perfect ranking, 0.5 = random.

    Args:
        y_true (np.ndarray): Actual values.
        y_pred (np.ndarray): Predicted values.

    Returns:
        Pairwise accuracy in [0, 1].
    """
    n = len(y_true)
    if n < 2:
        return float("nan")

    # Vectorized comparison over all pairs
    true_diff = y_true[:, None] - y_true[None, :]  # (n, n)
    pred_diff = y_pred[:, None] - y_pred[None, :]
    # Count pairs where the sign of the difference agrees
    sign_agree = np.sign(true_diff) == np.sign(pred_diff)
    # Exclude diagonal and tied pairs (true_diff == 0)
    valid_pairs = true_diff != 0
    if valid_pairs.sum() == 0:
        return float("nan")
    return float(sign_agree[valid_pairs].mean())


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_p10: np.ndarray | None = None,
    y_p90: np.ndarray | None = None,
    top_ns: list[int] | None = None,
) -> dict[str, float]:
    """Compute the full evaluation suite for a set of predictions.

    Args:
        y_true (np.ndarray): Actual fantasy point totals.
        y_pred (np.ndarray): Mean/median point predictions.
        y_p10 (np.ndarray | None): 10th-percentile predictions for interval checks.
        y_p90 (np.ndarray | None): 90th-percentile predictions for interval checks.
        top_ns (list[int] | None): Top-N thresholds to evaluate. Defaults to
            [5, 10, 12, 24, 36].

    Returns:
        Dict mapping metric name -> value. All metrics are computed on the
        provided arrays; no filtering or stratification is applied here.
    """
    ns = top_ns or [5, 10, 12, 24, 36]
    metrics: dict[str, float] = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mbe": mean_bias_error(y_true, y_pred),
        "spearman_rho": spearman_rank_correlation(y_true, y_pred),
        "pairwise_accuracy": pairwise_ranking_accuracy(y_true, y_pred),
    }

    for n in ns:
        metrics[f"top{n}_accuracy"] = top_n_accuracy(y_true, y_pred, n)

    if y_p10 is not None and y_p90 is not None:
        pi_80 = prediction_interval_coverage(y_true, y_p10, y_p90, 0.80)
        metrics.update({
            "pi80_coverage": pi_80["empirical_coverage"],
            "pi80_mean_width": pi_80["mean_width"],
            "pi80_coverage_gap": pi_80["coverage_gap"],
        })

    return metrics
