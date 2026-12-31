"""Prediction calibration diagnostics.

Computes reliability diagrams and calibration metrics for probabilistic
predictions. A well-calibrated model's 80% prediction intervals should
contain the actual value 80% of the time.
"""

from __future__ import annotations

import numpy as np


def compute_calibration_curve(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reliability diagram data: predicted vs observed quantile bins.

    Args:
        y_true (np.ndarray): Actual target values.
        y_pred_mean (np.ndarray): Predicted mean values.
        n_bins (int): Number of bins for the reliability diagram.

    Returns:
        Tuple of (bin_centers, observed_fracs) arrays.
    """
    quantile_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (quantile_edges[:-1] + quantile_edges[1:]) / 2

    pred_quantile_bins = np.digitize(
        np.argsort(y_pred_mean) / len(y_pred_mean), quantile_edges[:-1]
    ) - 1
    pred_quantile_bins = np.clip(pred_quantile_bins, 0, n_bins - 1)

    observed_fracs = np.zeros(n_bins)
    for b in range(n_bins):
        mask = pred_quantile_bins == b
        if mask.sum() > 0:
            observed_fracs[b] = y_true[mask].mean() / max(y_true.mean(), 1e-9)

    return bin_centers, observed_fracs


def compute_interval_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    nominal_coverage: float = 0.80,
) -> dict[str, float]:
    """Compute actual coverage rate of a prediction interval.

    A well-calibrated 80% interval should contain the actual value
    in approximately 80% of cases.

    Args:
        y_true (np.ndarray): Actual target values.
        y_lower (np.ndarray): Lower bound of prediction interval.
        y_upper (np.ndarray): Upper bound of prediction interval.
        nominal_coverage (float): Claimed coverage (e.g., 0.80 for 80%).

    Returns:
        Dict with 'coverage', 'coverage_error', 'mean_width', 'winkler_score'.
    """
    inside = ((y_true >= y_lower) & (y_true <= y_upper)).astype(float)
    coverage = inside.mean()
    mean_width = (y_upper - y_lower).mean()
    alpha = 1.0 - nominal_coverage

    # Winkler interval score: width + 2/alpha * penalty for misses
    lower_pen = np.where(y_true < y_lower, (y_lower - y_true) * 2 / alpha, 0.0)
    upper_pen = np.where(y_true > y_upper, (y_true - y_upper) * 2 / alpha, 0.0)
    winkler = mean_width + lower_pen.mean() + upper_pen.mean()

    return {
        "coverage": float(coverage),
        "coverage_error": float(coverage - nominal_coverage),
        "mean_width": float(mean_width),
        "winkler_score": float(winkler),
    }


def compute_sharpness(y_lower: np.ndarray, y_upper: np.ndarray) -> float:
    """Compute mean prediction interval width (sharpness).

    Narrower intervals are better given the same coverage.

    Args:
        y_lower (np.ndarray): Lower bound of prediction intervals.
        y_upper (np.ndarray): Upper bound of prediction intervals.

    Returns:
        Mean interval width.
    """
    return float((y_upper - y_lower).mean())


def compute_crps_gaussian(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """Compute CRPS assuming Gaussian predictive distribution.

    CRPS (Continuous Ranked Probability Score) is a proper scoring rule
    that rewards sharp, calibrated probabilistic predictions.

    Args:
        y_true (np.ndarray): Actual observations.
        y_pred (np.ndarray): Predicted means.
        sigma (np.ndarray): Predicted standard deviations.

    Returns:
        Mean CRPS across all observations.
    """
    from scipy.stats import norm  # type: ignore[import]

    sigma = np.maximum(sigma, 1e-6)
    z = (y_true - y_pred) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(crps.mean())
