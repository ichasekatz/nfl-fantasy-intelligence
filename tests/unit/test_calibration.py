"""Tests for prediction calibration diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.calibration.reliability import (
    compute_interval_coverage,
    compute_sharpness,
    compute_calibration_curve,
)


class TestComputeIntervalCoverage:
    def test_perfect_coverage(self) -> None:
        """When all actuals are within the interval, coverage = 1.0."""
        y_true = np.array([5.0, 10.0, 15.0, 20.0])
        y_lower = np.array([0.0, 5.0, 10.0, 15.0])
        y_upper = np.array([10.0, 15.0, 20.0, 25.0])
        result = compute_interval_coverage(y_true, y_lower, y_upper, nominal_coverage=0.80)
        assert result["coverage"] == pytest.approx(1.0)

    def test_zero_coverage(self) -> None:
        """When all actuals are outside the interval, coverage = 0.0."""
        y_true = np.array([100.0, 200.0, 300.0])
        y_lower = np.array([0.0, 0.0, 0.0])
        y_upper = np.array([1.0, 1.0, 1.0])
        result = compute_interval_coverage(y_true, y_lower, y_upper, nominal_coverage=0.80)
        assert result["coverage"] == pytest.approx(0.0)

    def test_partial_coverage(self) -> None:
        """Coverage should match fraction inside the interval."""
        y_true = np.array([1.0, 10.0, 1.0, 10.0])
        y_lower = np.array([0.0, 0.0, 0.0, 0.0])
        y_upper = np.array([5.0, 5.0, 5.0, 5.0])
        result = compute_interval_coverage(y_true, y_lower, y_upper)
        assert result["coverage"] == pytest.approx(0.5)

    def test_coverage_error_sign(self) -> None:
        """Undercoverage should produce negative coverage_error."""
        y_true = np.array([50.0, 50.0])  # all outside
        result = compute_interval_coverage(
            y_true, np.zeros(2), np.ones(2), nominal_coverage=0.80
        )
        assert result["coverage_error"] < 0

    def test_winkler_score_positive(self) -> None:
        """Winkler score should always be positive."""
        y_true = np.random.default_rng(0).uniform(0, 30, 50)
        y_lower = y_true - 5
        y_upper = y_true + 5
        result = compute_interval_coverage(y_true, y_lower, y_upper)
        assert result["winkler_score"] > 0

    def test_mean_width_matches_interval_size(self) -> None:
        """Mean width should equal the constant interval size."""
        y_true = np.ones(10)
        y_lower = np.zeros(10)
        y_upper = np.full(10, 8.0)
        result = compute_interval_coverage(y_true, y_lower, y_upper)
        assert result["mean_width"] == pytest.approx(8.0)


class TestComputeSharpness:
    def test_constant_width(self) -> None:
        """Should return exact constant width."""
        result = compute_sharpness(np.zeros(5), np.full(5, 10.0))
        assert result == pytest.approx(10.0)

    def test_varying_width_mean(self) -> None:
        """Should return mean of varying widths."""
        y_lower = np.array([0.0, 0.0])
        y_upper = np.array([2.0, 4.0])
        result = compute_sharpness(y_lower, y_upper)
        assert result == pytest.approx(3.0)


class TestComputeCalibrationCurve:
    def test_returns_two_arrays(self) -> None:
        """Should return bin_centers and observed_fracs arrays."""
        y_true = np.random.default_rng(1).uniform(0, 25, 100)
        y_pred = y_true + np.random.default_rng(2).normal(0, 2, 100)
        centers, fracs = compute_calibration_curve(y_true, y_pred, n_bins=5)
        assert len(centers) == 5
        assert len(fracs) == 5

    def test_bin_centers_in_zero_one(self) -> None:
        """Bin centers should be in [0, 1]."""
        y_true = np.arange(10, dtype=float)
        y_pred = y_true + 0.1
        centers, _ = compute_calibration_curve(y_true, y_pred, n_bins=5)
        assert centers.min() >= 0.0
        assert centers.max() <= 1.0
