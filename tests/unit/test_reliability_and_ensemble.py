"""Tests for calibration reliability diagnostics and weighted average ensemble."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from nfl_intelligence.calibration.reliability import (
    compute_calibration_curve,
    compute_crps_gaussian,
    compute_interval_coverage,
    compute_sharpness,
)
from nfl_intelligence.ensembles.weighted_average import WeightedAverageEnsemble


# ---------------------------------------------------------------------------
# Reliability / calibration diagnostics
# ---------------------------------------------------------------------------

class TestComputeIntervalCoverage:
    def test_perfect_coverage(self):
        y = np.array([5.0, 10.0, 15.0])
        lower = y - 1.0
        upper = y + 1.0
        result = compute_interval_coverage(y, lower, upper, nominal_coverage=0.80)
        assert result["coverage"] == pytest.approx(1.0)

    def test_zero_coverage(self):
        y = np.array([5.0, 10.0, 15.0])
        result = compute_interval_coverage(y, y + 10, y + 20, nominal_coverage=0.80)
        assert result["coverage"] == pytest.approx(0.0)

    def test_coverage_error_sign(self):
        # 100% coverage vs 80% nominal → positive error
        y = np.array([5.0, 10.0, 15.0])
        result = compute_interval_coverage(y, y - 1, y + 1, nominal_coverage=0.80)
        assert result["coverage_error"] > 0

    def test_winkler_includes_miss_penalty(self):
        y = np.ones(5) * 10.0
        # Interval brackets the actual value
        inside = compute_interval_coverage(y, y - 1, y + 1, nominal_coverage=0.8)
        # Interval misses: same width but actual is outside → penalty added
        outside = compute_interval_coverage(y, y + 1, y + 3, nominal_coverage=0.8)
        # Outside interval should have higher winkler (penalty for miss)
        assert outside["winkler_score"] > inside["winkler_score"]

    def test_mean_width(self):
        y = np.zeros(5)
        result = compute_interval_coverage(y, y - 2.0, y + 2.0)
        assert result["mean_width"] == pytest.approx(4.0)


class TestComputeSharpness:
    def test_sharpness_equals_mean_width(self):
        lower = np.zeros(5)
        upper = np.ones(5) * 6.0
        assert compute_sharpness(lower, upper) == pytest.approx(6.0)


class TestComputeCrpsGaussian:
    def test_crps_zero_for_perfect_point_pred(self):
        y = np.array([10.0, 20.0, 30.0])
        crps = compute_crps_gaussian(y, y, sigma=np.full(3, 1e-6))
        assert crps < 0.01

    def test_crps_positive(self):
        y = np.array([10.0, 20.0, 30.0])
        crps = compute_crps_gaussian(y, y + 5, sigma=np.ones(3) * 3.0)
        assert crps > 0

    def test_crps_lower_for_better_prediction(self):
        y = np.ones(50) * 15.0
        crps_good = compute_crps_gaussian(y, y + 1.0, sigma=np.ones(50) * 2.0)
        crps_bad = compute_crps_gaussian(y, y + 10.0, sigma=np.ones(50) * 2.0)
        assert crps_good < crps_bad


class TestComputeCalibrationCurve:
    def test_returns_two_arrays(self):
        y = np.arange(20, dtype=float)
        centers, fracs = compute_calibration_curve(y, y + 0.1, n_bins=5)
        assert len(centers) == 5
        assert len(fracs) == 5


# ---------------------------------------------------------------------------
# Weighted average ensemble
# ---------------------------------------------------------------------------

class TestWeightedAverageEnsemble:
    def _make_xy(self, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(99)
        X = rng.random((n, 2))
        y = 3 * X[:, 0] + X[:, 1] + rng.normal(0, 0.5, n)
        return X, y

    def test_equal_weights_by_default(self):
        X, y = self._make_xy()
        m1, m2 = Ridge(), Ridge()
        ens = WeightedAverageEnsemble([m1, m2])
        ens.fit(X, y)
        preds = ens.predict(X)
        assert preds.shape == (len(X),)
        # With equal weights: (m1.pred + m2.pred) / 2 == ens.pred
        expected = (m1.predict(X) + m2.predict(X)) / 2
        np.testing.assert_allclose(preds, expected, rtol=1e-5)

    def test_explicit_weights_normalized(self):
        X, y = self._make_xy()
        m1, m2 = Ridge(), Ridge()
        ens = WeightedAverageEnsemble([m1, m2], weights=[1.0, 3.0])
        ens.fit(X, y)
        # Weights should sum to 1 internally
        assert np.isclose(ens._fitted_weights.sum(), 1.0)
        assert np.isclose(ens._fitted_weights[1], 0.75)

    def test_optimize_weights(self):
        X, y = self._make_xy(80)
        m1, m2 = Ridge(alpha=1.0), Ridge(alpha=100.0)
        ens = WeightedAverageEnsemble([m1, m2], optimize_weights=True)
        ens.fit(X[:60], y[:60], X_val=X[60:], y_val=y[60:])
        # Optimized weights should be non-negative and sum to ~1
        assert all(w >= 0 for w in ens._fitted_weights)
        assert np.isclose(ens._fitted_weights.sum(), 1.0)

    def test_predict_before_fit_uses_equal_weights(self):
        X, y = self._make_xy()
        m1 = Ridge().fit(X, y)
        m2 = Ridge().fit(X, y)
        ens = WeightedAverageEnsemble([m1, m2])
        # _fitted_weights is None — predict should still work
        preds = ens.predict(X)
        assert preds.shape == (len(X),)
