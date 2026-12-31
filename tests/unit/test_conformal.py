"""Tests for split-conformal prediction module."""

import numpy as np
import pytest

from nfl_intelligence.calibration.conformal import (
    SplitConformalPredictor,
    compute_nonconformity_scores,
    conformal_intervals,
    conformal_quantile,
    evaluate_coverage,
    multi_level_conformal,
)


class TestNonconformityScores:
    def test_basic(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.5, 4.0])
        scores = compute_nonconformity_scores(y_true, y_pred)
        np.testing.assert_array_almost_equal(scores, [0.5, 0.5, 1.0])

    def test_perfect_pred_gives_zeros(self):
        y = np.array([5.0, 10.0, 15.0])
        scores = compute_nonconformity_scores(y, y)
        assert scores.max() < 1e-9

    def test_non_negative(self):
        rng = np.random.default_rng(0)
        y_true = rng.normal(50, 20, 200)
        y_pred = y_true + rng.normal(0, 5, 200)
        scores = compute_nonconformity_scores(y_true, y_pred)
        assert (scores >= 0).all()


class TestConformalQuantile:
    def test_alpha_10_gives_90pct_quantile(self):
        scores = np.arange(1, 101, dtype=float)
        q = conformal_quantile(scores, alpha=0.10)
        # Should be close to the 90th-ish quantile, with the ceil(n+1)(1-alpha)/n correction
        assert q >= np.quantile(scores, 0.90)

    def test_smaller_alpha_larger_q(self):
        scores = np.arange(1, 201, dtype=float)
        q05 = conformal_quantile(scores, alpha=0.05)
        q20 = conformal_quantile(scores, alpha=0.20)
        assert q05 >= q20

    def test_alpha_half_gives_median_ish(self):
        scores = np.arange(1, 101, dtype=float)
        q = conformal_quantile(scores, alpha=0.50)
        assert q <= np.median(scores) + 2  # within 2 of median

    def test_clamped_to_1(self):
        # Very small n → level could exceed 1.0 → clamp
        scores = np.array([1.0, 2.0])
        q = conformal_quantile(scores, alpha=0.01)
        assert np.isfinite(q)


class TestConformalIntervals:
    def test_symmetric(self):
        y_pred = np.array([10.0, 20.0, 30.0])
        q = 5.0
        lower, upper = conformal_intervals(y_pred, q)
        np.testing.assert_array_almost_equal(lower, [5.0, 15.0, 25.0])
        np.testing.assert_array_almost_equal(upper, [15.0, 25.0, 35.0])

    def test_width_equals_2q(self):
        y_pred = np.ones(50)
        q = 3.5
        lower, upper = conformal_intervals(y_pred, q)
        np.testing.assert_allclose(upper - lower, 2 * q, atol=1e-9)


class TestSplitConformalPredictor:
    def test_fit_stores_q_hat(self):
        rng = np.random.default_rng(1)
        y_true = rng.normal(60, 20, 100)
        y_pred = y_true + rng.normal(0, 5, 100)
        cp = SplitConformalPredictor(alpha=0.10)
        cp.fit(y_true, y_pred)
        assert cp.q_hat is not None
        assert cp.q_hat > 0

    def test_marginal_coverage_90pct(self):
        rng = np.random.default_rng(2)
        n_calib = 500
        n_test = 1000
        y_calib = rng.normal(70, 25, n_calib)
        pred_calib = y_calib + rng.normal(0, 8, n_calib)
        y_test = rng.normal(70, 25, n_test)
        pred_test = y_test + rng.normal(0, 8, n_test)

        cp = SplitConformalPredictor(alpha=0.10)
        cp.fit(y_calib, pred_calib)
        lower, upper = cp.predict_interval(pred_test)
        coverage = float(((y_test >= lower) & (y_test <= upper)).mean())
        # Should be >= 90% (slight variance allowed)
        assert coverage >= 0.88

    def test_raises_if_not_fitted(self):
        cp = SplitConformalPredictor()
        with pytest.raises(RuntimeError):
            cp.predict_interval(np.array([1.0, 2.0]))

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            SplitConformalPredictor(alpha=1.5)

    def test_coverage_target_property(self):
        cp = SplitConformalPredictor(alpha=0.20)
        assert cp.coverage_target == pytest.approx(0.80)


class TestEvaluateCoverage:
    def test_perfect_coverage(self):
        y_true = np.array([5.0, 10.0, 15.0])
        lower = y_true - 1
        upper = y_true + 1
        result = evaluate_coverage(y_true, lower, upper)
        assert result["empirical_coverage"] == pytest.approx(1.0)

    def test_zero_coverage(self):
        y_true = np.array([5.0, 10.0, 15.0])
        lower = y_true + 100
        upper = y_true + 200
        result = evaluate_coverage(y_true, lower, upper)
        assert result["empirical_coverage"] == pytest.approx(0.0)

    def test_coverage_error_sign(self):
        y_true = np.array([1.0] * 10)
        lower = y_true - 1
        upper = y_true + 1
        result = evaluate_coverage(y_true, lower, upper, nominal_coverage=0.80)
        # Empirical = 1.0, nominal = 0.80 → error > 0
        assert result["coverage_error"] > 0

    def test_avg_width(self):
        y_true = np.zeros(5)
        lower = y_true - 3
        upper = y_true + 3
        result = evaluate_coverage(y_true, lower, upper)
        assert result["avg_width"] == pytest.approx(6.0)


class TestMultiLevelConformal:
    def test_returns_all_alphas(self):
        rng = np.random.default_rng(10)
        y_calib = rng.normal(50, 15, 200)
        pred_calib = y_calib + rng.normal(0, 5, 200)
        y_test = rng.normal(50, 15, 50)

        alphas = (0.10, 0.20, 0.50)
        result = multi_level_conformal(y_calib, pred_calib, y_test, alphas=alphas)
        assert set(result.keys()) == set(alphas)

    def test_smaller_alpha_wider_interval(self):
        rng = np.random.default_rng(11)
        y_calib = rng.normal(50, 15, 300)
        pred_calib = y_calib + rng.normal(0, 5, 300)
        y_test = np.zeros(50)

        result = multi_level_conformal(y_calib, pred_calib, y_test, alphas=(0.05, 0.50))
        low05, high05 = result[0.05]
        low50, high50 = result[0.50]
        width05 = float((high05 - low05).mean())
        width50 = float((high50 - low50).mean())
        assert width05 >= width50
