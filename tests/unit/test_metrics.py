"""Unit tests for evaluation metrics.

Tests verify correctness of all metric functions against known results,
edge cases (zero variance, ties, small samples), and that the full
compute_all_metrics() suite returns expected keys.
"""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.evaluation.metrics import (
    compute_all_metrics,
    mean_absolute_error,
    mean_bias_error,
    pairwise_ranking_accuracy,
    prediction_interval_coverage,
    quantile_pinball_loss,
    root_mean_squared_error,
    spearman_rank_correlation,
    top_n_accuracy,
)


class TestMeanAbsoluteError:
    """Tests for mean_absolute_error."""

    def test_perfect_predictions_return_zero(self):
        """Perfect predictions yield MAE of 0."""
        y = np.array([10.0, 20.0, 15.0])
        assert mean_absolute_error(y, y) == pytest.approx(0.0)

    def test_known_mae(self):
        """MAE is correct for known inputs."""
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 18.0])
        # |10-12| + |20-18| / 2 = 2.0
        assert mean_absolute_error(y_true, y_pred) == pytest.approx(2.0)

    def test_asymmetric_errors(self):
        """MAE treats over- and under-projection equally."""
        y_true = np.array([10.0, 10.0])
        y_pred = np.array([15.0, 5.0])  # +5 and -5
        assert mean_absolute_error(y_true, y_pred) == pytest.approx(5.0)


class TestRootMeanSquaredError:
    """Tests for root_mean_squared_error."""

    def test_perfect_predictions(self):
        """Perfect predictions yield RMSE of 0."""
        y = np.array([5.0, 10.0, 15.0])
        assert root_mean_squared_error(y, y) == pytest.approx(0.0)

    def test_rmse_penalizes_large_errors(self):
        """RMSE penalizes large errors more than MAE."""
        y_true = np.array([10.0, 10.0])
        y_pred_a = np.array([12.0, 12.0])  # uniform 2-pt error
        y_pred_b = np.array([10.0, 14.0])  # concentrated 4-pt error
        mae_a = mean_absolute_error(y_true, y_pred_a)
        mae_b = mean_absolute_error(y_true, y_pred_b)
        rmse_a = root_mean_squared_error(y_true, y_pred_a)
        rmse_b = root_mean_squared_error(y_true, y_pred_b)
        assert mae_a == pytest.approx(mae_b)   # same MAE
        assert rmse_b > rmse_a                  # but b has higher RMSE


class TestMeanBiasError:
    """Tests for mean_bias_error."""

    def test_positive_bias_when_overprojecting(self):
        """Positive MBE when predictions exceed actuals."""
        y_true = np.array([10.0, 10.0])
        y_pred = np.array([15.0, 15.0])
        assert mean_bias_error(y_true, y_pred) == pytest.approx(5.0)

    def test_zero_bias_for_unbiased_model(self):
        """Zero MBE when over- and under-projections cancel."""
        y_true = np.array([10.0, 10.0])
        y_pred = np.array([12.0, 8.0])
        assert mean_bias_error(y_true, y_pred) == pytest.approx(0.0)


class TestSpearmanRankCorrelation:
    """Tests for spearman_rank_correlation."""

    def test_perfect_ranking(self):
        """Perfect rank ordering returns rho = 1.0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([10.0, 20.0, 30.0, 40.0])
        assert spearman_rank_correlation(y_true, y_pred) == pytest.approx(1.0)

    def test_reverse_ranking(self):
        """Perfectly reversed ordering returns rho = -1.0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([40.0, 30.0, 20.0, 10.0])
        assert spearman_rank_correlation(y_true, y_pred) == pytest.approx(-1.0)


class TestTopNAccuracy:
    """Tests for top_n_accuracy."""

    def test_perfect_top3_accuracy(self):
        """When predicted and actual top-3 match perfectly, accuracy = 1.0."""
        y_true = np.array([1.0, 2.0, 5.0, 10.0, 8.0])
        y_pred = np.array([1.0, 2.0, 5.0, 10.0, 8.0])
        assert top_n_accuracy(y_true, y_pred, n=3) == pytest.approx(1.0)

    def test_no_overlap(self):
        """Zero overlap yields accuracy = 0.0."""
        # Actual top-3: indices 0,1,2 (10,9,8). Predicted top-3: indices 3,4,2 ... fix data.
        # Actual top-3: indices 0,1,2. Predicted top-3: indices 3,4 and NOT 0,1,2.
        # Use 5 players where actual top 3 are idx 0,1,2 and predicted top 3 are idx 2,3,4
        # Actual top 3: 10,9,8 => indices 0,1,2. Predicted top 3: 15,12,10 => indices 3,4,2
        # idx 2 appears in both — still 1/3 overlap. Need completely different top 3.
        # Actual top 3: indices 0,1,2 (10,9,8). Predicted rank order assigns top 3 as 3,4,5.
        y_true = np.array([10.0, 9.0, 8.0, 1.0, 2.0, 3.0])
        # Predicted top 3 by sorted order: indices 3,4,5 (scores 20,19,18)
        y_pred = np.array([1.0, 2.0, 3.0, 20.0, 19.0, 18.0])
        assert top_n_accuracy(y_true, y_pred, n=3) == pytest.approx(0.0)

    def test_partial_overlap(self):
        """Two of three top players correctly identified yields 2/3."""
        y_true = np.array([10.0, 9.0, 8.0, 7.0, 1.0])
        # Actual top 3: indices 0, 1, 2 (scores 10, 9, 8)
        # Predicted top 3: indices 0, 1, 3 (scores 10.0, 9.0, 7.0)
        y_pred = np.array([10.0, 9.0, 1.0, 7.0, 0.5])
        assert top_n_accuracy(y_true, y_pred, n=3) == pytest.approx(2 / 3)


class TestPairwiseRankingAccuracy:
    """Tests for pairwise_ranking_accuracy."""

    def test_perfect_ranking(self):
        """Perfect pairwise ordering = 1.0."""
        y = np.array([1.0, 2.0, 3.0])
        assert pairwise_ranking_accuracy(y, y) == pytest.approx(1.0)

    def test_all_ties_returns_nan(self):
        """All-tied actuals return NaN (no valid pairs)."""
        y_true = np.array([5.0, 5.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        result = pairwise_ranking_accuracy(y_true, y_pred)
        assert np.isnan(result)


class TestPredictionIntervalCoverage:
    """Tests for prediction_interval_coverage."""

    def test_perfect_coverage(self):
        """Intervals that contain all actuals have 100% empirical coverage."""
        y_true = np.array([5.0, 10.0, 15.0])
        y_lower = np.array([0.0, 0.0, 0.0])
        y_upper = np.array([100.0, 100.0, 100.0])
        result = prediction_interval_coverage(y_true, y_lower, y_upper, 0.90)
        assert result["empirical_coverage"] == pytest.approx(1.0)

    def test_zero_coverage(self):
        """Intervals that miss all actuals have 0% empirical coverage."""
        y_true = np.array([50.0, 50.0])
        y_lower = np.array([0.0, 0.0])
        y_upper = np.array([10.0, 10.0])
        result = prediction_interval_coverage(y_true, y_lower, y_upper, 0.80)
        assert result["empirical_coverage"] == pytest.approx(0.0)


class TestComputeAllMetrics:
    """Tests for compute_all_metrics integration."""

    def test_returns_expected_keys(self):
        """compute_all_metrics returns all expected metric keys."""
        y_true = np.arange(30, dtype=float)
        y_pred = y_true + np.random.default_rng(0).normal(0, 2, 30)
        metrics = compute_all_metrics(y_true, y_pred, top_ns=[5, 12])
        required_keys = ["mae", "rmse", "mbe", "spearman_rho", "pairwise_accuracy",
                         "top5_accuracy", "top12_accuracy"]
        for key in required_keys:
            assert key in metrics, f"Missing key: {key}"

    def test_metrics_are_finite(self):
        """All metrics should be finite for well-behaved inputs."""
        rng = np.random.default_rng(42)
        y_true = rng.normal(10, 5, 50).clip(0)
        y_pred = y_true + rng.normal(0, 2, 50)
        metrics = compute_all_metrics(y_true, y_pred)
        for key, val in metrics.items():
            assert np.isfinite(val), f"Metric '{key}' is not finite: {val}"
