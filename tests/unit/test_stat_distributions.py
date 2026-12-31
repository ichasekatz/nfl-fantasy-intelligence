"""Tests for StatDistributionModel and PredictionDistribution."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.player_models.stat_distributions import (
    PredictionDistribution,
    StatDistributionModel,
    StatFamily,
)


def _make_distribution(
    mean: float = 15.0,
    std: float = 5.0,
    p10: float = 8.0,
    p90: float = 22.0,
    stat_col: str = "receiving_yards",
) -> PredictionDistribution:
    return PredictionDistribution(
        mean=mean,
        median=mean,
        std=std,
        p10=p10,
        p25=mean - 0.674 * std,
        p75=mean + 0.674 * std,
        p90=p90,
        prob_zero=0.0,
        stat_col=stat_col,
        family=StatFamily.continuous,
        n_train=1000,
    )


class TestPredictionDistributionThresholds:
    def test_prob_over_above_mean_lt_half(self) -> None:
        """P(Y > mean) should be ~0.5 for symmetric distribution."""
        dist = _make_distribution(mean=15.0)
        prob = dist.prob_over(15.0)
        assert 0.3 < prob < 0.7

    def test_prob_over_zero_near_one(self) -> None:
        """P(Y > 0) for a dist centered at 15 with std 5 should be near 1."""
        dist = _make_distribution(mean=15.0, std=5.0)
        assert dist.prob_over(0.0) > 0.99

    def test_prob_under_plus_prob_over_near_one(self) -> None:
        """P(Y < t) + P(Y > t) ≈ 1 (continuous)."""
        dist = _make_distribution()
        for threshold in [5.0, 15.0, 25.0]:
            total = dist.prob_over(threshold) + dist.prob_under(threshold)
            assert abs(total - 1.0) < 0.01

    def test_prob_between_positive(self) -> None:
        """P(10 < Y < 20) should be positive for dist centered at 15."""
        dist = _make_distribution(mean=15.0, std=5.0)
        prob = dist.prob_between(10.0, 20.0)
        assert prob > 0.3

    def test_threshold_probs_precomputed(self) -> None:
        """Pre-stored threshold probs are returned directly."""
        dist = _make_distribution()
        dist.threshold_probs = {249.5: 0.42}
        assert dist.prob_over(249.5) == pytest.approx(0.42)


class TestStatDistributionModel:
    def _make_data(self, n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, 5))
        y = np.maximum(0, X[:, 0] * 20 + X[:, 1] * 5 + 50 + rng.standard_normal(n) * 10)
        return X, y

    def test_fit_returns_self(self) -> None:
        X, y = self._make_data()
        model = StatDistributionModel("receiving_yards", n_estimators=50)
        result = model.fit(X, y)
        assert result is model

    def test_predict_distribution_length(self) -> None:
        """Should return one distribution per row."""
        X_train, y_train = self._make_data()
        model = StatDistributionModel("receiving_yards", n_estimators=50)
        model.fit(X_train, y_train)
        X_test = X_train[:10]
        dists = model.predict_distribution(X_test)
        assert len(dists) == 10

    def test_predict_has_required_fields(self) -> None:
        """Each distribution should have mean, std, p10, p90."""
        X_train, y_train = self._make_data()
        model = StatDistributionModel("passing_yards", n_estimators=50)
        model.fit(X_train, y_train)
        dist = model.predict_distribution(X_train[:1])[0]
        assert np.isfinite(dist.mean)
        assert np.isfinite(dist.std)
        assert np.isfinite(dist.p10)
        assert np.isfinite(dist.p90)
        assert dist.p10 <= dist.p90

    def test_predict_raises_before_fit(self) -> None:
        X, _ = self._make_data()
        model = StatDistributionModel("rushing_yards")
        with pytest.raises(RuntimeError, match="fit"):
            model.predict_distribution(X[:1])

    def test_threshold_probs_computed(self) -> None:
        """With thresholds specified, threshold_probs should be populated."""
        X_train, y_train = self._make_data()
        model = StatDistributionModel("receiving_yards", n_estimators=50)
        model.fit(X_train, y_train)
        dists = model.predict_distribution(X_train[:3], thresholds=[30.0, 60.0])
        for dist in dists:
            assert 30.0 in dist.threshold_probs
            assert 60.0 in dist.threshold_probs
            assert 0 <= dist.threshold_probs[30.0] <= 1
