"""Tests for the threshold probability engine."""

from __future__ import annotations

import pytest

from nfl_intelligence.player_models.stat_distributions import PredictionDistribution, StatFamily
from nfl_intelligence.player_models.threshold_engine import (
    ThresholdDirection,
    ThresholdQuery,
    ThresholdResult,
    batch_threshold_probabilities,
    compute_threshold_probability,
)


def _dist(mean: float = 100.0, p10: float = 70.0, p90: float = 130.0) -> PredictionDistribution:
    sigma = (p90 - p10) / (2 * 1.282)
    return PredictionDistribution(
        mean=mean,
        median=mean,
        std=sigma,
        p10=p10,
        p25=mean - 0.674 * sigma,
        p75=mean + 0.674 * sigma,
        p90=p90,
        prob_zero=0.0,
        stat_col="passing_yards",
        family=StatFamily.continuous,
        n_train=500,
    )


class TestComputeThresholdProbability:
    def test_over_below_mean_gt_half(self) -> None:
        """P(Y > 50) for dist centered at 100 should be > 0.5."""
        result = compute_threshold_probability(
            _dist(mean=100.0), ThresholdQuery(line=50.0, direction=ThresholdDirection.over)
        )
        assert result.probability > 0.5

    def test_over_above_mean_lt_half(self) -> None:
        """P(Y > 150) for dist centered at 100 should be < 0.5."""
        result = compute_threshold_probability(
            _dist(mean=100.0), ThresholdQuery(line=150.0, direction=ThresholdDirection.over)
        )
        assert result.probability < 0.5

    def test_under_complements_over(self) -> None:
        """P(Y < t) + P(Y > t) ≈ 1 for continuous."""
        dist = _dist()
        q_over = ThresholdQuery(line=100.0, direction=ThresholdDirection.over)
        q_under = ThresholdQuery(line=100.0, direction=ThresholdDirection.under)
        p_over = compute_threshold_probability(dist, q_over).probability
        p_under = compute_threshold_probability(dist, q_under).probability
        assert abs(p_over + p_under - 1.0) < 0.01

    def test_between_positive(self) -> None:
        """P(80 < Y < 120) for dist at 100 should be substantial."""
        result = compute_threshold_probability(
            _dist(),
            ThresholdQuery(line=80.0, direction=ThresholdDirection.between, line_hi=120.0),
        )
        assert result.probability > 0.3

    def test_between_missing_line_hi_raises(self) -> None:
        """'between' without line_hi should raise ValueError."""
        with pytest.raises(ValueError, match="line_hi"):
            compute_threshold_probability(
                _dist(), ThresholdQuery(line=80.0, direction=ThresholdDirection.between)
            )

    def test_exactly_nonzero(self) -> None:
        """P(Y == 1) for a touchdown dist should be nonzero."""
        td_dist = PredictionDistribution(
            mean=0.5, median=0, std=0.6, p10=0.0, p25=0.0, p75=1.0, p90=1.5,
            prob_zero=0.5, stat_col="rushing_tds", family=StatFamily.zero_inflated_count, n_train=200
        )
        result = compute_threshold_probability(
            td_dist, ThresholdQuery(line=1.0, direction=ThresholdDirection.exactly)
        )
        assert result.probability > 0.0

    def test_result_probability_in_01(self) -> None:
        """Probability must always be in [0, 1]."""
        for line in [-100.0, 0.0, 50.0, 100.0, 300.0, 1000.0]:
            result = compute_threshold_probability(
                _dist(), ThresholdQuery(line=line, direction=ThresholdDirection.over)
            )
            assert 0.0 <= result.probability <= 1.0


class TestBatchThresholdProbabilities:
    def test_batch_shape(self) -> None:
        """Batch should return len(dists) x len(queries) results."""
        dists = [_dist(), _dist(mean=120.0), _dist(mean=80.0)]
        queries = [
            ThresholdQuery(line=100.0),
            ThresholdQuery(line=249.5),
        ]
        results = batch_threshold_probabilities(dists, queries)
        assert len(results) == 3
        for row in results:
            assert len(row) == 2
