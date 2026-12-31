"""Tests for game simulation module."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.player_models.stat_distributions import PredictionDistribution, StatFamily
from nfl_intelligence.simulations.game_sim import (
    SimulatedPlayer,
    lineup_total_distribution,
    simulate_lineup,
    simulate_player,
)


def _make_dist(mean: float = 80.0, std: float = 30.0, prob_zero: float = 0.0) -> PredictionDistribution:
    p10 = mean - 1.282 * std
    p90 = mean + 1.282 * std
    return PredictionDistribution(
        stat_col="receiving_yards",
        family=StatFamily.continuous,
        n_train=500,
        mean=mean,
        median=mean,
        std=std,
        p10=max(p10, 0),
        p25=mean - 0.674 * std,
        p75=mean + 0.674 * std,
        p90=p90,
        prob_zero=prob_zero,
    )


class TestSimulatePlayer:
    def test_shape(self) -> None:
        dist = _make_dist()
        result = simulate_player("P1", "Josh Allen", dist, n_sims=1000)
        assert result.simulated_values.shape == (1000,)

    def test_mean_close_to_input(self) -> None:
        dist = _make_dist(mean=100.0, std=20.0)
        result = simulate_player("P1", "Josh Allen", dist, n_sims=50_000)
        assert abs(result.mean - 100.0) < 2.0

    def test_all_nonnegative(self) -> None:
        """Simulated values should never be negative (clipped at 0)."""
        dist = _make_dist(mean=5.0, std=50.0)
        result = simulate_player("P1", "X", dist, n_sims=5000)
        assert (result.simulated_values >= 0).all()

    def test_zero_inflation(self) -> None:
        """With prob_zero=0.5, roughly half the draws should be 0."""
        dist = _make_dist(mean=50.0, std=10.0, prob_zero=0.5)
        result = simulate_player("P1", "X", dist, n_sims=50_000)
        assert 0.40 < result.prob_zero < 0.60

    def test_prob_over(self) -> None:
        """P(X > threshold) should be consistent with Gaussian."""
        dist = _make_dist(mean=100.0, std=20.0)
        result = simulate_player("P1", "X", dist, n_sims=50_000)
        # P(X > 100) ≈ 0.5 for symmetric dist
        assert abs(result.prob_over(100.0) - 0.5) < 0.03

    def test_reproducible_with_seed(self) -> None:
        """Same seed should produce same result."""
        dist = _make_dist()
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        r1 = simulate_player("P1", "X", dist, n_sims=100, rng=rng1)
        r2 = simulate_player("P1", "X", dist, n_sims=100, rng=rng2)
        np.testing.assert_array_equal(r1.simulated_values, r2.simulated_values)


class TestSimulateLineup:
    def test_multiple_players(self) -> None:
        """Should simulate all players and return dict."""
        players = [
            ("P1", "Mahomes", _make_dist(300, 60)),
            ("P2", "Adams", _make_dist(80, 30)),
            ("P3", "Henry", _make_dist(90, 40)),
        ]
        result = simulate_lineup(players, n_sims=1000)
        assert set(result.keys()) == {"P1", "P2", "P3"}

    def test_total_distribution_shape(self) -> None:
        """Total distribution should have length n_sims."""
        players = [
            ("P1", "X", _make_dist(100, 20)),
            ("P2", "Y", _make_dist(50, 10)),
        ]
        sims = simulate_lineup(players, n_sims=5000)
        total = lineup_total_distribution(sims)
        assert total.shape == (5000,)

    def test_total_mean_sum(self) -> None:
        """Total distribution mean should ≈ sum of individual means."""
        players = [
            ("P1", "X", _make_dist(100, 10)),
            ("P2", "Y", _make_dist(50, 10)),
        ]
        sims = simulate_lineup(players, n_sims=50_000, seed=0)
        total = lineup_total_distribution(sims)
        assert abs(total.mean() - 150.0) < 3.0
