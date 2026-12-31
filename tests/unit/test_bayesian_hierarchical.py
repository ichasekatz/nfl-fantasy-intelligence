"""Tests for Bayesian hierarchical models (Beta-Binomial, Gamma-Poisson)."""

import numpy as np
import pytest

from nfl_intelligence.bayesian.hierarchical import (
    BetaPosterior,
    CarryRatePrior,
    GammaPosterior,
    TargetSharePrior,
    fit_priors_from_dataframe,
)


# ---------------------------------------------------------------------------
# BetaPosterior
# ---------------------------------------------------------------------------


class TestBetaPosterior:
    def test_mean_in_range(self):
        p = BetaPosterior(alpha=3.0, beta=7.0)
        assert 0 < p.mean < 1

    def test_mean_formula(self):
        p = BetaPosterior(alpha=2.0, beta=8.0)
        assert abs(p.mean - 0.2) < 1e-9

    def test_credible_interval_ordered(self):
        p = BetaPosterior(alpha=5.0, beta=5.0)
        lo, hi = p.credible_interval(0.90)
        assert lo < hi

    def test_credible_interval_contains_mean(self):
        p = BetaPosterior(alpha=10.0, beta=10.0)
        lo, hi = p.credible_interval(0.95)
        assert lo < p.mean < hi

    def test_prob_over(self):
        p = BetaPosterior(alpha=8.0, beta=2.0)
        # With alpha >> beta, P(rate > 0.5) should be high
        assert p.prob_over(0.5) > 0.9

    def test_prob_over_zero_is_one(self):
        p = BetaPosterior(alpha=3.0, beta=3.0)
        assert abs(p.prob_over(0.0) - 1.0) < 1e-6

    def test_sample_shape(self):
        p = BetaPosterior(alpha=3.0, beta=7.0)
        s = p.sample(1000)
        assert s.shape == (1000,)
        assert np.all(s >= 0) and np.all(s <= 1)


# ---------------------------------------------------------------------------
# TargetSharePrior
# ---------------------------------------------------------------------------


class TestTargetSharePrior:
    def test_fit_from_rates_valid(self):
        rates = np.random.default_rng(42).uniform(0.05, 0.35, 200)
        prior = TargetSharePrior.fit_from_rates(rates, position="WR")
        assert prior.alpha0 > 0
        assert prior.beta0 > 0

    def test_fit_from_rates_single_value(self):
        # Degenerate: all same rate → fallback to uniform
        rates = [0.2] * 50
        prior = TargetSharePrior.fit_from_rates(rates)
        # Should not raise, should produce valid prior
        assert prior.alpha0 > 0 and prior.beta0 > 0

    def test_update_basic(self):
        prior = TargetSharePrior(alpha0=2.0, beta0=8.0)
        post = prior.update(targets=5, team_targets=35, player_id="xyz")
        assert post.alpha == 7.0
        assert post.beta == 38.0
        assert post.player_id == "xyz"

    def test_update_mean_shifts_up(self):
        prior = TargetSharePrior(alpha0=2.0, beta0=8.0)
        post_before = prior.update(targets=0, team_targets=30)
        post_after = prior.update(targets=10, team_targets=30)
        assert post_after.mean > post_before.mean

    def test_update_validates_targets(self):
        prior = TargetSharePrior(alpha0=2.0, beta0=8.0)
        with pytest.raises(ValueError):
            prior.update(targets=10, team_targets=5)

    def test_update_from_history(self):
        prior = TargetSharePrior(alpha0=2.0, beta0=8.0)
        post = prior.update_from_history(
            player_targets=[5, 7, 4, 6],
            team_targets=[35, 38, 32, 36],
            player_id="abc",
        )
        assert post.alpha == 2.0 + 22
        assert post.n_games == 4

    def test_invalid_alpha0(self):
        with pytest.raises(ValueError):
            TargetSharePrior(alpha0=0.0, beta0=1.0)


# ---------------------------------------------------------------------------
# GammaPosterior
# ---------------------------------------------------------------------------


class TestGammaPosterior:
    def test_mean(self):
        p = GammaPosterior(alpha=10.0, beta_rate=1.0)
        assert abs(p.mean - 10.0) < 1e-9

    def test_credible_interval_ordered(self):
        p = GammaPosterior(alpha=5.0, beta_rate=0.5)
        lo, hi = p.credible_interval(0.90)
        assert lo < hi and lo > 0

    def test_prob_over(self):
        p = GammaPosterior(alpha=20.0, beta_rate=1.0)  # mean=20
        # P(rate > 5) should be near 1
        assert p.prob_over(5.0) > 0.99

    def test_predictive_prob_at_least_zero(self):
        p = GammaPosterior(alpha=5.0, beta_rate=0.5)
        prob = p.predictive_prob_at_least(0)
        # NB P(X >= 0) = 1 since NB is non-negative integer, but CDF(k=-1) = 0
        assert abs(prob - 1.0) < 0.01

    def test_predictive_prob_at_least_decreasing(self):
        p = GammaPosterior(alpha=5.0, beta_rate=0.5)
        p1 = p.predictive_prob_at_least(5)
        p2 = p.predictive_prob_at_least(10)
        assert p1 > p2


# ---------------------------------------------------------------------------
# CarryRatePrior
# ---------------------------------------------------------------------------


class TestCarryRatePrior:
    def test_fit_from_counts(self):
        carries = np.random.default_rng(1).gamma(5, 2, 300)
        prior = CarryRatePrior.fit_from_counts(carries, position="RB")
        assert prior.alpha0 > 0 and prior.beta0 > 0

    def test_update_basic(self):
        prior = CarryRatePrior(alpha0=5.0, beta0=0.5)
        post = prior.update(total_carries=80, n_games=10, player_id="rb1")
        assert post.alpha == 85.0
        assert post.beta_rate == 10.5
        assert post.n_games == 10

    def test_update_mean_closer_to_data(self):
        prior = CarryRatePrior(alpha0=2.0, beta0=1.0)  # prior mean=2 carries/game
        # Observe 15 carries/game for 20 games
        post = prior.update(total_carries=300, n_games=20)
        # Posterior mean should be >> 2
        assert post.mean > 10

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            CarryRatePrior(alpha0=0.0, beta0=1.0)


# ---------------------------------------------------------------------------
# fit_priors_from_dataframe
# ---------------------------------------------------------------------------


class TestFitPriorsFromDataframe:
    def _make_df(self):
        import polars as pl

        rng = np.random.default_rng(99)
        n = 500
        return pl.DataFrame(
            {
                "position": ["WR"] * 300 + ["RB"] * 200,
                "targets": rng.integers(0, 12, n).tolist(),
                "team_targets": rng.integers(25, 45, n).tolist(),
                "carries": rng.integers(0, 20, n).tolist(),
                "season": [2022] * n,
            }
        )

    def test_returns_priors(self):
        df = self._make_df()
        tp, cp = fit_priors_from_dataframe(df, position="WR")
        assert isinstance(tp, TargetSharePrior)
        assert isinstance(cp, CarryRatePrior)

    def test_different_positions(self):
        df = self._make_df()
        tp_wr, _ = fit_priors_from_dataframe(df, position="WR")
        tp_rb, _ = fit_priors_from_dataframe(df, position="RB")
        # Priors should differ between positions
        assert tp_wr.alpha0 != tp_rb.alpha0 or tp_wr.beta0 != tp_rb.beta0

    def test_cutoff_season(self):
        df = self._make_df()
        # Cutoff before data season → should return fallback
        tp, cp = fit_priors_from_dataframe(df, position="WR", cutoff_season=2020)
        assert isinstance(tp, TargetSharePrior)
