"""Tests for stat forecastability ranking system."""

import numpy as np
import pytest

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

pytestmark = pytest.mark.skipif(not HAS_POLARS, reason="polars required")

from nfl_intelligence.evaluation.stat_forecastability import (
    SeasonRankRow,
    StatRankRow,
    _bias,
    _bootstrap_ci,
    _relative_mae,
    _skill_score,
    compute_season_forecastability,
    compute_stat_forecastability,
)


class TestSkillScore:
    def test_perfect_model(self):
        assert _skill_score(0.0, 10.0) == pytest.approx(1.0)

    def test_baseline_model(self):
        assert _skill_score(5.0, 5.0) == pytest.approx(0.0)

    def test_worse_than_baseline(self):
        assert _skill_score(8.0, 5.0) < 0

    def test_zero_baseline_safe(self):
        # Should not raise
        result = _skill_score(5.0, 0.0)
        assert result == 0.0


class TestRelativeMAE:
    def test_basic(self):
        r = _relative_mae(10.0, 100.0)
        assert r == pytest.approx(0.1)

    def test_zero_mean_returns_nan(self):
        import math
        r = _relative_mae(5.0, 0.0)
        assert math.isnan(r)


class TestBias:
    def test_over_predicting(self):
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([15.0, 25.0, 35.0])
        assert _bias(y_true, y_pred) == pytest.approx(5.0)

    def test_zero_bias(self):
        y = np.array([5.0, 10.0])
        assert _bias(y, y) == pytest.approx(0.0)


class TestBootstrapCI:
    def test_returns_tuple(self):
        rng = np.random.default_rng(0)
        errors = rng.uniform(5, 15, 100)
        baseline = rng.uniform(10, 20, 100)
        lower, upper = _bootstrap_ci(errors, baseline, n_boot=50)
        assert lower <= upper

    def test_small_sample_safe(self):
        errors = np.array([1.0, 2.0])
        baseline = np.array([3.0, 4.0])
        lower, upper = _bootstrap_ci(errors, baseline, n_boot=10)
        assert lower <= upper


class TestComputeStatForecastability:
    def _make_df(self, n: int = 100, n_seasons: int = 2, seed: int = 0):
        rng = np.random.default_rng(seed)
        rows = []
        for s in range(n_seasons):
            season = 2022 + s
            true_vals = rng.normal(80, 20, n)
            pred_vals = true_vals + rng.normal(0, 5, n)  # good preds
            rows.extend([
                {"player_id": f"P{i}", "season": season,
                 "receiving_yards": float(true_vals[i]),
                 "pred_receiving_yards": float(pred_vals[i])}
                for i in range(n)
            ])
        return pl.DataFrame(rows)

    def test_basic_returns_rows(self):
        df = self._make_df()
        rows = compute_stat_forecastability(df, ["receiving_yards"], min_obs=10, n_boot=50)
        assert len(rows) > 0
        assert isinstance(rows[0], StatRankRow)

    def test_sorted_descending_by_skill(self):
        df = self._make_df()
        # Add a noisy stat
        df = df.with_columns([
            (pl.col("receiving_yards") * 0.5 + pl.lit(50.0)).alias("rushing_yards"),
            (pl.col("receiving_yards") + pl.Series([float(i % 20 - 10) for i in range(len(df))])).alias("pred_rushing_yards"),
        ])
        rows = compute_stat_forecastability(
            df, ["receiving_yards", "rushing_yards"], min_obs=10, n_boot=50
        )
        skills = [r.skill_score for r in rows]
        assert skills == sorted(skills, reverse=True)

    def test_good_preds_positive_skill(self):
        df = self._make_df(n=200, seed=1)
        rows = compute_stat_forecastability(df, ["receiving_yards"], min_obs=20, n_boot=100)
        assert len(rows) == 1
        assert rows[0].skill_score > 0

    def test_missing_pred_col_skipped(self):
        df = self._make_df()
        rows = compute_stat_forecastability(df, ["rushing_yards"], min_obs=5, n_boot=10)
        assert len(rows) == 0

    def test_ci_bounds_ordered(self):
        df = self._make_df(n=200)
        rows = compute_stat_forecastability(df, ["receiving_yards"], min_obs=10, n_boot=100)
        # CI lower <= upper; point estimate may differ due to shrinkage
        for r in rows:
            assert r.skill_lower <= r.skill_upper + 1e-6

    def test_shrinkage_applied(self):
        # Very small sample should shrink skill toward 0
        rng = np.random.default_rng(42)
        y = rng.normal(50, 5, 15)
        df = pl.DataFrame({
            "season": [2024] * 15,
            "receiving_yards": y.tolist(),
            "pred_receiving_yards": (y - 1.0).tolist(),
        })
        rows = compute_stat_forecastability(df, ["receiving_yards"], min_obs=5, n_boot=50, shrinkage_prior_obs=1000)
        # With huge prior, skill is shrunk toward 0
        assert rows[0].skill_score < 0.5


class TestComputeSeasonForecastability:
    def _make_df(self):
        rng = np.random.default_rng(7)
        rows = []
        for s, season in enumerate([2022, 2023, 2024]):
            y = rng.normal(70 + s * 5, 20, 50)
            p = y + rng.normal(0, 8, 50)
            rows.extend([
                {"season": season, "receiving_yards": float(y[i]), "pred_receiving_yards": float(p[i])}
                for i in range(50)
            ])
        return pl.DataFrame(rows)

    def test_returns_per_season_rows(self):
        df = self._make_df()
        rows = compute_season_forecastability(df, ["receiving_yards"], min_obs=5)
        seasons = {r.season for r in rows}
        assert seasons == {2022, 2023, 2024}

    def test_sorted_by_season(self):
        df = self._make_df()
        rows = compute_season_forecastability(df, ["receiving_yards"], min_obs=5)
        seasons = [r.season for r in rows]
        assert seasons == sorted(seasons)
