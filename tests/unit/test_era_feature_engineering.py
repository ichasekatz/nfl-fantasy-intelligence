"""Tests for era-aware feature engineering."""

import polars as pl
import pytest

from nfl_intelligence.ingestion.era_configs import MODEL_A, MODEL_B, MODEL_D, get_era_config
from nfl_intelligence.ingestion.era_feature_engineering import (
    _add_ewm_features,
    _add_lag_features,
    _add_rolling_features,
    _add_season_progress,
    engineer_all_eras,
    engineer_features_for_era,
    select_era_features,
)


def _make_df(n: int = 20, season: int = 2024) -> pl.DataFrame:
    return pl.DataFrame({
        "player_id": ["P00"] * n,
        "season": [season] * n,
        "week": list(range(1, n + 1)),
        "rushing_yards": [float(i * 5) for i in range(n)],
        "receiving_yards": [float(i * 8) for i in range(n)],
        "fantasy_points_hppr": [float(i * 2) for i in range(n)],
    })


class TestLagFeatures:
    def test_adds_lag_columns(self):
        df = _make_df()
        out = _add_lag_features(df, ["rushing_yards"], n_lags=2)
        assert "lag1_rushing_yards" in out.columns
        assert "lag2_rushing_yards" in out.columns

    def test_lag1_is_shifted(self):
        df = _make_df(5)
        out = _add_lag_features(df, ["rushing_yards"], n_lags=1)
        # First row lag should be null; row[1] should equal row[0] original
        assert out["lag1_rushing_yards"][0] is None
        assert out["lag1_rushing_yards"][1] == out["rushing_yards"][0]

    def test_missing_col_skipped(self):
        df = _make_df()
        out = _add_lag_features(df, ["nonexistent_col"], n_lags=2)
        assert "lag1_nonexistent_col" not in out.columns


class TestRollingFeatures:
    def test_adds_rolling_columns(self):
        df = _make_df(20)
        out = _add_rolling_features(df, ["rushing_yards"], windows=[3])
        assert "roll3_rushing_yards" in out.columns

    def test_missing_col_skipped(self):
        df = _make_df()
        out = _add_rolling_features(df, ["not_a_col"])
        assert all("not_a_col" not in c for c in out.columns)


class TestEWMFeatures:
    def test_adds_ewm_col(self):
        df = _make_df(20)
        out = _add_ewm_features(df, ["rushing_yards"])
        assert "ewm_rushing_yards" in out.columns

    def test_first_ewm_null(self):
        df = _make_df(10)
        out = _add_ewm_features(df, ["rushing_yards"])
        assert out["ewm_rushing_yards"][0] is None


class TestSeasonProgress:
    def test_added(self):
        df = _make_df(18)
        out = _add_season_progress(df)
        assert "season_progress" in out.columns
        assert out["season_progress"].min() >= 0.0
        assert out["season_progress"].max() <= 1.0

    def test_no_week_col_safe(self):
        df = pl.DataFrame({"season": [2024], "yards": [100.0]})
        out = _add_season_progress(df)
        assert "season_progress" not in out.columns


class TestEngineerFeaturesForEra:
    def test_base_era_adds_features(self):
        df = _make_df(20, season=2000)
        era = MODEL_A
        out = engineer_features_for_era(df, era)
        derived = [c for c in out.columns if c.startswith(("lag", "roll", "ewm"))]
        assert len(derived) > 0

    def test_modern_era_adds_more(self):
        df = _make_df(20, season=2022)
        era = MODEL_D
        out_d = engineer_features_for_era(df, era)
        out_a = engineer_features_for_era(df, MODEL_A)
        # Modern era may have same columns (depends on data) but should not error
        assert len(out_d.columns) >= len(out_a.columns)


class TestEngineerAllEras:
    def test_multi_era_concat(self):
        frames = []
        for season in [2000, 2010, 2022]:
            frames.append(_make_df(10, season=season))
        df = pl.concat(frames, how="diagonal")
        out = engineer_all_eras(df)
        assert len(out) == 30

    def test_missing_season_col_safe(self):
        df = pl.DataFrame({"yards": [100.0]})
        out = engineer_all_eras(df)
        assert "yards" in out.columns


class TestSelectEraFeatures:
    def test_returns_subset(self):
        df = _make_df(20)
        df = _add_lag_features(df, ["rushing_yards"])
        feats = select_era_features(df, MODEL_A)
        # All returned features must exist in df
        assert all(f in df.columns for f in feats)

    def test_includes_derived(self):
        df = _make_df(20)
        df = _add_lag_features(df, ["rushing_yards"])
        feats = select_era_features(df, MODEL_A)
        derived = [f for f in feats if f.startswith("lag")]
        assert len(derived) > 0
