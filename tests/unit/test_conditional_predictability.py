"""Tests for ConditionalPredictabilityAnalyzer."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.player_models.conditional_predictability import (
    ConditionalPredictabilityAnalyzer,
    HeatmapCell,
)


def _make_df(n: int = 120, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        "player_name": ["PlayerA"] * (n // 2) + ["PlayerB"] * (n // 2),
        "actual": rng.normal(60, 20, n).clip(0).tolist(),
        "predicted": rng.normal(62, 18, n).clip(0).tolist(),
        "zone_rate": rng.uniform(0.0, 1.0, n).tolist(),
        "blitz_rate": rng.uniform(0.0, 0.6, n).tolist(),
        "week": rng.integers(1, 19, n).tolist(),
        "opp_rank_vs_pos": rng.integers(1, 33, n).tolist(),
        "is_dome": rng.integers(0, 2, n).astype(bool).tolist(),
        "rest_days": rng.integers(4, 14, n).tolist(),
    })


class TestConditionalPredictabilityAnalyzer:

    @pytest.fixture()
    def analyzer(self):
        return ConditionalPredictabilityAnalyzer(_make_df(), min_obs=5)

    def test_build_heatmap_returns_cells(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "coverage_bucket")
        assert len(cells) > 0
        assert all(isinstance(c, HeatmapCell) for c in cells)

    def test_heatmap_coverage_buckets(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "coverage_bucket")
        values = {c.context_value for c in cells}
        assert values <= {"man_heavy", "mixed", "zone_heavy"}

    def test_heatmap_blitz_buckets(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "blitz_bucket")
        values = {c.context_value for c in cells}
        assert values <= {"low", "moderate", "high"}

    def test_heatmap_week_buckets(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "week_bucket")
        values = {c.context_value for c in cells}
        assert values <= {"early", "mid", "late"}

    def test_heatmap_opp_rank_quartile(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "opp_rank_quartile")
        values = {c.context_value for c in cells}
        assert values <= {"Q1_tough", "Q2", "Q3", "Q4_easy"}

    def test_heatmap_stadium_type(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "stadium_type")
        values = {c.context_value for c in cells}
        assert values <= {"dome", "outdoor"}

    def test_mae_non_negative(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "week_bucket")
        for c in cells:
            assert c.mae >= 0

    def test_reliable_flag_respects_min_obs(self):
        small_df = _make_df(20)
        ana = ConditionalPredictabilityAnalyzer(small_df, min_obs=100)
        cells = ana.build_heatmap("player_name", "receiving_yards", "week_bucket")
        # With min_obs=100, most cells with n<100 should be unreliable
        assert any(not c.is_reliable for c in cells)

    def test_heatmap_to_dataframe_shape(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "coverage_bucket")
        df = analyzer.heatmap_to_dataframe(cells)
        assert isinstance(df, pl.DataFrame)
        assert "skill_score" in df.columns
        assert len(df) == len(cells)

    def test_all_heatmaps_combines_dims(self, analyzer):
        df = analyzer.all_heatmaps("player_name", "receiving_yards")
        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        # Multiple context dims present
        assert df["context_dim"].n_unique() > 1

    def test_missing_context_dim_returns_empty(self, analyzer):
        # 'game_script' not in data → empty list
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "game_script")
        assert cells == []

    def test_two_players_in_output(self, analyzer):
        cells = analyzer.build_heatmap("player_name", "receiving_yards", "coverage_bucket")
        players = {c.player_name for c in cells}
        assert len(players) == 2
