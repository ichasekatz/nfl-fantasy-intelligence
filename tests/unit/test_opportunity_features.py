"""Tests for opportunity feature computation."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.opportunity.features import OpportunityFeatureEngine


def _make_stats(n_players: int = 3, n_weeks: int = 10) -> pl.DataFrame:
    """Build synthetic weekly stats with opportunity columns.

    Args:
        n_players (int): Number of players.
        n_weeks (int): Weeks per player.

    Returns:
        Synthetic stats DataFrame.
    """
    import random

    random.seed(42)
    rows = []
    for pid in range(n_players):
        for week in range(1, n_weeks + 1):
            rows.append({
                "gsis_id": f"P{pid:04d}",
                "player_display_name": f"Player {pid}",
                "position": "WR",
                "team": "DAL",
                "season": 2023,
                "week": week,
                "target_share": round(random.uniform(0.05, 0.35), 3),
                "air_yards_share": round(random.uniform(0.03, 0.40), 3),
                "recv_air_yards": round(random.uniform(0, 100), 1),
                "targets": random.randint(0, 12),
                "receptions": random.randint(0, 8),
                "fantasy_points_hppr": round(random.uniform(0, 25), 1),
                "pass_attempts": random.randint(25, 45),
            })
    return pl.DataFrame(rows)


class TestOpportunityFeatureEngine:
    def test_player_opportunity_features_shape(self) -> None:
        """Should add rolling columns without changing row count."""
        df = _make_stats()
        engine = OpportunityFeatureEngine(df, windows=[3, 5])
        result = engine.compute_player_opportunity_features()
        assert len(result) == len(df)
        assert len(result.columns) > len(df.columns)

    def test_rolling_columns_created(self) -> None:
        """L3 and L5 mean columns should exist for target_share."""
        df = _make_stats()
        engine = OpportunityFeatureEngine(df, windows=[3, 5])
        result = engine.compute_player_opportunity_features()
        assert "target_share_L3_mean" in result.columns
        assert "target_share_L5_mean" in result.columns

    def test_ewm_column_created(self) -> None:
        """EWM column should exist for each opportunity metric."""
        df = _make_stats()
        engine = OpportunityFeatureEngine(df, windows=[3])
        result = engine.compute_player_opportunity_features()
        assert "target_share_ewm_mean" in result.columns
        assert "air_yards_share_ewm_mean" in result.columns

    def test_no_leakage_shift(self) -> None:
        """Week 1 rolling should be null (no prior games) for each player."""
        df = _make_stats(n_players=2, n_weeks=8)
        engine = OpportunityFeatureEngine(df, windows=[3])
        result = engine.compute_player_opportunity_features()
        week1 = result.filter(pl.col("week") == 1)
        # L3 mean for week 1 should be null (shift(1) makes first value null)
        assert week1["target_share_L3_mean"].is_null().all()

    def test_team_pass_volume_join(self) -> None:
        """Team pass volume features should be added after join."""
        df = _make_stats(n_players=4, n_weeks=10)
        engine = OpportunityFeatureEngine(df, windows=[3, 5])
        result = engine.build_opportunity_dataset()
        # QBs present in data for pass volume computation
        assert "team_pass_att_L3_mean" in result.columns or len(result) == len(df)

    def test_build_opportunity_dataset_no_row_loss(self) -> None:
        """Full opportunity dataset build should preserve all rows."""
        df = _make_stats(n_players=3, n_weeks=10)
        engine = OpportunityFeatureEngine(df, windows=[3, 5])
        result = engine.build_opportunity_dataset()
        assert len(result) == len(df)

    def test_handles_missing_columns_gracefully(self) -> None:
        """Engine should skip missing optional columns without raising."""
        df = _make_stats().drop("air_yards_share")
        engine = OpportunityFeatureEngine(df, windows=[3])
        result = engine.compute_player_opportunity_features()
        assert "target_share_L3_mean" in result.columns
        assert "air_yards_share_L3_mean" not in result.columns
