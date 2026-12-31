"""Tests for temporal feature engine."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine


def _make_stats(n_players: int = 3, n_weeks: int = 10, n_seasons: int = 2) -> pl.DataFrame:
    """Build synthetic weekly stats for testing.

    Args:
        n_players (int): Number of players.
        n_weeks (int): Weeks per season per player.
        n_seasons (int): Number of seasons.

    Returns:
        Synthetic stats DataFrame.
    """
    import random
    random.seed(99)
    rows = []
    for season in range(2020, 2020 + n_seasons):
        for pid in range(n_players):
            for week in range(1, n_weeks + 1):
                rows.append({
                    "gsis_id": f"P{pid:04d}",
                    "player_display_name": f"Player {pid}",
                    "position": "WR",
                    "team": "KC",
                    "season": season,
                    "week": week,
                    "targets": random.randint(0, 10),
                    "receptions": random.randint(0, 7),
                    "recv_yards": random.randint(0, 120),
                    "recv_tds": random.randint(0, 2),
                    "recv_air_yards": float(random.randint(0, 100)),
                    "target_share": round(random.uniform(0.05, 0.3), 3),
                    "air_yards_share": round(random.uniform(0.03, 0.35), 3),
                    "rush_attempts": 0,
                    "rush_yards": 0,
                    "rush_tds": 0,
                    "pass_attempts": 0,
                    "pass_yards": 0,
                    "pass_tds": 0,
                    "interceptions": 0,
                    "fantasy_points_std": round(random.uniform(0, 20), 1),
                    "fantasy_points_hppr": round(random.uniform(0, 22), 1),
                    "fantasy_points_ppr": round(random.uniform(0, 25), 1),
                })
    return pl.DataFrame(rows)


class TestTemporalFeatureEngine:
    def test_build_training_dataset_shape(self) -> None:
        """Feature matrix should have more columns than input."""
        df = _make_stats()
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        assert len(result.columns) > len(df.columns)

    def test_no_future_leakage_l3(self) -> None:
        """L3 rolling mean uses only prior games — first few rows of first season are dropped.

        Rolling crosses season boundaries intentionally (prior season performance
        is a valid predictor). Season 1 week-1 rows are dropped as they have no
        prior games. Season 2 week-1 is NOT null (uses prior season's last 3 games).
        """
        df = _make_stats(n_players=2, n_weeks=10, n_seasons=1)
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        # With 1 season, week 1 and 2 should be dropped (no L3 history, min_games=2)
        # so the minimum week in the result should be >= 3
        min_week = result["week"].min()
        assert min_week is not None and min_week >= 3

    def test_ewm_columns_present(self) -> None:
        """EWM recent and moderate columns should be built for core stats."""
        df = _make_stats()
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        assert "fantasy_points_hppr_ewm_recent_mean" in result.columns
        assert "fantasy_points_hppr_ewm_moderate_mean" in result.columns

    def test_opportunity_features_included(self) -> None:
        """target_share and air_yards_share should produce rolling features."""
        df = _make_stats()
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        assert "target_share_L3_mean" in result.columns
        assert "air_yards_share_ewm_recent_mean" in result.columns

    def test_season_to_date_resets(self) -> None:
        """Season-to-date cumsum should restart each season."""
        df = _make_stats(n_players=1, n_weeks=5, n_seasons=2)
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        # STD mean col
        std_col = "fantasy_points_hppr_std_mean"
        if std_col in result.columns:
            # Week-1 STD for 2021 should not include 2020 data
            w1_2021 = result.filter((pl.col("season") == 2021) & (pl.col("week") == 1))[std_col]
            assert w1_2021.is_null().all() or (w1_2021 == 0).all()

    def test_drop_null_rows(self) -> None:
        """build_training_dataset drops rows with no L3 rolling data."""
        df = _make_stats(n_players=2, n_weeks=10, n_seasons=2)
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        # At minimum week-1 and week-2 should be dropped (insufficient L3 history)
        assert len(result) < len(df)

    def test_per_player_isolation(self) -> None:
        """Rolling features should not bleed across players."""
        df = _make_stats(n_players=2, n_weeks=5, n_seasons=1)
        engine = TemporalFeatureEngine(df)
        result = engine.build_training_dataset()
        p0 = result.filter(pl.col("gsis_id") == "P0000")
        p1 = result.filter(pl.col("gsis_id") == "P0001")
        # Each player's EWM column should differ if their raw stats differ
        col = "fantasy_points_hppr_ewm_recent_mean"
        if col in result.columns and len(p0) > 0 and len(p1) > 0:
            # They should not be identical (synthetic random data)
            assert p0[col].to_list() != p1[col].to_list()
