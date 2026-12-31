"""Tests for defensive matchup and scheme feature engineering."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.defensive_schemes.features import DefensiveSchemeEngine


def _make_stats() -> pl.DataFrame:
    """Minimal player-week stats with opponent column."""
    return pl.DataFrame({
        "gsis_id": ["P1", "P1", "P2", "P2", "P3", "P3"],
        "player_name": ["QB1", "QB1", "WR1", "WR1", "RB1", "RB1"],
        "position": ["QB", "QB", "WR", "WR", "RB", "RB"],
        "team": ["KC", "KC", "KC", "KC", "KC", "KC"],
        "opponent": ["LV", "DEN", "LV", "DEN", "LV", "DEN"],
        "season": [2023, 2023, 2023, 2023, 2023, 2023],
        "week": [1, 2, 1, 2, 1, 2],
        "passing_yards": [280.0, 310.0, 0.0, 0.0, 0.0, 0.0],
        "passing_attempts": [32.0, 38.0, 0.0, 0.0, 0.0, 0.0],
        "rushing_yards": [0.0, 0.0, 0.0, 0.0, 85.0, 72.0],
        "receiving_yards": [0.0, 0.0, 95.0, 110.0, 25.0, 30.0],
        "fantasy_points_hppr": [22.0, 28.0, 14.0, 17.0, 12.0, 11.0],
    })


class TestDefensiveSchemeEngine:
    def test_dvp_columns_created(self) -> None:
        """DvP features should be added per position and window."""
        df = _make_stats()
        engine = DefensiveSchemeEngine(df, windows=[4])
        result = engine.compute_dvp_features()
        dvp_cols = [c for c in result.columns if c.startswith("dvp_")]
        assert len(dvp_cols) > 0

    def test_no_opponent_column_returns_unchanged(self) -> None:
        """Missing opponent column should return df without error."""
        df = _make_stats().drop("opponent")
        engine = DefensiveSchemeEngine(df)
        result = engine.compute_dvp_features()
        assert len(result.columns) == len(df.columns)

    def test_pass_defense_tendency_added(self) -> None:
        """Pass defense features should be joined onto player rows."""
        df = _make_stats()
        engine = DefensiveSchemeEngine(df, windows=[4])
        result = engine.compute_pass_defense_tendency()
        opp_cols = [c for c in result.columns if c.startswith("opp_pass_")]
        assert len(opp_cols) > 0

    def test_build_defensive_dataset(self) -> None:
        """Full build should produce defensively enriched df."""
        df = _make_stats()
        engine = DefensiveSchemeEngine(df, windows=[4])
        result = engine.build_defensive_dataset()
        assert len(result) == len(df)
        combined_def_cols = [c for c in result.columns
                             if c.startswith("dvp_") or c.startswith("opp_pass_")]
        assert len(combined_def_cols) > 0

    def test_row_count_preserved(self) -> None:
        """DvP join should not add or drop rows."""
        df = _make_stats()
        engine = DefensiveSchemeEngine(df, windows=[4])
        result = engine.build_defensive_dataset()
        assert len(result) == len(df)
