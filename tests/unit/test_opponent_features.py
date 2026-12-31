"""Tests for opponent defensive strength features."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.matchups.opponent_features import (
    build_opponent_features_for_position,
    compute_points_allowed_rolling,
    join_opponent_features,
)


def _make_full_stats() -> pl.DataFrame:
    """Build synthetic weekly stats with opponent_team and all positions.

    Returns:
        Synthetic stats DataFrame.
    """
    import random
    random.seed(777)
    rows = []
    teams = ["KC", "SF", "PHI", "DAL"]
    for season in [2022, 2023]:
        for week in range(1, 10):
            # Offense players
            for i, team in enumerate(teams):
                opp = teams[(i + 1) % len(teams)]
                for pos in ["WR", "RB", "QB", "TE"]:
                    for pid in range(2):
                        rows.append({
                            "gsis_id": f"{team}_{pos}{pid}",
                            "player_display_name": f"{team} {pos} {pid}",
                            "position": pos,
                            "team": team,
                            "opponent_team": opp,
                            "season": season,
                            "week": week,
                            "fantasy_points_hppr": round(random.uniform(0, 25), 1),
                        })
    return pl.DataFrame(rows)


class TestComputePointsAllowedRolling:
    def test_produces_rolling_columns(self) -> None:
        """Should create pts_allowed_to_{pos}_L3_mean and L5_mean columns."""
        df = _make_full_stats()
        result = compute_points_allowed_rolling(df, position="WR", windows=[3, 5])
        assert "pts_allowed_to_WR_L3_mean" in result.columns
        assert "pts_allowed_to_WR_L5_mean" in result.columns

    def test_one_row_per_team_week(self) -> None:
        """Output should have one row per (team, season, week)."""
        df = _make_full_stats()
        result = compute_points_allowed_rolling(df, position="WR", windows=[3])
        n_unique_team_weeks = result.select(["team", "season", "week"]).n_unique()
        assert len(result) == n_unique_team_weeks

    def test_missing_opponent_team_returns_empty(self) -> None:
        """If opponent_team column missing, return empty DataFrame."""
        df = _make_full_stats().drop("opponent_team")
        result = compute_points_allowed_rolling(df, position="WR")
        assert len(result) == 0

    def test_shift_prevents_leakage(self) -> None:
        """Week 1 allowed pts rolling should be null (no prior week)."""
        df = _make_full_stats().filter(pl.col("season") == 2022)
        result = compute_points_allowed_rolling(df, position="WR", windows=[3])
        week1 = result.filter(pl.col("week") == 1)
        assert week1["pts_allowed_to_WR_L3_mean"].is_null().all()


class TestJoinOpponentFeatures:
    def test_join_adds_columns(self) -> None:
        """Player rows should gain opponent allowed-points columns after join."""
        df = _make_full_stats()
        opp_feats = compute_points_allowed_rolling(df, position="WR", windows=[3])
        wr_df = df.filter(pl.col("position") == "WR")
        result = join_opponent_features(wr_df, opp_feats)
        assert "pts_allowed_to_WR_L3_mean" in result.columns

    def test_join_preserves_row_count(self) -> None:
        """Join should not add or drop rows."""
        df = _make_full_stats()
        opp_feats = compute_points_allowed_rolling(df, position="WR", windows=[3])
        wr_df = df.filter(pl.col("position") == "WR")
        result = join_opponent_features(wr_df, opp_feats)
        assert len(result) == len(wr_df)


class TestBuildOpponentFeaturesForPosition:
    def test_full_pipeline_shape(self) -> None:
        """Full pipeline should return position-filtered rows with opp features."""
        df = _make_full_stats()
        result = build_opponent_features_for_position(df, "WR", windows=[3])
        wr_count = len(df.filter(pl.col("position") == "WR"))
        assert len(result) == wr_count
        assert "pts_allowed_to_WR_L3_mean" in result.columns
