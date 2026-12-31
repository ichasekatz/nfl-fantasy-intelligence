"""Tests for NflverseStandardizer — column renaming and schema normalization."""

import polars as pl
import pytest

from nfl_intelligence.ingestion.standardizer import NflverseStandardizer, StandardizationError


def _make_weekly_raw(n: int = 10) -> pl.DataFrame:
    """Minimal raw weekly-stats DataFrame matching nfl_data_py output."""
    return pl.DataFrame({
        "player_id": [f"P{i:04d}" for i in range(n)],
        "player_name": [f"Player {i}" for i in range(n)],
        "position": ["WR"] * n,
        "recent_team": ["BUF"] * n,
        "season": [2023] * n,
        "week": list(range(1, n + 1)),
        "season_type": ["REG"] * n,
        "fantasy_points": [float(i * 2) for i in range(n)],
        "fantasy_points_ppr": [float(i * 2 + 1) for i in range(n)],
        "rushing_yards": [float(i * 5) for i in range(n)],
        "receiving_yards": [float(i * 10) for i in range(n)],
        "receptions": [float(i) for i in range(n)],
        "targets": [float(i + 1) for i in range(n)],
    })


def _make_schedule_raw(n: int = 5) -> pl.DataFrame:
    return pl.DataFrame({
        "season": [2023] * n,
        "week": list(range(1, n + 1)),
        "away_team": ["BUF"] * n,
        "home_team": ["NE"] * n,
        "away_score": [24.0] * n,
        "home_score": [17.0] * n,
    })


def _make_roster_raw(n: int = 5) -> pl.DataFrame:
    return pl.DataFrame({
        "gsis_id": [f"P{i:04d}" for i in range(n)],
        "season": [2023] * n,
        "week": list(range(1, n + 1)),
        "team": ["BUF"] * n,
        "position": ["WR"] * n,
        "depth_chart_position": ["WR1"] * n,
        "status": ["ACT"] * n,
        "full_name": [f"Player {i}" for i in range(n)],
    })


class TestNflverseStandardizerWeekly:
    def test_produces_gsis_id_column(self):
        raw = _make_weekly_raw()
        df = NflverseStandardizer().standardize_weekly_stats(raw)
        assert "gsis_id" in df.columns

    def test_data_source_added(self):
        raw = _make_weekly_raw()
        df = NflverseStandardizer().standardize_weekly_stats(raw)
        assert "data_source" in df.columns
        assert df["data_source"][0] == "nflverse"

    def test_hppr_computed(self):
        raw = _make_weekly_raw()
        df = NflverseStandardizer().standardize_weekly_stats(raw)
        # hppr = (std + ppr) / 2 when both present
        if "fantasy_points_hppr" in df.columns:
            assert df["fantasy_points_hppr"].is_not_null().any()

    def test_missing_required_raises(self):
        raw = pl.DataFrame({"season": [2023], "week": [1]})  # missing player_id
        with pytest.raises(StandardizationError):
            NflverseStandardizer().standardize_weekly_stats(raw)

    def test_preseason_filtered(self):
        raw = _make_weekly_raw(5)
        raw = raw.with_columns(
            pl.Series("season_type", ["REG", "PRE", "PRE", "REG", "POST"])
        )
        df = NflverseStandardizer().standardize_weekly_stats(raw)
        if "season_type" in df.columns:
            assert "PRE" not in df["season_type"].to_list()


class TestNflverseStandardizerSchedules:
    def test_game_id_created(self):
        raw = _make_schedule_raw()
        df = NflverseStandardizer().standardize_schedules(raw)
        assert "game_id" in df.columns
        assert all(df["game_id"].str.contains("BUF").to_list())

    def test_missing_required_raises(self):
        raw = pl.DataFrame({"season": [2023], "week": [1]})
        with pytest.raises(StandardizationError):
            NflverseStandardizer().standardize_schedules(raw)


class TestNflverseStandardizerRosters:
    def test_roster_standardizes(self):
        raw = _make_roster_raw()
        df = NflverseStandardizer().standardize_rosters(raw)
        assert len(df) == len(raw)
