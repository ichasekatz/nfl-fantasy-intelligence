"""Tests for ScheduleFeatureEngine."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.schedule.features import ScheduleFeatureEngine


def _make_games(n_teams: int = 4, seasons: list[int] | None = None) -> pl.DataFrame:
    """Build a minimal games DataFrame for testing."""
    seasons = seasons or [2022]
    rows = []
    teams = [f"T{i}" for i in range(n_teams)]
    week = 1
    for season in seasons:
        for i in range(0, n_teams, 2):
            rows.append({
                "season": season,
                "week": week,
                "home_team": teams[i],
                "away_team": teams[i + 1],
                "home_rest": 7,
                "away_rest": 7,
                "spread_line": -3.0,
                "total_line": 48.5,
                "roof": "closed",
                "surface": "fieldturf",
                "temp": 72.0,
                "wind": 5.0,
                "game_type": "REG",
            })
        week += 1
    return pl.DataFrame(rows)


def _make_players(games: pl.DataFrame) -> pl.DataFrame:
    """Build player-week rows for each team in the games DataFrame."""
    rows = []
    for row in games.iter_rows(named=True):
        for team in [row["home_team"], row["away_team"]]:
            rows.append({"team": team, "season": row["season"], "week": row["week"], "player_id": f"p_{team}"})
    return pl.DataFrame(rows)


class TestScheduleFeatureEngineBuildTeamSchedule:
    def test_doubles_rows(self) -> None:
        """Team schedule should have 2 rows per game (home + away)."""
        games = _make_games(n_teams=4)
        engine = ScheduleFeatureEngine(games_df=games)
        sched = engine._build_team_schedule()
        # 2 games × 2 teams = 4 rows
        assert len(sched) == 4

    def test_home_flag_correct(self) -> None:
        """Home team rows should have is_home=1, away=0."""
        games = _make_games(n_teams=4)
        engine = ScheduleFeatureEngine(games_df=games)
        sched = engine._build_team_schedule()
        home_rows = sched.filter(pl.col("is_home") == 1)
        away_rows = sched.filter(pl.col("is_home") == 0)
        assert len(home_rows) == 2
        assert len(away_rows) == 2

    def test_rest_days_present(self) -> None:
        """rest_days column should be non-null for all rows."""
        games = _make_games(n_teams=4)
        engine = ScheduleFeatureEngine(games_df=games)
        sched = engine._build_team_schedule()
        assert sched["rest_days"].null_count() == 0


class TestScheduleFeatureEngineJoin:
    def test_adds_schedule_columns(self) -> None:
        """Join should add is_home and rest_days to player DataFrame."""
        games = _make_games(n_teams=4)
        players = _make_players(games)
        engine = ScheduleFeatureEngine(games_df=games)
        result = engine.join_to_players(players, team_col="team")
        assert "is_home" in result.columns
        assert "rest_days" in result.columns

    def test_preserves_row_count(self) -> None:
        """Left join must not drop any player rows."""
        games = _make_games(n_teams=4)
        players = _make_players(games)
        engine = ScheduleFeatureEngine(games_df=games)
        result = engine.join_to_players(players, team_col="team")
        assert len(result) == len(players)

    def test_missing_team_col_returns_unchanged(self) -> None:
        """When team_col missing from player_df, return unchanged."""
        games = _make_games(n_teams=4)
        players = pl.DataFrame({"player_id": ["p1"], "season": [2022], "week": [1]})
        engine = ScheduleFeatureEngine(games_df=games)
        result = engine.join_to_players(players, team_col="team")
        assert "is_home" not in result.columns
        assert len(result) == 1

    def test_home_team_has_is_home_1(self) -> None:
        """Home team player rows should map to is_home=1."""
        games = _make_games(n_teams=2, seasons=[2022])
        engine = ScheduleFeatureEngine(games_df=games)
        home_team = games["home_team"][0]
        players = pl.DataFrame({"team": [home_team], "season": [2022], "week": [1]})
        result = engine.join_to_players(players, team_col="team")
        assert result["is_home"][0] == 1
