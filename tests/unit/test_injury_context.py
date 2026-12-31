"""Tests for injury report and context feature engineering."""

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.injuries.features import InjuryContextEngine


def _make_weekly_stats(n_weeks: int = 8, n_players: int = 10, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_weeks * n_players
    rows = {
        "gsis_id": [f"P{j:02d}" for j in range(n_players) for _ in range(n_weeks)],
        "season": [2023] * n,
        "week": list(range(1, n_weeks + 1)) * n_players,
        "team": [f"T{j % 4:02d}" for j in range(n_players) for _ in range(n_weeks)],
        "fantasy_points_hppr": rng.uniform(0, 30, n).tolist(),
        "injury_status": (
            ["full"] * (n_weeks * (n_players - 2)) +
            ["questionable"] * n_weeks +
            ["out"] * n_weeks
        ),
    }
    return pl.DataFrame(rows)


class TestInjuryStatusFeatures:
    def test_adds_injury_severity(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert "injury_severity" in result.columns

    def test_adds_was_limited(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert "was_limited" in result.columns

    def test_full_severity_is_zero(self):
        df = pl.DataFrame({
            "gsis_id": ["P01"], "season": [2023], "week": [1],
            "injury_status": ["full"],
        })
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert int(result["injury_severity"][0]) == 0

    def test_out_severity_is_max(self):
        df = pl.DataFrame({
            "gsis_id": ["P01"], "season": [2023], "week": [1],
            "injury_status": ["out"],
        })
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert int(result["injury_severity"][0]) == 4

    def test_questionable_severity_between(self):
        df = pl.DataFrame({
            "gsis_id": ["P01"], "season": [2023], "week": [1],
            "injury_status": ["questionable"],
        })
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        severity = int(result["injury_severity"][0])
        assert 1 <= severity <= 3

    def test_no_injury_column_defaults_zero(self):
        df = _make_weekly_stats().drop("injury_status")
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert result["injury_severity"].max() == 0
        assert result["was_limited"].max() == 0

    def test_row_count_preserved(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert len(result) == len(df)

    def test_was_limited_binary(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        vals = set(result["was_limited"].to_list())
        assert vals <= {0, 1}


class TestGamesMissedStreak:
    def test_adds_games_missed_streak(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert "games_missed_streak" in result.columns

    def test_adds_returning_from_miss(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert "returning_from_miss" in result.columns

    def test_no_fp_column_defaults_zero(self):
        df = _make_weekly_stats().drop("fantasy_points_hppr")
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert result["games_missed_streak"].max() == 0

    def test_row_count_preserved(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert len(result) == len(df)

    def test_missed_streak_non_negative(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert result["games_missed_streak"].min() >= 0

    def test_returning_binary(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        vals = set(result["returning_from_miss"].to_list())
        assert vals <= {0, 1}


class TestBuildInjuryContextDataset:
    def test_contains_all_features(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.build_injury_context_dataset()
        for col in ["injury_severity", "was_limited", "games_missed_streak", "returning_from_miss"]:
            assert col in result.columns

    def test_row_count_preserved(self):
        df = _make_weekly_stats()
        engine = InjuryContextEngine(df)
        result = engine.build_injury_context_dataset()
        assert len(result) == len(df)

    def test_handles_missing_injury_status_gracefully(self):
        df = _make_weekly_stats().drop("injury_status")
        engine = InjuryContextEngine(df)
        result = engine.build_injury_context_dataset()
        assert len(result) == len(df)
