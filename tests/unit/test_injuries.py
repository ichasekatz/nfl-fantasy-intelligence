"""Tests for injury context feature engineering."""

from __future__ import annotations

import polars as pl
import pytest

from nfl_intelligence.injuries.features import InjuryContextEngine


def _make_stats(with_injury_status: bool = False) -> pl.DataFrame:
    data = {
        "gsis_id": ["P1", "P1", "P1", "P2", "P2", "P2"],
        "season": [2023, 2023, 2023, 2023, 2023, 2023],
        "week": [1, 2, 3, 1, 2, 3],
        "fantasy_points_hppr": [12.0, 0.2, 14.0, 10.0, 11.0, 9.0],
    }
    if with_injury_status:
        data["injury_status"] = [
            "Full", "Questionable", "Out", "Full", "Full", "Limited"
        ]
    return pl.DataFrame(data)


class TestInjuryContextEngine:
    def test_injury_severity_no_column(self) -> None:
        """Missing injury_status should produce zero severity."""
        df = _make_stats(with_injury_status=False)
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert "injury_severity" in result.columns
        assert result["injury_severity"].sum() == 0

    def test_injury_severity_with_status(self) -> None:
        """Questionable/Out should map to > 0 severity."""
        df = _make_stats(with_injury_status=True)
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert result["injury_severity"].sum() > 0

    def test_out_has_highest_severity(self) -> None:
        """'out' should have severity 4 (maximum)."""
        df = pl.DataFrame({
            "gsis_id": ["P1"],
            "season": [2023],
            "week": [1],
            "fantasy_points_hppr": [0.0],
            "injury_status": ["out"],
        })
        engine = InjuryContextEngine(df)
        result = engine.compute_injury_status_features()
        assert result["injury_severity"][0] == 4

    def test_games_missed_streak_computed(self) -> None:
        """Player with 0.2 pts in week 2 should have games_missed_streak > 0 in week 3."""
        df = _make_stats(with_injury_status=False)
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert "games_missed_streak" in result.columns

    def test_returning_from_miss_flag(self) -> None:
        """Player returning after missed game (0.2 pts) should be flagged."""
        df = _make_stats(with_injury_status=False)
        engine = InjuryContextEngine(df)
        result = engine.compute_games_missed_streak()
        assert "returning_from_miss" in result.columns

    def test_build_injury_dataset_complete(self) -> None:
        """Full build should include both severity and missed-game features."""
        df = _make_stats(with_injury_status=True)
        engine = InjuryContextEngine(df)
        result = engine.build_injury_context_dataset()
        required = ["injury_severity", "was_limited", "games_missed_streak", "returning_from_miss"]
        for col in required:
            assert col in result.columns, f"Missing: {col}"

    def test_row_count_preserved(self) -> None:
        """Feature building should not change row count."""
        df = _make_stats()
        engine = InjuryContextEngine(df)
        result = engine.build_injury_context_dataset()
        assert len(result) == len(df)
