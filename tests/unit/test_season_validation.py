"""Tests for season completeness validation module."""

import polars as pl
import pytest

from nfl_intelligence.ingestion.season_validation import (
    SeasonReport,
    _era_for_season,
    report_to_dataframe,
    validate_all_seasons,
    validate_season,
)


def _make_season_df(
    season: int,
    n_players: int = 60,
    n_weeks: int = 17,
    include_ngs: bool = False,
) -> pl.DataFrame:
    rows = []
    for w in range(1, n_weeks + 1):
        for p in range(n_players):
            row = {
                "gsis_id": f"P{p:04d}",
                "season": season,
                "week": w,
                "fantasy_points_hppr": float(p + w),
                "player_id": f"P{p:04d}",
                "passing_yards": float(p * 10),
                "rushing_yards": float(p * 5),
                "receiving_yards": float(p * 8),
                "targets": float(p),
            }
            if include_ngs:
                row["avg_time_to_throw"] = 2.5
                row["avg_air_yards_differential"] = 1.2
                row["target_share"] = 0.15
                row["air_yards_share"] = 0.12
                row["snap_pct"] = 0.75
            rows.append(row)
    return pl.DataFrame(rows)


class TestEraForSeason:
    def test_basic_pbp_always_present(self):
        eras = _era_for_season(2010)
        assert "basic" in eras
        assert "pbp" in eras

    def test_charting_ngs_from_2016(self):
        eras_2016 = _era_for_season(2016)
        assert "charting" in eras_2016
        assert "ngs" in eras_2016

    def test_no_ngs_before_2016(self):
        eras = _era_for_season(2015)
        assert "ngs" not in eras


class TestValidateSeason:
    def test_complete_season(self):
        df = _make_season_df(2015, n_players=60, n_weeks=17)
        report = validate_season(df, 2015)
        assert report.n_rows == 60 * 17
        assert report.n_weeks == 17
        assert report.n_players == 60
        assert report.is_complete

    def test_too_few_weeks_flagged(self):
        df = _make_season_df(2023, n_players=60, n_weeks=5)
        report = validate_season(df, 2023)
        assert not report.is_complete
        assert any("5 weeks" in w for w in report.warnings)

    def test_too_few_players_flagged(self):
        df = _make_season_df(2023, n_players=10, n_weeks=17)
        report = validate_season(df, 2023)
        assert not report.is_complete
        assert any("10" in w for w in report.warnings)

    def test_missing_ngs_cols_flagged_post_2016(self):
        df = _make_season_df(2020, n_players=60, n_weeks=17, include_ngs=False)
        report = validate_season(df, 2020)
        assert any("ngs" in c for c in report.missing_cols)

    def test_no_missing_cols_when_ngs_present(self):
        df = _make_season_df(2020, n_players=60, n_weeks=17, include_ngs=True)
        report = validate_season(df, 2020)
        ngs_missing = [c for c in report.missing_cols if "ngs" in c]
        assert ngs_missing == []


class TestValidateAllSeasons:
    def test_multiple_seasons(self):
        df = pl.concat([
            _make_season_df(2022, n_players=60, n_weeks=17),
            _make_season_df(2023, n_players=65, n_weeks=17),
        ])
        reports = validate_all_seasons(df, seasons=[2022, 2023])
        assert len(reports) == 2
        seasons = {r.season for r in reports}
        assert 2022 in seasons and 2023 in seasons

    def test_auto_detect_seasons(self):
        df = _make_season_df(2021, n_players=60, n_weeks=17)
        reports = validate_all_seasons(df)
        assert any(r.season == 2021 for r in reports)


class TestReportToDataframe:
    def test_converts_to_polars(self):
        df = _make_season_df(2023, n_players=60, n_weeks=17)
        report = validate_season(df, 2023)
        result = report_to_dataframe([report])
        assert isinstance(result, pl.DataFrame)
        assert "season" in result.columns
        assert "is_complete" in result.columns
