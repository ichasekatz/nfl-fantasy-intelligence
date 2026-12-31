"""Tests for historical data coverage probe (roadmap historical data section 2)."""

import pytest

from nfl_intelligence.ingestion.coverage_probe import (
    CoverageMatrix,
    CoverageRow,
    build_coverage_report,
    probe_coverage,
)


class TestProbeConverage:
    def test_returns_coverage_matrix(self):
        matrix = probe_coverage(start_season=2020, end_season=2022)
        assert isinstance(matrix, CoverageMatrix)
        assert matrix.start_season == 2020
        assert matrix.end_season == 2022

    def test_seasons_range(self):
        matrix = probe_coverage(start_season=2020, end_season=2022)
        assert set(matrix.seasons) == {2020, 2021, 2022}

    def test_all_sources_present(self):
        matrix = probe_coverage(start_season=2020, end_season=2020)
        sources_in_rows = {r.source for r in matrix.rows}
        assert "weekly_stats" in sources_in_rows
        assert "schedules" in sources_in_rows
        assert "pbp" in sources_in_rows

    def test_row_count(self):
        matrix = probe_coverage(start_season=2020, end_season=2022)
        n_seasons = 3
        n_sources = len(matrix.sources)
        assert len(matrix.rows) == n_seasons * n_sources

    def test_weekly_stats_available_for_modern_season(self):
        matrix = probe_coverage(start_season=2023, end_season=2023)
        d = matrix.as_dict()
        assert d[2023]["weekly_stats"] is True

    def test_ngs_unavailable_before_2016(self):
        matrix = probe_coverage(start_season=2014, end_season=2014)
        d = matrix.as_dict()
        assert d[2014]["ngs_passing"] is False
        assert d[2014]["ngs_rushing"] is False

    def test_injuries_unavailable_before_2009(self):
        matrix = probe_coverage(start_season=2005, end_season=2005)
        d = matrix.as_dict()
        assert d[2005]["injuries"] is False

    def test_snap_counts_unavailable_before_2012(self):
        matrix = probe_coverage(start_season=2010, end_season=2010)
        d = matrix.as_dict()
        assert d[2010]["snap_counts"] is False


class TestCoverageMatrix:
    def _make_matrix(self) -> CoverageMatrix:
        return probe_coverage(start_season=2018, end_season=2020)

    def test_as_dict_structure(self):
        matrix = self._make_matrix()
        d = matrix.as_dict()
        assert 2018 in d
        assert isinstance(d[2018], dict)

    def test_missing_sources(self):
        matrix = probe_coverage(start_season=2010, end_season=2010)
        missing = matrix.missing_sources(2010)
        assert "snap_counts" in missing

    def test_available_seasons_for_weekly_stats(self):
        matrix = probe_coverage(start_season=1999, end_season=2005)
        seasons = matrix.available_seasons_for("weekly_stats")
        assert 1999 in seasons
        assert 2005 in seasons

    def test_summary_contains_seasons(self):
        matrix = self._make_matrix()
        s = matrix.summary()
        assert "2018" in s
        assert "2019" in s
        assert "2020" in s


class TestBuildCoverageReport:
    def test_returns_list_of_dicts(self):
        matrix = probe_coverage(start_season=2023, end_season=2023)
        report = build_coverage_report(matrix)
        assert isinstance(report, list)
        assert len(report) > 0
        for row in report:
            assert "season" in row
            assert "source" in row
            assert "available" in row
            assert "verified" in row

    def test_convertible_to_polars(self):
        import polars as pl
        matrix = probe_coverage(start_season=2023, end_season=2023)
        report = build_coverage_report(matrix)
        df = pl.DataFrame(report)
        assert "season" in df.columns
        assert len(df) > 0
