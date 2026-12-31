"""Tests for season coverage probe module.

Uses mocking to avoid network calls — nfl_data_py pulls from GitHub.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nfl_intelligence.coverage.season_probe import (
    SourceCoverage,
    build_coverage_matrix,
    probe_injuries,
    probe_rosters,
    probe_schedules,
    probe_weekly_stats,
)


def _make_df(seasons: list[int], n_per: int = 100) -> pd.DataFrame:
    rows = []
    for s in seasons:
        for _ in range(n_per):
            rows.append({"season": s, "value": np.random.rand()})
    return pd.DataFrame(rows)


class TestProbeWeeklyStats:
    def test_success(self):
        mock_df = _make_df([2021, 2022, 2023])
        with patch("nfl_data_py.import_weekly_data", return_value=mock_df):
            result = probe_weekly_stats()
        assert result.available
        assert result.min_season == 2021
        assert result.max_season == 2023
        assert result.n_seasons == 3
        assert result.n_rows == 300

    def test_empty_response(self):
        with patch("nfl_data_py.import_weekly_data", return_value=pd.DataFrame()):
            result = probe_weekly_stats()
        assert not result.available
        assert "empty" in result.error.lower()

    def test_exception_handled(self):
        with patch("nfl_data_py.import_weekly_data", side_effect=RuntimeError("network error")):
            result = probe_weekly_stats()
        assert not result.available
        assert "network error" in result.error

    def test_no_nfl_package(self):
        with patch("nfl_intelligence.coverage.season_probe._safe_import_nfl", return_value=False):
            result = probe_weekly_stats()
        assert not result.available
        assert "not installed" in result.error


class TestProbeSchedules:
    def test_success(self):
        mock_df = _make_df([2020, 2021, 2022])
        with patch("nfl_data_py.import_schedules", return_value=mock_df):
            result = probe_schedules()
        assert result.available
        assert result.min_season == 2020
        assert result.max_season == 2022


class TestProbeRosters:
    def test_success(self):
        mock_df = _make_df([2019, 2020])
        with patch("nfl_data_py.import_seasonal_rosters", return_value=mock_df):
            result = probe_rosters()
        assert result.available
        assert result.n_rows == 200


class TestProbeInjuries:
    def test_success(self):
        mock_df = _make_df([2015, 2016, 2017])
        with patch("nfl_data_py.import_injuries", return_value=mock_df):
            result = probe_injuries()
        assert result.available
        assert result.min_season == 2015
        assert result.max_season == 2017


class TestBuildCoverageMatrix:
    def _mock_probes(self):
        mock_df = _make_df([2022, 2023])
        patches = [
            patch("nfl_data_py.import_weekly_data", return_value=mock_df),
            patch("nfl_data_py.import_schedules", return_value=mock_df),
            patch("nfl_data_py.import_rosters", return_value=mock_df),
            patch("nfl_data_py.import_injuries", return_value=mock_df),
        ]
        return patches

    def test_returns_list_of_sources(self):
        mock_df = _make_df([2022, 2023])
        with (
            patch("nfl_data_py.import_weekly_data", return_value=mock_df),
            patch("nfl_data_py.import_schedules", return_value=mock_df),
            patch("nfl_data_py.import_seasonal_rosters", return_value=mock_df),
            patch("nfl_data_py.import_injuries", return_value=mock_df),
        ):
            results = build_coverage_matrix(output_dir=None, quick=True)
        assert isinstance(results, list)
        assert len(results) >= 4
        assert all(isinstance(r, SourceCoverage) for r in results)

    def test_saves_parquet(self, tmp_path: Path):
        mock_df = _make_df([2023])
        with (
            patch("nfl_data_py.import_weekly_data", return_value=mock_df),
            patch("nfl_data_py.import_schedules", return_value=mock_df),
            patch("nfl_data_py.import_seasonal_rosters", return_value=mock_df),
            patch("nfl_data_py.import_injuries", return_value=mock_df),
        ):
            build_coverage_matrix(output_dir=tmp_path, quick=True)
        assert (tmp_path / "coverage_matrix.parquet").exists()

    def test_all_unavailable_on_import_error(self):
        with patch("nfl_intelligence.coverage.season_probe._safe_import_nfl", return_value=False):
            results = build_coverage_matrix(output_dir=None, quick=True)
        assert all(not r.available for r in results)

    def test_source_coverage_fields(self):
        mock_df = _make_df([2023])
        with (
            patch("nfl_data_py.import_weekly_data", return_value=mock_df),
            patch("nfl_data_py.import_schedules", return_value=mock_df),
            patch("nfl_data_py.import_seasonal_rosters", return_value=mock_df),
            patch("nfl_data_py.import_injuries", return_value=mock_df),
        ):
            results = build_coverage_matrix(output_dir=None, quick=True)
        for r in results:
            assert hasattr(r, "source")
            assert hasattr(r, "available")
            assert hasattr(r, "n_rows")
