"""Tests for incremental historical data loader."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest


class TestCachedSeasons:
    def test_returns_empty_when_no_file(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import _cached_seasons
        with patch("nfl_intelligence.ingestion.historical_loader._PROCESSED_DIR", tmp_path):
            result = _cached_seasons()
        assert result == []

    def test_reads_seasons_from_parquet(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import _cached_seasons
        df = pl.DataFrame({"season": [2022, 2022, 2023, 2024]})
        path = tmp_path / "standardized_weekly_stats.parquet"
        df.write_parquet(path)
        with patch("nfl_intelligence.ingestion.historical_loader._PROCESSED_DIR", tmp_path):
            result = _cached_seasons()
        assert result == [2022, 2023, 2024]


class TestMergeAllCachedSeasons:
    def test_returns_empty_when_no_files(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import _merge_all_cached_seasons
        with patch("nfl_intelligence.ingestion.historical_loader._CACHE_DIR", tmp_path):
            df = _merge_all_cached_seasons()
        assert len(df) == 0

    def test_merges_multiple_files(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import _merge_all_cached_seasons
        for season in [2022, 2023]:
            pl.DataFrame({"season": [season], "yards": [100 + season]}).write_parquet(
                tmp_path / f"weekly_{season}.parquet"
            )
        with patch("nfl_intelligence.ingestion.historical_loader._CACHE_DIR", tmp_path):
            df = _merge_all_cached_seasons()
        assert len(df) == 2
        assert set(df["season"].to_list()) == {2022, 2023}


class TestSaveSeasonCache:
    def test_writes_parquet(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import _save_season_cache
        df = pl.DataFrame({"season": [2024], "yards": [150]})
        with patch("nfl_intelligence.ingestion.historical_loader._CACHE_DIR", tmp_path):
            _save_season_cache(2024, df)
        path = tmp_path / "weekly_2024.parquet"
        assert path.exists()
        loaded = pl.read_parquet(path)
        assert len(loaded) == 1


class TestUpdateHistoricalCache:
    def test_no_fetch_when_up_to_date(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import update_historical_cache
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        # Pre-populate cache with one season
        pl.DataFrame({"season": [2024], "yards": [100]}).write_parquet(
            raw_dir / "weekly_2024.parquet"
        )
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        pl.DataFrame({"season": [2024]}).write_parquet(
            processed_dir / "standardized_weekly_stats.parquet"
        )
        with (
            patch("nfl_intelligence.ingestion.historical_loader._CACHE_DIR", raw_dir),
            patch("nfl_intelligence.ingestion.historical_loader._PROCESSED_DIR", processed_dir),
            patch(
                "nfl_intelligence.ingestion.historical_loader._discover_available_seasons",
                return_value=[2024],
            ),
        ):
            df = update_historical_cache()
        # Should return merged data without fetching
        assert len(df) > 0

    def test_force_seasons_fetches_given_seasons(self, tmp_path: Path):
        from nfl_intelligence.ingestion.historical_loader import update_historical_cache

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()

        mock_df = pl.DataFrame({"season": [2023], "yards": [100], "fetched_at": ["2024Z"]})

        with (
            patch("nfl_intelligence.ingestion.historical_loader._CACHE_DIR", raw_dir),
            patch("nfl_intelligence.ingestion.historical_loader._PROCESSED_DIR", processed_dir),
            patch(
                "nfl_intelligence.ingestion.historical_loader._fetch_season",
                return_value=mock_df,
            ) as mock_fetch,
        ):
            update_historical_cache(force_seasons=[2023])

        mock_fetch.assert_called_once_with(2023)
