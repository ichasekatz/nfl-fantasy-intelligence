"""nflverse data ingestion via nfl_data_py.

Downloads, caches, and loads NFL data from the nflverse ecosystem. All fetched
DataFrames gain an ``available_at`` column recording the ingestion timestamp —
critical for point-in-time correctness in model training.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import polars as pl
from loguru import logger

if TYPE_CHECKING:
    pass

# Maximum recommended seasons for play-by-play without an explicit override.
_pbp_season_warn_threshold = 3


class NflverseIngestionError(RuntimeError):
    """Raised when an nflverse data fetch fails."""


class NflverseIngester:
    """Downloads and caches NFL data using nfl_data_py.

    Data is stored as per-season Parquet files under ``data_root/raw/nflverse/``.
    If a cached file already exists, it is loaded without re-downloading.

    Args:
        data_root: Root directory for all project data.
        cache_raw: Whether to persist downloaded data to Parquet. Defaults to True.
    """

    def __init__(self, data_root: Path, cache_raw: bool = True) -> None:
        """Initialize the ingester with a data root and caching preference."""
        self._data_root = Path(data_root)
        self._cache_raw = cache_raw
        self._raw_dir = self._data_root / "raw" / "nflverse"
        self._raw_dir.mkdir(parents=True, exist_ok=True)

    # ── Public fetch methods ───────────────────────────────────────────────

    def fetch_weekly_stats(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch weekly player statistics for the given seasons.

        Args:
            seasons: List of NFL seasons (year integers, e.g. [2022, 2023]).

        Returns:
            Combined polars DataFrame with one row per player-week.

        Raises:
            NflverseIngestionError: If the download fails for any season.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="weekly",
            download_fn=self._download_weekly,
        )

    def fetch_play_by_play(self, seasons: list[int], force: bool = False) -> pl.DataFrame:
        """Fetch play-by-play data for the given seasons.

        Note: PBP data is very large (~1–2 GB per season compressed). Fetching
        more than three seasons at once is not recommended without sufficient RAM.

        Args:
            seasons: List of NFL seasons.
            force: If True, suppress the large-dataset warning.

        Returns:
            Combined polars DataFrame with one row per play.

        Raises:
            NflverseIngestionError: If the download fails for any season.
        """
        if len(seasons) > _pbp_season_warn_threshold and not force:
            logger.warning(
                "Fetching PBP data for {} seasons. This may require >{}GB of RAM. "
                "Pass force=True to suppress this warning.",
                len(seasons),
                len(seasons) * 2,
            )
        return self._fetch_per_season(
            seasons=seasons,
            prefix="pbp",
            download_fn=self._download_pbp,
        )

    def fetch_rosters(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch weekly roster data for the given seasons.

        Args:
            seasons: List of NFL seasons.

        Returns:
            Combined polars DataFrame with roster entries per player-week.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="rosters",
            download_fn=self._download_rosters,
        )

    def fetch_schedules(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch game schedule data for the given seasons.

        Args:
            seasons: List of NFL seasons.

        Returns:
            Combined polars DataFrame with one row per game.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="schedules",
            download_fn=self._download_schedules,
        )

    def fetch_injuries(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch weekly injury report data for the given seasons.

        Args:
            seasons: List of NFL seasons.

        Returns:
            Combined polars DataFrame with injury designations per player-week.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="injuries",
            download_fn=self._download_injuries,
        )

    def fetch_snap_counts(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch weekly snap count data for the given seasons.

        Args:
            seasons: List of NFL seasons.

        Returns:
            Combined polars DataFrame with offensive/defensive snap counts per player-week.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="snap_counts",
            download_fn=self._download_snap_counts,
        )

    def fetch_depth_charts(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch weekly depth chart data for the given seasons.

        Args:
            seasons: List of NFL seasons.

        Returns:
            Combined polars DataFrame with depth chart positions per player-week.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="depth_charts",
            download_fn=self._download_depth_charts,
        )

    def fetch_draft_picks(self, seasons: list[int]) -> pl.DataFrame:
        """Fetch NFL draft pick data for the given seasons.

        Args:
            seasons: List of NFL seasons (draft year).

        Returns:
            Combined polars DataFrame with one row per draft pick.

        Raises:
            NflverseIngestionError: If the download fails.
        """
        return self._fetch_per_season(
            seasons=seasons,
            prefix="draft_picks",
            download_fn=self._download_draft_picks,
        )

    # ── Private orchestration ──────────────────────────────────────────────

    def _fetch_per_season(
        self,
        seasons: list[int],
        prefix: str,
        download_fn: object,
    ) -> pl.DataFrame:
        """Fetch data for each season, using cache when available.

        Args:
            seasons: List of NFL season years.
            prefix: File prefix used to form the cache path (e.g. "weekly").
            download_fn: Callable accepting a list[int] and returning pd.DataFrame.

        Returns:
            Combined polars DataFrame across all seasons with an ``available_at`` column.

        Raises:
            NflverseIngestionError: If a download or cache read fails.
        """
        frames: list[pl.DataFrame] = []
        ingestion_ts = datetime.now(tz=timezone.utc).isoformat()

        for season in seasons:
            cache_path = self._raw_dir / f"{prefix}_{season}.parquet"

            if self._cache_raw and cache_path.exists():
                logger.info("Loading cached {} for season {} from {}", prefix, season, cache_path)
                try:
                    df = pl.read_parquet(cache_path)
                    frames.append(df)
                    continue
                except Exception as exc:
                    logger.warning("Cache read failed ({}), re-downloading: {}", cache_path, exc)

            logger.info("Downloading {} for season {} …", prefix, season)
            try:
                raw_pd: pd.DataFrame = download_fn([season])
            except Exception as exc:
                raise NflverseIngestionError(
                    f"Failed to download {prefix} for season {season}: {exc}"
                ) from exc

            df = pl.from_pandas(raw_pd, schema_overrides={})
            df = df.with_columns(pl.lit(ingestion_ts).alias("available_at"))

            if self._cache_raw:
                logger.info("Caching {} season {} → {}", prefix, season, cache_path)
                try:
                    df.write_parquet(cache_path)
                except Exception as exc:
                    logger.warning("Cache write failed for {}: {}", cache_path, exc)

            frames.append(df)

        if not frames:
            raise NflverseIngestionError(f"No data returned for {prefix} seasons={seasons}")

        return pl.concat(frames, how="diagonal_relaxed")

    # ── Private download wrappers (lazy-import nfl_data_py) ───────────────

    def _download_weekly(self, seasons: list[int]) -> pd.DataFrame:
        """Download weekly player stats via nfl_data_py.

        Lazy-imports the library so the worker process only pays the import cost once.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_weekly_data(seasons)

    def _download_pbp(self, seasons: list[int]) -> pd.DataFrame:
        """Download play-by-play data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_pbp_data(seasons)

    def _download_rosters(self, seasons: list[int]) -> pd.DataFrame:
        """Download weekly roster data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_rosters(seasons)

    def _download_schedules(self, seasons: list[int]) -> pd.DataFrame:
        """Download game schedule data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_schedules(seasons)

    def _download_injuries(self, seasons: list[int]) -> pd.DataFrame:
        """Download weekly injury report data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_injuries(seasons)

    def _download_snap_counts(self, seasons: list[int]) -> pd.DataFrame:
        """Download snap count data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_snap_counts(seasons)

    def _download_depth_charts(self, seasons: list[int]) -> pd.DataFrame:
        """Download depth chart data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_depth_charts(seasons)

    def _download_draft_picks(self, seasons: list[int]) -> pd.DataFrame:
        """Download draft pick data via nfl_data_py.

        Args:
            seasons: List of seasons to download.

        Returns:
            pandas DataFrame from nfl_data_py.
        """
        import nfl_data_py as nfl

        return nfl.import_draft_picks(seasons)
