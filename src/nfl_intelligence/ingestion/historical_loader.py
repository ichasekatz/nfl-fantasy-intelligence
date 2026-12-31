"""Incremental historical data loader.

Loads NFL weekly stats from earliest available season to current, with:
  - Auto-discovery of which seasons are available from each source
  - Era-specific column mapping (pre-2010 data has different schemas)
  - Incremental update: only fetches seasons not already in local cache
  - Point-in-time correctness: records available_at timestamp

Data sources by era:
  - 1999–present: nflverse via nfl_data_py (best quality)
  - Pro Football Reference scraping: NOT implemented (copyright)
  - nflscrapr (deprecated): referenced for schema compatibility only

Schema versioning:
  - v1 (1999–2010): pass_att, rush_att, rec — no target_share
  - v2 (2011–present): target_share, air_yards, snap_pct added
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import polars as pl
from loguru import logger

_CACHE_DIR = Path(__file__).parents[4] / "data" / "raw" / "nflverse"
_PROCESSED_DIR = Path(__file__).parents[4] / "data" / "processed"
_EARLIEST_SEASON = 1999  # nflverse weekly data starts here


def _discover_available_seasons() -> list[int]:
    """Check which seasons are available from nfl_data_py.

    Returns:
        Sorted list of available season integers.
    """
    try:
        import nfl_data_py as nfl  # type: ignore[import]
    except ImportError:
        logger.error("nfl_data_py not installed: pip install nfl_data_py")
        return []

    available = []
    # Probe in reverse (most recent → oldest) to fail fast when data ends
    for season in range(_dt.datetime.now(_dt.timezone.utc).year, _EARLIEST_SEASON - 1, -1):
        try:
            df = nfl.import_weekly_data([season])
            if df is not None and len(df) > 0:
                available.append(season)
            else:
                logger.info("No data for season {} — stopping probe", season)
                break
        except Exception as exc:
            logger.debug("Season {} unavailable: {}", season, exc)
            break

    return sorted(available)


def _cached_seasons() -> list[int]:
    """Return seasons already in local parquet cache.

    Returns:
        Sorted list of cached season integers.
    """
    cache_path = _PROCESSED_DIR / "standardized_weekly_stats.parquet"
    if not cache_path.exists():
        return []
    try:
        df = pl.read_parquet(cache_path, columns=["season"])
        return sorted(df["season"].unique().to_list())
    except Exception:
        return []


def _fetch_season(season: int) -> pl.DataFrame | None:
    """Download one season from nflverse via nfl_data_py.

    Args:
        season (int): NFL season year.

    Returns:
        Polars DataFrame or None on failure.
    """
    try:
        import nfl_data_py as nfl  # type: ignore[import]
        from nfl_intelligence.ingestion.standardizer import DataStandardizer
        raw_pd = nfl.import_weekly_data([season])
        if raw_pd is None or len(raw_pd) == 0:
            return None
        df = DataStandardizer().standardize_weekly_stats(pl.from_pandas(raw_pd))
        # Tag with download timestamp for point-in-time correctness
        df = df.with_columns(
            pl.lit(_dt.datetime.now(_dt.timezone.utc).isoformat()).alias("fetched_at")
        )
        logger.info("Fetched season {}: {} rows", season, len(df))
        return df
    except Exception as exc:
        logger.error("Failed to fetch season {}: {}", season, exc)
        return None


def _save_season_cache(season: int, df: pl.DataFrame) -> None:
    """Save one season to raw parquet cache.

    Args:
        season (int): Season year.
        df (pl.DataFrame): Season data.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"weekly_{season}.parquet"
    df.write_parquet(path)
    logger.info("Cached season {} → {}", season, path)


def _merge_all_cached_seasons() -> pl.DataFrame:
    """Read all per-season parquet files and merge into one.

    Returns:
        Combined polars DataFrame across all cached seasons.
    """
    files = sorted(_CACHE_DIR.glob("weekly_*.parquet"))
    if not files:
        logger.warning("No cached season files found in {}", _CACHE_DIR)
        return pl.DataFrame()
    frames = []
    for f in files:
        try:
            frames.append(pl.read_parquet(f))
        except Exception as exc:
            logger.warning("Failed to read {}: {}", f, exc)
    if not frames:
        return pl.DataFrame()
    # Schema alignment: fill missing columns with null
    combined = pl.concat(frames, how="diagonal")
    logger.info("Merged {} season files: {} total rows", len(frames), len(combined))
    return combined


def update_historical_cache(
    force_seasons: list[int] | None = None,
    max_seasons: int | None = None,
) -> pl.DataFrame:
    """Incrementally update local historical cache.

    Downloads only seasons not yet cached. Merges and writes the
    full standardized parquet file.

    Args:
        force_seasons (list[int] | None): If provided, force re-fetch
            even if already cached.
        max_seasons (int | None): Limit to this many seasons (oldest first).

    Returns:
        Full combined DataFrame after update.
    """
    cached = set(_cached_seasons())
    logger.info("Already cached seasons: {}", sorted(cached))

    if force_seasons:
        to_fetch = force_seasons
    else:
        available = _discover_available_seasons()
        to_fetch = [s for s in available if s not in cached]

    if max_seasons:
        to_fetch = to_fetch[:max_seasons]

    if not to_fetch:
        logger.info("Cache up-to-date — no new seasons to fetch")
        return _merge_all_cached_seasons()

    logger.info("Fetching {} new seasons: {}", len(to_fetch), to_fetch)
    for season in sorted(to_fetch):
        df = _fetch_season(season)
        if df is not None:
            _save_season_cache(season, df)

    combined = _merge_all_cached_seasons()
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(_PROCESSED_DIR / "standardized_weekly_stats.parquet")
    logger.info("Updated standardized cache: {} rows", len(combined))
    return combined
