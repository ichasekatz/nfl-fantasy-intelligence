"""Probe nflverse / nfl_data_py for available season coverage.

Builds a coverage matrix: source → {min_season, max_season, n_seasons, notes}.
Saves result to data/processed/coverage_matrix.parquet.

Usage:
    python -m nfl_intelligence.coverage.season_probe

No external scraping. Only nflverse package (nfl_data_py) which pulls from
GitHub-hosted parquet files under its authorised terms.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class SourceCoverage:
    source: str
    description: str
    min_season: int | None = None
    max_season: int | None = None
    n_seasons: int = 0
    n_rows: int = 0
    available: bool = False
    error: str = ""
    notes: str = ""


def _safe_import_nfl() -> bool:
    try:
        import nfl_data_py  # noqa: F401
        return True
    except ImportError:
        return False


def probe_weekly_stats() -> SourceCoverage:
    cov = SourceCoverage(
        source="nfl_data_py.weekly_stats",
        description="Weekly player stats (rushing/receiving/passing) via nfl_data_py",
    )
    if not _safe_import_nfl():
        cov.error = "nfl_data_py not installed"
        return cov
    try:
        import nfl_data_py as nfl

        # Try fetching a known range; widen if needed
        seasons = list(range(1999, datetime.date.today().year + 1))
        df = nfl.import_weekly_data(seasons, downcast=False)
        if df is None or len(df) == 0:
            cov.error = "empty response"
            return cov
        season_col = "season" if "season" in df.columns else None
        if season_col:
            cov.min_season = int(df[season_col].min())
            cov.max_season = int(df[season_col].max())
            cov.n_seasons = int(df[season_col].nunique())
        cov.n_rows = len(df)
        cov.available = True
    except Exception as exc:
        cov.error = str(exc)[:200]
    return cov


def probe_schedules() -> SourceCoverage:
    cov = SourceCoverage(
        source="nfl_data_py.schedules",
        description="Game schedules (home/away/spread/totals) via nfl_data_py",
    )
    if not _safe_import_nfl():
        cov.error = "nfl_data_py not installed"
        return cov
    try:
        import nfl_data_py as nfl

        seasons = list(range(1999, datetime.date.today().year + 1))
        df = nfl.import_schedules(seasons)
        if df is None or len(df) == 0:
            cov.error = "empty response"
            return cov
        season_col = "season" if "season" in df.columns else None
        if season_col:
            cov.min_season = int(df[season_col].min())
            cov.max_season = int(df[season_col].max())
            cov.n_seasons = int(df[season_col].nunique())
        cov.n_rows = len(df)
        cov.available = True
    except Exception as exc:
        cov.error = str(exc)[:200]
    return cov


def probe_pbp(sample_seasons: list[int] | None = None) -> SourceCoverage:
    """Probe play-by-play. Only fetches 1 season for speed; reports available range."""
    cov = SourceCoverage(
        source="nfl_data_py.pbp",
        description="Play-by-play data (yards, epa, success) via nfl_data_py",
    )
    if not _safe_import_nfl():
        cov.error = "nfl_data_py not installed"
        return cov
    try:
        import nfl_data_py as nfl

        seasons = sample_seasons or [2023]
        df = nfl.import_pbp_data(seasons, downcast=False, cache=False)
        if df is None or len(df) == 0:
            cov.error = "empty response"
            return cov
        season_col = "season" if "season" in df.columns else None
        if season_col:
            cov.min_season = int(df[season_col].min())
            cov.max_season = int(df[season_col].max())
            cov.n_seasons = len(seasons)
        cov.n_rows = len(df)
        cov.available = True
        cov.notes = "Full historical range: 1999+. Probe uses sample season for speed."
    except Exception as exc:
        cov.error = str(exc)[:200]
    return cov


def probe_rosters() -> SourceCoverage:
    cov = SourceCoverage(
        source="nfl_data_py.rosters",
        description="Seasonal roster data (position, team) via nfl_data_py",
    )
    if not _safe_import_nfl():
        cov.error = "nfl_data_py not installed"
        return cov
    try:
        import nfl_data_py as nfl

        seasons = list(range(2000, datetime.date.today().year + 1))
        df = nfl.import_seasonal_rosters(seasons)
        if df is None or len(df) == 0:
            cov.error = "empty response"
            return cov
        season_col = "season" if "season" in df.columns else None
        if season_col:
            cov.min_season = int(df[season_col].min())
            cov.max_season = int(df[season_col].max())
            cov.n_seasons = int(df[season_col].nunique())
        cov.n_rows = len(df)
        cov.available = True
    except Exception as exc:
        cov.error = str(exc)[:200]
    return cov


def probe_injuries() -> SourceCoverage:
    cov = SourceCoverage(
        source="nfl_data_py.injuries",
        description="Weekly injury designations via nfl_data_py",
    )
    if not _safe_import_nfl():
        cov.error = "nfl_data_py not installed"
        return cov
    try:
        import nfl_data_py as nfl

        seasons = list(range(2009, datetime.date.today().year + 1))
        df = nfl.import_injuries(seasons)
        if df is None or len(df) == 0:
            cov.error = "empty response"
            return cov
        season_col = "season" if "season" in df.columns else None
        if season_col:
            cov.min_season = int(df[season_col].min())
            cov.max_season = int(df[season_col].max())
            cov.n_seasons = int(df[season_col].nunique())
        cov.n_rows = len(df)
        cov.available = True
    except Exception as exc:
        cov.error = str(exc)[:200]
    return cov


def build_coverage_matrix(
    output_dir: Path | None = None,
    quick: bool = False,
) -> list[SourceCoverage]:
    """Run all probes and return coverage list.

    Args:
        output_dir: If given, saves coverage_matrix.parquet there.
        quick: Skip slow pbp probe.

    Returns:
        List of SourceCoverage dataclass instances.
    """
    logger.info("Probing data source coverage...")
    results: list[SourceCoverage] = []

    for probe_fn in [probe_weekly_stats, probe_schedules, probe_rosters, probe_injuries]:
        logger.info(f"  Probing {probe_fn.__name__}...")
        results.append(probe_fn())

    if not quick:
        logger.info("  Probing pbp (sample season)...")
        results.append(probe_pbp([2023]))

    for r in results:
        status = "✓" if r.available else "✗"
        season_range = f"{r.min_season}–{r.max_season}" if r.min_season else "n/a"
        logger.info(f"  {status} {r.source}: {season_range} ({r.n_rows:,} rows)")

    if output_dir:
        try:
            import polars as pl

            rows = [
                {
                    "source": r.source,
                    "description": r.description,
                    "min_season": r.min_season,
                    "max_season": r.max_season,
                    "n_seasons": r.n_seasons,
                    "n_rows": r.n_rows,
                    "available": r.available,
                    "error": r.error,
                    "notes": r.notes,
                    "probed_at": datetime.datetime.now().isoformat(),
                }
                for r in results
            ]
            df = pl.DataFrame(rows)
            output_dir.mkdir(parents=True, exist_ok=True)
            df.write_parquet(str(output_dir / "coverage_matrix.parquet"))
            logger.info(f"Coverage matrix saved → {output_dir / 'coverage_matrix.parquet'}")
        except Exception as exc:
            logger.warning(f"Could not save coverage matrix: {exc}")

    return results


if __name__ == "__main__":
    import os
    from pathlib import Path as _Path

    _repo_root = _Path(__file__).parents[4]
    _data_dir = _Path(os.environ.get("DATA_DIR", str(_repo_root / "data")))
    build_coverage_matrix(output_dir=_data_dir / "processed", quick=False)
