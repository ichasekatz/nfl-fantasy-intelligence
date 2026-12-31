"""Probe nflverse data sources for available historical coverage.

Builds a coverage matrix showing which season/data-type combinations are
available via nfl_data_py, without loading full data (uses small test fetches).

Usage:
    from nfl_intelligence.ingestion.coverage_probe import probe_coverage
    matrix = probe_coverage(start_season=1999, end_season=2026)
    print(matrix)
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

from loguru import logger


_CURRENT_YEAR = _dt.datetime.now().year

# nflverse data source availability by era (approximate)
_SOURCE_MIN_SEASONS: dict[str, int] = {
    "weekly_stats": 1999,
    "schedules": 1999,
    "rosters": 1999,
    "injuries": 2009,
    "snap_counts": 2012,
    "pbp": 1999,
    "ngs_passing": 2016,
    "ngs_rushing": 2016,
    "ngs_receiving": 2016,
    "depth_charts": 2001,
    "pfr_weekly": 2018,
}

_SOURCE_MAX_SEASONS: dict[str, int] = {
    k: _CURRENT_YEAR for k in _SOURCE_MIN_SEASONS
}


@dataclass
class CoverageRow:
    """Availability of one data source for one season.

    Args:
        season: NFL season year.
        source: nflverse data source name.
        available: Whether the source is expected to have data.
        verified: Whether a live fetch was attempted.
        note: Human-readable note (error or info).
    """

    season: int
    source: str
    available: bool
    verified: bool = False
    note: str = ""


@dataclass
class CoverageMatrix:
    """Full coverage matrix for a season range.

    Args:
        start_season: First season in range.
        end_season: Last season in range.
        rows: Individual CoverageRow objects.
        sources: Unique source names in matrix.
        seasons: Unique seasons in matrix.
    """

    start_season: int
    end_season: int
    rows: list[CoverageRow] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    seasons: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[int, dict[str, bool]]:
        """Return {season: {source: available}} mapping."""
        result: dict[int, dict[str, bool]] = {}
        for row in self.rows:
            result.setdefault(row.season, {})[row.source] = row.available
        return result

    def missing_sources(self, season: int) -> list[str]:
        """Return sources unavailable for a given season."""
        d = self.as_dict()
        return [s for s, avail in d.get(season, {}).items() if not avail]

    def available_seasons_for(self, source: str) -> list[int]:
        """Return sorted list of seasons where source is available."""
        return sorted(r.season for r in self.rows if r.source == source and r.available)

    def summary(self) -> str:
        """Human-readable summary."""
        d = self.as_dict()
        lines = ["Coverage Matrix Summary", "=" * 40]
        for s in sorted(d):
            avail = sum(1 for v in d[s].values() if v)
            total = len(d[s])
            lines.append(f"  {s}: {avail}/{total} sources available")
        return "\n".join(lines)


def probe_coverage(
    start_season: int = 1999,
    end_season: int | None = None,
    verify: bool = False,
) -> CoverageMatrix:
    """Build a coverage matrix for nflverse sources over a season range.

    Uses known min/max seasons from nflverse documentation without fetching
    data unless verify=True. When verify=True, attempts a minimal fetch for
    each source/season combination to confirm actual availability.

    Args:
        start_season: First season to probe (default 1999).
        end_season: Last season to probe (default current year).
        verify: Attempt live fetches to confirm availability (slow).

    Returns:
        CoverageMatrix with availability per season per source.
    """
    if end_season is None:
        end_season = _CURRENT_YEAR

    seasons = list(range(start_season, end_season + 1))
    sources = sorted(_SOURCE_MIN_SEASONS.keys())

    rows: list[CoverageRow] = []
    for season in seasons:
        for source in sources:
            min_s = _SOURCE_MIN_SEASONS.get(source, 9999)
            max_s = _SOURCE_MAX_SEASONS.get(source, 0)
            expected = min_s <= season <= max_s

            verified = False
            note = ""

            if verify and expected:
                verified, note = _verify_source(source, season)
            elif not expected:
                note = f"outside known range ({min_s}–{max_s})"

            rows.append(CoverageRow(
                season=season,
                source=source,
                available=expected if not verify else verified,
                verified=verify,
                note=note,
            ))

    logger.info(
        "Coverage probe: {} seasons × {} sources = {} rows",
        len(seasons), len(sources), len(rows),
    )
    return CoverageMatrix(
        start_season=start_season,
        end_season=end_season,
        rows=rows,
        sources=sources,
        seasons=seasons,
    )


def _verify_source(source: str, season: int) -> tuple[bool, str]:
    """Attempt a minimal live fetch to verify source availability.

    Args:
        source: nflverse source name.
        season: NFL season year.

    Returns:
        (available, note)
    """
    try:
        import nfl_data_py as nfl

        fetch_map = {
            "weekly_stats": lambda: nfl.import_weekly_data([season], ["player_id", "player_name", "position"]),
            "schedules": lambda: nfl.import_schedules([season]),
            "rosters": lambda: nfl.import_weekly_rosters([season]),
            "snap_counts": lambda: nfl.import_snap_counts([season]),
            "pbp": lambda: nfl.import_pbp_data([season], columns=["game_id", "play_id", "posteam"]),
            "ngs_passing": lambda: nfl.import_ngs_data(stat_type="passing", seasons=[season]),
            "ngs_rushing": lambda: nfl.import_ngs_data(stat_type="rushing", seasons=[season]),
            "ngs_receiving": lambda: nfl.import_ngs_data(stat_type="receiving", seasons=[season]),
            "injuries": lambda: nfl.import_injuries([season]),
            "depth_charts": lambda: nfl.import_depth_charts([season]),
            "pfr_weekly": lambda: nfl.import_weekly_pfr(stat_type="passing", years=[season]),
        }

        fn = fetch_map.get(source)
        if fn is None:
            return False, f"no fetch function for {source}"

        df = fn()
        if df is None or (hasattr(df, "__len__") and len(df) == 0):
            return False, "empty response"
        return True, f"{len(df)} rows"

    except Exception as e:
        return False, str(e)[:120]


def build_coverage_report(matrix: CoverageMatrix) -> list[dict]:
    """Convert CoverageMatrix to list of dicts for DataFrame or JSON export.

    Args:
        matrix: CoverageMatrix from probe_coverage().

    Returns:
        list of {season, source, available, verified, note}.
    """
    return [
        {
            "season": r.season,
            "source": r.source,
            "available": r.available,
            "verified": r.verified,
            "note": r.note,
        }
        for r in matrix.rows
    ]
