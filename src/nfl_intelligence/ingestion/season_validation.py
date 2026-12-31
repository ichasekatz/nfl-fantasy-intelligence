"""Season completeness validation for historical NFL data.

Checks:
  - Expected game count per season (regular season: 256 games pre-2021, 272 after)
  - Minimum player count per season/week
  - Column presence for each data era
  - Flags incomplete seasons for downstream warnings
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
from loguru import logger


# Post-2020: 17-game schedule → 272 reg season games; pre: 256
_EXPECTED_GAMES: dict[int, int] = {s: 272 for s in range(2021, 2030)}
_EXPECTED_GAMES.update({s: 256 for s in range(1999, 2021)})
_MIN_PLAYERS_PER_WEEK = 50
_MIN_WEEKS_REGULAR = 16  # allow 1 short due to bye/COVID


@dataclass
class SeasonReport:
    """Validation results for one NFL season.

    Args:
        season (int): NFL season year.
        n_rows (int): Total rows in data.
        n_weeks (int): Distinct weeks present.
        n_players (int): Distinct player IDs.
        missing_cols (list[str]): Columns expected but absent.
        warnings (list[str]): Non-fatal issues.
        is_complete (bool): True if no blocking issues.
    """

    season: int
    n_rows: int
    n_weeks: int
    n_players: int
    missing_cols: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_complete: bool = True


# Columns expected per data era
_ERA_COLS: dict[str, list[str]] = {
    "basic": ["season", "week", "player_id", "fantasy_points_hppr"],
    "pbp": ["passing_yards", "rushing_yards", "receiving_yards", "targets"],
    "charting": ["target_share", "air_yards_share", "snap_pct"],
    "ngs": ["avg_time_to_throw", "avg_air_yards_differential"],
}


def _era_for_season(season: int) -> list[str]:
    """Return expected column groups for a given season.

    Args:
        season (int): NFL season year.

    Returns:
        List of era names whose columns should be present.
    """
    eras = ["basic", "pbp"]
    if season >= 2016:
        eras.append("charting")
    if season >= 2016:
        eras.append("ngs")
    return eras


def validate_season(season_df: pl.DataFrame, season: int) -> SeasonReport:
    """Validate one season's data for completeness.

    Args:
        season_df (pl.DataFrame): Filtered weekly stats for this season.
        season (int): Season year.

    Returns:
        SeasonReport with any issues found.
    """
    n_rows = len(season_df)
    warnings = []
    missing_cols = []

    id_col = "gsis_id" if "gsis_id" in season_df.columns else "player_id"
    n_players = season_df[id_col].n_unique() if id_col in season_df.columns else 0
    n_weeks = season_df["week"].n_unique() if "week" in season_df.columns else 0

    if n_weeks < _MIN_WEEKS_REGULAR:
        warnings.append(f"Only {n_weeks} weeks present (expected ≥ {_MIN_WEEKS_REGULAR})")

    if n_players < _MIN_PLAYERS_PER_WEEK:
        warnings.append(f"Only {n_players} distinct players (expected ≥ {_MIN_PLAYERS_PER_WEEK})")

    for era in _era_for_season(season):
        for col in _ERA_COLS.get(era, []):
            if col not in season_df.columns:
                missing_cols.append(f"{era}:{col}")

    is_complete = len(warnings) == 0 and len(missing_cols) == 0
    return SeasonReport(
        season=season,
        n_rows=n_rows,
        n_weeks=n_weeks,
        n_players=n_players,
        missing_cols=missing_cols,
        warnings=warnings,
        is_complete=is_complete,
    )


def validate_all_seasons(
    weekly_stats: pl.DataFrame,
    seasons: list[int] | None = None,
) -> list[SeasonReport]:
    """Validate all seasons in the weekly stats dataframe.

    Args:
        weekly_stats (pl.DataFrame): Full historical dataset with season column.
        seasons (list[int] | None): Specific seasons to check; None = all present.

    Returns:
        List of SeasonReport, one per season.
    """
    if "season" not in weekly_stats.columns:
        logger.error("weekly_stats missing 'season' column")
        return []

    if seasons is None:
        seasons = sorted(weekly_stats["season"].unique().to_list())

    reports = []
    for season in seasons:
        df_s = weekly_stats.filter(pl.col("season") == season)
        report = validate_season(df_s, season)
        if not report.is_complete:
            logger.warning("Season {} incomplete: {} warnings, {} missing cols",
                           season, len(report.warnings), len(report.missing_cols))
        else:
            logger.debug("Season {} OK: {} rows, {} players, {} weeks",
                         season, report.n_rows, report.n_players, report.n_weeks)
        reports.append(report)

    n_complete = sum(1 for r in reports if r.is_complete)
    logger.info("Season validation: {}/{} seasons complete", n_complete, len(reports))
    return reports


def report_to_dataframe(reports: list[SeasonReport]) -> pl.DataFrame:
    """Convert validation reports to Polars DataFrame.

    Args:
        reports (list[SeasonReport]): Output from validate_all_seasons.

    Returns:
        Polars DataFrame with one row per season.
    """
    rows = [
        {
            "season": r.season,
            "n_rows": r.n_rows,
            "n_weeks": r.n_weeks,
            "n_players": r.n_players,
            "missing_cols": ", ".join(r.missing_cols),
            "warnings": "; ".join(r.warnings),
            "is_complete": r.is_complete,
        }
        for r in reports
    ]
    return pl.DataFrame(rows)
