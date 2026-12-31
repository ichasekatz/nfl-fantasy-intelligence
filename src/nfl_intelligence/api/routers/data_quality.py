"""Data quality router — season completeness and coverage endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/data-quality", tags=["data-quality"])


class SeasonCoverage(BaseModel):
    season: int
    n_rows: int
    n_weeks: int
    n_players: int
    is_complete: bool
    warnings: str
    missing_cols: str


class DataQualityResponse(BaseModel):
    seasons: list[SeasonCoverage]
    total_rows: int
    cached_path: str


@router.get("", response_model=DataQualityResponse)
async def get_data_quality() -> DataQualityResponse:
    """Return season-by-season data coverage and completeness."""
    import polars as pl
    from nfl_intelligence.ingestion.season_validation import validate_all_seasons, report_to_dataframe

    cache = processed_dir / "standardized_weekly_stats.parquet"
    if not cache.exists():
        raise HTTPException(
            status_code=404,
            detail="No cached data. Run scripts/update_historical_data.py first.",
        )

    df = pl.read_parquet(str(cache))
    reports = validate_all_seasons(df)
    report_df = report_to_dataframe(reports)

    seasons = [
        SeasonCoverage(
            season=int(r["season"]),
            n_rows=int(r["n_rows"]),
            n_weeks=int(r["n_weeks"]),
            n_players=int(r["n_players"]),
            is_complete=bool(r["is_complete"]),
            warnings=str(r["warnings"] or ""),
            missing_cols=str(r["missing_cols"] or ""),
        )
        for r in report_df.to_dicts()
    ]

    return DataQualityResponse(
        seasons=seasons,
        total_rows=len(df),
        cached_path=str(cache),
    )


class SourceRow(BaseModel):
    source: str
    description: str
    min_season: int | None
    max_season: int | None
    n_seasons: int
    n_rows: int
    available: bool
    error: str
    notes: str


@router.get("/source-coverage", response_model=list[SourceRow])
async def get_source_coverage() -> list[SourceRow]:
    """Return cached data-source coverage matrix (nflverse probe results).

    Returns empty list if probe has not been run yet.
    Run `python -m nfl_intelligence.coverage.season_probe` to generate.
    """
    import polars as pl

    matrix_path = processed_dir / "coverage_matrix.parquet"
    if not matrix_path.exists():
        return []

    df = pl.read_parquet(str(matrix_path))
    rows = []
    for r in df.to_dicts():
        rows.append(
            SourceRow(
                source=str(r.get("source", "")),
                description=str(r.get("description", "")),
                min_season=r.get("min_season"),
                max_season=r.get("max_season"),
                n_seasons=int(r.get("n_seasons", 0) or 0),
                n_rows=int(r.get("n_rows", 0) or 0),
                available=bool(r.get("available", False)),
                error=str(r.get("error", "") or ""),
                notes=str(r.get("notes", "") or ""),
            )
        )
    return rows


class CoverageMatrixRow(BaseModel):
    season: int
    source: str
    available: bool
    verified: bool
    note: str


@router.get("/coverage-matrix", response_model=list[CoverageMatrixRow])
async def get_coverage_matrix(
    start_season: Annotated[int, Query()] = 1999,
    end_season: Annotated[int | None, Query()] = None,
) -> list[CoverageMatrixRow]:
    """Return historical data coverage matrix from nflverse probe.

    Args:
        start_season: First season to include (default 1999).
        end_season: Last season to include (default current year).
    """
    from nfl_intelligence.ingestion.coverage_probe import build_coverage_report, probe_coverage

    matrix = probe_coverage(start_season=start_season, end_season=end_season, verify=False)
    rows = build_coverage_report(matrix)
    return [CoverageMatrixRow(**r) for r in rows]


class CoverageTendencyRow(BaseModel):
    team: str
    season: int
    weeks_observed: int
    zone_fraction: float
    blitz_rate: float
    pressure_rate: float
    yards_per_target_allowed: float
    completion_pct_allowed: float
    air_yards_fraction: float
    coverage_label: str
    is_zone_heavy: bool
    is_blitz_heavy: bool
    is_pass_friendly: bool


@router.get("/coverage-tendency", response_model=list[CoverageTendencyRow])
async def get_coverage_tendency(
    season: Annotated[int, Query(ge=2016, le=2030)] = 2023,
    week_cutoff: Annotated[int | None, Query(ge=1, le=22)] = None,
) -> list[CoverageTendencyRow]:
    """Classify each team's defensive coverage tendency (zone vs man).

    Derives zone/man/blitz classification from box-score proxy signals:
    air yards fraction, completion percentage allowed, yards per attempt.

    No look-ahead: when week_cutoff is provided, only uses data before that week.

    Args:
        season: NFL season year.
        week_cutoff: Exclude games from this week onward (for in-season use).
    """
    import polars as pl
    from nfl_intelligence.defensive_schemes.features import classify_coverage_tendency

    cache = processed_dir / "standardized_weekly_stats.parquet"
    if not cache.exists():
        return []

    df = pl.read_parquet(str(cache))
    result = classify_coverage_tendency(df, season=season, week_cutoff=week_cutoff)

    return [
        CoverageTendencyRow(
            team=ct.team,
            season=ct.season,
            weeks_observed=ct.weeks_observed,
            zone_fraction=round(ct.zone_fraction, 4),
            blitz_rate=round(ct.blitz_rate, 4),
            pressure_rate=round(ct.pressure_rate, 4),
            yards_per_target_allowed=round(ct.yards_per_target_allowed, 4),
            completion_pct_allowed=round(ct.completion_pct_allowed, 4),
            air_yards_fraction=round(ct.air_yards_fraction, 4),
            coverage_label=ct.coverage_label,
            is_zone_heavy=ct.is_zone_heavy,
            is_blitz_heavy=ct.is_blitz_heavy,
            is_pass_friendly=ct.is_pass_friendly,
        )
        for ct in sorted(result.values(), key=lambda x: x.team)
    ]
