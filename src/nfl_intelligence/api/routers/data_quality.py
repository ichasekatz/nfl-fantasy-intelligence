"""Data quality router — season completeness and coverage endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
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
