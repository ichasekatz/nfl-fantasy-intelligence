"""Data quality router — season completeness and coverage endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/data-quality", tags=["data-quality"])

_repo_root = Path(__file__).parents[6]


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

    cache = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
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
