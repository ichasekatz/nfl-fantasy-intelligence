"""Projections router — weekly player projection endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/projections", tags=["projections"])

_repo_root = Path(__file__).parents[6]


class ProjectionRow(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    opponent: str
    season: int
    week: int
    projected_points: float
    floor: float
    ceiling: float
    std: float
    scoring_format: str


class ProjectionsResponse(BaseModel):
    players: list[ProjectionRow]
    total: int
    page: int
    page_size: int
    season: int
    week: int


@router.get("", response_model=ProjectionsResponse)
async def get_projections(
    position: Annotated[str | None, Query()] = None,
    season: Annotated[int, Query(ge=1999, le=2030)] = 2024,
    week: Annotated[int, Query(ge=1, le=22)] = 1,
    scoring_format: Annotated[str, Query()] = "half_ppr",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ProjectionsResponse:
    """Return weekly player projections with pagination.

    Falls back to EWM rolling predictions from cached data.
    """
    import polars as pl

    data_root = _repo_root / "data"
    cache_path = data_root / "processed" / "standardized_weekly_stats.parquet"

    if not cache_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No cached weekly stats. Run update_historical_data.py first.",
        )

    df = pl.read_parquet(str(cache_path))

    # Filter to season/week — use previous week's data as proxy for projections
    target_col_map = {
        "half_ppr": "fantasy_points_hppr",
        "standard": "fantasy_points_std",
        "full_ppr": "fantasy_points_ppr",
    }
    target = target_col_map.get(scoring_format, "fantasy_points_hppr")

    if "fantasy_points_hppr" not in df.columns:
        # Try alternate column names
        for alt in ["half_ppr_points", "half_ppr", "fantasy_pts_hppr"]:
            if alt in df.columns:
                df = df.rename({alt: "fantasy_points_hppr"})
                break

    # Build rolling EWM projections using prior weeks
    prior = df.filter(pl.col("season") == season).filter(pl.col("week") < week)
    if len(prior) == 0:
        prior = df.filter(pl.col("season") == season - 1)

    if position:
        pos_col = "position"
        if pos_col in prior.columns:
            prior = prior.filter(pl.col(pos_col) == position)

    if target not in prior.columns:
        # Fallback to any available fantasy points column
        fp_cols = [c for c in prior.columns if "fantasy" in c.lower() or "pts" in c.lower()]
        if fp_cols:
            prior = prior.rename({fp_cols[0]: target})
        else:
            raise HTTPException(status_code=422, detail=f"No fantasy points column found.")

    # Latest-week EWM per player
    id_col = "gsis_id" if "gsis_id" in prior.columns else "player_id"
    name_col = "player_name" if "player_name" in prior.columns else id_col
    team_col = "team" if "team" in prior.columns else "recent_team"

    alpha = 1 - 0.5 ** (1 / 3.0)

    latest = (
        prior
        .sort([id_col, "season", "week"])
        .group_by(id_col)
        .agg([
            pl.col(name_col).last().alias("player_name"),
            pl.col("position").last().alias("position") if "position" in prior.columns else pl.lit("?").alias("position"),
            pl.col(team_col).last().alias("team") if team_col in prior.columns else pl.lit("?").alias("team"),
            pl.col(target).ewm_mean(alpha=alpha).last().alias("projected_points"),
            pl.col(target).std().alias("std"),
        ])
        .with_columns([
            (pl.col("projected_points") - pl.col("std")).alias("floor"),
            (pl.col("projected_points") + pl.col("std")).alias("ceiling"),
        ])
        .sort("projected_points", descending=True)
    )

    total = len(latest)
    offset = (page - 1) * page_size
    page_df = latest.slice(offset, page_size)

    rows = []
    for row in page_df.to_dicts():
        rows.append(ProjectionRow(
            player_id=str(row.get(id_col, "")),
            player_name=str(row.get("player_name", "")),
            position=str(row.get("position", "?")),
            team=str(row.get("team", "")),
            opponent="",  # schedule join not implemented here
            season=season,
            week=week,
            projected_points=round(float(row.get("projected_points") or 0), 2),
            floor=round(float(row.get("floor") or 0), 2),
            ceiling=round(float(row.get("ceiling") or 0), 2),
            std=round(float(row.get("std") or 0), 2),
            scoring_format=scoring_format,
        ))

    return ProjectionsResponse(players=rows, total=total, page=page, page_size=page_size, season=season, week=week)
