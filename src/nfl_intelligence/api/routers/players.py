"""Players router — player search and detail endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, HTTPException, Path as FPath
from pydantic import BaseModel

router = APIRouter(prefix="/players", tags=["players"])

_repo_root = Path(__file__).parents[6]


class PlayerSummary(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    seasons_in_data: list[int]


class PlayerSearchResponse(BaseModel):
    players: list[PlayerSummary]
    total: int


class WeeklyStatRow(BaseModel):
    season: int
    week: int
    team: str
    opponent: str
    fantasy_points_hppr: float | None
    passing_yards: float | None
    rushing_yards: float | None
    receiving_yards: float | None
    targets: float | None
    receptions: float | None
    target_share: float | None
    snap_pct: float | None


class PlayerDetailResponse(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    weekly_stats: list[WeeklyStatRow]
    career_games: int
    career_avg_fantasy_pts: float | None


@router.get("/search", response_model=PlayerSearchResponse)
async def search_players(
    q: Annotated[str, Query(min_length=1)] = "",
    position: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> PlayerSearchResponse:
    """Search players by name."""
    import polars as pl

    cache = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if not cache.exists():
        return PlayerSearchResponse(players=[], total=0)

    df = pl.read_parquet(str(cache))
    id_col = "gsis_id" if "gsis_id" in df.columns else "player_id"
    name_col = "player_name" if "player_name" in df.columns else id_col

    if q:
        df = df.filter(pl.col(name_col).str.to_lowercase().str.contains(q.lower()))
    if position and "position" in df.columns:
        df = df.filter(pl.col("position") == position)

    team_col = "team" if "team" in df.columns else "recent_team"
    players_df = (
        df
        .group_by(id_col)
        .agg([
            pl.col(name_col).last().alias("player_name"),
            pl.col("position").last().alias("position") if "position" in df.columns else pl.lit("?").alias("position"),
            pl.col(team_col).last().alias("team") if team_col in df.columns else pl.lit("?").alias("team"),
            pl.col("season").unique().sort().alias("seasons"),
        ])
        .sort("player_name")
        .head(limit)
    )

    rows = [
        PlayerSummary(
            player_id=str(r[id_col]),
            player_name=str(r["player_name"]),
            position=str(r.get("position", "?")),
            team=str(r.get("team", "")),
            seasons_in_data=sorted(r["seasons"]),
        )
        for r in players_df.to_dicts()
    ]
    return PlayerSearchResponse(players=rows, total=len(rows))


@router.get("/{player_id}", response_model=PlayerDetailResponse)
async def get_player(
    player_id: Annotated[str, FPath()],
    season: Annotated[int | None, Query()] = None,
) -> PlayerDetailResponse:
    """Return full player detail with weekly stats."""
    import polars as pl

    cache = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if not cache.exists():
        raise HTTPException(status_code=503, detail="No data cached. Run update_historical_data.py.")

    df = pl.read_parquet(str(cache))
    id_col = "gsis_id" if "gsis_id" in df.columns else "player_id"

    player_df = df.filter(pl.col(id_col) == player_id)
    if len(player_df) == 0:
        raise HTTPException(status_code=404, detail=f"Player {player_id} not found.")

    if season:
        player_df = player_df.filter(pl.col("season") == season)

    name_col = "player_name" if "player_name" in player_df.columns else id_col
    team_col = "team" if "team" in player_df.columns else "recent_team"
    opp_col = "opponent" if "opponent" in player_df.columns else None

    def _safe_float(row: dict, col: str) -> float | None:
        v = row.get(col)
        return float(v) if v is not None else None

    weekly = []
    for row in player_df.sort(["season", "week"]).to_dicts():
        weekly.append(WeeklyStatRow(
            season=int(row.get("season", 0)),
            week=int(row.get("week", 0)),
            team=str(row.get(team_col, "")),
            opponent=str(row.get(opp_col, "")) if opp_col else "",
            fantasy_points_hppr=_safe_float(row, "fantasy_points_hppr"),
            passing_yards=_safe_float(row, "passing_yards"),
            rushing_yards=_safe_float(row, "rushing_yards"),
            receiving_yards=_safe_float(row, "receiving_yards"),
            targets=_safe_float(row, "targets"),
            receptions=_safe_float(row, "receptions"),
            target_share=_safe_float(row, "target_share"),
            snap_pct=_safe_float(row, "snap_pct"),
        ))

    fp_col = "fantasy_points_hppr"
    career_avg = None
    if fp_col in player_df.columns:
        vals = player_df[fp_col].drop_nulls()
        career_avg = round(float(vals.mean()), 2) if len(vals) > 0 else None

    return PlayerDetailResponse(
        player_id=player_id,
        player_name=str(player_df[name_col][0]),
        position=str(player_df["position"][0]) if "position" in player_df.columns else "?",
        team=str(player_df[team_col][-1]) if team_col in player_df.columns else "",
        weekly_stats=weekly,
        career_games=len(player_df),
        career_avg_fantasy_pts=career_avg,
    )
