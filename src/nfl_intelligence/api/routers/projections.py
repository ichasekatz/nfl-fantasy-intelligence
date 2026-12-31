"""Projections router — weekly player projection endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/projections", tags=["projections"])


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

    cache_path = processed_dir / "standardized_weekly_stats.parquet"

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


class GameScriptResponse(BaseModel):
    team: str
    opponent: str
    point_spread: float
    win_probability: float
    expected_game_script: str
    pass_rate_multiplier: float
    rb_opportunity_multiplier: float
    wr_opportunity_multiplier: float
    note: str


@router.get("/game-script", response_model=GameScriptResponse)
async def get_game_script(
    team: Annotated[str, Query(description="Team abbreviation (e.g. KC)")],
    opponent: Annotated[str, Query(description="Opponent abbreviation")],
    point_spread: Annotated[float, Query(description="Team's point spread (negative = favored)")] = 0.0,
) -> GameScriptResponse:
    """Compute pre-game script adjustment from a point spread.

    Converts spread to win probability using NFL normal approximation and
    returns opportunity multipliers per position group.

    Args:
        team: Team abbreviation.
        opponent: Opponent abbreviation.
        point_spread: Team's point spread (negative = favored).
    """
    from nfl_intelligence.schedule.game_script import build_game_script_adjustment

    adj = build_game_script_adjustment(team=team, opponent=opponent, point_spread=point_spread)
    return GameScriptResponse(
        team=adj.team,
        opponent=adj.opponent,
        point_spread=adj.point_spread,
        win_probability=adj.win_probability,
        expected_game_script=adj.expected_game_script,
        pass_rate_multiplier=adj.pass_rate_multiplier,
        rb_opportunity_multiplier=adj.rb_opportunity_multiplier,
        wr_opportunity_multiplier=adj.wr_opportunity_multiplier,
        note=adj.note,
    )


class ContextAdjustedProjectionRequest(BaseModel):
    player_id: str
    position: str
    base_projection: float
    team: str = ""
    opponent: str = ""
    point_spread: float = 0.0
    temperature_f: float = 70.0
    wind_mph: float = 0.0
    is_dome: bool = False
    is_raining: bool = False
    is_snowing: bool = False
    injury_designation: str = "full"
    season: int = 2024
    week: int = 1


class ContextAdjustedProjectionResponse(BaseModel):
    player_id: str
    position: str
    base_projection: float
    adjusted_projection: float
    play_probability: float
    multipliers: dict[str, float]
    total_multiplier: float


@router.post("/adjusted-projection", response_model=ContextAdjustedProjectionResponse)
async def get_adjusted_projection(req: ContextAdjustedProjectionRequest) -> ContextAdjustedProjectionResponse:
    """Apply all context adjustments to a base EWM projection.

    Combines game-script, weather, and availability (injury) factors
    into a single adjusted projection for research and display.

    This is a pure-computation endpoint — no live data, no orders.

    Args:
        req: Player, position, base projection, and game context fields.
    """
    from nfl_intelligence.forecasting.context_pipeline import (
        ContextAdjustmentPipeline,
        GameContext,
        WeatherContext,
    )

    pipeline = ContextAdjustmentPipeline()
    ctx = GameContext(
        team=req.team,
        opponent=req.opponent,
        point_spread=req.point_spread,
        weather=WeatherContext(
            temperature_f=req.temperature_f,
            wind_mph=req.wind_mph,
            is_dome=req.is_dome,
            is_raining=req.is_raining,
            is_snowing=req.is_snowing,
        ),
        injury_designation=req.injury_designation,
        season=req.season,
        week=req.week,
    )
    result = pipeline.adjust(req.player_id, req.position, req.base_projection, ctx)
    return ContextAdjustedProjectionResponse(
        player_id=result.player_id,
        position=result.position,
        base_projection=result.base_projection,
        adjusted_projection=result.adjusted_projection,
        play_probability=result.play_probability,
        multipliers=result.multipliers,
        total_multiplier=round(result.total_multiplier(), 4),
    )


class GameContextResponse(BaseModel):
    team: str
    opponent: str
    point_spread: float
    win_probability: float
    expected_game_script: str
    temperature_f: float
    wind_mph: float
    is_dome: bool
    weather_impact_level: str
    # Combined multipliers (game script * weather)
    qb_multiplier: float
    wr_multiplier: float
    rb_multiplier: float
    k_multiplier: float
    game_script_note: str
    weather_note: str


@router.get("/game-context", response_model=GameContextResponse)
async def get_game_context(
    team: Annotated[str, Query(description="Team abbreviation")],
    opponent: Annotated[str, Query(description="Opponent abbreviation")],
    point_spread: Annotated[float, Query(description="Team's point spread (negative = favored)")] = 0.0,
    temperature_f: Annotated[float, Query(description="Temperature °F")] = 70.0,
    wind_mph: Annotated[float, Query(description="Wind speed in mph")] = 0.0,
    is_dome: Annotated[bool, Query(description="Indoor dome game")] = False,
    is_raining: Annotated[bool, Query(description="Significant rain expected")] = False,
    is_snowing: Annotated[bool, Query(description="Snow expected")] = False,
) -> GameContextResponse:
    """Combined game script + weather adjustment for all position groups.

    Merges point-spread-based opportunity multipliers with weather impact
    into combined per-position projection adjustment factors.

    Args:
        team: Team abbreviation.
        opponent: Opponent abbreviation.
        point_spread: Team's spread (negative = favored).
        temperature_f: Game temperature in °F.
        wind_mph: Wind speed in mph.
        is_dome: Whether the game is indoors.
        is_raining: Whether significant rain is forecast.
        is_snowing: Whether snow is forecast.
    """
    from nfl_intelligence.schedule.game_script import build_game_script_adjustment, apply_game_script_to_projection
    from nfl_intelligence.weather.impact import WeatherConditions, compute_weather_adjustment, apply_weather_to_projection

    script = build_game_script_adjustment(team=team, opponent=opponent, point_spread=point_spread)
    conditions = WeatherConditions(
        temperature_f=temperature_f,
        wind_mph=wind_mph,
        is_dome=is_dome,
        is_raining=is_raining,
        is_snowing=is_snowing,
    )
    weather = compute_weather_adjustment(conditions)

    base = 1.0
    return GameContextResponse(
        team=team,
        opponent=opponent,
        point_spread=point_spread,
        win_probability=script.win_probability,
        expected_game_script=script.expected_game_script,
        temperature_f=temperature_f,
        wind_mph=wind_mph,
        is_dome=is_dome,
        weather_impact_level=weather.impact_level,
        qb_multiplier=round(apply_game_script_to_projection(base, "QB", script) * apply_weather_to_projection(base, "QB", weather), 4),
        wr_multiplier=round(apply_game_script_to_projection(base, "WR", script) * apply_weather_to_projection(base, "WR", weather), 4),
        rb_multiplier=round(apply_game_script_to_projection(base, "RB", script) * apply_weather_to_projection(base, "RB", weather), 4),
        k_multiplier=round(apply_game_script_to_projection(base, "K", script) * apply_weather_to_projection(base, "K", weather), 4),
        game_script_note=script.note,
        weather_note=weather.note,
    )
