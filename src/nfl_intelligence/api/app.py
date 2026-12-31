"""FastAPI prediction service for NFL Fantasy Intelligence Engine.

Exposes endpoints for:
- POST /predict: single-player fantasy point prediction
- POST /rankings: position rankings using EWM model
- GET /health: service health check
- GET /metrics: latest model performance metrics

Run:
    uv run uvicorn nfl_intelligence.api.app:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nfl_intelligence.api.routers import (
    projections,
    players,
    predictability as pred_router,
    data_quality,
    season_info,
    distributions,
    threshold,
    markets as markets_router,
    paper_trading,
    calibration as calibration_router,
    refresh as refresh_router,
    reports as reports_router,
)
from nfl_intelligence.api.routers import optimizer as optimizer_router

app = FastAPI(
    title="NFL Fantasy Intelligence API",
    description="Research-grade NFL fantasy point forecasting with walk-forward validation.",
    version="0.2.0",
)

import os as _os_cors

_cors_origins_env = _os_cors.environ.get("CORS_ORIGINS", "")
_cors_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
] + [o.strip() for o in _cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projections.router)
app.include_router(players.router)
app.include_router(pred_router.router)
app.include_router(data_quality.router)
app.include_router(season_info.router)
app.include_router(distributions.router)
app.include_router(threshold.router)
app.include_router(markets_router.router)
app.include_router(paper_trading.router)
app.include_router(calibration_router.router)
app.include_router(refresh_router.router)
app.include_router(reports_router.router)
app.include_router(optimizer_router.router)

import os as _os

_repo_root = Path(__file__).parents[4]
# In production (Render), DATA_DIR env var points to the persistent disk mount
_data_root = Path(_os.environ.get("DATA_DIR", str(_repo_root / "data")))
_reports = Path(_os.environ.get("REPORTS_DIR", str(_repo_root / "reports" / "generated")))


# ── request / response models ───────────────────────────────────────────────

class PlayerStatsInput(BaseModel):
    """Input stats for a single player-game prediction.

    Attributes:
        player_id (str): GSIS player ID.
        position (str): QB/RB/WR/TE.
        season (int): NFL season year.
        week (int): Game week.
        scoring_format (str): half_ppr / standard / full_ppr.
    """

    player_id: str = Field(..., description="GSIS player identifier")
    position: str = Field(..., pattern="^(QB|RB|WR|TE)$")
    season: int = Field(..., ge=2016, le=2030)
    week: int = Field(..., ge=1, le=22)
    scoring_format: str = Field("half_ppr", pattern="^(standard|half_ppr|full_ppr)$")


class PredictionResponse(BaseModel):
    """Point prediction for a single player-game.

    Attributes:
        player_id (str): GSIS player ID.
        projected_points (float): Projected fantasy points.
        model (str): Model used for prediction.
        scoring_format (str): Scoring format applied.
    """

    player_id: str
    projected_points: float
    model: str
    scoring_format: str


class RankingsRequest(BaseModel):
    """Request rankings for a position in a given week.

    Attributes:
        position (str): QB/RB/WR/TE.
        season (int): NFL season year.
        week (int): Game week to rank for.
        scoring_format (str): Scoring format.
        top_n (int): Number of players to return.
    """

    position: str = Field(..., pattern="^(QB|RB|WR|TE)$")
    season: int = Field(..., ge=2016, le=2030)
    week: int = Field(..., ge=1, le=22)
    scoring_format: str = Field("half_ppr", pattern="^(standard|half_ppr|full_ppr)$")
    top_n: int = Field(24, ge=1, le=100)


class PlayerRanking(BaseModel):
    """Single player in a rankings response.

    Attributes:
        rank (int): 1-indexed rank.
        player_id (str): GSIS player ID.
        player_name (str): Display name.
        team (str): Team abbreviation.
        projected_points (float): Projected fantasy points.
    """

    rank: int
    player_id: str
    player_name: str
    team: str
    projected_points: float


class RankingsResponse(BaseModel):
    """Ranked player list for a position/week.

    Attributes:
        position (str): Position ranked.
        season (int): Season.
        week (int): Week.
        scoring_format (str): Scoring format.
        model (str): Model used.
        rankings (list[PlayerRanking]): Ranked players.
    """

    position: str
    season: int
    week: int
    scoring_format: str
    model: str
    rankings: list[PlayerRanking]


# ── helpers ─────────────────────────────────────────────────────────────────

def _load_features_for_week(position: str, season: int, week: int) -> Any:
    """Load weekly stats and build features through the given week.

    Args:
        position (str): QB/RB/WR/TE.
        season (int): Season year.
        week (int): Game week.

    Returns:
        Tuple of (feature_df, feature_cols).

    Raises:
        HTTPException: If data is unavailable.
    """
    import polars as pl
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine

    try:
        ingester = NflverseIngester(data_root=_data_root)
        std = NflverseStandardizer()
        raw = ingester.fetch_weekly_stats([season - 2, season - 1, season])
        df_std = std.standardize_weekly_stats(raw)
        pos_df = df_std.filter(pl.col("position") == position)
        # Only use data through week-1 (prior games)
        pos_df = pos_df.filter(pl.col("week") < week)
        engine = TemporalFeatureEngine(pos_df)
        features = engine.build_training_dataset()
        feature_cols = [c for c in features.columns if any(
            s in c for s in ["_L1_mean", "_L3_mean", "_ewm_recent_mean"]
        )]
        return features, feature_cols
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Data unavailable: {exc}") from exc


# ── endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint.

    Returns:
        Status dict.
    """
    return {"status": "ok", "version": "0.1.0"}


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    """Return latest model performance metrics from pipeline results.

    Returns:
        Latest evaluation results keyed by position and model.
    """
    import polars as pl

    results_path = _reports / "full_pipeline_results.csv"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="No pipeline results found. Run run_full_pipeline.py first.")

    df = pl.read_csv(str(results_path))
    return {"results": df.to_dicts(), "source": str(results_path)}


@app.post("/rankings", response_model=RankingsResponse)
async def get_rankings(req: RankingsRequest) -> RankingsResponse:
    """Return EWM-based player rankings for a position and week.

    Uses features from prior games only (point-in-time correct).

    Args:
        req (RankingsRequest): Position, season, week, and format.

    Returns:
        Ranked player list.
    """
    import polars as pl
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine

    target_col_map = {
        "half_ppr": "fantasy_points_hppr",
        "standard": "fantasy_points_std",
        "full_ppr": "fantasy_points_ppr",
    }
    target = target_col_map[req.scoring_format]

    try:
        ingester = NflverseIngester(data_root=_data_root)
        std_obj = NflverseStandardizer()
        seasons = [req.season - 2, req.season - 1, req.season]
        raw = ingester.fetch_weekly_stats(seasons)
        df_std = std_obj.standardize_weekly_stats(raw)
        pos_df = df_std.filter(
            (pl.col("position") == req.position) &
            (pl.col("season") == req.season) &
            (pl.col("week") < req.week)
        )
        if len(pos_df) == 0:
            raise HTTPException(status_code=404, detail=f"No data for {req.position} season {req.season} week <{req.week}")

        engine = TemporalFeatureEngine(pos_df)
        features = engine.build_training_dataset()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ewm_col = f"{target}_ewm_recent_mean"
    if ewm_col not in features.columns:
        raise HTTPException(status_code=422, detail=f"EWM column {ewm_col} not found. Need more historical data.")

    name_col = "player_display_name" if "player_display_name" in features.columns else "player_name"
    latest_week_per_player = (
        features.sort(["gsis_id", "week"], descending=[False, True])
        .group_by("gsis_id")
        .first()
        .sort(ewm_col, descending=True)
        .head(req.top_n)
    )

    rankings = [
        PlayerRanking(
            rank=i + 1,
            player_id=row["gsis_id"],
            player_name=row[name_col] or "",
            team=row.get("team", "") or "",
            projected_points=round(float(row[ewm_col] or 0), 2),
        )
        for i, row in enumerate(latest_week_per_player.to_dicts())
    ]

    return RankingsResponse(
        position=req.position,
        season=req.season,
        week=req.week,
        scoring_format=req.scoring_format,
        model="ewm_recent",
        rankings=rankings,
    )
