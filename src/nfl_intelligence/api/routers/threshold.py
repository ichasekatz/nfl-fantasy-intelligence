"""Threshold probability router — P(stat > threshold) for arbitrary lines.

Endpoints:
  GET /threshold/prob   — probability that a stat exceeds a threshold
  POST /threshold/batch — batch thresholds for one player/stat
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/threshold", tags=["threshold"])


class ThresholdResult(BaseModel):
    player_id: str
    player_name: str
    stat_col: str
    threshold: float
    direction: str  # "over" or "under"
    prob: float
    prob_conditional: float  # P(over | player active)
    prob_adjusted: float     # P(over) adjusted for availability
    play_probability: float  # P(player appears in game)
    mean: float
    std: float
    n_historical_games: int
    model: str
    injury_designation: str
    warning: str | None = None


class BatchThresholdRequest(BaseModel):
    player_id: str
    stat_col: str
    season: int
    week: int
    thresholds: list[float]
    direction: str = "over"


class BatchThresholdResponse(BaseModel):
    player_id: str
    player_name: str
    stat_col: str
    season: int
    week: int
    results: list[ThresholdResult]


@router.get("/prob", response_model=ThresholdResult)
async def get_threshold_prob(
    player_id: Annotated[str, Query(description="GSIS player ID")],
    stat_col: Annotated[str, Query(description="Stat column e.g. passing_yards")],
    threshold: Annotated[float, Query(description="Statistical threshold (e.g. 249.5)")],
    season: Annotated[int, Query(ge=2016, le=2030)],
    week: Annotated[int, Query(ge=1, le=22)],
    direction: Annotated[str, Query(description="'over' or 'under'")] = "over",
    injury_designation: Annotated[str, Query(description="Injury report designation (e.g. 'full', 'questionable', 'out')")] = "full",
) -> ThresholdResult:
    """Compute P(stat > threshold) or P(stat < threshold) for a player/week.

    Uses Gaussian distribution fit from historical EWM data.
    No look-ahead bias: uses data through week-1 only.

    Args:
        player_id: GSIS player identifier.
        stat_col: Stat column name.
        threshold: Market-line threshold value.
        season: NFL season year.
        week: Target game week.
        direction: 'over' or 'under'.
    """
    import numpy as np
    import polars as pl
    from scipy import stats as sp_stats

    if direction not in ("over", "under"):
        raise HTTPException(status_code=422, detail="direction must be 'over' or 'under'.")

    cache = processed_dir / "standardized_weekly_stats.parquet"
    if not cache.exists():
        raise HTTPException(status_code=404, detail="No cached stats. Run update_historical_data.py first.")

    df = pl.read_parquet(str(cache))
    if stat_col not in df.columns:
        raise HTTPException(status_code=422, detail=f"stat_col '{stat_col}' not in dataset.")

    history = df.filter(
        (pl.col("gsis_id") == player_id)
        & (
            (pl.col("season") < season)
            | ((pl.col("season") == season) & (pl.col("week") < week))
        )
    )

    if len(history) == 0:
        raise HTTPException(status_code=404, detail=f"No history for player {player_id} before {season} W{week}.")

    name_col = "player_display_name" if "player_display_name" in history.columns else "player_name"
    player_name = history[name_col][-1] or player_id
    n_hist = len(history)

    vals = history[stat_col].drop_nulls().to_numpy().astype(float)
    if len(vals) < 2:
        raise HTTPException(status_code=422, detail="Insufficient historical data for distribution.")

    weights = np.exp(np.linspace(-1, 0, len(vals)))
    weights /= weights.sum()
    mean = float((vals * weights).sum())
    var = float(((vals - mean) ** 2 * weights).sum())
    std = max(float(np.sqrt(var)), 0.5)

    if direction == "over":
        prob = float(sp_stats.norm.sf(threshold, loc=mean, scale=std))
    else:
        prob = float(sp_stats.norm.cdf(threshold, loc=mean, scale=std))

    from nfl_intelligence.forecasting.availability import (
        AvailabilityEstimate,
        adjust_threshold_probability,
    )
    availability = AvailabilityEstimate.from_designation(injury_designation, player_id=player_id)
    adjusted = adjust_threshold_probability(prob, availability, stat_col=stat_col,
                                            threshold=threshold, direction=direction)

    warning = None
    if n_hist < 5:
        warning = f"Only {n_hist} historical games — probability estimate is uncertain."

    return ThresholdResult(
        player_id=player_id,
        player_name=player_name,
        stat_col=stat_col,
        threshold=threshold,
        direction=direction,
        prob=round(adjusted.adjusted_prob, 4),
        prob_conditional=round(prob, 4),
        prob_adjusted=round(adjusted.adjusted_prob, 4),
        play_probability=round(adjusted.play_probability, 4),
        mean=round(mean, 3),
        std=round(std, 3),
        n_historical_games=n_hist,
        model="ewm_gaussian",
        injury_designation=injury_designation,
        warning=warning,
    )


@router.post("/batch", response_model=BatchThresholdResponse)
async def get_batch_threshold_probs(req: BatchThresholdRequest) -> BatchThresholdResponse:
    """Compute threshold probabilities for multiple lines for one player/stat.

    Args:
        req: BatchThresholdRequest with player_id, stat_col, season, week,
             thresholds list, and direction.
    """
    import numpy as np
    import polars as pl
    from scipy import stats as sp_stats

    if req.direction not in ("over", "under"):
        raise HTTPException(status_code=422, detail="direction must be 'over' or 'under'.")
    if not req.thresholds:
        raise HTTPException(status_code=422, detail="thresholds list must not be empty.")

    cache = processed_dir / "standardized_weekly_stats.parquet"
    if not cache.exists():
        raise HTTPException(status_code=404, detail="No cached stats. Run update_historical_data.py first.")

    df = pl.read_parquet(str(cache))
    if req.stat_col not in df.columns:
        raise HTTPException(status_code=422, detail=f"stat_col '{req.stat_col}' not in dataset.")

    history = df.filter(
        (pl.col("gsis_id") == req.player_id)
        & (
            (pl.col("season") < req.season)
            | ((pl.col("season") == req.season) & (pl.col("week") < req.week))
        )
    )

    if len(history) == 0:
        raise HTTPException(status_code=404, detail=f"No history for player {req.player_id}.")

    name_col = "player_display_name" if "player_display_name" in history.columns else "player_name"
    player_name = history[name_col][-1] or req.player_id
    n_hist = len(history)

    vals = history[req.stat_col].drop_nulls().to_numpy().astype(float)
    if len(vals) < 2:
        raise HTTPException(status_code=422, detail="Insufficient historical data.")

    weights = np.exp(np.linspace(-1, 0, len(vals)))
    weights /= weights.sum()
    mean = float((vals * weights).sum())
    var = float(((vals - mean) ** 2 * weights).sum())
    std = max(float(np.sqrt(var)), 0.5)

    warning = None
    if n_hist < 5:
        warning = f"Only {n_hist} historical games — estimates are uncertain."

    results = []
    for t in req.thresholds:
        if req.direction == "over":
            prob = float(sp_stats.norm.sf(t, loc=mean, scale=std))
        else:
            prob = float(sp_stats.norm.cdf(t, loc=mean, scale=std))
        results.append(
            ThresholdResult(
                player_id=req.player_id,
                player_name=player_name,
                stat_col=req.stat_col,
                threshold=t,
                direction=req.direction,
                prob=round(prob, 4),
                mean=round(mean, 3),
                std=round(std, 3),
                n_historical_games=n_hist,
                model="ewm_gaussian",
                warning=warning,
            )
        )

    return BatchThresholdResponse(
        player_id=req.player_id,
        player_name=player_name,
        stat_col=req.stat_col,
        season=req.season,
        week=req.week,
        results=results,
    )
