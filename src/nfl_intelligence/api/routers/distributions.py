"""Stat distribution router — full predictive distributions for player stats.

Endpoints:
  GET /distributions/player   — distribution for one player/stat/week
  GET /distributions/families — available stat families by position
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/distributions", tags=["distributions"])

_STAT_FAMILIES: dict[str, dict[str, list[str]]] = {
    "QB": {
        "continuous": ["passing_yards", "rushing_yards"],
        "count": ["completions", "attempts", "carries", "sacks"],
        "small_count": ["passing_tds", "rushing_tds", "interceptions"],
        "fantasy": ["fantasy_points_hppr", "fantasy_points_std", "fantasy_points_ppr"],
    },
    "RB": {
        "continuous": ["rushing_yards", "receiving_yards"],
        "count": ["carries", "targets", "receptions"],
        "small_count": ["rushing_tds", "receiving_tds"],
        "fantasy": ["fantasy_points_hppr", "fantasy_points_std", "fantasy_points_ppr"],
    },
    "WR": {
        "continuous": ["receiving_yards"],
        "count": ["targets", "receptions"],
        "small_count": ["receiving_tds"],
        "fantasy": ["fantasy_points_hppr", "fantasy_points_std", "fantasy_points_ppr"],
    },
    "TE": {
        "continuous": ["receiving_yards"],
        "count": ["targets", "receptions"],
        "small_count": ["receiving_tds"],
        "fantasy": ["fantasy_points_hppr", "fantasy_points_std", "fantasy_points_ppr"],
    },
}


class QuantileRow(BaseModel):
    quantile: float
    value: float


class DistributionResponse(BaseModel):
    player_id: str
    player_name: str
    position: str
    stat_col: str
    season: int
    week: int
    mean: float
    median: float
    std: float
    p10: float
    p25: float
    p75: float
    p90: float
    prob_zero: float
    quantiles: list[QuantileRow]
    model: str
    n_historical_games: int
    warning: str | None = None


@router.get("/families")
async def get_stat_families() -> dict[str, dict[str, list[str]]]:
    """Return available stat columns per position, grouped by distribution family."""
    return _STAT_FAMILIES


@router.get("/player", response_model=DistributionResponse)
async def get_player_distribution(
    player_id: Annotated[str, Query(description="GSIS player ID")],
    stat_col: Annotated[str, Query(description="Stat column name, e.g. passing_yards")],
    season: Annotated[int, Query(ge=2016, le=2030)],
    week: Annotated[int, Query(ge=1, le=22)],
    n_sims: Annotated[int, Query(ge=100, le=50_000)] = 10_000,
) -> DistributionResponse:
    """Compute predictive distribution for a player's stat in a given week.

    Uses EWM rolling history from cached weekly stats to fit a simple
    Gaussian distribution. Full distributional model training happens
    offline; this endpoint uses historical data for fast approximate response.

    Args:
        player_id: GSIS player identifier.
        stat_col: Stat column to forecast.
        season: NFL season year.
        week: Target week (distributions use data through week-1).
        n_sims: Monte Carlo simulation count.
    """
    import numpy as np
    import polars as pl
    from scipy import stats as sp_stats

    cache = processed_dir / "standardized_weekly_stats.parquet"
    if not cache.exists():
        raise HTTPException(status_code=404, detail="No cached stats. Run update_historical_data.py first.")

    df = pl.read_parquet(str(cache))

    if stat_col not in df.columns:
        raise HTTPException(status_code=422, detail=f"stat_col '{stat_col}' not in dataset.")

    # Historical data: prior weeks only (no look-ahead)
    history = df.filter(
        (pl.col("gsis_id") == player_id)
        & (
            (pl.col("season") < season)
            | ((pl.col("season") == season) & (pl.col("week") < week))
        )
    ).sort(["season", "week"])

    if len(history) == 0:
        raise HTTPException(status_code=404, detail=f"No history for player {player_id} before {season} W{week}.")

    name_col = "player_display_name" if "player_display_name" in history.columns else "player_name"
    player_name = history[name_col][-1] or player_id
    position = history["position"][-1] if "position" in history.columns else "UNK"
    n_hist = len(history)

    vals = history[stat_col].drop_nulls().to_numpy().astype(float)
    if len(vals) < 2:
        raise HTTPException(status_code=422, detail=f"Insufficient data for {stat_col} distribution (need >= 2 observations).")

    # Fit Gaussian (robust: use recent N games with higher weight)
    weights = np.exp(np.linspace(-1, 0, len(vals)))  # EWM-like
    weights /= weights.sum()
    mean = float((vals * weights).sum())
    var = float(((vals - mean) ** 2 * weights).sum())
    std = max(float(np.sqrt(var)), 0.5)

    rng = np.random.default_rng(42)
    sims = rng.normal(mean, std, size=n_sims)
    sims = np.maximum(sims, 0)  # Stats can't be negative

    prob_zero = float((sims <= 0.5).mean())
    quantile_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    quantile_values = np.quantile(sims, quantile_levels)

    warning = None
    if n_hist < 5:
        warning = f"Only {n_hist} historical games — distribution is uncertain."

    return DistributionResponse(
        player_id=player_id,
        player_name=player_name,
        position=position,
        stat_col=stat_col,
        season=season,
        week=week,
        mean=round(mean, 3),
        median=round(float(np.median(sims)), 3),
        std=round(std, 3),
        p10=round(float(np.percentile(sims, 10)), 3),
        p25=round(float(np.percentile(sims, 25)), 3),
        p75=round(float(np.percentile(sims, 75)), 3),
        p90=round(float(np.percentile(sims, 90)), 3),
        prob_zero=round(prob_zero, 4),
        quantiles=[
            QuantileRow(quantile=q, value=round(float(v), 3))
            for q, v in zip(quantile_levels, quantile_values)
        ],
        model="ewm_gaussian",
        n_historical_games=n_hist,
        warning=warning,
    )
