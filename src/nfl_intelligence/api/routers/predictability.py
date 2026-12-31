"""Predictability router — model accuracy and skill metrics endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/predictability", tags=["predictability"])

_repo_root = Path(__file__).parents[6]


class PredictabilityRow(BaseModel):
    gsis_id: str
    player_name: str
    position: str
    stat_col: str
    n_games: int
    mae: float
    rmse: float
    skill_score: float
    spearman_rho: float
    crps: float | None = None
    brier_score: float | None = None
    wis: float | None = None


class PredictabilityResponse(BaseModel):
    rows: list[PredictabilityRow]
    total: int


@router.get("", response_model=PredictabilityResponse)
async def get_predictability(
    position: Annotated[str | None, Query()] = None,
    stat_col: Annotated[str | None, Query()] = None,
    min_games: Annotated[int, Query(ge=1)] = 8,
    sort_by: Annotated[str, Query()] = "skill_score",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PredictabilityResponse:
    """Return predictability metrics per player-stat combination."""
    import polars as pl

    cache = _repo_root / "data" / "processed" / "predictability_lab.parquet"
    if not cache.exists():
        raise HTTPException(
            status_code=404,
            detail="No predictability data. Run scripts/run_predictability_lab.py first.",
        )

    df = pl.read_parquet(str(cache))

    if position:
        df = df.filter(pl.col("position") == position)
    if stat_col:
        df = df.filter(pl.col("stat_col") == stat_col)
    if "n_games" in df.columns:
        df = df.filter(pl.col("n_games") >= min_games)

    descending = sort_by in ("skill_score", "spearman_rho", "n_games")
    if sort_by in df.columns:
        df = df.sort(sort_by, descending=descending)

    df = df.head(limit)

    def _f(row: dict, col: str) -> float | None:
        v = row.get(col)
        return float(v) if v is not None else None

    rows = [
        PredictabilityRow(
            gsis_id=str(r.get("gsis_id", "")),
            player_name=str(r.get("player_name", "")),
            position=str(r.get("position", "?")),
            stat_col=str(r.get("stat_col", "")),
            n_games=int(r.get("n_games", 0)),
            mae=float(r.get("mae", 0)),
            rmse=float(r.get("rmse", 0)),
            skill_score=float(r.get("skill_score", 0)),
            spearman_rho=float(r.get("spearman_rho", 0)),
            crps=_f(r, "crps"),
            brier_score=_f(r, "brier_score"),
            wis=_f(r, "wis"),
        )
        for r in df.to_dicts()
    ]

    return PredictabilityResponse(rows=rows, total=len(rows))


class HeatmapRow(BaseModel):
    player_name: str
    stat_col: str
    context_dim: str
    context_value: str
    n_obs: int
    mae: float
    skill_score: float
    bias: float
    is_reliable: bool


class HeatmapResponse(BaseModel):
    rows: list[HeatmapRow]
    stat_col: str
    context_dim: str


@router.get("/heatmap", response_model=HeatmapResponse)
async def get_predictability_heatmap(
    stat_col: Annotated[str, Query()] = "receiving_yards",
    context_dim: Annotated[str, Query()] = "coverage_bucket",
    min_obs: Annotated[int, Query(ge=1)] = 10,
) -> HeatmapResponse:
    """Return conditional predictability heatmap data."""
    import polars as pl

    cache = _repo_root / "data" / "processed" / "prediction_history.parquet"
    if not cache.exists():
        raise HTTPException(
            status_code=404,
            detail="No prediction history. Run the benchmark pipeline first.",
        )

    df = pl.read_parquet(str(cache))

    if stat_col not in df.columns:
        raise HTTPException(status_code=422, detail=f"stat_col '{stat_col}' not in prediction history.")

    actual_col = "actual"
    predicted_col = "predicted"
    if actual_col not in df.columns or predicted_col not in df.columns:
        raise HTTPException(status_code=422, detail="Prediction history missing 'actual' or 'predicted' columns.")

    from nfl_intelligence.player_models.conditional_predictability import ConditionalPredictabilityAnalyzer

    analyzer = ConditionalPredictabilityAnalyzer(df, min_obs=min_obs)
    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    cells = analyzer.build_heatmap(name_col, stat_col, context_dim, actual_col, predicted_col)  # type: ignore[arg-type]

    return HeatmapResponse(
        rows=[
            HeatmapRow(
                player_name=c.player_name,
                stat_col=c.stat_col,
                context_dim=c.context_dim,
                context_value=c.context_value,
                n_obs=c.n_obs,
                mae=c.mae,
                skill_score=c.skill_score,
                bias=c.bias,
                is_reliable=c.is_reliable,
            )
            for c in cells
        ],
        stat_col=stat_col,
        context_dim=context_dim,
    )
