"""Predictability router — model accuracy and skill metrics endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/predictability", tags=["predictability"])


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

    cache = processed_dir / "predictability_lab.parquet"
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

    cache = processed_dir / "prediction_history.parquet"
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


# ── Prediction history ────────────────────────────────────────────────────────


class PredHistoryRow(BaseModel):
    player_name: str
    position: str
    season: int
    week: int
    stat_col: str
    predicted: float
    actual: float
    error: float
    abs_error: float
    model: str


class PredHistoryResponse(BaseModel):
    rows: list[PredHistoryRow]
    mae: float
    bias: float
    n: int


@router.get("/history", response_model=PredHistoryResponse)
async def get_prediction_history(
    position: Annotated[str, Query(description="Position filter (QB/RB/WR/TE or empty for all)")] = "",
    stat_col: Annotated[str, Query(description="Stat column")] = "fantasy_points_hppr",
    season: Annotated[int | None, Query(description="Season filter")] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> PredHistoryResponse:
    """Return walk-forward prediction history rows.

    Args:
        position: Optional position filter.
        stat_col: Stat column to filter on.
        season: Optional season filter.
        limit: Maximum rows to return.
    """
    import polars as pl

    cache = processed_dir / "prediction_history.parquet"
    if not cache.exists():
        return PredHistoryResponse(rows=[], mae=0.0, bias=0.0, n=0)

    df = pl.read_parquet(str(cache))

    if position:
        df = df.filter(pl.col("position") == position)
    if season is not None:
        df = df.filter(pl.col("season") == season)
    if stat_col in df.columns:
        # If stat_col is a column selector, filter to rows for that stat
        if "stat_col" in df.columns:
            df = df.filter(pl.col("stat_col") == stat_col)

    if len(df) == 0:
        return PredHistoryResponse(rows=[], mae=0.0, bias=0.0, n=0)

    actual_col = "actual" if "actual" in df.columns else stat_col
    pred_col = "predicted" if "predicted" in df.columns else None

    if pred_col is None or actual_col not in df.columns:
        return PredHistoryResponse(rows=[], mae=0.0, bias=0.0, n=0)

    df = df.with_columns([
        (pl.col(pred_col) - pl.col(actual_col)).alias("error"),
        (pl.col(pred_col) - pl.col(actual_col)).abs().alias("abs_error"),
    ])

    mae = float(df["abs_error"].mean() or 0)
    bias = float(df["error"].mean() or 0)
    n = len(df)

    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    model_col = "model" if "model" in df.columns else None

    rows = []
    for row in df.head(limit).to_dicts():
        rows.append(
            PredHistoryRow(
                player_name=str(row.get(name_col) or ""),
                position=str(row.get("position") or ""),
                season=int(row.get("season") or 0),
                week=int(row.get("week") or 0),
                stat_col=str(row.get("stat_col") or stat_col),
                predicted=float(row.get(pred_col) or 0),
                actual=float(row.get(actual_col) or 0),
                error=float(row.get("error") or 0),
                abs_error=float(row.get("abs_error") or 0),
                model=str(row.get(model_col) or "ewm") if model_col else "ewm",
            )
        )

    return PredHistoryResponse(rows=rows, mae=round(mae, 4), bias=round(bias, 4), n=n)


class LeaderboardRow(BaseModel):
    player_id: str
    stat_col: str
    n_games: int
    mae_model: float
    mae_baseline: float
    skill_score: float
    bias: float
    rmse: float
    crps: float | None
    player_mean: float


class LeaderboardResponse(BaseModel):
    rows: list[LeaderboardRow]
    position: str
    stat_col: str | None
    n_players: int


@router.get("/leaderboard", response_model=LeaderboardResponse)
async def get_predictability_leaderboard(
    position: Annotated[str, Query()] = "WR",
    stat_col: Annotated[str | None, Query()] = "receiving_yards",
    min_games: Annotated[int, Query(ge=1, le=50)] = 5,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> LeaderboardResponse:
    """Return per-player predictability leaderboard ranked by skill score.

    Skill score = 1 - MAE_model / MAE_baseline (player mean baseline).
    Positive = model beats naive mean forecast. Computed on walk-forward predictions.

    Args:
        position: Player position for file selection.
        stat_col: Stat column. If None, all available stat columns.
        min_games: Minimum games per player to include.
        limit: Max players to return.
    """
    import polars as pl
    from nfl_intelligence.evaluation.predictability_leaderboard import (
        build_full_leaderboard,
        build_stat_leaderboard,
    )

    path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not path.exists():
        return LeaderboardResponse(rows=[], position=position, stat_col=stat_col, n_players=0)

    df = pl.read_parquet(str(path))

    if stat_col:
        raw_rows = build_stat_leaderboard(df, stat_col, min_games=min_games)
    else:
        # Find all stat columns with matching pred_ counterpart
        all_stats = [
            c.replace("pred_", "", 1)
            for c in df.columns
            if c.startswith("pred_") and not c.endswith("_std")
        ]
        raw_rows = build_full_leaderboard(df, all_stats, min_games=min_games)

    rows = [
        LeaderboardRow(
            player_id=r["player_id"],
            stat_col=r.get("stat_col", stat_col or ""),
            n_games=r["n_games"],
            mae_model=r["mae_model"],
            mae_baseline=r["mae_baseline"],
            skill_score=r["skill_score"],
            bias=r["bias"],
            rmse=r["rmse"],
            crps=r.get("crps"),
            player_mean=r["player_mean"],
        )
        for r in raw_rows[:limit]
    ]
    return LeaderboardResponse(rows=rows, position=position, stat_col=stat_col, n_players=len(rows))


class ConfidenceAssessmentResult(BaseModel):
    predicted_mean: float
    predicted_sigma: float
    confidence: float
    should_abstain: bool
    sharpness: float
    calibration_error: float
    days_since_obs_penalty: float
    role_stability: float
    ensemble_agreement: float
    interval_width: float
    model_version: str
    timestamp: str
    note: str


@router.post("/confidence", response_model=ConfidenceAssessmentResult)
async def assess_confidence(
    predicted_mean: Annotated[float, Query(description="Predicted mean value")],
    predicted_sigma: Annotated[float, Query(description="Predicted std deviation")],
    calibration_error: Annotated[float, Query(ge=0, le=1)] = 0.05,
    days_since_obs: Annotated[int, Query(ge=0, le=365)] = 3,
    role_share_std: Annotated[float, Query(ge=0, le=1)] = 0.05,
    ensemble_std: Annotated[float, Query(ge=0)] = 0.0,
    training_sigma_ref: Annotated[float, Query(ge=0)] = 20.0,
) -> ConfidenceAssessmentResult:
    """Assess forecast confidence and signal reliability for a single prediction.

    Args:
        predicted_mean: Point prediction.
        predicted_sigma: Predicted standard deviation.
        calibration_error: Historical calibration error for this player/stat.
        days_since_obs: Days since last observation.
        role_share_std: Standard deviation of target/snap share (role uncertainty).
        ensemble_std: Standard deviation across ensemble members (0=single model).
        training_sigma_ref: Typical training distribution sigma (for shift detection).
    """
    import datetime
    from nfl_intelligence.forecasting.model_confidence import ModelConfidenceAssessor

    assessor = ModelConfidenceAssessor()
    report = assessor.assess(
        predicted_mean=predicted_mean,
        predicted_sigma=predicted_sigma,
        calibration_error=calibration_error,
        interval_width_80=predicted_sigma * 2.56,
        training_sigma_ref=training_sigma_ref,
        days_since_last_obs=days_since_obs,
        role_share_std=role_share_std,
        ensemble_std=ensemble_std,
    )

    return ConfidenceAssessmentResult(
        predicted_mean=predicted_mean,
        predicted_sigma=predicted_sigma,
        confidence=round(report.confidence, 4),
        should_abstain=report.should_abstain,
        sharpness=round(report.sharpness_score, 4),
        calibration_error=calibration_error,
        days_since_obs_penalty=round(1.0 - report.freshness_score, 4),
        role_stability=round(report.role_stability_score, 4),
        ensemble_agreement=round(1.0 - min(ensemble_std / max(predicted_sigma, 1e-3), 1.0), 4),
        interval_width=round(predicted_sigma * 2.56, 2),
        model_version="v1",
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        note="Confidence [0,1]. <0.35 → abstain. No real-money trading. Research only.",
    )


class ForecastabilityRankRow(BaseModel):
    stat_col: str
    n_obs: int
    skill_score: float
    skill_lower: float
    skill_upper: float
    mae: float
    mae_baseline: float
    rmse: float
    bias: float
    relative_mae: float
    seasons: list[int]
    note: str


class SeasonForecastabilityRow(BaseModel):
    stat_col: str
    season: int
    n_obs: int
    skill_score: float
    mae: float
    mae_baseline: float


class ForecastabilityResponse(BaseModel):
    rankings: list[ForecastabilityRankRow]
    season_trends: list[SeasonForecastabilityRow]
    position: str
    n_stats: int


@router.get("/forecastability", response_model=ForecastabilityResponse)
async def get_forecastability(
    position: Annotated[str, Query()] = "WR",
    min_obs: Annotated[int, Query(ge=5, le=500)] = 30,
) -> ForecastabilityResponse:
    """Stat forecastability ranking with bootstrap CIs and season trends.

    Args:
        position: Player position to analyze.
        min_obs: Minimum observations per stat to include.
    """
    import polars as pl
    from nfl_intelligence.evaluation.stat_forecastability import (
        compute_season_forecastability,
        compute_stat_forecastability,
    )

    pred_path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not pred_path.exists():
        return ForecastabilityResponse(
            rankings=[], season_trends=[], position=position, n_stats=0
        )

    df = pl.read_parquet(str(pred_path))
    stat_cols = [
        c.removeprefix("pred_")
        for c in df.columns
        if c.startswith("pred_") and not c.endswith("_std") and c.removeprefix("pred_") in df.columns
    ]

    raw_ranks = compute_stat_forecastability(df, stat_cols, min_obs=min_obs)
    raw_season = compute_season_forecastability(df, stat_cols, min_obs=10)

    rankings = [
        ForecastabilityRankRow(
            stat_col=r.stat_col, n_obs=r.n_obs,
            skill_score=r.skill_score, skill_lower=r.skill_lower, skill_upper=r.skill_upper,
            mae=r.mae, mae_baseline=r.mae_baseline, rmse=r.rmse,
            bias=r.bias, relative_mae=r.relative_mae,
            seasons=r.seasons, note=r.note,
        )
        for r in raw_ranks
    ]
    season_trends = [
        SeasonForecastabilityRow(
            stat_col=r.stat_col, season=r.season, n_obs=r.n_obs,
            skill_score=r.skill_score, mae=r.mae, mae_baseline=r.mae_baseline,
        )
        for r in raw_season
    ]
    return ForecastabilityResponse(
        rankings=rankings, season_trends=season_trends,
        position=position, n_stats=len(rankings)
    )
