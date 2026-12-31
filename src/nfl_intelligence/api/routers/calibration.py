"""Calibration router — prediction interval and reliability diagnostics.

Endpoints:
  GET /calibration/conformal   — compute conformal q_hat from stored predictions
  GET /calibration/reliability — reliability diagram data (probability calibration)
  GET /calibration/coverage    — empirical interval coverage at multiple levels
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import APIRouter, Query
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/calibration", tags=["calibration"])


class ConformalResult(BaseModel):
    alpha: float
    q_hat: float
    n_calib: int
    coverage_target: float
    empirical_coverage: float | None
    avg_interval_width: float | None
    note: str


class ReliabilityPoint(BaseModel):
    bin_center: float
    observed_frac: float
    count: int


class ReliabilityResult(BaseModel):
    position: str
    stat_col: str
    n_bins: int
    points: list[ReliabilityPoint]
    brier_score: float | None


class CoverageLevel(BaseModel):
    alpha: float
    nominal_coverage: float
    empirical_coverage: float
    avg_width: float
    coverage_error: float


class MultiCoverageResult(BaseModel):
    position: str
    stat_col: str
    n_points: int
    levels: list[CoverageLevel]


def _load_pred_df(position: str, stat_col: str, season: int | None):
    """Load walk-forward prediction parquet, return polars DataFrame or None."""
    import polars as pl

    path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(str(path))

    if stat_col and f"pred_{stat_col}" not in df.columns:
        return None
    if season:
        season_col = "season" if "season" in df.columns else None
        if season_col:
            df = df.filter(pl.col(season_col) == season)
    return df


@router.get("/conformal", response_model=ConformalResult)
async def get_conformal_quantile(
    position: Annotated[str, Query()] = "WR",
    stat_col: Annotated[str, Query()] = "receiving_yards",
    alpha: Annotated[float, Query(ge=0.01, le=0.49)] = 0.10,
    season: Annotated[int | None, Query()] = None,
) -> ConformalResult:
    """Compute split-conformal q_hat from walk-forward prediction residuals.

    Uses stored walk-forward predictions as the calibration set.
    q_hat is the smallest margin s.t. a symmetric interval [pred-q, pred+q]
    achieves >= (1-alpha) empirical coverage.

    Args:
        position: Player position (QB/RB/WR/TE).
        stat_col: Stat column name (e.g. receiving_yards).
        alpha: Miscoverage level (0.10 = 90% coverage).
        season: Optional season filter.
    """
    from nfl_intelligence.calibration.conformal import (
        SplitConformalPredictor,
        evaluate_coverage,
    )

    df = _load_pred_df(position, stat_col, season)
    if df is None:
        return ConformalResult(
            alpha=alpha,
            q_hat=float("nan"),
            n_calib=0,
            coverage_target=1 - alpha,
            empirical_coverage=None,
            avg_interval_width=None,
            note="No walk-forward predictions found. Run model training first.",
        )

    import polars as pl

    pred_col = f"pred_{stat_col}"
    act_col = stat_col if stat_col in df.columns else None
    if act_col is None:
        return ConformalResult(
            alpha=alpha, q_hat=float("nan"), n_calib=0,
            coverage_target=1 - alpha, empirical_coverage=None,
            avg_interval_width=None,
            note=f"Actual column '{stat_col}' not found in predictions file.",
        )

    df_clean = df.filter(
        pl.col(pred_col).is_not_null() & pl.col(act_col).is_not_null()
    )
    if len(df_clean) < 10:
        return ConformalResult(
            alpha=alpha, q_hat=float("nan"), n_calib=len(df_clean),
            coverage_target=1 - alpha, empirical_coverage=None,
            avg_interval_width=None,
            note="Fewer than 10 calibration samples available.",
        )

    y_true = df_clean[act_col].to_numpy().astype(float)
    y_pred = df_clean[pred_col].to_numpy().astype(float)

    predictor = SplitConformalPredictor(alpha=alpha)
    predictor.fit(y_true, y_pred)
    q_hat = predictor.q_hat

    lower = y_pred - q_hat
    upper = y_pred + q_hat
    cov = evaluate_coverage(y_true, lower, upper, nominal_coverage=1 - alpha)

    return ConformalResult(
        alpha=alpha,
        q_hat=round(q_hat, 3),
        n_calib=predictor.n_calib_,
        coverage_target=1 - alpha,
        empirical_coverage=round(cov["empirical_coverage"], 4),
        avg_interval_width=round(cov["avg_width"], 2),
        note="Split-conformal on walk-forward calibration set.",
    )


@router.get("/reliability", response_model=ReliabilityResult)
async def get_reliability_diagram(
    position: Annotated[str, Query()] = "WR",
    stat_col: Annotated[str, Query()] = "receiving_yards",
    n_bins: Annotated[int, Query(ge=5, le=20)] = 10,
    season: Annotated[int | None, Query()] = None,
) -> ReliabilityResult:
    """Compute reliability diagram data: predicted quantile bin vs observed mean.

    Bins predictions by decile and shows the actual mean in each bin.
    A perfectly calibrated model has a diagonal line.

    Args:
        position: Player position.
        stat_col: Stat column.
        n_bins: Number of bins.
        season: Optional season filter.
    """
    df = _load_pred_df(position, stat_col, season)
    if df is None:
        return ReliabilityResult(
            position=position, stat_col=stat_col, n_bins=n_bins, points=[], brier_score=None
        )

    import polars as pl

    pred_col = f"pred_{stat_col}"
    act_col = stat_col if stat_col in df.columns else None
    if act_col is None:
        return ReliabilityResult(
            position=position, stat_col=stat_col, n_bins=n_bins, points=[], brier_score=None
        )

    df_clean = df.filter(
        pl.col(pred_col).is_not_null() & pl.col(act_col).is_not_null()
    )
    if len(df_clean) < 20:
        return ReliabilityResult(
            position=position, stat_col=stat_col, n_bins=n_bins, points=[], brier_score=None
        )

    y_true = df_clean[act_col].to_numpy().astype(float)
    y_pred = df_clean[pred_col].to_numpy().astype(float)

    # Bin by predicted rank
    ranks = np.argsort(np.argsort(y_pred)) / len(y_pred)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(ranks, edges[:-1]) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    points = []
    for b in range(n_bins):
        mask = bin_indices == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        center = float((edges[b] + edges[b + 1]) / 2)
        obs_mean = float(y_true[mask].mean())
        global_mean = float(y_true.mean())
        observed_frac = obs_mean / max(global_mean, 1e-9)
        points.append(ReliabilityPoint(bin_center=round(center, 3), observed_frac=round(observed_frac, 4), count=cnt))

    return ReliabilityResult(
        position=position, stat_col=stat_col, n_bins=n_bins, points=points, brier_score=None
    )


@router.get("/coverage", response_model=MultiCoverageResult)
async def get_multi_coverage(
    position: Annotated[str, Query()] = "WR",
    stat_col: Annotated[str, Query()] = "receiving_yards",
    season: Annotated[int | None, Query()] = None,
) -> MultiCoverageResult:
    """Empirical interval coverage at 50%, 80%, and 90% levels.

    Uses Gaussian intervals (mean ± z * std) derived from point predictions.
    Requires pred_{stat_col}_std column for heteroscedastic width.

    Args:
        position: Player position.
        stat_col: Stat column.
        season: Optional season filter.
    """
    from scipy import stats as scipy_stats

    from nfl_intelligence.calibration.conformal import evaluate_coverage

    df = _load_pred_df(position, stat_col, season)
    if df is None:
        return MultiCoverageResult(position=position, stat_col=stat_col, n_points=0, levels=[])

    import polars as pl

    pred_col = f"pred_{stat_col}"
    std_col = f"pred_{stat_col}_std"
    act_col = stat_col if stat_col in df.columns else None

    if act_col is None or pred_col not in df.columns:
        return MultiCoverageResult(position=position, stat_col=stat_col, n_points=0, levels=[])

    has_std = std_col in df.columns
    df_clean = df.filter(
        pl.col(pred_col).is_not_null() & pl.col(act_col).is_not_null()
    )
    if len(df_clean) < 10:
        return MultiCoverageResult(position=position, stat_col=stat_col, n_points=len(df_clean), levels=[])

    y_true = df_clean[act_col].to_numpy().astype(float)
    y_pred = df_clean[pred_col].to_numpy().astype(float)
    if has_std:
        y_std = df_clean[std_col].to_numpy().astype(float)
    else:
        y_std = np.full_like(y_pred, np.abs(y_true - y_pred).mean())

    levels = []
    for alpha in (0.50, 0.20, 0.10):
        z = float(scipy_stats.norm.ppf(1 - alpha / 2))
        lower = y_pred - z * y_std
        upper = y_pred + z * y_std
        cov = evaluate_coverage(y_true, lower, upper, nominal_coverage=1 - alpha)
        levels.append(
            CoverageLevel(
                alpha=alpha,
                nominal_coverage=1 - alpha,
                empirical_coverage=round(cov["empirical_coverage"], 4),
                avg_width=round(cov["avg_width"], 2),
                coverage_error=round(cov["coverage_error"], 4),
            )
        )

    return MultiCoverageResult(
        position=position, stat_col=stat_col, n_points=len(df_clean), levels=levels
    )
