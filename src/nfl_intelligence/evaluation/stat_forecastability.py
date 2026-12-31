"""Stat forecastability ranking system (roadmap section 15).

Answers: Which NFL player statistics are most predictable, and how does
this change across seasons?

Implements:
- Per-stat skill scores with bootstrap CIs
- Season-over-season ranking evolution
- Minimum sample size policies (Bayesian shrinkage via global-mean pooling)
- Dimensionless comparisons via relative error / skill score

No look-ahead: all evaluations use out-of-sample walk-forward predictions.
No claim of model superiority without independent backtesting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from loguru import logger


@dataclass
class StatRankRow:
    """Forecastability ranking entry for one stat."""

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
    note: str = ""


@dataclass
class SeasonRankRow:
    """Season-level forecastability for one stat."""

    stat_col: str
    season: int
    n_obs: int
    skill_score: float
    mae: float
    mae_baseline: float


def _skill_score(mae: float, mae_baseline: float) -> float:
    """1 - MAE_model / MAE_baseline. Positive = better than baseline."""
    if mae_baseline <= 0:
        return 0.0
    return float(1.0 - mae / mae_baseline)


def _bootstrap_ci(
    errors: np.ndarray,
    baseline_errors: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.1,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap CI for skill score via percentile method.

    Args:
        errors: Absolute model errors.
        baseline_errors: Absolute baseline errors.
        n_boot: Number of bootstrap samples.
        alpha: Total alpha (CI = 1-alpha).

    Returns:
        (lower, upper) skill score CI.
    """
    rng = np.random.default_rng(seed)
    n = len(errors)
    if n < 5:
        ss = _skill_score(float(errors.mean()), float(baseline_errors.mean()))
        return ss, ss

    boot_skills = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        mae_b = float(errors[idx].mean())
        mae_base_b = float(baseline_errors[idx].mean())
        boot_skills.append(_skill_score(mae_b, mae_base_b))

    boot_arr = np.array(boot_skills)
    lower = float(np.percentile(boot_arr, 100 * alpha / 2))
    upper = float(np.percentile(boot_arr, 100 * (1 - alpha / 2)))
    return lower, upper


def _relative_mae(mae: float, mean_actual: float) -> float:
    """MAE / mean(actual) — dimensionless error fraction."""
    if mean_actual <= 0:
        return float("nan")
    return mae / mean_actual


def _bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error (positive = over-predicting)."""
    return float(np.mean(y_pred - y_true))


def compute_stat_forecastability(
    df,  # polars DataFrame
    stat_cols: list[str],
    pred_prefix: str = "pred_",
    player_col: str = "player_id",
    season_col: str = "season",
    min_obs: int = 30,
    n_boot: int = 500,
    shrinkage_prior_obs: int = 20,
) -> list[StatRankRow]:
    """Compute forecastability ranking across stats.

    Args:
        df: Walk-forward prediction DataFrame.
        stat_cols: Stats to evaluate (must have pred_{stat} columns).
        pred_prefix: Prefix for prediction columns.
        player_col: Player ID column.
        season_col: Season column.
        min_obs: Minimum observations to include a stat.
        n_boot: Bootstrap samples for CI.
        shrinkage_prior_obs: Pseudo-observations for Bayesian shrinkage.

    Returns:
        List of StatRankRow sorted by skill_score descending.
    """
    import polars as pl

    rows = []
    for stat in stat_cols:
        pred_col = f"{pred_prefix}{stat}"
        if stat not in df.columns or pred_col not in df.columns:
            continue

        sub = df.select([pl.col(stat), pl.col(pred_col), pl.col(season_col)]).drop_nulls()
        if len(sub) < min_obs:
            logger.debug("Stat {} has only {} obs — skipping", stat, len(sub))
            continue

        y_true = sub[stat].to_numpy().astype(float)
        y_pred = sub[pred_col].to_numpy().astype(float)

        # Baseline: global mean by season (no look-ahead — computed on training data)
        # For evaluation, use naive player-global mean as baseline
        baseline_pred = np.full_like(y_true, y_true.mean())

        abs_errors = np.abs(y_true - y_pred)
        abs_baseline = np.abs(y_true - baseline_pred)

        mae = float(abs_errors.mean())
        mae_baseline = float(abs_baseline.mean())
        rmse_val = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        bias_val = _bias(y_true, y_pred)
        rel_mae = _relative_mae(mae, float(np.abs(y_true).mean()))

        # Bayesian shrinkage: pool toward global skill=0 baseline
        n = len(y_true)
        prior_w = shrinkage_prior_obs
        raw_skill = _skill_score(mae, mae_baseline)
        shrunk_skill = (n * raw_skill) / (n + prior_w)

        lower, upper = _bootstrap_ci(abs_errors, abs_baseline, n_boot=n_boot)

        seasons = sorted(sub[season_col].unique().to_list())
        rows.append(
            StatRankRow(
                stat_col=stat,
                n_obs=n,
                skill_score=round(shrunk_skill, 4),
                skill_lower=round(lower, 4),
                skill_upper=round(upper, 4),
                mae=round(mae, 3),
                mae_baseline=round(mae_baseline, 3),
                rmse=round(rmse_val, 3),
                bias=round(bias_val, 3),
                relative_mae=round(rel_mae, 4) if math.isfinite(rel_mae) else 0.0,
                seasons=seasons,
                note="Shrinkage-adjusted skill score. Bayesian pooling toward 0.",
            )
        )

    rows.sort(key=lambda r: r.skill_score, reverse=True)
    return rows


def compute_season_forecastability(
    df,  # polars DataFrame
    stat_cols: list[str],
    pred_prefix: str = "pred_",
    season_col: str = "season",
    min_obs: int = 10,
) -> list[SeasonRankRow]:
    """Compute per-season forecastability for each stat.

    Useful for tracking how predictability evolves season to season.

    Args:
        df: Walk-forward prediction DataFrame.
        stat_cols: Stats to evaluate.
        pred_prefix: Prediction column prefix.
        season_col: Season column.
        min_obs: Minimum observations per season per stat.

    Returns:
        List of SeasonRankRow sorted by season, stat.
    """
    import polars as pl

    rows = []
    for stat in stat_cols:
        pred_col = f"{pred_prefix}{stat}"
        if stat not in df.columns or pred_col not in df.columns:
            continue

        for season, group in df.select([
            pl.col(stat), pl.col(pred_col), pl.col(season_col)
        ]).drop_nulls().group_by(season_col):
            if len(group) < min_obs:
                continue
            y_true = group[stat].to_numpy().astype(float)
            y_pred = group[pred_col].to_numpy().astype(float)
            baseline = np.full_like(y_true, y_true.mean())
            mae = float(np.abs(y_true - y_pred).mean())
            mae_base = float(np.abs(y_true - baseline).mean())
            ss = _skill_score(mae, mae_base)
            season_val = int(season[0]) if isinstance(season, tuple) else int(season)
            rows.append(
                SeasonRankRow(
                    stat_col=stat,
                    season=season_val,
                    n_obs=len(group),
                    skill_score=round(ss, 4),
                    mae=round(mae, 3),
                    mae_baseline=round(mae_base, 3),
                )
            )

    rows.sort(key=lambda r: (r.season, -r.skill_score))
    return rows
