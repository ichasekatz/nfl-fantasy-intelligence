"""Predictability leaderboard: rank players/stats by forecasting skill.

Skill score = 1 - MAE_model / MAE_baseline, where baseline is the
historical-mean (climatological) forecast. Positive = model beats baseline.

For each (player, stat_col) pair in the walk-forward prediction file,
compute:
  - MAE model, MAE baseline (mean forecast)
  - Skill score (normalized improvement over baseline)
  - Bias (mean error)
  - CRPS if std column available
  - n_games used in evaluation

Outputs a ranked DataFrame sorted by skill score descending.
"""

from __future__ import annotations

import numpy as np
from loguru import logger


def _crps_gaussian(y_true: float, mu: float, sigma: float) -> float:
    """CRPS for a single Gaussian predictive distribution."""
    from scipy import stats

    z = (y_true - mu) / max(sigma, 1e-9)
    phi = float(stats.norm.pdf(z))
    cap_phi = float(stats.norm.cdf(z))
    return float(sigma * (z * (2 * cap_phi - 1) + 2 * phi - 1 / np.sqrt(np.pi)))


def compute_player_skill_scores(
    df,  # polars DataFrame
    pred_col: str,
    actual_col: str,
    std_col: str | None = None,
    player_col: str = "player_id",
    min_games: int = 5,
) -> list[dict]:
    """Compute per-player predictability metrics for one (stat, model) pair.

    Args:
        df: Polars DataFrame with predictions and actuals.
        pred_col: Column name of model predictions.
        actual_col: Column name of actual values.
        std_col: Optional column name of predicted std dev (for CRPS).
        player_col: Column name identifying players.
        min_games: Minimum games required to include player.

    Returns:
        List of dicts with keys: player_id, n_games, mae_model, mae_baseline,
        skill_score, bias, rmse, crps (or None).
    """
    import polars as pl

    if pred_col not in df.columns or actual_col not in df.columns:
        return []

    df_clean = df.filter(
        pl.col(pred_col).is_not_null() & pl.col(actual_col).is_not_null()
    )
    if len(df_clean) == 0:
        return []

    global_mean = float(df_clean[actual_col].mean())
    results = []

    for player_id, group in df_clean.group_by(player_col):
        n = len(group)
        if n < min_games:
            continue

        y_true = group[actual_col].to_numpy().astype(float)
        y_pred = group[pred_col].to_numpy().astype(float)
        player_mean = float(y_true.mean())

        # Baselines: global mean and player-historical mean (use global for first few games)
        baseline_preds = np.full_like(y_true, player_mean)
        mae_model = float(np.abs(y_true - y_pred).mean())
        mae_baseline = float(np.abs(y_true - baseline_preds).mean())

        skill = 1.0 - mae_model / max(mae_baseline, 1e-9)
        bias = float((y_pred - y_true).mean())
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        crps = None
        if std_col and std_col in group.columns:
            y_std = group[std_col].to_numpy().astype(float)
            crps_vals = [
                _crps_gaussian(yt, yp, ys)
                for yt, yp, ys in zip(y_true, y_pred, y_std)
            ]
            crps = round(float(np.mean(crps_vals)), 4)

        player_name = str(player_id[0]) if isinstance(player_id, tuple) else str(player_id)
        results.append(
            {
                "player_id": player_name,
                "n_games": n,
                "mae_model": round(mae_model, 3),
                "mae_baseline": round(mae_baseline, 3),
                "skill_score": round(skill, 4),
                "bias": round(bias, 3),
                "rmse": round(rmse, 3),
                "crps": crps,
                "player_mean": round(player_mean, 2),
            }
        )

    results.sort(key=lambda r: r["skill_score"], reverse=True)
    return results


def build_stat_leaderboard(
    df,  # polars DataFrame
    stat_col: str,
    player_col: str = "player_id",
    min_games: int = 5,
) -> list[dict]:
    """Build predictability leaderboard for one stat column.

    Args:
        df: Polars DataFrame with walk-forward prediction columns.
        stat_col: Stat column name (e.g. "receiving_yards").
        player_col: Player identifier column.
        min_games: Minimum games per player.

    Returns:
        Ranked list of player skill dicts with stat_col field added.
    """
    pred_col = f"pred_{stat_col}"
    std_col = f"pred_{stat_col}_std"
    if pred_col not in df.columns:
        logger.warning(f"pred column '{pred_col}' not found — skipping {stat_col}")
        return []

    has_std = std_col in df.columns
    rows = compute_player_skill_scores(
        df,
        pred_col=pred_col,
        actual_col=stat_col,
        std_col=std_col if has_std else None,
        player_col=player_col,
        min_games=min_games,
    )
    for r in rows:
        r["stat_col"] = stat_col
    return rows


def build_full_leaderboard(
    df,  # polars DataFrame
    stat_cols: list[str],
    player_col: str = "player_id",
    min_games: int = 5,
) -> list[dict]:
    """Build predictability leaderboard across multiple stat columns.

    Args:
        df: Polars DataFrame with walk-forward prediction columns.
        stat_cols: List of stat columns to evaluate.
        player_col: Player identifier column.
        min_games: Minimum games per player.

    Returns:
        Combined sorted list across all stats.
    """
    all_rows = []
    for sc in stat_cols:
        rows = build_stat_leaderboard(df, sc, player_col=player_col, min_games=min_games)
        all_rows.extend(rows)
    all_rows.sort(key=lambda r: r["skill_score"], reverse=True)
    return all_rows
