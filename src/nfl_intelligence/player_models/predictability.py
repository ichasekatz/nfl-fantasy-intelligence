"""Predictability Research Laboratory.

Answers: which NFL players, statistics, and matchup conditions are most
predictable? Uses dimensionless skill scores so passing yards (MAE ~30)
can be compared with touchdowns (MAE ~0.3).

Skill Score = 1 - (model_error / baseline_error)
  > 0 → model beats naive baseline
  = 0 → model equivalent to baseline
  < 0 → baseline beats model

Baseline: season-average prediction (each week predicts the season mean
so far for that player — equivalent to a no-information prior on each game).

Predictability metrics per (player, stat_col):
  - mae, rmse, bias, median_abs_error
  - skill_score (normalized by seasonal-mean baseline)
  - spearman_rho
  - n_games (sample size)
  - uncertainty (std of weekly errors)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from loguru import logger
from scipy import stats as scipy_stats  # type: ignore[import]


@dataclass
class PlayerStatPredictability:
    """Per-player, per-stat predictability summary.

    Args:
        gsis_id (str): Player identifier.
        player_name (str): Display name.
        position (str): QB/RB/WR/TE.
        stat_col (str): Statistic column name.
        n_games (int): Out-of-sample games evaluated.
        mae (float): Mean absolute error.
        rmse (float): Root mean squared error.
        bias (float): Mean signed error (positive = over-prediction).
        median_abs_error (float): Median absolute error.
        skill_score (float): 1 - MAE/baseline_MAE; > 0 beats baseline.
        spearman_rho (float): Rank correlation between predicted and actual.
        error_std (float): Standard deviation of per-game errors.
    """

    gsis_id: str
    player_name: str
    position: str
    stat_col: str
    n_games: int
    mae: float
    rmse: float
    bias: float
    median_abs_error: float
    skill_score: float
    spearman_rho: float
    error_std: float


class PredictabilityLab:
    """Compute out-of-sample predictability metrics for all player-stat combos.

    Args:
        weekly_stats (pl.DataFrame): Full standardized weekly stats
            (must include gsis_id, player_name, position, season, week,
            and the target stat columns).
        predictions (pl.DataFrame): Model predictions per player-week
            (must include gsis_id, season, week, and {stat_col}_pred columns).
        stat_cols (list[str]): Stat columns to evaluate.
        min_games (int): Minimum games required for a player to be ranked.
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame,
        predictions: pl.DataFrame,
        stat_cols: list[str],
        min_games: int = 8,
    ) -> None:
        """Initialize lab with actual stats and model predictions."""
        self.weekly_stats = weekly_stats
        self.predictions = predictions
        self.stat_cols = [c for c in stat_cols if c in weekly_stats.columns]
        self.min_games = min_games

    def _compute_baseline_mae(
        self,
        actuals: np.ndarray,
        player_seasons: np.ndarray,
        weeks: np.ndarray,
    ) -> float:
        """Compute baseline MAE using expanding season-average prediction.

        Args:
            actuals (np.ndarray): Actual values in chronological order.
            player_seasons (np.ndarray): Season for each row.
            weeks (np.ndarray): Week for each row.

        Returns:
            Baseline MAE from season-average prediction.
        """
        baseline_preds = np.zeros_like(actuals, dtype=float)
        seasons = np.unique(player_seasons)
        for s in seasons:
            mask = player_seasons == s
            week_order = np.argsort(weeks[mask])
            vals = actuals[mask][week_order]
            # Expanding average: predict week k using mean of weeks 1..k-1
            # Week 1 gets the previous season mean or 0
            prev_mean = actuals[player_seasons < s].mean() if (player_seasons < s).sum() > 0 else 0.0
            expanding = np.zeros(len(vals))
            expanding[0] = prev_mean
            for i in range(1, len(vals)):
                expanding[i] = vals[:i].mean()
            baseline_preds[mask] = expanding[np.argsort(week_order)]
        return float(np.abs(actuals - baseline_preds).mean())

    def _metric_one_player_stat(
        self,
        player_data: pl.DataFrame,
        stat_col: str,
        pred_col: str,
    ) -> PlayerStatPredictability | None:
        """Compute predictability metrics for one player + stat.

        Args:
            player_data (pl.DataFrame): Player's joined actual+prediction rows.
            stat_col (str): Actual statistic column.
            pred_col (str): Predicted value column.

        Returns:
            Metrics dataclass, or None if too few games.
        """
        if len(player_data) < self.min_games:
            return None

        y = player_data[stat_col].fill_null(0.0).to_numpy()
        y_hat = player_data[pred_col].fill_null(0.0).to_numpy()
        seasons = player_data["season"].to_numpy()
        weeks = player_data["week"].to_numpy()

        errors = y - y_hat
        mae = float(np.abs(errors).mean())
        rmse = float(np.sqrt((errors**2).mean()))
        bias = float(errors.mean())
        median_abs_error = float(np.median(np.abs(errors)))
        error_std = float(errors.std())

        baseline_mae = self._compute_baseline_mae(y, seasons, weeks)
        skill_score = float(1.0 - mae / max(baseline_mae, 1e-9))

        rho, _ = scipy_stats.spearmanr(y, y_hat)
        spearman_rho = float(rho) if np.isfinite(rho) else 0.0

        gsis_id = str(player_data["gsis_id"][0])
        player_name = str(player_data["player_name"][0]) if "player_name" in player_data.columns else gsis_id
        position = str(player_data["position"][0]) if "position" in player_data.columns else "?"

        return PlayerStatPredictability(
            gsis_id=gsis_id,
            player_name=player_name,
            position=position,
            stat_col=stat_col,
            n_games=len(y),
            mae=mae,
            rmse=rmse,
            bias=bias,
            median_abs_error=median_abs_error,
            skill_score=skill_score,
            spearman_rho=spearman_rho,
            error_std=error_std,
        )

    def run(self) -> pl.DataFrame:
        """Compute predictability metrics for all players and stats.

        Returns:
            Polars DataFrame with one row per (gsis_id, stat_col).
        """
        join_keys = ["gsis_id", "season", "week"]
        joined = self.weekly_stats.join(self.predictions, on=join_keys, how="inner")
        logger.info("PredictabilityLab: {} player-weeks after join", len(joined))

        rows: list[dict] = []
        for stat_col in self.stat_cols:
            pred_col = f"{stat_col}_pred"
            if pred_col not in joined.columns:
                logger.warning("Prediction column '{}' missing; skipping", pred_col)
                continue

            for gsis_id, player_df in joined.group_by("gsis_id"):
                result = self._metric_one_player_stat(player_df, stat_col, pred_col)
                if result is not None:
                    rows.append({
                        "gsis_id": result.gsis_id,
                        "player_name": result.player_name,
                        "position": result.position,
                        "stat_col": result.stat_col,
                        "n_games": result.n_games,
                        "mae": result.mae,
                        "rmse": result.rmse,
                        "bias": result.bias,
                        "median_abs_error": result.median_abs_error,
                        "skill_score": result.skill_score,
                        "spearman_rho": result.spearman_rho,
                        "error_std": result.error_std,
                    })

        if not rows:
            logger.warning("No predictability results computed.")
            return pl.DataFrame()

        result_df = pl.DataFrame(rows).sort("skill_score", descending=True)
        logger.info("Predictability lab: {} player-stat combos", len(result_df))
        return result_df

    def leaderboard(
        self,
        stat_col: str | None = None,
        position: str | None = None,
        top_n: int = 20,
        rank_by: str = "skill_score",
    ) -> pl.DataFrame:
        """Generate predictability leaderboard.

        Args:
            stat_col (str | None): Filter to specific stat.
            position (str | None): Filter to specific position.
            top_n (int): Number of rows to return.
            rank_by (str): Column to sort by.

        Returns:
            Top-N predictable players DataFrame.
        """
        all_results = self.run()
        if len(all_results) == 0:
            return pl.DataFrame()

        filtered = all_results
        if stat_col is not None:
            filtered = filtered.filter(pl.col("stat_col") == stat_col)
        if position is not None:
            filtered = filtered.filter(pl.col("position") == position)

        descending = rank_by in ("skill_score", "spearman_rho", "n_games")
        return filtered.sort(rank_by, descending=descending).head(top_n)
