"""Conditional predictability analysis module.

Answers: how does prediction quality change across game contexts?

Computes error metrics for player-stat combinations sliced by:
  - Defensive scheme (coverage_type, blitz_rate buckets)
  - Opponent rank quartile
  - Game script (favored / underdog / neutral)
  - Stadium type (dome / outdoor)
  - Rest advantage
  - Week of season bucket

Produces a heatmap-ready DataFrame and serializable summary.

Usage:
    cpa = ConditionalPredictabilityAnalyzer(predictions_df)
    heatmap = cpa.build_heatmap(
        player_col="player_name",
        stat_col="receiving_yards",
        context_col="coverage_bucket",
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl


ContextDim = Literal[
    "coverage_bucket",
    "blitz_bucket",
    "opp_rank_quartile",
    "game_script",
    "stadium_type",
    "rest_bucket",
    "week_bucket",
]


@dataclass
class HeatmapCell:
    """One cell in the conditional predictability heatmap.

    Attributes:
        player_name: Player display name.
        stat_col: Statistical outcome column.
        context_dim: Dimension name (e.g. 'coverage_bucket').
        context_value: Dimension value (e.g. 'cover_2').
        n_obs: Number of observations.
        mae: Mean absolute error.
        skill_score: Skill vs. player-season baseline.
        bias: Mean signed error (pred - actual).
        is_reliable: True if n_obs >= min_obs.
    """

    player_name: str
    stat_col: str
    context_dim: str
    context_value: str
    n_obs: int
    mae: float
    skill_score: float
    bias: float
    is_reliable: bool


class ConditionalPredictabilityAnalyzer:
    """Compute conditional prediction error metrics across game contexts.

    Args:
        df: DataFrame with columns: player_name, actual, predicted, and context dims.
        min_obs: Minimum observations per cell for reliability flag.
    """

    _COVERAGE_BINS = [(0.0, 0.33, "man_heavy"), (0.33, 0.66, "mixed"), (0.66, 1.0, "zone_heavy")]
    _BLITZ_BINS = [(0.0, 0.25, "low"), (0.25, 0.45, "moderate"), (0.45, 1.0, "high")]
    _WEEK_BINS = [(1, 6, "early"), (7, 12, "mid"), (13, 18, "late")]

    def __init__(self, df: pl.DataFrame, min_obs: int = 10) -> None:
        self.df = df
        self.min_obs = min_obs

    def _add_buckets(self) -> pl.DataFrame:
        """Add discretized context columns if source columns are present."""
        df = self.df.clone()

        if "zone_rate" in df.columns:
            exprs = []
            for lo, hi, label in self._COVERAGE_BINS:
                exprs.append(
                    pl.when((pl.col("zone_rate") >= lo) & (pl.col("zone_rate") < hi))
                    .then(pl.lit(label))
                )
            df = df.with_columns(
                pl.coalesce(*exprs).alias("coverage_bucket")
            )

        if "blitz_rate" in df.columns:
            exprs = []
            for lo, hi, label in self._BLITZ_BINS:
                exprs.append(
                    pl.when((pl.col("blitz_rate") >= lo) & (pl.col("blitz_rate") < hi))
                    .then(pl.lit(label))
                )
            df = df.with_columns(pl.coalesce(*exprs).alias("blitz_bucket"))

        if "week" in df.columns:
            exprs = []
            for lo, hi, label in self._WEEK_BINS:
                exprs.append(
                    pl.when((pl.col("week") >= lo) & (pl.col("week") <= hi))
                    .then(pl.lit(label))
                )
            df = df.with_columns(pl.coalesce(*exprs).alias("week_bucket"))

        if "opp_rank_vs_pos" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("opp_rank_vs_pos") <= 8).then(pl.lit("Q1_tough"))
                .when(pl.col("opp_rank_vs_pos") <= 16).then(pl.lit("Q2"))
                .when(pl.col("opp_rank_vs_pos") <= 24).then(pl.lit("Q3"))
                .otherwise(pl.lit("Q4_easy"))
                .alias("opp_rank_quartile")
            )

        if "is_dome" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("is_dome")).then(pl.lit("dome")).otherwise(pl.lit("outdoor"))
                .alias("stadium_type")
            )

        if "rest_days" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("rest_days") <= 5).then(pl.lit("short"))
                .when(pl.col("rest_days") >= 10).then(pl.lit("long"))
                .otherwise(pl.lit("normal"))
                .alias("rest_bucket")
            )

        return df

    def build_heatmap(
        self,
        player_col: str,
        stat_col: str,
        context_dim: ContextDim,
        actual_col: str = "actual",
        predicted_col: str = "predicted",
    ) -> list[HeatmapCell]:
        """Build heatmap cells for one player × stat × context combination.

        Args:
            player_col: Column with player identifiers.
            stat_col: Name of the statistical outcome being analyzed.
            context_dim: Which context dimension to slice on.
            actual_col: Column with true observed values.
            predicted_col: Column with model predictions.

        Returns:
            List of HeatmapCell objects, one per (player, context_value).
        """
        df = self._add_buckets()

        required = {player_col, actual_col, predicted_col, context_dim}
        missing = required - set(df.columns)
        if missing:
            return []

        df = df.with_columns([
            (pl.col(predicted_col) - pl.col(actual_col)).alias("_error"),
            (pl.col(predicted_col) - pl.col(actual_col)).abs().alias("_ae"),
        ])

        # Per-player baseline MAE (unconditional)
        player_baselines = (
            df.group_by(player_col)
            .agg(pl.col("_ae").mean().alias("_baseline_mae"))
        )

        grouped = (
            df.group_by([player_col, context_dim])
            .agg([
                pl.col("_ae").mean().alias("mae"),
                pl.col("_error").mean().alias("bias"),
                pl.len().alias("n_obs"),
            ])
            .join(player_baselines, on=player_col)
        )

        cells = []
        for row in grouped.to_dicts():
            baseline = row["_baseline_mae"] or 1e-9
            skill = float(1.0 - row["mae"] / baseline)
            cells.append(HeatmapCell(
                player_name=str(row[player_col]),
                stat_col=stat_col,
                context_dim=context_dim,
                context_value=str(row[context_dim] or "unknown"),
                n_obs=int(row["n_obs"]),
                mae=float(row["mae"]),
                skill_score=skill,
                bias=float(row["bias"]),
                is_reliable=int(row["n_obs"]) >= self.min_obs,
            ))

        return cells

    def heatmap_to_dataframe(self, cells: list[HeatmapCell]) -> pl.DataFrame:
        """Convert heatmap cells to Polars DataFrame for export.

        Args:
            cells: Output from build_heatmap().

        Returns:
            Polars DataFrame with one row per cell.
        """
        return pl.DataFrame([
            {
                "player_name": c.player_name,
                "stat_col": c.stat_col,
                "context_dim": c.context_dim,
                "context_value": c.context_value,
                "n_obs": c.n_obs,
                "mae": c.mae,
                "skill_score": c.skill_score,
                "bias": c.bias,
                "is_reliable": c.is_reliable,
            }
            for c in cells
        ])

    def all_heatmaps(
        self,
        player_col: str,
        stat_col: str,
        actual_col: str = "actual",
        predicted_col: str = "predicted",
    ) -> pl.DataFrame:
        """Compute heatmaps across all available context dimensions.

        Args:
            player_col: Column with player identifiers.
            stat_col: Name of the statistical outcome.
            actual_col: Column with true values.
            predicted_col: Column with predictions.

        Returns:
            Combined DataFrame with all dimension slices.
        """
        df = self._add_buckets()
        available_dims: list[ContextDim] = [
            d for d in [  # type: ignore[assignment]
                "coverage_bucket", "blitz_bucket", "opp_rank_quartile",
                "stadium_type", "rest_bucket", "week_bucket",
            ]
            if d in df.columns
        ]

        all_cells: list[HeatmapCell] = []
        for dim in available_dims:
            cells = self.build_heatmap(player_col, stat_col, dim, actual_col, predicted_col)  # type: ignore[arg-type]
            all_cells.extend(cells)

        if not all_cells:
            return pl.DataFrame()

        return self.heatmap_to_dataframe(all_cells)
