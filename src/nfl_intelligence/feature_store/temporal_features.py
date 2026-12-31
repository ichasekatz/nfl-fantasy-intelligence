"""Point-in-time correct temporal feature computation for player performance.

All features are computed as of a specific prediction timestamp — no future
data ever enters a historical feature window. Rolling statistics, weighted
averages, and exponential decay weights are computed over prior games only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import polars as pl
from loguru import logger

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path


# Exponential decay half-life options in weeks.
_half_life_options: dict[str, float] = {
    "recent": 3.0,
    "moderate": 6.0,
    "slow": 12.0,
    "season": 17.0,
}

# Player identifier column in the canonical weekly stats table.
_player_id_col: str = "gsis_id"

# Canonical stat columns that exist in the weekly stats table.
_stat_cols: list[str] = [
    "pass_attempts", "pass_yards", "pass_tds", "interceptions",
    "rush_attempts", "rush_yards", "rush_tds",
    "targets", "receptions", "recv_yards", "recv_tds", "recv_air_yards",
    "target_share", "air_yards_share",
    "pass_epa", "rush_epa", "recv_epa",
    "fantasy_points_std", "fantasy_points_hppr", "fantasy_points_ppr",
    "snap_pct",
]


@dataclass
class RollingWindowSpec:
    """Specification for a rolling feature window.

    Attributes:
        n_games (int): Number of prior games to include.
        label (str): Short label used in feature column names (e.g., 'L3').
        min_games (int): Minimum games required; NaN if below this.
    """

    n_games: int
    label: str
    min_games: int = 1


# Standard rolling windows applied to all players.
default_windows: list[RollingWindowSpec] = [
    RollingWindowSpec(n_games=1, label="L1", min_games=1),
    RollingWindowSpec(n_games=3, label="L3", min_games=2),
    RollingWindowSpec(n_games=5, label="L5", min_games=3),
    RollingWindowSpec(n_games=17, label="season", min_games=1),
]


class TemporalFeatureEngine:
    """Compute rolling and exponentially weighted features for player predictions.

    Operates on a weekly stats DataFrame sorted by (player_id, season, week).
    All computations look backward only — the current game row is excluded
    from its own features.

    Args:
        weekly_stats (pl.DataFrame): Canonical weekly stats with columns from
            the standardized schema (see storage.schemas).
        windows (list[RollingWindowSpec]): Rolling window specifications to apply.
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame,
        windows: list[RollingWindowSpec] | None = None,
    ) -> None:
        """Initialize with weekly stats and optional custom windows."""
        self._stats = weekly_stats.sort([_player_id_col, "season", "week"])
        self._windows = windows or default_windows

    @cached_property
    def _sorted_stats(self) -> pl.DataFrame:
        """Return stats sorted by player and chronological order."""
        return self._stats.sort([_player_id_col, "season", "week"])

    def compute_rolling_features(
        self,
        stat_cols: list[str] | None = None,
    ) -> pl.DataFrame:
        """Compute rolling mean features over prior games for each player-week.

        Each output row contains rolling means for all requested stats over
        each window size. The current game is excluded (shift by 1) so features
        represent only prior-game information.

        Args:
            stat_cols (list[str] | None): Stat columns to roll. Defaults to
                all numeric stat columns in _stat_cols.

        Returns:
            DataFrame with original columns plus rolling feature columns.
            Feature column naming: `{stat}_{window.label}_mean`.
        """
        cols = stat_cols or [c for c in _stat_cols if c in self._stats.columns]
        result = self._sorted_stats

        for window in self._windows:
            for col in cols:
                if col not in result.columns:
                    continue
                feature_name = f"{col}_{window.label}_mean"
                result = result.with_columns(
                    pl.col(col)
                    .shift(1)
                    .rolling_mean(
                        window_size=window.n_games,
                        min_samples=window.min_games,
                    )
                    .over(_player_id_col)
                    .alias(feature_name)
                )

        logger.debug(
            "Computed rolling features for {} windows over {} stat columns",
            len(self._windows),
            len(cols),
        )
        return result

    def compute_ewm_features(
        self,
        stat_cols: list[str] | None = None,
        half_lives: list[str] | None = None,
    ) -> pl.DataFrame:
        """Compute exponentially weighted moving average features.

        Uses configurable half-lives so recent performance is weighted more
        heavily. The shift(1) ensures no current-game leakage.

        Args:
            stat_cols (list[str] | None): Stats to compute EWM for.
            half_lives (list[str] | None): Half-life keys from _half_life_options.
                Defaults to ['recent', 'moderate'].

        Returns:
            DataFrame with ewm feature columns appended.
            Naming: `{stat}_ewm_{half_life}_mean`.
        """
        cols = stat_cols or [c for c in _stat_cols if c in self._stats.columns]
        selected_half_lives = half_lives or ["recent", "moderate"]
        result = self._sorted_stats

        for hl_key in selected_half_lives:
            if hl_key not in _half_life_options:
                logger.warning("Unknown half-life key '{}'; skipping.", hl_key)
                continue
            half_life = _half_life_options[hl_key]
            # Polars EWM alpha from half-life: alpha = 1 - 0.5^(1/half_life)
            alpha = 1.0 - 0.5 ** (1.0 / half_life)

            for col in cols:
                if col not in result.columns:
                    continue
                feature_name = f"{col}_ewm_{hl_key}_mean"
                result = result.with_columns(
                    pl.col(col)
                    .shift(1)
                    .ewm_mean(alpha=alpha, adjust=False)
                    .over(_player_id_col)
                    .alias(feature_name)
                )

        return result

    def compute_season_to_date_features(
        self,
        stat_cols: list[str] | None = None,
    ) -> pl.DataFrame:
        """Compute cumulative season-to-date averages through prior games.

        Useful for capturing season-long trends that rolling windows miss.
        Resets each season, so week 1 of a new season uses only that week
        (which shifts to null with shift(1)).

        Args:
            stat_cols (list[str] | None): Stats to accumulate.

        Returns:
            DataFrame with season_to_date feature columns appended.
            Naming: `{stat}_std_mean` (season-to-date mean).
        """
        cols = stat_cols or [c for c in _stat_cols if c in self._stats.columns]
        result = self._sorted_stats

        for col in cols:
            if col not in result.columns:
                continue
            feature_name = f"{col}_std_mean"
            result = result.with_columns(
                pl.col(col)
                .shift(1)
                .cum_sum()
                .over([_player_id_col, "season"])
                .alias(f"_{col}_cum_sum"),
            ).with_columns(
                (
                    pl.col(f"_{col}_cum_sum")
                    / (pl.col("week") - 1).clip(lower_bound=1)
                ).alias(feature_name)
            ).drop(f"_{col}_cum_sum")

        return result

    def build_training_dataset(
        self,
        stat_cols: list[str] | None = None,
        include_ewm: bool = True,
        include_std: bool = True,
    ) -> pl.DataFrame:
        """Build a complete feature matrix for model training.

        Applies all feature groups in sequence and returns a wide DataFrame
        where each row is one player-week and columns are features and targets.

        Args:
            stat_cols (list[str] | None): Stats to featurize.
            include_ewm (bool): Whether to add exponential weighted features.
            include_std (bool): Whether to add season-to-date features.

        Returns:
            Wide training DataFrame ready for model ingestion.
        """
        logger.info("Building training dataset with rolling features...")
        cols = stat_cols or [c for c in _stat_cols if c in self._stats.columns]

        # Chain all feature groups onto the same DataFrame, starting from the
        # sorted base. Each method is called directly on the growing df instead
        # of re-computing from self._sorted_stats (which is cached at init time).
        df = self._sorted_stats

        # Rolling windows (L1, L3, L5, season)
        for window in self._windows:
            for col in cols:
                if col not in df.columns:
                    continue
                df = df.with_columns(
                    pl.col(col)
                    .shift(1)
                    .rolling_mean(window_size=window.n_games, min_samples=window.min_games)
                    .over(_player_id_col)
                    .alias(f"{col}_{window.label}_mean")
                )

        if include_ewm:
            for hl_key in ["recent", "moderate"]:
                half_life = _half_life_options[hl_key]
                alpha = 1.0 - 0.5 ** (1.0 / half_life)
                for col in cols:
                    if col not in df.columns:
                        continue
                    df = df.with_columns(
                        pl.col(col)
                        .shift(1)
                        .ewm_mean(alpha=alpha, adjust=False)
                        .over(_player_id_col)
                        .alias(f"{col}_ewm_{hl_key}_mean")
                    )

        if include_std:
            for col in cols:
                if col not in df.columns:
                    continue
                df = df.with_columns(
                    pl.col(col).shift(1).cum_sum().over([_player_id_col, "season"])
                    .alias(f"_{col}_cs")
                ).with_columns(
                    (pl.col(f"_{col}_cs") / (pl.col("week") - 1).clip(lower_bound=1))
                    .alias(f"{col}_std_mean")
                ).drop(f"_{col}_cs")

        # Drop rows with no prior game data (week 1 / no history)
        # Use whichever fantasy scoring column is present
        for candidate in ["fantasy_points_hppr", "fantasy_points_ppr", "fantasy_points_std"]:
            rolling_col = f"{candidate}_L3_mean"
            if rolling_col in df.columns:
                df = df.drop_nulls(subset=[rolling_col])
                break

        logger.info("Training dataset: {} rows × {} columns", len(df), len(df.columns))
        return df
