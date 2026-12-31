"""Opportunity and role-based feature engineering.

Computes rolling target share, air yards share, and team-context features
from standardized weekly stats. All features are shifted by one game to
prevent data leakage (predict next game using prior games only).
"""

from __future__ import annotations

import polars as pl
from loguru import logger

_player_id_col: str = "gsis_id"

_opportunity_cols: list[str] = [
    "target_share",
    "air_yards_share",
    "recv_air_yards",
    "targets",
    "receptions",
    "snap_pct",          # snap share (0-1) when available
    "route_participation", # route participation rate when available
]

_pass_vol_cols: list[str] = [
    "pass_attempts",
    "pass_yards",
]


class OpportunityFeatureEngine:
    """Builds opportunity and role features from standardized weekly stats.

    Args:
        weekly_stats (pl.DataFrame): Standardized player-week stats. Must include
            gsis_id, season, week, team, position, target_share, air_yards_share,
            recv_air_yards, targets, receptions.
        windows (list[int]): Rolling window sizes in games.
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame,
        windows: list[int] | None = None,
    ) -> None:
        self._stats = weekly_stats.sort([_player_id_col, "season", "week"])
        self._windows = windows or [3, 5]

    def compute_player_opportunity_features(self) -> pl.DataFrame:
        """Compute per-player rolling opportunity features.

        Returns:
            pl.DataFrame with rolling target share, air yards share, and
            absolute target/air yard volume features (all shifted by 1 game).
        """
        df = self._stats
        for col in _opportunity_cols:
            if col not in df.columns:
                logger.warning("Column {} not in stats — skipping", col)
                continue
            for n in self._windows:
                df = df.with_columns(
                    pl.col(col)
                    .shift(1)
                    .rolling_mean(window_size=n, min_samples=1)
                    .over(_player_id_col)
                    .alias(f"{col}_L{n}_mean")
                )
            # EWM with 3-game half-life
            alpha = 1.0 - 0.5 ** (1.0 / 3.0)
            df = df.with_columns(
                pl.col(col)
                .shift(1)
                .ewm_mean(alpha=alpha, adjust=False)
                .over(_player_id_col)
                .alias(f"{col}_ewm_mean")
            )
        logger.info("Player opportunity features: {} columns", len(df.columns))
        return df

    def compute_team_pass_volume_features(self) -> pl.DataFrame:
        """Compute per-team rolling pass attempt volume.

        High pass volume teams generate more fantasy-relevant opportunity.
        Returns team-level features joined back to player rows.

        Returns:
            pl.DataFrame with team_pass_attempts_L3_mean and L5_mean.
        """
        if "pass_attempts" not in self._stats.columns:
            return self._stats

        # Aggregate to QB/team level per game then roll forward
        team_pass = (
            self._stats.filter(pl.col("position") == "QB")
            .group_by(["team", "season", "week"])
            .agg(pl.col("pass_attempts").sum().alias("team_pass_att"))
            .sort(["team", "season", "week"])
        )
        for n in [3, 5]:
            team_pass = team_pass.with_columns(
                pl.col("team_pass_att")
                .shift(1)
                .rolling_mean(window_size=n, min_samples=1)
                .over("team")
                .alias(f"team_pass_att_L{n}_mean")
            )

        result = self._stats.join(
            team_pass.select(["team", "season", "week", "team_pass_att_L3_mean", "team_pass_att_L5_mean"]),
            on=["team", "season", "week"],
            how="left",
        )
        logger.info("Team pass volume features joined")
        return result

    def compute_usage_change_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute week-over-week usage change flags.

        Rising/falling usage trends can signal role changes before they
        appear in seasonal averages. Computes delta from L1 to L3 mean.

        Args:
            df (pl.DataFrame): DataFrame with rolling opportunity features.

        Returns:
            pl.DataFrame with _usage_delta columns per opportunity stat.
        """
        for col in ["target_share", "snap_pct"]:
            l1 = f"{col}_L1" if f"{col}_L1_mean" in df.columns else None
            l3 = f"{col}_L3_mean"
            ewm = f"{col}_ewm_mean"
            # EWM minus L3 mean: positive = trending up recently
            if ewm in df.columns and l3 in df.columns:
                df = df.with_columns(
                    (pl.col(ewm) - pl.col(l3)).alias(f"{col}_trend_delta")
                )
        return df

    def build_opportunity_dataset(self) -> pl.DataFrame:
        """Build full opportunity feature dataset.

        Returns:
            pl.DataFrame with player opportunity, usage trends, and team context features.
        """
        logger.info("Building opportunity feature dataset...")
        df = self.compute_player_opportunity_features()
        df = self.compute_usage_change_features(df)
        engine_with_team = OpportunityFeatureEngine(df, self._windows)
        engine_with_team._stats = df
        df = engine_with_team.compute_team_pass_volume_features()
        opp_cols = [c for c in df.columns if any(
            x in c for x in ["target_share_", "air_yards_share_", "recv_air_yards_",
                              "targets_", "receptions_", "snap_pct_", "team_pass_att",
                              "_trend_delta"]
        )]
        logger.info("Opportunity dataset: {} rows, {} opportunity features", len(df), len(opp_cols))
        return df
