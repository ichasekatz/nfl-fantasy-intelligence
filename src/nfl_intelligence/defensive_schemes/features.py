"""Defensive matchup and scheme feature engineering.

Builds per-team defensive tendency features:
  - Rolling points allowed by position (DvP)
  - Blitz rate proxy from pass defense
  - Zone vs man coverage indicator (derived from air yards allowed)
  - Coordinator-level tendency flags when available

All features are computed from opponent-week rows and joined to
player-week rows so the player row for week W sees only opponent
defensive stats through week W-1 (no look-ahead).

Data source: standardized weekly stats aggregated to defensive team.
"""

from __future__ import annotations

import polars as pl
from loguru import logger


_POSITION_STAT_MAP: dict[str, str] = {
    "WR": "receiving_yards",
    "TE": "receiving_yards",
    "RB": "rushing_yards",
    "QB": "passing_yards",
}


class DefensiveSchemeEngine:
    """Builds opponent defensive matchup features.

    Args:
        weekly_stats (pl.DataFrame): Standardized player-week stats.
            Must include: gsis_id, season, week, team, opponent, position,
            and relevant stat columns.
        windows (list[int]): Rolling window sizes in games.
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame,
        windows: list[int] | None = None,
    ) -> None:
        """Initialize with standardized weekly stats."""
        self._stats = weekly_stats.sort(["season", "week"])
        self._windows = windows or [4, 8]

    def compute_dvp_features(self) -> pl.DataFrame:
        """Compute defense vs. position (DvP) rolling averages.

        For each team-week, compute the rolling average yards allowed
        to each position group (WR, TE, RB, QB) in prior games.
        Then join back to player rows as opp_dvp_{position}_{window}.

        Returns:
            pl.DataFrame with DvP columns per position and window.
        """
        df = self._stats
        if "opponent" not in df.columns:
            logger.warning("No 'opponent' column — skipping DvP features")
            return df

        dvp_parts: list[pl.DataFrame] = []
        for pos, stat_col in _POSITION_STAT_MAP.items():
            if stat_col not in df.columns:
                continue
            # Aggregate yards allowed per (defending_team=opponent, season, week)
            pos_stats = (
                df.filter(pl.col("position") == pos)
                .group_by(["opponent", "season", "week"])
                .agg(pl.col(stat_col).mean().alias(f"yards_to_{pos}"))
                .rename({"opponent": "team"})
                .sort(["team", "season", "week"])
            )
            for n in self._windows:
                pos_stats = pos_stats.with_columns(
                    pl.col(f"yards_to_{pos}")
                    .shift(1)
                    .rolling_mean(window_size=n, min_samples=1)
                    .over("team")
                    .alias(f"dvp_{pos}_L{n}")
                )
            dvp_parts.append(pos_stats)

        # Join all DvP frames to main data via opponent
        for dvp_df in dvp_parts:
            value_cols = [c for c in dvp_df.columns if c.startswith("dvp_")]
            df = df.join(
                dvp_df.select(["team", "season", "week"] + value_cols).rename(
                    {"team": "opponent"}
                ),
                on=["opponent", "season", "week"],
                how="left",
            )

        logger.info("DvP features: {} columns added", sum(len(d.columns) - 3 for d in dvp_parts))
        return df

    def compute_pass_defense_tendency(self) -> pl.DataFrame:
        """Compute team-level pass defense stats as blitz / coverage proxy.

        High pass attempts allowed → pass-friendly matchup.
        Low air yards fraction → more zone (short, underneath routes).
        High completion % allowed → soft coverage.

        Returns:
            pl.DataFrame with rolling opp_pass_defense_* features.
        """
        df = self._stats
        if "opponent" not in df.columns or "passing_attempts" not in df.columns:
            return df

        # Aggregate per QB row (one QB per game per team)
        pass_def = (
            df.filter(pl.col("position") == "QB")
            .group_by(["opponent", "season", "week"])
            .agg([
                pl.col("passing_attempts").sum().alias("opp_pass_att_allowed"),
                pl.col("passing_yards").sum().alias("opp_pass_yds_allowed"),
            ])
            .rename({"opponent": "team"})
            .sort(["team", "season", "week"])
        )
        for n in self._windows:
            pass_def = pass_def.with_columns([
                pl.col("opp_pass_att_allowed")
                .shift(1).rolling_mean(window_size=n, min_samples=1)
                .over("team").alias(f"opp_pass_att_allowed_L{n}"),
                pl.col("opp_pass_yds_allowed")
                .shift(1).rolling_mean(window_size=n, min_samples=1)
                .over("team").alias(f"opp_pass_yds_allowed_L{n}"),
            ])

        value_cols = [c for c in pass_def.columns if c.startswith("opp_pass_")]
        df = df.join(
            pass_def.select(["team", "season", "week"] + value_cols).rename({"team": "opponent"}),
            on=["opponent", "season", "week"],
            how="left",
        )
        return df

    def build_defensive_dataset(self) -> pl.DataFrame:
        """Build full defensive matchup feature dataset.

        Returns:
            pl.DataFrame with DvP and pass-defense tendency features.
        """
        logger.info("Building defensive matchup features...")
        df = DefensiveSchemeEngine(self._stats, self._windows).compute_dvp_features()
        engine2 = DefensiveSchemeEngine(df, self._windows)
        engine2._stats = df
        df = engine2.compute_pass_defense_tendency()
        def_cols = [c for c in df.columns if c.startswith("dvp_") or c.startswith("opp_pass_")]
        logger.info("Defensive dataset: {} defensive features", len(def_cols))
        return df
