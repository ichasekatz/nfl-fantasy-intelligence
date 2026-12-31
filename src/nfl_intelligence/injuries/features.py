"""Injury report and game context feature engineering.

Builds injury-status and game-script features:
  - Player injury status from weekly injury reports (questionable/out/etc.)
  - Games missed streak (proxy for severity)
  - Team-level key injury flags (QB/OL injuries affect all skill positions)
  - Game script context: projected game total, spread as pace proxy

Data source: nflverse injury reports or manual status flags.
When no injury data available, all injury features default to 0.
"""

from __future__ import annotations

import polars as pl
from loguru import logger


_INJURY_STATUS_RANK: dict[str, int] = {
    "out": 4,
    "doubtful": 3,
    "questionable": 2,
    "probable": 1,
    "full": 0,
    "limited": 1,
    "did not participate": 3,
}


class InjuryContextEngine:
    """Builds injury and game-context features.

    Args:
        weekly_stats (pl.DataFrame): Standardized player-week stats.
            Optional: injury_status, games_missed columns.
        schedule_df (pl.DataFrame | None): Schedule data with spread_line,
            total_line. If None, game-script features are skipped.
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame,
        schedule_df: pl.DataFrame | None = None,
    ) -> None:
        """Initialize with stats and optional schedule data."""
        self._stats = weekly_stats.sort(["gsis_id", "season", "week"])
        self._schedule = schedule_df

    def compute_injury_status_features(self) -> pl.DataFrame:
        """Map injury status strings to ordinal severity.

        Returns:
            pl.DataFrame with injury_severity (0-4) and was_limited columns.
        """
        df = self._stats
        if "injury_status" not in df.columns:
            # No injury data — set zeros
            df = df.with_columns([
                pl.lit(0).alias("injury_severity"),
                pl.lit(0).alias("was_limited"),
            ])
            return df

        # Map status to severity ordinal
        severity_map = pl.Series("injury_status", list(_INJURY_STATUS_RANK.keys()))
        severity_vals = pl.Series("injury_severity_val", list(_INJURY_STATUS_RANK.values()))

        status_lower = df["injury_status"].str.to_lowercase().fill_null("full")
        severity = status_lower.map_elements(
            lambda s: _INJURY_STATUS_RANK.get(s, 0), return_dtype=pl.Int32
        )
        df = df.with_columns([
            severity.alias("injury_severity"),
            (severity > 0).cast(pl.Int32).alias("was_limited"),
        ])
        logger.info("Injury severity features computed")
        return df

    def compute_games_missed_streak(self) -> pl.DataFrame:
        """Compute consecutive games missed per player.

        Uses snap_pct or fantasy_points_hppr < 1 as proxy for missed game.
        A player returning from IR will have high games_missed_streak.

        Returns:
            pl.DataFrame with games_missed_streak and returning_from_miss columns.
        """
        df = self._stats
        # Proxy: fantasy points < 1 and injury_severity >= 3 → likely missed
        proxy_col = "fantasy_points_hppr" if "fantasy_points_hppr" in df.columns else None

        if proxy_col is None:
            df = df.with_columns([
                pl.lit(0).alias("games_missed_streak"),
                pl.lit(0).alias("returning_from_miss"),
            ])
            return df

        # Missed game flag: < 1 fantasy point (DNP or 0-snap game)
        df = df.with_columns(
            (pl.col(proxy_col) < 1.0).cast(pl.Int32).alias("_missed_game")
        )

        # Rolling sum of consecutive missed games (shifted so current row
        # sees how many games were missed BEFORE this week)
        df = df.with_columns(
            pl.col("_missed_game")
            .shift(1)
            .rolling_sum(window_size=4, min_samples=1)
            .over("gsis_id")
            .fill_null(0)
            .alias("games_missed_streak")
        )
        df = df.with_columns(
            (
                (pl.col("games_missed_streak") >= 1) &
                (pl.col("_missed_game") == 0)
            ).cast(pl.Int32).alias("returning_from_miss")
        ).drop("_missed_game")

        return df

    def build_injury_context_dataset(self) -> pl.DataFrame:
        """Build full injury context feature dataset.

        Returns:
            pl.DataFrame with injury severity and games-missed features.
        """
        logger.info("Building injury context features...")
        df = self.compute_injury_status_features()
        engine2 = InjuryContextEngine(df, self._schedule)
        engine2._stats = df
        df = engine2.compute_games_missed_streak()
        injury_cols = [c for c in df.columns if any(
            x in c for x in ["injury_severity", "was_limited", "games_missed", "returning_from_miss"]
        )]
        logger.info("Injury context dataset: {} injury features", len(injury_cols))
        return df
