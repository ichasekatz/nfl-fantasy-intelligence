"""Standardization of raw nflverse DataFrames to canonical schema.

Converts provider-specific column names and formats to the project's
canonical schema. All transformations are pure functions — no side effects,
no I/O. Callers are responsible for caching the standardized output.
"""

from __future__ import annotations

import polars as pl
from loguru import logger

# ── Canonical column mappings ──────────────────────────────────────────────

# nfl_data_py weekly stats → canonical column names
_weekly_rename: dict[str, str] = {
    "player_id": "gsis_id",
    "player_name": "player_name",
    "player_display_name": "player_display_name",
    "position": "position",
    "position_group": "position_group",
    "headshot_url": "headshot_url",
    "recent_team": "team",
    "season": "season",
    "week": "week",
    "season_type": "season_type",
    "opponent_team": "opponent_team",
    "completions": "completions",
    "attempts": "pass_attempts",
    "passing_yards": "pass_yards",
    "passing_tds": "pass_tds",
    "interceptions": "interceptions",
    "sacks": "sacks",
    "sack_yards": "sack_yards",
    "sack_fumbles": "sack_fumbles",
    "sack_fumbles_lost": "sack_fumbles_lost",
    "passing_air_yards": "pass_air_yards",
    "passing_yards_after_catch": "pass_yac",
    "passing_first_downs": "pass_first_downs",
    "passing_epa": "pass_epa",
    "passing_2pt_conversions": "pass_2pt",
    "pacr": "pacr",
    "dakota": "dakota",
    "carries": "rush_attempts",
    "rushing_yards": "rush_yards",
    "rushing_tds": "rush_tds",
    "rushing_fumbles": "rush_fumbles",
    "rushing_fumbles_lost": "rush_fumbles_lost",
    "rushing_first_downs": "rush_first_downs",
    "rushing_epa": "rush_epa",
    "rushing_2pt_conversions": "rush_2pt",
    "receptions": "receptions",
    "targets": "targets",
    "receiving_yards": "recv_yards",
    "receiving_tds": "recv_tds",
    "receiving_fumbles": "recv_fumbles",
    "receiving_fumbles_lost": "recv_fumbles_lost",
    "receiving_air_yards": "recv_air_yards",
    "receiving_yards_after_catch": "recv_yac",
    "receiving_first_downs": "recv_first_downs",
    "receiving_epa": "recv_epa",
    "receiving_2pt_conversions": "recv_2pt",
    "racr": "racr",
    "target_share": "target_share",
    "air_yards_share": "air_yards_share",
    "wopr_x": "wopr",
    "fantasy_points": "fantasy_points_std",
    "fantasy_points_ppr": "fantasy_points_ppr",
    "special_teams_tds": "st_tds",
}

# nfl_data_py schedule → canonical column names
_schedule_rename: dict[str, str] = {
    "game_id": "nflverse_game_id",
    "season": "season",
    "game_type": "game_type",
    "week": "week",
    "gameday": "gameday",
    "weekday": "weekday",
    "gametime": "gametime",
    "away_team": "away_team",
    "home_team": "home_team",
    "away_score": "away_score",
    "home_score": "home_score",
    "location": "location",
    "result": "result",
    "total": "total_score",
    "overtime": "overtime",
    "old_game_id": "old_game_id",
    "gsis": "gsis",
    "nfl_detail_id": "nfl_detail_id",
    "pfr": "pfr_game_id",
    "pff": "pff_game_id",
    "espn": "espn_game_id",
    "away_rest": "away_rest_days",
    "home_rest": "home_rest_days",
    "away_moneyline": "away_moneyline",
    "home_moneyline": "home_moneyline",
    "spread_line": "spread_line",
    "away_spread_odds": "away_spread_odds",
    "home_spread_odds": "home_spread_odds",
    "total_line": "total_line",
    "over_odds": "over_odds",
    "under_odds": "under_odds",
    "div_game": "div_game",
    "roof": "roof",
    "surface": "surface",
    "temp": "temp_f",
    "wind": "wind_mph",
    "away_coach": "away_coach",
    "home_coach": "home_coach",
    "referee": "referee",
    "stadium_id": "stadium_id",
    "stadium": "stadium",
}

# nfl_data_py roster → canonical column names
_roster_rename: dict[str, str] = {
    "season": "season",
    "team": "team",
    "position": "position",
    "depth_chart_position": "depth_chart_position",
    "jersey_number": "jersey_number",
    "status": "status",
    "player_name": "player_name",
    "first_name": "first_name",
    "last_name": "last_name",
    "birth_date": "birth_date",
    "height": "height_in",
    "weight": "weight_lbs",
    "college": "college",
    "gsis_id": "gsis_id",
    "espn_id": "espn_id",
    "sportradar_id": "sportradar_id",
    "yahoo_id": "yahoo_id",
    "rotowire_id": "rotowire_id",
    "pff_id": "pff_id",
    "pfr_id": "pfr_id",
    "fantasy_data_id": "fantasy_data_id",
    "sleeper_id": "sleeper_id",
    "years_exp": "years_exp",
    "headshot_url": "headshot_url",
    "nfl_id": "nfl_id",
    "entry_year": "entry_year",
    "rookie_year": "rookie_year",
    "draft_club": "draft_club",
    "draft_number": "draft_number",
}

# Team abbreviation normalization: historical/alternate → current canonical
_team_abbrev_map: dict[str, str] = {
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    "JAC": "JAX",
    "LA": "LAR",
    "LV": "LV",
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LAR",
}


class StandardizationError(ValueError):
    """Raised when a DataFrame cannot be standardized due to missing required columns."""


class NflverseStandardizer:
    """Converts raw nfl_data_py DataFrames to the project's canonical schema.

    All methods are pure transforms — they accept a polars DataFrame and return
    a new one. No I/O is performed.
    """

    def standardize_weekly_stats(self, raw: pl.DataFrame) -> pl.DataFrame:
        """Standardize a raw weekly-stats DataFrame.

        Renames columns to canonical names, adds a ``data_source`` column,
        normalizes types, and handles known null patterns.

        Args:
            raw: DataFrame as returned by ``NflverseIngester.fetch_weekly_stats``.

        Returns:
            Standardized DataFrame with canonical column names and types.

        Raises:
            StandardizationError: If required columns are missing from ``raw``.
        """
        self._check_required(raw, required=["player_id", "season", "week"], context="weekly_stats")

        present = {c for c in _weekly_rename if c in raw.columns}
        rename_map = {k: v for k, v in _weekly_rename.items() if k in present}

        # Only keep columns we have a canonical mapping for, plus point-in-time metadata
        keep = list(rename_map.keys())
        if "available_at" in raw.columns:
            keep.append("available_at")

        df = raw.select(keep).rename(rename_map)

        # Coerce core numeric columns, filling parse failures with null
        numeric_cols = [
            "pass_attempts", "pass_yards", "pass_tds", "interceptions",
            "rush_attempts", "rush_yards", "rush_tds",
            "targets", "receptions", "recv_yards", "recv_tds",
            "fantasy_points_std", "fantasy_points_ppr",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df = df.with_columns(pl.col(col).cast(pl.Float32, strict=False))

        df = df.with_columns(pl.lit("nflverse").alias("data_source"))

        # Compute half-PPR as the average of std and full PPR
        if "fantasy_points_std" in df.columns and "fantasy_points_ppr" in df.columns:
            df = df.with_columns(
                ((pl.col("fantasy_points_std") + pl.col("fantasy_points_ppr")) / 2.0)
                .alias("fantasy_points_hppr")
            )

        # Filter to regular season + postseason only (drop preseason for modeling)
        if "season_type" in df.columns:
            df = df.filter(pl.col("season_type").is_in(["REG", "POST"]))

        logger.debug("Standardized weekly stats: {} rows, {} columns", df.height, df.width)
        return df

    def standardize_schedules(self, raw: pl.DataFrame) -> pl.DataFrame:
        """Standardize a raw schedules DataFrame.

        Renames columns, normalizes team abbreviations, and adds a canonical
        ``game_id`` column formatted as ``{season}_{week:02d}_{away}_{home}``.

        Args:
            raw: DataFrame as returned by ``NflverseIngester.fetch_schedules``.

        Returns:
            Standardized DataFrame with a canonical ``game_id`` and normalized team codes.

        Raises:
            StandardizationError: If required columns are missing from ``raw``.
        """
        self._check_required(raw, required=["season", "week", "away_team", "home_team"], context="schedules")

        present = {c for c in _schedule_rename if c in raw.columns}
        rename_map = {k: v for k, v in _schedule_rename.items() if k in present}
        keep = list(rename_map.keys())
        if "available_at" in raw.columns:
            keep.append("available_at")

        df = raw.select(keep).rename(rename_map)

        # Normalize team abbreviations
        df = df.with_columns([
            pl.col("away_team").replace(_team_abbrev_map).alias("away_team"),
            pl.col("home_team").replace(_team_abbrev_map).alias("home_team"),
        ])

        # Build canonical game_id: "2022_01_BUF_NE"
        df = df.with_columns(
            (
                pl.col("season").cast(pl.Utf8)
                + pl.lit("_")
                + pl.col("week").cast(pl.Utf8).str.zfill(2)
                + pl.lit("_")
                + pl.col("away_team")
                + pl.lit("_")
                + pl.col("home_team")
            ).alias("game_id")
        )

        df = df.with_columns(pl.lit("nflverse").alias("data_source"))
        logger.debug("Standardized schedules: {} rows, {} columns", df.height, df.width)
        return df

    def standardize_rosters(self, raw: pl.DataFrame) -> pl.DataFrame:
        """Standardize a raw roster DataFrame.

        Renames columns to canonical names and normalizes team abbreviations.

        Args:
            raw: DataFrame as returned by ``NflverseIngester.fetch_rosters``.

        Returns:
            Standardized roster DataFrame.

        Raises:
            StandardizationError: If required columns are missing from ``raw``.
        """
        self._check_required(raw, required=["season", "team", "gsis_id"], context="rosters")

        present = {c for c in _roster_rename if c in raw.columns}
        rename_map = {k: v for k, v in _roster_rename.items() if k in present}
        keep = list(rename_map.keys())
        if "available_at" in raw.columns:
            keep.append("available_at")

        df = raw.select(keep).rename(rename_map)

        if "team" in df.columns:
            df = df.with_columns(pl.col("team").replace(_team_abbrev_map).alias("team"))

        df = df.with_columns(pl.lit("nflverse").alias("data_source"))
        logger.debug("Standardized rosters: {} rows, {} columns", df.height, df.width)
        return df

    # ── Private helpers ────────────────────────────────────────────────────

    def _check_required(self, df: pl.DataFrame, required: list[str], context: str) -> None:
        """Verify that all required columns are present in a DataFrame.

        Args:
            df: DataFrame to check.
            required: Column names that must be present.
            context: Description of the data type, used in the error message.

        Raises:
            StandardizationError: If any required column is absent.
        """
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise StandardizationError(
                f"Standardizing {context}: required columns missing: {missing}. "
                f"Available columns: {df.columns[:20]}"
            )
