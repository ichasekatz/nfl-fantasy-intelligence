"""Schedule context features: rest days, home/away, game conditions.

Sources game schedule data from nflverse's games.csv (nfldata GitHub repo).
Joins rest days, home/away indicator, spread line, over/under, roof, surface,
temperature, and wind to the player-week feature set.

All features are point-in-time correct: schedule data is public before kickoff,
so no shift is needed here — but we only join scheduled games (not future games
the model will never see during training).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from loguru import logger

_GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
_CACHE_FILE = Path("data/raw/nflverse/games_schedule.parquet")


def _load_games(cache: bool = True) -> pl.DataFrame:
    """Load schedule data, using parquet cache when available.

    Args:
        cache (bool): If True, write parquet cache after first download.

    Returns:
        Games DataFrame with rest, spread, and game-condition columns.
    """
    if _CACHE_FILE.exists():
        logger.info("Loading cached schedule from {}", _CACHE_FILE)
        return pl.read_parquet(str(_CACHE_FILE))

    logger.info("Fetching schedule from nflverse GitHub...")
    import pandas as pd  # noqa: PLC0415

    raw = pd.read_csv(_GAMES_URL)
    df = pl.from_pandas(raw)

    if cache:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(str(_CACHE_FILE))
        logger.info("Saved schedule cache to {}", _CACHE_FILE)

    return df


class ScheduleFeatureEngine:
    """Builds schedule-context features for each player-week row.

    Args:
        games_df (pl.DataFrame | None): Pre-loaded games DataFrame.
            If None, loads from cache or nflverse GitHub.
    """

    def __init__(self, games_df: pl.DataFrame | None = None) -> None:
        """Initialize with optional pre-loaded schedule data."""
        self._games = games_df if games_df is not None else _load_games()

    def _build_team_schedule(self) -> pl.DataFrame:
        """Expand per-game rows to per-team rows with rest/home columns.

        Returns:
            One row per team-week: (team, season, week, is_home, rest_days,
            spread_line, total_line, roof, surface, temp, wind).
        """
        g = self._games
        keep = ["season", "week", "home_team", "away_team",
                "home_rest", "away_rest", "spread_line", "total_line",
                "roof", "surface", "temp", "wind", "game_type"]
        g = g.select([c for c in keep if c in g.columns])

        home = g.rename({
            "home_team": "team",
            "home_rest": "rest_days",
        }).with_columns(pl.lit(1).alias("is_home")).select(
            ["team", "season", "week", "is_home", "rest_days"]
            + [c for c in ["spread_line", "total_line", "roof", "surface", "temp", "wind"]
               if c in g.columns]
        )

        away = g.rename({
            "away_team": "team",
            "away_rest": "rest_days",
        }).with_columns(pl.lit(0).alias("is_home")).with_columns(
            # Away team faces negative spread from home's perspective
            (pl.col("spread_line") * -1).alias("spread_line") if "spread_line" in g.columns
            else pl.lit(None, dtype=pl.Float64).alias("spread_line")
        ).select(
            ["team", "season", "week", "is_home", "rest_days"]
            + [c for c in ["spread_line", "total_line", "roof", "surface", "temp", "wind"]
               if c in g.columns]
        )

        return pl.concat([home, away])

    def join_to_players(self, player_df: pl.DataFrame, team_col: str = "team") -> pl.DataFrame:
        """Join schedule features to a player-week DataFrame.

        Args:
            player_df (pl.DataFrame): Player-week rows with team, season, week.
            team_col (str): Column name for the player's team abbreviation.

        Returns:
            player_df with schedule feature columns added (left join).
        """
        sched = self._build_team_schedule()

        if team_col not in player_df.columns:
            logger.warning("Column '{}' not in player_df; skipping schedule join", team_col)
            return player_df

        joined = player_df.join(
            sched.rename({"team": team_col}),
            on=[team_col, "season", "week"],
            how="left",
        )
        logger.info("Joined schedule features ({} cols added)", len(sched.columns) - 3)
        return joined
