"""Opponent defensive strength features.

Computes how much fantasy production a defense has allowed to each position
over rolling windows, adjusted for pace. These features capture matchup
quality: a WR facing a sieve secondary should project higher than their
baseline alone would suggest.

All features are point-in-time correct — computed only from prior games.
"""

from __future__ import annotations

import polars as pl
from loguru import logger

_team_col: str = "team"
_opp_col: str = "opponent_team"


def compute_points_allowed_rolling(
    weekly_stats: pl.DataFrame,
    position: str,
    windows: list[int] | None = None,
    target_col: str = "fantasy_points_hppr",
) -> pl.DataFrame:
    """Compute rolling fantasy points allowed by each team to a given position.

    For each team-week row, produces the team's rolling average points allowed
    to `position` opponents over the prior N games. This is then joinable back
    to player rows via `opponent_team`.

    Args:
        weekly_stats (pl.DataFrame): Standardized player-week stats. Must have
            opponent_team, season, week, position, and target_col columns.
        position (str): Position filter (WR, RB, QB, TE).
        windows (list[int] | None): Rolling window sizes in games.
        target_col (str): Fantasy points column to aggregate.

    Returns:
        pl.DataFrame with columns: team, season, week,
            pts_allowed_L{N}_mean for each window.
    """
    wins = windows or [3, 5, 8]
    if _opp_col not in weekly_stats.columns:
        logger.warning("opponent_team column missing — skipping opponent features")
        return pl.DataFrame()

    # Aggregate actual fantasy points scored against each team per week
    pos_df = weekly_stats.filter(pl.col("position") == position)
    if len(pos_df) == 0:
        return pl.DataFrame()

    team_allowed = (
        pos_df.group_by([_opp_col, "season", "week"])
        .agg(pl.col(target_col).sum().alias("pts_allowed"))
        .rename({_opp_col: "team"})
        .sort(["team", "season", "week"])
    )

    for n in wins:
        team_allowed = team_allowed.with_columns(
            pl.col("pts_allowed")
            .shift(1)
            .rolling_mean(window_size=n, min_samples=1)
            .over("team")
            .alias(f"pts_allowed_to_{position}_L{n}_mean")
        )

    logger.info("Computed pts_allowed rolling features for {} vs {}", "defense", position)
    return team_allowed.drop("pts_allowed")


def join_opponent_features(
    player_df: pl.DataFrame,
    opponent_features: pl.DataFrame,
) -> pl.DataFrame:
    """Join opponent allowed-points features onto player rows.

    Args:
        player_df (pl.DataFrame): Player-week DataFrame with opponent_team, season, week.
        opponent_features (pl.DataFrame): Output of compute_points_allowed_rolling.

    Returns:
        Player DataFrame with opponent features joined in. Players with no
        matching opponent row (e.g., early weeks) get null values.
    """
    if len(opponent_features) == 0:
        return player_df

    return player_df.join(
        opponent_features,
        left_on=[_opp_col, "season", "week"],
        right_on=["team", "season", "week"],
        how="left",
    )


def build_opponent_features_for_position(
    weekly_stats: pl.DataFrame,
    position: str,
    windows: list[int] | None = None,
    target_col: str = "fantasy_points_hppr",
) -> pl.DataFrame:
    """Build and join opponent defensive features onto player rows.

    Full pipeline shortcut: computes defense allowed stats and joins them
    back onto the same DataFrame filtered to the given position.

    Args:
        weekly_stats (pl.DataFrame): Full standardized weekly stats (all positions).
        position (str): Position to build features for.
        windows (list[int] | None): Rolling window sizes.
        target_col (str): Fantasy points column.

    Returns:
        Position-filtered DataFrame with opponent defensive context features.
    """
    opp_features = compute_points_allowed_rolling(weekly_stats, position, windows, target_col)
    pos_df = weekly_stats.filter(pl.col("position") == position)
    return join_opponent_features(pos_df, opp_features)
