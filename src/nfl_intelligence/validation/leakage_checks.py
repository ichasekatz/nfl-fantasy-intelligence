"""Point-in-time data leakage detection for the feature store.

Every feature used in a prediction must have been publicly available
at the prediction timestamp. This module provides checks that enforce
that invariant during feature computation and model training.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import polars as pl
from loguru import logger

if TYPE_CHECKING:
    from pathlib import Path


class LeakageCheckError(ValueError):
    """Raised when a point-in-time violation is detected in a feature set."""


# Minimum publication lag per data type, in hours.
# Conservative defaults when exact publication times are unknown.
_publication_lags: dict[str, int] = {
    "play_by_play": 48,       # nflverse typically 2-3 days post-game
    "weekly_stats": 48,
    "snap_counts": 72,        # less reliable timing
    "injuries": 2,            # injury reports published Wed/Thu/Fri/Sat
    "depth_charts": 24,
    "schedules": 168,         # published well in advance
    "weather_forecast": 0,    # forecast available pre-game by definition
    "weather_actual": 2,      # postgame actuals available after game
    "betting_lines": 0,       # opening lines available well in advance
    "pff_grades": 96,         # PFF grades typically 4+ days post-game
    "next_gen_stats": 48,
}


def required_availability_lag(data_type: str) -> int:
    """Return the conservative publication lag for a data type, in hours.

    Args:
        data_type (str): One of the keys in the internal lag registry.

    Returns:
        Minimum hours after the event before this data is assumed available.

    Raises:
        KeyError: If data_type is not in the registry.
    """
    if data_type not in _publication_lags:
        raise KeyError(
            f"Unknown data type '{data_type}'. Known types: {sorted(_publication_lags)}"
        )
    return _publication_lags[data_type]


def check_no_future_stats(
    features: pl.DataFrame,
    prediction_timestamp: datetime,
    game_date_col: str = "game_date",
    available_at_col: str = "available_at",
) -> None:
    """Assert that no feature row has data available after the prediction timestamp.

    This is the core leakage check: a prediction made at `prediction_timestamp`
    must not use any data that wasn't available until after that timestamp.

    Args:
        features (pl.DataFrame): Feature DataFrame with availability metadata.
        prediction_timestamp (datetime): When the prediction is being made.
        game_date_col (str): Column name for the game date.
        available_at_col (str): Column name for when each row's data became available.

    Raises:
        LeakageCheckError: If any row has available_at > prediction_timestamp.
    """
    if available_at_col not in features.columns:
        logger.warning(
            "Column '{}' not in features; skipping leakage check. "
            "Add available_at timestamps during ingestion.",
            available_at_col,
        )
        return

    leaked = features.filter(
        pl.col(available_at_col) > pl.lit(prediction_timestamp)
    )
    if len(leaked) > 0:
        raise LeakageCheckError(
            f"{len(leaked)} rows have data available after prediction_timestamp "
            f"({prediction_timestamp}). Earliest leak: "
            f"{leaked[available_at_col].min()}. "
            "This is a point-in-time violation."
        )


def check_no_postgame_stats_in_pregame_features(
    features: pl.DataFrame,
    prediction_timestamp: datetime,
    game_date_col: str = "game_date",
    game_time_col: str | None = "gametime",
) -> None:
    """Assert that features don't include stats from games not yet played.

    For week N predictions, only stats through week N-1 should appear.

    Args:
        features (pl.DataFrame): Feature DataFrame with game dates.
        prediction_timestamp (datetime): When the prediction is being made.
        game_date_col (str): Column name for the game date being predicted.
        game_time_col (str | None): Optional column with kickoff time.

    Raises:
        LeakageCheckError: If target game stats appear in features.
    """
    if game_date_col not in features.columns:
        return

    target_games_in_features = features.filter(
        pl.col(game_date_col).cast(pl.Datetime) <= pl.lit(prediction_timestamp)
        if game_time_col is None
        else pl.col(game_date_col).cast(pl.Datetime) < pl.lit(prediction_timestamp)
    )

    if len(target_games_in_features) != len(features):
        future_rows = len(features) - len(target_games_in_features)
        raise LeakageCheckError(
            f"{future_rows} rows contain stats from games occurring after "
            f"prediction_timestamp ({prediction_timestamp}). "
            "Only use historical rolling features, not target-game outcomes."
        )


def assert_rolling_window_safe(
    feature_name: str,
    source_data_type: str,
    prediction_timestamp: datetime,
    latest_source_event: datetime,
) -> None:
    """Assert that a rolling feature's source data is old enough.

    Accounts for the publication lag of the source data type, ensuring
    the most recent game used in the rolling window was available by
    prediction_timestamp.

    Args:
        feature_name (str): Human-readable feature name for error messages.
        source_data_type (str): The data type being used (e.g., 'weekly_stats').
        prediction_timestamp (datetime): When the prediction is being made.
        latest_source_event (datetime): Timestamp of the most recent event
            contributing to this feature.

    Raises:
        LeakageCheckError: If the source event is too recent.
    """
    lag_hours = required_availability_lag(source_data_type)
    lag_seconds = lag_hours * 3600
    earliest_allowed_event = datetime.fromtimestamp(
        prediction_timestamp.timestamp() - lag_seconds
    )
    if latest_source_event > earliest_allowed_event:
        raise LeakageCheckError(
            f"Feature '{feature_name}' uses {source_data_type} data from "
            f"{latest_source_event}, but that data type requires a "
            f"{lag_hours}h publication lag. The prediction at "
            f"{prediction_timestamp} is too early to use it safely."
        )
