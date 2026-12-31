"""Era-aware feature engineering for NFL historical data.

Applies feature transformations that are safe for each historical era:
  - Era A (1999-2008): rolling windows on basic stats only
  - Era B (2009-2015): adds play-by-play-derived columns when available
  - Era C (2016-2018): adds air yards, target share, snap counts
  - Era D (2019+): adds NGS columns (separation, cushion, etc.)
  - Era E (adaptive): uses whatever columns are available

No look-ahead bias: all rolling/lag features are computed with closed="left"
so only data before the current row is used.

No future season data leaks into training features.
"""

from __future__ import annotations

import polars as pl
from loguru import logger

from nfl_intelligence.ingestion.era_configs import ALL_ERA_CONFIGS as ERA_CONFIGS, EraConfig, get_era_config


def _add_lag_features(
    df: pl.DataFrame,
    cols: list[str],
    n_lags: int = 3,
    group_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Add lag-N features for each column in cols.

    Args:
        df: Input DataFrame, sorted by season+week.
        cols: Columns to lag.
        n_lags: Number of lag steps.
        group_cols: Grouping columns (e.g. ["player_id"]).

    Returns:
        DataFrame with added lag_N_* columns.
    """
    group_cols = group_cols or ["player_id"]
    new_cols = []
    for col in cols:
        if col not in df.columns:
            continue
        for n in range(1, n_lags + 1):
            new_cols.append(
                pl.col(col).shift(n).over(group_cols).alias(f"lag{n}_{col}")
            )
    if new_cols:
        df = df.with_columns(new_cols)
    return df


def _add_rolling_features(
    df: pl.DataFrame,
    cols: list[str],
    windows: list[int] | None = None,
    group_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Add rolling mean features (no look-ahead: shift by 1 before rolling).

    Args:
        df: Input DataFrame sorted by season+week.
        cols: Columns to compute rolling stats for.
        windows: Rolling window sizes (default [3, 5]).
        group_cols: Group by these columns.

    Returns:
        DataFrame with rolling_N_* columns.
    """
    windows = windows or [3, 5]
    group_cols = group_cols or ["player_id"]
    new_cols = []
    for col in cols:
        if col not in df.columns:
            continue
        for w in windows:
            new_cols.append(
                pl.col(col)
                .shift(1)
                .rolling_mean(w)
                .over(group_cols)
                .alias(f"roll{w}_{col}")
            )
    if new_cols:
        df = df.with_columns(new_cols)
    return df


def _add_season_progress(df: pl.DataFrame) -> pl.DataFrame:
    """Add week_of_season fraction (0=week1, 1=week18)."""
    if "week" not in df.columns:
        return df
    return df.with_columns(
        (pl.col("week") / 18.0).clip(0.0, 1.0).alias("season_progress")
    )


def _add_ewm_features(
    df: pl.DataFrame,
    cols: list[str],
    alpha: float = 0.3,
    group_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Add exponentially weighted moving averages (shifted to avoid look-ahead).

    Args:
        df: Input DataFrame.
        cols: Columns to compute EWM for.
        alpha: EWM decay factor.
        group_cols: Group by these columns.

    Returns:
        DataFrame with ewm_* columns.
    """
    group_cols = group_cols or ["player_id"]
    new_cols = []
    for col in cols:
        if col not in df.columns:
            continue
        new_cols.append(
            pl.col(col)
            .shift(1)
            .ewm_mean(alpha=alpha, adjust=True)
            .over(group_cols)
            .alias(f"ewm_{col}")
        )
    if new_cols:
        df = df.with_columns(new_cols)
    return df


def engineer_features_for_era(
    df: pl.DataFrame,
    era: EraConfig,
    group_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Apply era-appropriate feature engineering to a DataFrame slice.

    Args:
        df: Weekly stats DataFrame for seasons in this era.
        era: EraConfig describing available features.
        group_cols: Group-by keys for rolling/lag features.

    Returns:
        DataFrame with added features (only uses safe columns for era).
    """
    group_cols = group_cols or ["player_id"]

    # Sort for correct temporal ordering
    sort_cols = [c for c in ["player_id", "season", "week"] if c in df.columns]
    if sort_cols:
        df = df.sort(sort_cols)

    # Base lag + rolling features (use raw stat names, not pre-computed feature names)
    _RAW_STATS = [
        "rushing_yards", "receiving_yards", "passing_yards",
        "receptions", "targets", "carries", "fantasy_points_hppr",
        "passing_touchdowns", "rushing_touchdowns", "receiving_touchdowns",
    ]
    base_cols = [c for c in _RAW_STATS if c in df.columns]

    df = _add_lag_features(df, base_cols, n_lags=3, group_cols=group_cols)
    df = _add_rolling_features(df, base_cols, windows=[3, 5], group_cols=group_cols)
    df = _add_ewm_features(df, base_cols, alpha=0.3, group_cols=group_cols)
    df = _add_season_progress(df)

    # Era B+ features (2009+)
    if era.seasons[0] >= 2009:
        pbp_cols = [c for c in [
            "air_yards", "yards_after_catch", "first_downs_rushing", "first_downs_receiving",
        ] if c in df.columns]
        if pbp_cols:
            df = _add_rolling_features(df, pbp_cols, windows=[3], group_cols=group_cols)

    # Era C+ features (2016+)
    if era.seasons[0] >= 2016:
        advanced_cols = [c for c in [
            "target_share", "air_yards_share", "wopr", "racr",
            "snap_count", "snap_pct",
        ] if c in df.columns]
        if advanced_cols:
            df = _add_rolling_features(df, advanced_cols, windows=[3], group_cols=group_cols)

    # Era D+ features (2019+)
    if era.seasons[0] >= 2019:
        ngs_cols = [c for c in [
            "avg_separation", "avg_cushion", "avg_intended_air_yards",
            "passer_rating",
        ] if c in df.columns]
        if ngs_cols:
            df = _add_lag_features(df, ngs_cols, n_lags=2, group_cols=group_cols)

    n_added = len(df.columns) - len(df.columns)  # trivially 0, computed below
    logger.info(
        "Era {} ({}-{}) feature engineering: {} rows, {} columns",
        era.name, era.seasons[0], era.seasons[1], len(df), len(df.columns)
    )
    return df


def engineer_all_eras(
    df: pl.DataFrame,
    group_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Apply era-aware feature engineering to full historical dataset.

    Splits the DataFrame by era, engineers features per era,
    then concatenates with diagonal merge to handle schema differences.

    Args:
        df: Combined weekly stats DataFrame (all seasons).
        group_cols: Group-by keys for rolling/lag features.

    Returns:
        Combined engineered DataFrame (all eras, diagonal schema merge).
    """
    if "season" not in df.columns:
        logger.error("DataFrame missing 'season' column")
        return df

    frames = []
    for era in ERA_CONFIGS:
        mask = (pl.col("season") >= era.seasons[0]) & (pl.col("season") <= era.seasons[1])
        era_df = df.filter(mask)
        if len(era_df) == 0:
            continue
        try:
            engineered = engineer_features_for_era(era_df, era, group_cols=group_cols)
            frames.append(engineered)
        except Exception as exc:
            logger.warning("Era {} feature engineering failed: {}", era.name, exc)
            frames.append(era_df)

    if not frames:
        return df

    combined = pl.concat(frames, how="diagonal")
    logger.info("All-era engineering complete: {} rows, {} columns", len(combined), len(combined.columns))
    return combined


def select_era_features(df: pl.DataFrame, era: EraConfig) -> list[str]:
    """Return available feature columns for this era that exist in df.

    Args:
        df: Engineered DataFrame.
        era: EraConfig with desired feature list.

    Returns:
        Sorted list of column names present in both df and era.feature_cols.
    """
    available = set(df.columns)
    # Also include derived features (lag*, roll*, ewm*) that were created
    derived = {
        c for c in df.columns
        if any(c.startswith(prefix) for prefix in ["lag", "roll", "ewm"])
    }
    wanted = set(era.feature_cols) | derived
    return sorted(available & wanted)
