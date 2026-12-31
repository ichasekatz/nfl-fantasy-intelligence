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

from dataclasses import dataclass

import polars as pl
from loguru import logger


@dataclass
class CoverageTendency:
    """Coverage tendency classification for a team-season.

    Args:
        team: Team abbreviation.
        season: NFL season year.
        weeks_observed: Number of weeks in the sample.
        zone_fraction: Estimated fraction of plays in zone coverage (0-1).
        blitz_rate: Estimated blitz rate (passes with extra rushers).
        pressure_rate: Estimated QB pressure rate.
        yards_per_target_allowed: Mean receiving yards per target allowed.
        completion_pct_allowed: Mean completion percentage allowed.
        air_yards_fraction: Air yards as fraction of total receiving yards.
        coverage_label: "zone_heavy" / "man_heavy" / "balanced" / "blitz_heavy" / "unknown".
    """

    team: str
    season: int
    weeks_observed: int
    zone_fraction: float
    blitz_rate: float
    pressure_rate: float
    yards_per_target_allowed: float
    completion_pct_allowed: float
    air_yards_fraction: float
    coverage_label: str

    @property
    def is_zone_heavy(self) -> bool:
        return self.zone_fraction > 0.55

    @property
    def is_blitz_heavy(self) -> bool:
        return self.blitz_rate > 0.35

    @property
    def is_pass_friendly(self) -> bool:
        return self.yards_per_target_allowed > 8.0


def classify_coverage_tendency(
    weekly_stats: pl.DataFrame,
    season: int,
    week_cutoff: int | None = None,
    min_weeks: int = 4,
) -> dict[str, CoverageTendency]:
    """Classify each team's coverage tendency for a given season.

    Uses proxy signals from box-score data:
    - High completion % allowed → soft zone (underneath routes open)
    - Low air yards fraction → zone (short routes)
    - High yard-per-attempt allowed → man (big plays given up)

    No look-ahead: if week_cutoff is set, uses data through that week only.

    Args:
        weekly_stats: Standardized player-week DataFrame with opponent column.
        season: NFL season to classify.
        week_cutoff: Exclude games at or after this week (for no-look-ahead).
        min_weeks: Minimum games needed to classify (otherwise "unknown").

    Returns:
        Dict mapping team abbreviation → CoverageTendency.
    """
    df = weekly_stats.filter(pl.col("season") == season)
    if week_cutoff is not None:
        df = df.filter(pl.col("week") < week_cutoff)

    if len(df) == 0:
        return {}

    # Only QB rows for pass defense stats
    qb_rows = df.filter(pl.col("position") == "QB")
    if len(qb_rows) == 0:
        return {}

    needed = ["passing_yards", "passing_attempts", "completions", "opponent"]
    for col in needed:
        if col not in qb_rows.columns:
            return {}

    # Aggregate per defending team
    team_def = (
        qb_rows.group_by("opponent")
        .agg([
            pl.len().alias("weeks_observed"),
            pl.col("passing_yards").mean().alias("pass_yds_per_game"),
            pl.col("passing_attempts").mean().alias("pass_att_per_game"),
            (pl.col("passing_yards") / pl.col("passing_attempts").clip(lower_bound=1))
            .mean().alias("yards_per_attempt"),
            (pl.col("completions") / pl.col("passing_attempts").clip(lower_bound=1))
            .mean().alias("completion_pct"),
        ])
        .rename({"opponent": "team"})
    )

    # Air yards fraction — optional column
    if "air_yards" in qb_rows.columns and "passing_yards" in qb_rows.columns:
        air_df = (
            qb_rows.group_by("opponent")
            .agg(
                (pl.col("air_yards").sum() / pl.col("passing_yards").sum().clip(lower_bound=1))
                .alias("air_yards_fraction")
            )
            .rename({"opponent": "team"})
        )
        team_def = team_def.join(air_df, on="team", how="left")
    else:
        team_def = team_def.with_columns(pl.lit(0.5).alias("air_yards_fraction"))

    result: dict[str, CoverageTendency] = {}
    for row in team_def.to_dicts():
        team = str(row["team"])
        n = int(row.get("weeks_observed", 0))
        if n < min_weeks:
            coverage_label = "unknown"
        else:
            ypa = float(row.get("yards_per_attempt") or 7.0)
            comp = float(row.get("completion_pct") or 0.65)
            air_frac = float(row.get("air_yards_fraction") or 0.5)
            # Heuristic classifier (box-score proxy only)
            if air_frac < 0.45 and comp > 0.68:
                coverage_label = "zone_heavy"
            elif air_frac > 0.60 and comp < 0.62:
                coverage_label = "man_heavy"
            elif ypa > 8.5:
                coverage_label = "man_heavy"
            else:
                coverage_label = "balanced"

        result[team] = CoverageTendency(
            team=team,
            season=season,
            weeks_observed=n,
            zone_fraction=float(1 - (row.get("air_yards_fraction") or 0.5)),
            blitz_rate=0.3,  # placeholder — requires play-by-play pressure data
            pressure_rate=0.3,
            yards_per_target_allowed=float(row.get("yards_per_attempt") or 0.0),
            completion_pct_allowed=float(row.get("completion_pct") or 0.0),
            air_yards_fraction=float(row.get("air_yards_fraction") or 0.5),
            coverage_label=coverage_label,
        )

    return result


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
