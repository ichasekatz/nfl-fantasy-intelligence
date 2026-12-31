"""Historical correlation estimation for correlated lineup simulation.

Builds player-pair stat correlations from weekly box-score data.
Used to populate the corr_matrix argument of simulate_lineup_correlated.

Key design decisions:
- Shrink toward identity: protects against noise in small-sample pairs
- Same-game only: teammates and opponents share game environment
- Minimum observations guard: refuse to estimate with < min_obs samples
- Returns nearest positive-definite matrix via eigenvalue clipping
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from loguru import logger


@dataclass
class CorrelationEstimate:
    """Pairwise correlation matrix for a set of players."""

    player_ids: list[str]
    corr_matrix: np.ndarray  # shape (n, n), symmetric, diagonal = 1
    n_obs: dict[tuple[str, str], int] = field(default_factory=dict)
    shrinkage_alpha: float = 0.0

    def get(self, pid_a: str, pid_b: str) -> float | None:
        """Return correlation between two players, or None if not estimated."""
        if pid_a not in self.player_ids or pid_b not in self.player_ids:
            return None
        i = self.player_ids.index(pid_a)
        j = self.player_ids.index(pid_b)
        return float(self.corr_matrix[i, j])


def _nearest_positive_definite(matrix: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip negative eigenvalues to eps, then re-normalize to correlation matrix."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, eps)
    pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(pd))
    d = np.where(d < 1e-9, 1.0, d)
    return pd / np.outer(d, d)


def estimate_player_correlations(
    weekly_stats: pl.DataFrame,
    player_ids: list[str],
    stat_col: str = "fantasy_points_hppr",
    min_obs: int = 8,
    shrinkage_alpha: float = 0.3,
    same_team_only: bool = False,
) -> CorrelationEstimate:
    """Estimate pairwise correlations from co-occurrence weeks.

    For each player pair, computes Pearson correlation over weeks where
    both players appeared in the same week (and optionally same team).
    Shrinks toward the identity matrix to reduce noise.

    Args:
        weekly_stats: DataFrame with gsis_id, season, week, stat_col columns.
        player_ids: Players to include; ordering matches corr_matrix rows/cols.
        stat_col: Stat column to correlate.
        min_obs: Minimum co-occurrence weeks to estimate (else 0 correlation).
        shrinkage_alpha: Shrinkage toward identity (0 = no shrinkage, 1 = identity).
        same_team_only: If True, only pair players with same team in that week.

    Returns:
        CorrelationEstimate with n×n matrix.
    """
    n = len(player_ids)
    corr = np.eye(n, dtype=float)
    n_obs: dict[tuple[str, str], int] = {}

    id_col = "gsis_id" if "gsis_id" in weekly_stats.columns else "player_id"

    if stat_col not in weekly_stats.columns:
        logger.warning("stat_col '{}' not in weekly_stats; returning identity matrix", stat_col)
        return CorrelationEstimate(
            player_ids=player_ids,
            corr_matrix=corr,
            n_obs=n_obs,
            shrinkage_alpha=shrinkage_alpha,
        )

    subset = weekly_stats.filter(pl.col(id_col).is_in(player_ids))

    has_team = "team" in subset.columns or "recent_team" in subset.columns
    team_col = "team" if "team" in subset.columns else "recent_team" if has_team else None

    for i in range(n):
        for j in range(i + 1, n):
            pid_a, pid_b = player_ids[i], player_ids[j]
            df_a = subset.filter(pl.col(id_col) == pid_a).select(
                ["season", "week", stat_col] + ([team_col] if team_col else [])
            )
            df_b = subset.filter(pl.col(id_col) == pid_b).select(
                ["season", "week", stat_col] + ([team_col] if team_col else [])
            )

            joined = df_a.join(
                df_b,
                on=["season", "week"],
                how="inner",
                suffix="_b",
            )

            if same_team_only and team_col:
                team_a_col = team_col
                team_b_col = f"{team_col}_b"
                if team_a_col in joined.columns and team_b_col in joined.columns:
                    joined = joined.filter(pl.col(team_a_col) == pl.col(team_b_col))

            obs = len(joined)
            n_obs[(pid_a, pid_b)] = obs
            n_obs[(pid_b, pid_a)] = obs

            if obs < min_obs:
                logger.debug(
                    "Pair ({}, {}): only {} obs < min_obs {}, using 0",
                    pid_a, pid_b, obs, min_obs
                )
                continue

            vals_a = joined[stat_col].to_numpy(allow_copy=True).astype(float)
            vals_b = joined[f"{stat_col}_b"].to_numpy(allow_copy=True).astype(float)

            std_a = vals_a.std()
            std_b = vals_b.std()
            if std_a < 1e-9 or std_b < 1e-9:
                continue

            r = float(np.corrcoef(vals_a, vals_b)[0, 1])
            # Clamp to valid range (floating-point rounding)
            r = max(-1.0, min(1.0, r))
            corr[i, j] = r
            corr[j, i] = r

    # Shrink toward identity
    if shrinkage_alpha > 0:
        identity = np.eye(n)
        corr = (1 - shrinkage_alpha) * corr + shrinkage_alpha * identity

    corr = _nearest_positive_definite(corr)

    logger.info(
        "Correlation matrix estimated: {} players, shrinkage={:.2f}",
        n, shrinkage_alpha
    )
    return CorrelationEstimate(
        player_ids=player_ids,
        corr_matrix=corr,
        n_obs=n_obs,
        shrinkage_alpha=shrinkage_alpha,
    )


def build_team_correlation_matrix(
    weekly_stats: pl.DataFrame,
    team: str,
    stat_col: str = "fantasy_points_hppr",
    season: int | None = None,
    week_cutoff: int | None = None,
    min_appearances: int = 6,
    min_obs: int = 8,
    shrinkage_alpha: float = 0.4,
) -> CorrelationEstimate:
    """Build correlation matrix for all qualified players on a team.

    Filters to players with at least min_appearances weeks of data,
    then estimates pairwise correlations (same-team co-occurrence only).

    Args:
        weekly_stats: Full weekly stats DataFrame.
        team: Team abbreviation.
        stat_col: Stat column to correlate.
        season: Filter to this season (None = all seasons).
        week_cutoff: Use only weeks < week_cutoff (no look-ahead).
        min_appearances: Minimum weeks a player must appear to be included.
        min_obs: Minimum co-occurrence weeks per pair.
        shrinkage_alpha: Shrinkage toward identity.

    Returns:
        CorrelationEstimate for team's qualified players.
    """
    id_col = "gsis_id" if "gsis_id" in weekly_stats.columns else "player_id"
    team_col = "team" if "team" in weekly_stats.columns else "recent_team"

    df = weekly_stats
    if season is not None:
        df = df.filter(pl.col("season") == season)
    if week_cutoff is not None:
        df = df.filter(pl.col("week") < week_cutoff)
    if team_col in df.columns:
        df = df.filter(pl.col(team_col) == team)

    if stat_col not in df.columns or len(df) == 0:
        return CorrelationEstimate(player_ids=[], corr_matrix=np.eye(0), n_obs={})

    # Qualified players
    appearance_counts = (
        df.group_by(id_col)
        .agg(pl.len().alias("n_weeks"))
        .filter(pl.col("n_weeks") >= min_appearances)
    )
    qualified = appearance_counts[id_col].to_list()
    qualified.sort()

    if not qualified:
        return CorrelationEstimate(player_ids=[], corr_matrix=np.eye(0), n_obs={})

    return estimate_player_correlations(
        weekly_stats=df,
        player_ids=qualified,
        stat_col=stat_col,
        min_obs=min_obs,
        shrinkage_alpha=shrinkage_alpha,
        same_team_only=False,
    )
