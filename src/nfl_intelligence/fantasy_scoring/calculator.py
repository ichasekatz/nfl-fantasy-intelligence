"""Fantasy points calculator: per-game stat dicts and Polars DataFrames."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from nfl_intelligence.fantasy_scoring.rules import ScoringRules

if TYPE_CHECKING:
    pass


class FantasyCalculator:
    """Computes fantasy points from raw statistical inputs.

    Supports both single-game dict lookups and vectorized Polars DataFrame
    scoring across a full historical dataset.

    Args:
        rules: Scoring configuration to apply.
    """

    def __init__(self, rules: ScoringRules) -> None:
        """Initialize calculator with the given scoring rules."""
        self._rules = rules

    @property
    def rules(self) -> ScoringRules:
        """Return the active scoring rules (read-only).

        Returns:
            The ScoringRules instance used by this calculator.
        """
        return self._rules

    def calculate(self, stats: dict[str, float | int]) -> float:
        """Compute fantasy points for a single player-game stat line.

        Missing keys are treated as zero. The ``position`` key is used only
        to apply the TE reception bonus; all other positions receive 0 bonus.

        Args:
            stats: Mapping of stat name to value. Recognized keys:
                pass_yards (float): Passing yards.
                pass_tds (int): Passing touchdowns.
                interceptions (int): Interceptions thrown.
                sacks_taken (int): Times sacked (usually 0 pts).
                rush_yards (float): Rushing yards.
                rush_tds (int): Rushing touchdowns.
                receptions (int): Receptions.
                recv_yards (float): Receiving yards.
                recv_tds (int): Receiving touchdowns.
                fumbles_lost (int): Fumbles lost.
                two_point_conversions (int): Two-point conversions scored.
                position (str): Player position, e.g. "TE", "WR".

        Returns:
            Total fantasy points, in fantasy points.
        """
        r = self._rules
        g = stats.get

        pass_yards: float = float(g("pass_yards", 0))
        pass_tds: float = float(g("pass_tds", 0))
        interceptions: float = float(g("interceptions", 0))
        sacks_taken: float = float(g("sacks_taken", 0))
        rush_yards: float = float(g("rush_yards", 0))
        rush_tds: float = float(g("rush_tds", 0))
        receptions: float = float(g("receptions", 0))
        recv_yards: float = float(g("recv_yards", 0))
        recv_tds: float = float(g("recv_tds", 0))
        fumbles_lost: float = float(g("fumbles_lost", 0))
        two_point_convs: float = float(g("two_point_conversions", 0))
        position: str = str(g("position", ""))

        pts = (
            pass_yards * r.passing_yards_per_point
            + pass_tds * r.passing_td_points
            + interceptions * r.interception_points
            + sacks_taken * r.sack_points
            + rush_yards * r.rushing_yards_per_point
            + rush_tds * r.rushing_td_points
            + recv_yards * r.receiving_yards_per_point
            + recv_tds * r.receiving_td_points
            + receptions * r.reception_points
            + fumbles_lost * r.fumble_lost_points
            + two_point_convs * r.two_point_conversion_points
        )

        # TE reception bonus
        if position.upper() == "TE" and r.te_reception_bonus != 0.0:
            pts += receptions * r.te_reception_bonus

        # Yardage bonuses (threshold > 0 activates)
        if r.passing_yards_bonus_threshold > 0 and pass_yards >= r.passing_yards_bonus_threshold:
            pts += r.passing_yards_bonus_points
        if r.rushing_yards_bonus_threshold > 0 and rush_yards >= r.rushing_yards_bonus_threshold:
            pts += r.rushing_yards_bonus_points
        if r.receiving_yards_bonus_threshold > 0 and recv_yards >= r.receiving_yards_bonus_threshold:
            pts += r.receiving_yards_bonus_points

        return pts

    def calculate_dataframe(self, df: pl.DataFrame, position_col: str = "position") -> pl.DataFrame:
        """Add a ``fantasy_points`` column to a Polars DataFrame.

        Uses vectorized Polars expressions; no Python row iteration.
        Missing columns are treated as zero. TE premium is applied using
        ``position_col``; non-TE rows receive no bonus.

        Args:
            df: DataFrame with player-game rows. Expected optional columns:
                pass_yards, pass_tds, interceptions, sacks_taken,
                rush_yards, rush_tds, receptions, recv_yards, recv_tds,
                fumbles_lost, two_point_conversions, and ``position_col``.
            position_col: Column name containing the player's position string.

        Returns:
            Input DataFrame with an additional ``fantasy_points`` column
            (float, in fantasy points).
        """
        r = self._rules

        def _col(name: str) -> pl.Expr:
            """Return column expression or literal zero if column is absent."""
            return pl.col(name).cast(pl.Float64).fill_null(0.0) if name in df.columns else pl.lit(0.0)

        pts_expr = (
            _col("pass_yards") * r.passing_yards_per_point
            + _col("pass_tds") * r.passing_td_points
            + _col("interceptions") * r.interception_points
            + _col("sacks_taken") * r.sack_points
            + _col("rush_yards") * r.rushing_yards_per_point
            + _col("rush_tds") * r.rushing_td_points
            + _col("recv_yards") * r.receiving_yards_per_point
            + _col("recv_tds") * r.receiving_td_points
            + _col("receptions") * r.reception_points
            + _col("fumbles_lost") * r.fumble_lost_points
            + _col("two_point_conversions") * r.two_point_conversion_points
        )

        # TE premium — zero for non-TE or when no bonus configured
        if r.te_reception_bonus != 0.0 and position_col in df.columns:
            te_bonus_expr = (
                pl.when(pl.col(position_col).str.to_uppercase() == "TE")
                .then(_col("receptions") * r.te_reception_bonus)
                .otherwise(0.0)
            )
            pts_expr = pts_expr + te_bonus_expr

        # Passing yardage bonus
        if r.passing_yards_bonus_threshold > 0 and r.passing_yards_bonus_points != 0.0:
            pts_expr = pts_expr + (
                pl.when(_col("pass_yards") >= r.passing_yards_bonus_threshold)
                .then(pl.lit(r.passing_yards_bonus_points))
                .otherwise(0.0)
            )

        # Rushing yardage bonus
        if r.rushing_yards_bonus_threshold > 0 and r.rushing_yards_bonus_points != 0.0:
            pts_expr = pts_expr + (
                pl.when(_col("rush_yards") >= r.rushing_yards_bonus_threshold)
                .then(pl.lit(r.rushing_yards_bonus_points))
                .otherwise(0.0)
            )

        # Receiving yardage bonus
        if r.receiving_yards_bonus_threshold > 0 and r.receiving_yards_bonus_points != 0.0:
            pts_expr = pts_expr + (
                pl.when(_col("recv_yards") >= r.receiving_yards_bonus_threshold)
                .then(pl.lit(r.receiving_yards_bonus_points))
                .otherwise(0.0)
            )

        return df.with_columns(pts_expr.alias("fantasy_points"))

    def validate_against_known(
        self,
        df: pl.DataFrame,
        known_col: str,
        computed_col: str,
        tolerance: float = 0.1,
    ) -> dict[str, float]:
        """Compare computed fantasy points to a reference column.

        Args:
            df: DataFrame containing both columns.
            known_col: Column name with reference/official fantasy points.
            computed_col: Column name with this calculator's computed points.
            tolerance: Absolute difference threshold for "within tolerance", in
                fantasy points.

        Returns:
            Dictionary with keys:
                mae (float): Mean absolute error, in fantasy points.
                max_error (float): Maximum absolute error across all rows.
                pct_within_tolerance (float): Fraction of rows where
                    |computed - known| <= tolerance (range 0–1).
                n_rows (float): Number of rows evaluated.
        """
        diff = (df[computed_col] - df[known_col]).abs()
        n = len(df)
        return {
            "mae": float(diff.mean()) if n > 0 else 0.0,
            "max_error": float(diff.max()) if n > 0 else 0.0,
            "pct_within_tolerance": float((diff <= tolerance).sum()) / max(n, 1),
            "n_rows": float(n),
        }
