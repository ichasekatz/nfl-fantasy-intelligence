"""Prediction snapshot tracker — record model forecasts over time.

Saves prediction snapshots to processed/prediction_snapshots.parquet so we can:
  - Chart how predictions evolve week-over-week for a player/stat
  - Compare early predictions vs late predictions vs actuals
  - Track whether models update appropriately on new information

Schema:
  player_id, stat_col, season, week, snapshot_at (datetime),
  predicted_mean, predicted_std, threshold, prob_over, actual (nullable)

No market data stored here — purely model forecast snapshots.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass
class PredictionSnapshot:
    """One model forecast at a point in time."""

    player_id: str
    stat_col: str
    season: int
    week: int
    snapshot_at: str  # ISO datetime
    predicted_mean: float
    predicted_std: float | None
    threshold: float | None
    prob_over: float | None
    actual: float | None = None


def save_snapshots(
    snapshots: list[PredictionSnapshot],
    output_path: Path,
    merge: bool = True,
) -> int:
    """Save prediction snapshots to parquet, optionally merging with existing.

    Args:
        snapshots: List of PredictionSnapshot to save.
        output_path: Destination parquet path.
        merge: If True, merge with existing file (dedup by player/stat/season/week/snapshot_at).

    Returns:
        Total rows written.
    """
    import polars as pl

    if not snapshots:
        return 0

    rows = [
        {
            "player_id": s.player_id,
            "stat_col": s.stat_col,
            "season": s.season,
            "week": s.week,
            "snapshot_at": s.snapshot_at,
            "predicted_mean": s.predicted_mean,
            "predicted_std": s.predicted_std,
            "threshold": s.threshold,
            "prob_over": s.prob_over,
            "actual": s.actual,
        }
        for s in snapshots
    ]
    new_df = pl.DataFrame(rows)

    if merge and output_path.exists():
        try:
            existing = pl.read_parquet(str(output_path))
            combined = pl.concat([existing, new_df]).unique(
                subset=["player_id", "stat_col", "season", "week", "snapshot_at"],
                maintain_order=True,
            )
        except Exception as exc:
            logger.warning(f"Could not merge snapshots, overwriting: {exc}")
            combined = new_df
    else:
        combined = new_df

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(str(output_path))
    logger.info(f"Saved {len(combined)} snapshots → {output_path}")
    return len(combined)


def load_snapshots(
    path: Path,
    player_id: str | None = None,
    stat_col: str | None = None,
    season: int | None = None,
) -> list[dict]:
    """Load prediction snapshots from parquet with optional filters.

    Args:
        path: Parquet file path.
        player_id: Optional player filter.
        stat_col: Optional stat filter.
        season: Optional season filter.

    Returns:
        List of dicts with snapshot fields.
    """
    import polars as pl

    if not path.exists():
        return []

    df = pl.read_parquet(str(path))
    if player_id:
        df = df.filter(pl.col("player_id") == player_id)
    if stat_col:
        df = df.filter(pl.col("stat_col") == stat_col)
    if season:
        df = df.filter(pl.col("season") == season)

    return df.to_dicts()


def snapshot_from_pred_row(
    player_id: str,
    stat_col: str,
    season: int,
    week: int,
    predicted_mean: float,
    predicted_std: float | None = None,
    threshold: float | None = None,
    actual: float | None = None,
) -> PredictionSnapshot:
    """Create a snapshot from a prediction row.

    Args:
        player_id: Player identifier.
        stat_col: Stat column.
        season: NFL season year.
        week: NFL week.
        predicted_mean: Point prediction.
        predicted_std: Predicted standard deviation.
        threshold: Optional threshold for P(over) computation.
        actual: Optional actual outcome.

    Returns:
        PredictionSnapshot.
    """
    prob_over = None
    if threshold is not None and predicted_std is not None:
        from scipy import stats as scipy_stats

        prob_over = round(
            float(scipy_stats.norm.sf(threshold, loc=predicted_mean, scale=max(predicted_std, 1e-3))),
            4,
        )

    return PredictionSnapshot(
        player_id=player_id,
        stat_col=stat_col,
        season=season,
        week=week,
        snapshot_at=datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        predicted_mean=round(predicted_mean, 3),
        predicted_std=round(predicted_std, 3) if predicted_std is not None else None,
        threshold=threshold,
        prob_over=prob_over,
        actual=actual,
    )
