"""Model vs market forecast accuracy comparison.

Computes Brier score (and log score) for:
  - Model probabilistic forecasts: P(stat > threshold) from stored predictions
  - Market-implied probabilities: derived from cached market price parquet

Both are compared against binary outcomes (did stat > threshold happen?).

For each (player, stat, threshold):
  Brier score = mean((P - outcome)^2)
  Lower is better. Perfect calibration = Brier 0.0.

This is a research module. No real-money trading.
Market prices here are from stored/cached research data, not live execution.

No assumption that pricing discrepancy guarantees profit.
No claim of model superiority without independent backtesting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger


@dataclass
class AccuracyRow:
    """Single (player, stat, threshold) accuracy comparison."""

    player_id: str
    stat_col: str
    threshold: float
    n_events: int
    # Model
    model_brier: float
    model_log_loss: float
    model_avg_prob: float
    # Market (if available)
    market_brier: float | None
    market_log_loss: float | None
    market_avg_price: float | None
    # Comparison
    model_better: bool | None
    brier_diff: float | None
    note: str = ""


def _brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean squared probability error."""
    return float(np.mean((probs - outcomes) ** 2))


def _log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-9) -> float:
    """Binary log loss (lower = better)."""
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def compare_model_vs_market(
    df,  # polars DataFrame with pred_* and actual_* columns
    stat_col: str,
    threshold: float,
    player_col: str = "player_id",
    market_price_col: str | None = None,
    std_col: str | None = None,
    min_events: int = 10,
) -> list[AccuracyRow]:
    """Compare Brier scores for model vs market on a threshold event.

    Args:
        df: Walk-forward prediction DataFrame.
        stat_col: Stat column name (e.g. "receiving_yards").
        threshold: Over/under line (e.g. 74.5).
        player_col: Player ID column.
        market_price_col: Optional column of market P(over) prices.
        std_col: Optional predicted std column for Gaussian prob.
        min_events: Minimum games per player to include.

    Returns:
        List of AccuracyRow per player.
    """
    import polars as pl
    from scipy import stats as scipy_stats

    pred_col = f"pred_{stat_col}"
    if pred_col not in df.columns or stat_col not in df.columns:
        logger.warning(f"Missing columns: {pred_col} or {stat_col}")
        return []

    df_clean = df.filter(
        pl.col(pred_col).is_not_null() & pl.col(stat_col).is_not_null()
    )

    results = []
    for player_id, group in df_clean.group_by(player_col):
        n = len(group)
        if n < min_events:
            continue

        y_true = group[stat_col].to_numpy().astype(float)
        y_pred = group[pred_col].to_numpy().astype(float)
        outcomes = (y_true > threshold).astype(float)

        if outcomes.sum() == 0 or outcomes.sum() == n:
            # No variation in outcome — Brier score uninformative
            continue

        # Model probability: Gaussian P(X > threshold)
        if std_col and std_col in group.columns:
            y_std = group[std_col].to_numpy().astype(float)
            y_std = np.maximum(y_std, 1e-3)
        else:
            # Use MAE as proxy std
            y_std = np.full_like(y_pred, float(np.abs(y_true - y_pred).mean()))

        model_probs = np.array([
            float(scipy_stats.norm.sf(threshold, loc=mu, scale=sig))
            for mu, sig in zip(y_pred, y_std)
        ])
        model_probs = np.clip(model_probs, 1e-9, 1 - 1e-9)

        m_brier = _brier_score(model_probs, outcomes)
        m_log = _log_loss(model_probs, outcomes)

        # Market accuracy if available
        mkt_brier, mkt_log, mkt_avg = None, None, None
        model_better = None
        brier_diff = None

        if market_price_col and market_price_col in group.columns:
            mkt_probs = group[market_price_col].to_numpy().astype(float)
            mkt_probs = np.clip(mkt_probs, 1e-9, 1 - 1e-9)
            mkt_brier = round(_brier_score(mkt_probs, outcomes), 5)
            mkt_log = round(_log_loss(mkt_probs, outcomes), 5)
            mkt_avg = round(float(mkt_probs.mean()), 4)
            model_better = m_brier < mkt_brier
            brier_diff = round(mkt_brier - m_brier, 5)

        player_name = str(player_id[0]) if isinstance(player_id, tuple) else str(player_id)
        results.append(
            AccuracyRow(
                player_id=player_name,
                stat_col=stat_col,
                threshold=threshold,
                n_events=n,
                model_brier=round(m_brier, 5),
                model_log_loss=round(m_log, 5),
                model_avg_prob=round(float(model_probs.mean()), 4),
                market_brier=mkt_brier,
                market_log_loss=mkt_log,
                market_avg_price=mkt_avg,
                model_better=model_better,
                brier_diff=brier_diff,
                note="Gaussian P(X > threshold) from walk-forward predictions. No look-ahead.",
            )
        )

    results.sort(key=lambda r: r.model_brier)
    return results


def aggregate_accuracy_comparison(rows: list[AccuracyRow]) -> dict:
    """Aggregate accuracy comparison across all player-stat-threshold rows.

    Args:
        rows: List of AccuracyRow from compare_model_vs_market.

    Returns:
        Dict with aggregate Brier scores, win rate vs market, counts.
    """
    if not rows:
        return {}

    model_briers = np.array([r.model_brier for r in rows])
    has_market = [r for r in rows if r.market_brier is not None]

    out: dict = {
        "n_rows": len(rows),
        "avg_model_brier": round(float(model_briers.mean()), 5),
        "median_model_brier": round(float(np.median(model_briers)), 5),
        "best_model_brier": round(float(model_briers.min()), 5),
        "worst_model_brier": round(float(model_briers.max()), 5),
    }

    if has_market:
        mkt_briers = np.array([r.market_brier for r in has_market])
        wins = sum(1 for r in has_market if r.model_better)
        out["n_with_market"] = len(has_market)
        out["avg_market_brier"] = round(float(mkt_briers.mean()), 5)
        out["model_win_rate"] = round(wins / len(has_market), 4)
        out["avg_brier_diff"] = round(float(np.mean([r.brier_diff for r in has_market if r.brier_diff is not None])), 5)
        out["note"] = (
            "Statistical comparison only. No guarantee of profitability. "
            "Market price used is research-cached, not executable."
        )

    return out
