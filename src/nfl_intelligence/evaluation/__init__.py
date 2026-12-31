"""Evaluation module: walk-forward backtesting and metrics."""

from __future__ import annotations

from nfl_intelligence.evaluation.backtesting import (
    BacktestResult,
    WalkForwardBacktester,
    WalkForwardSplit,
    generate_walk_forward_splits,
)
from nfl_intelligence.evaluation.metrics import (
    compute_all_metrics,
    mean_absolute_error,
    pairwise_ranking_accuracy,
    root_mean_squared_error,
    spearman_rank_correlation,
    top_n_accuracy,
)

__all__ = [
    "WalkForwardSplit",
    "WalkForwardBacktester",
    "BacktestResult",
    "generate_walk_forward_splits",
    "compute_all_metrics",
    "mean_absolute_error",
    "root_mean_squared_error",
    "spearman_rank_correlation",
    "top_n_accuracy",
    "pairwise_ranking_accuracy",
]
