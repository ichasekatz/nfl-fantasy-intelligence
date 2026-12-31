"""Evaluation module: walk-forward backtesting, metrics, model vs market."""

from __future__ import annotations

from nfl_intelligence.evaluation.model_vs_market import (
    ComparisonReport,
    ModelMarketRecord,
    brier_score,
    brier_skill_score,
    compare_model_vs_market,
    log_loss,
)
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
    "ComparisonReport",
    "ModelMarketRecord",
    "brier_score",
    "brier_skill_score",
    "compare_model_vs_market",
    "log_loss",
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
