"""End-to-end baseline forecasting pipeline.

Downloads data from nflverse, computes temporal features, trains baseline
models with walk-forward backtesting, and reports real out-of-sample metrics.

Usage:
    uv run python scripts/run_baseline_pipeline.py --seasons 2018 2019 2020 2021 2022 2023 --position WR
    uv run python scripts/run_baseline_pipeline.py --seasons 2020 2021 2022 2023 --position all
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

# Add src to Python path so nfl_intelligence is importable without installing
_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import polars as pl
from loguru import logger

from nfl_intelligence.evaluation import (
    WalkForwardBacktester,
    compute_all_metrics,
    generate_walk_forward_splits,
)
from nfl_intelligence.evaluation.metrics import spearman_rank_correlation
from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
from nfl_intelligence.forecasting import (
    ExponentiallyWeightedBaseline,
    HistoricalMeanBaseline,
    LastGameBaseline,
    RollingMeanBaseline,
)
from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer

app = typer.Typer(help="NFL Fantasy Intelligence baseline pipeline")

# Positions mapped to their primary fantasy scoring stat for ranking context
_position_targets: dict[str, str] = {
    "QB": "fantasy_points_hppr",
    "RB": "fantasy_points_hppr",
    "WR": "fantasy_points_hppr",
    "TE": "fantasy_points_hppr",
}


def _load_weekly_stats(
    seasons: list[int], data_root: Path
) -> pl.DataFrame:
    """Download and standardize weekly player stats for given seasons.

    Args:
        seasons (list[int]): NFL seasons to load.
        data_root (Path): Root directory for cached raw data.

    Returns:
        Standardized polars DataFrame of weekly player stats.
    """
    ingester = NflverseIngester(data_root=data_root)
    standardizer = NflverseStandardizer()

    logger.info("Fetching weekly stats for seasons: {}", seasons)
    raw = ingester.fetch_weekly_stats(seasons)
    std = standardizer.standardize_weekly_stats(raw)
    logger.info("Loaded {} player-week rows", len(std))
    return std


def _build_features(weekly: pl.DataFrame, position: str | None) -> pl.DataFrame:
    """Compute temporal rolling and EWM features for model training.

    Args:
        weekly (pl.DataFrame): Standardized weekly stats.
        position (str | None): Filter to this position, or None for all.

    Returns:
        Wide feature DataFrame ready for training.
    """
    if position and position != "all":
        weekly = weekly.filter(pl.col("position") == position)
        logger.info("Filtered to {}: {} rows", position, len(weekly))

    engine = TemporalFeatureEngine(weekly_stats=weekly)
    return engine.build_training_dataset()


def _run_baselines(
    df: pl.DataFrame,
    seasons: list[int],
    target_col: str,
    position: str,
) -> dict[str, dict]:
    """Run all baseline models with walk-forward backtesting.

    Args:
        df (pl.DataFrame): Feature DataFrame with season/week columns.
        seasons (list[int]): All seasons present in df.
        target_col (str): Column to predict.
        position (str): Position label for logging.

    Returns:
        Dict mapping model_name -> aggregate metric dict.
    """
    # Build feature column list — all computed rolling/ewm features
    feature_cols = [
        c for c in df.columns
        if any(suffix in c for suffix in ["_L1_", "_L3_", "_L5_", "_season_", "_ewm_", "_std_"])
        and "fantasy_points" in c
    ]

    if not feature_cols:
        # Fallback: use the L3 mean if available
        fallback = f"{target_col}_L3_mean"
        if fallback in df.columns:
            feature_cols = [fallback]
        else:
            logger.warning("No rolling features found; using all numeric columns as features")
            feature_cols = [c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)]

    logger.info("Using {} features for backtesting", len(feature_cols))

    splits = generate_walk_forward_splits(seasons, min_train_seasons=2)
    backtester = WalkForwardBacktester(df, target_col=target_col)

    # Find column indices for feature-based baselines
    col_index = {col: i for i, col in enumerate(feature_cols)}
    l1_col = f"{target_col}_L1_mean"
    l3_col = f"{target_col}_L3_mean"
    ewm_col = f"{target_col}_ewm_recent_mean"

    models = {
        "historical_mean": HistoricalMeanBaseline(),
        "last_game": LastGameBaseline(
            last_game_col_idx=col_index.get(l1_col, 0)
        ),
        "rolling_3game": RollingMeanBaseline(
            rolling_col_idx=col_index.get(l3_col, 0)
        ),
        "ewm_recent": ExponentiallyWeightedBaseline(
            ewm_col_idx=col_index.get(ewm_col, 0)
        ),
    }

    all_results: dict[str, dict] = {}
    for name, model in models.items():
        logger.info("Backtesting model: {}", name)
        result = backtester.evaluate(
            model=model,
            splits=splits,
            feature_cols=feature_cols,
            model_name=name,
            position=None,  # already filtered upstream
            top_ns=[5, 10, 12, 24],
        )
        all_results[name] = result.aggregate_metrics
        logger.info(result.summarize())

    return all_results


def _print_comparison_table(results: dict[str, dict], position: str) -> None:
    """Print a formatted comparison table of all model metrics.

    Args:
        results (dict[str, dict]): Model name -> metric dict.
        position (str): Position label for the header.
    """
    metrics_to_show = ["mae", "rmse", "mbe", "spearman_rho", "top12_accuracy", "pairwise_accuracy"]
    header = f"\n{'='*70}\nBaseline Model Comparison — Position: {position}\n{'='*70}"
    print(header)

    col_width = 20
    header_row = f"{'Model':<{col_width}}" + "".join(f"{m:>12}" for m in metrics_to_show)
    print(header_row)
    print("-" * (col_width + 12 * len(metrics_to_show)))

    for model_name, metrics in results.items():
        row = f"{model_name:<{col_width}}"
        for metric in metrics_to_show:
            val = metrics.get(metric, float("nan"))
            row += f"{val:>12.4f}"
        print(row)
    print("=" * 70)


@app.command()
def run(
    seasons: list[int] = typer.Option(
        [2020, 2021, 2022, 2023],
        "--seasons",
        help="NFL seasons to include",
    ),
    position: str = typer.Option(
        "WR",
        "--position",
        help="Position to evaluate (QB/RB/WR/TE/all)",
    ),
    data_root: Path = typer.Option(
        Path("./data"),
        "--data-root",
        help="Root directory for cached data",
    ),
    output_csv: Path | None = typer.Option(
        None,
        "--output-csv",
        help="Save results to CSV",
    ),
) -> None:
    """Run baseline forecasting pipeline with walk-forward evaluation.

    Downloads nflverse data, builds temporal features, trains baseline
    models, and reports real out-of-sample metrics for the specified
    position and seasons.
    """
    logger.info("Starting baseline pipeline: seasons={}, position={}", seasons, position)
    target_col = "fantasy_points_hppr"  # computed as avg of std and ppr in standardizer

    # 1. Load data
    weekly = _load_weekly_stats(list(seasons), data_root)

    # 2. Build features
    pos = position if position != "all" else None
    df = _build_features(weekly, pos)

    if len(df) < 50:
        logger.error(
            "Too few rows ({}) after filtering/feature building; "
            "try more seasons or a different position.",
            len(df),
        )
        raise typer.Exit(1)

    # 3. Run baselines with walk-forward backtesting
    all_seasons = sorted(df["season"].unique().to_list())
    results = _run_baselines(df, all_seasons, target_col, position)

    # 4. Print comparison table
    _print_comparison_table(results, position)

    # 5. Optionally save to CSV
    if output_csv:
        rows = []
        for model_name, metrics in results.items():
            row = {"model": model_name, "position": position}
            row.update(metrics)
            rows.append(row)
        pl.DataFrame(rows).write_csv(output_csv)
        logger.info("Saved results to {}", output_csv)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    app()
