"""LightGBM forecasting pipeline with walk-forward evaluation.

Trains a LightGBM model on temporal features and compares it against
all baseline models. Reports real out-of-sample metrics.

Usage:
    uv run python scripts/run_lgbm_pipeline.py --position WR --seasons 2016 2017 ... 2023
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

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
from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
from nfl_intelligence.forecasting import (
    ExponentiallyWeightedBaseline,
    HistoricalMeanBaseline,
    RollingMeanBaseline,
)
from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster
from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer

app = typer.Typer(help="LightGBM NFL prediction pipeline")


def _load_and_build_features(
    seasons: list[int], position: str, data_root: Path
) -> tuple[pl.DataFrame, list[str]]:
    """Load weekly stats and build temporal feature matrix.

    Args:
        seasons (list[int]): NFL seasons to load.
        position (str): Position to filter ('QB', 'RB', 'WR', 'TE').
        data_root (Path): Root directory for cached data.

    Returns:
        Tuple of (feature_df, feature_col_names).
    """
    ingester = NflverseIngester(data_root=data_root)
    standardizer = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(seasons)
    std = standardizer.standardize_weekly_stats(raw)

    if position != "all":
        std = std.filter(pl.col("position") == position)
        logger.info("Filtered to {}: {} rows", position, len(std))

    engine = TemporalFeatureEngine(std)
    df = engine.build_training_dataset()

    # Build feature column list
    feature_cols = [
        c for c in df.columns
        if any(suffix in c for suffix in ["_L1_mean", "_L3_mean", "_L5_mean", "_season_mean",
                                           "_ewm_recent_mean", "_ewm_moderate_mean", "_std_mean"])
        and not c.startswith("_")
    ]
    logger.info("Feature matrix: {} rows × {} feature columns", len(df), len(feature_cols))
    return df, feature_cols


def _run_lgbm_vs_baselines(
    df: pl.DataFrame,
    feature_cols: list[str],
    seasons: list[int],
    target_col: str,
    position: str,
    min_train_seasons: int = 3,
) -> dict[str, dict]:
    """Run LightGBM and baseline models with walk-forward evaluation.

    Args:
        df (pl.DataFrame): Feature DataFrame with season/week columns.
        feature_cols (list[str]): Feature columns to use.
        seasons (list[int]): All seasons present in df.
        target_col (str): Column to predict.
        position (str): Position label for logging.
        min_train_seasons (int): Minimum seasons for training set.

    Returns:
        Dict mapping model_name -> aggregate metrics.
    """
    all_seasons = sorted(df["season"].unique().to_list())
    splits = generate_walk_forward_splits(all_seasons, min_train_seasons=min_train_seasons)
    logger.info("Generated {} splits for {} seasons", len(splits), len(all_seasons))

    backtester = WalkForwardBacktester(df, target_col=target_col)

    # Find column indices for feature-based baselines
    col_index = {col: i for i, col in enumerate(feature_cols)}
    l1_col = f"{target_col}_L1_mean"
    l3_col = f"{target_col}_L3_mean"
    ewm_col = f"{target_col}_ewm_recent_mean"

    models = {
        "historical_mean": HistoricalMeanBaseline(),
        "rolling_3game": RollingMeanBaseline(rolling_col_idx=col_index.get(l3_col, 0)),
        "ewm_recent": ExponentiallyWeightedBaseline(ewm_col_idx=col_index.get(ewm_col, 0)),
        "lightgbm": LightGBMForecaster(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=10,
            random_state=42,
            fit_quantile_models=False,  # skip quantiles for speed in comparison
        ),
    }

    all_results: dict[str, dict] = {}
    for name, model in models.items():
        logger.info("Backtesting: {}", name)
        result = backtester.evaluate(
            model=model,
            splits=splits,
            feature_cols=feature_cols,
            model_name=name,
            top_ns=[5, 10, 12, 24],
        )
        all_results[name] = result.aggregate_metrics
        logger.info("{}: MAE={:.3f} RMSE={:.3f} Spearman={:.3f}",
                    name,
                    result.aggregate_metrics.get("mae", float("nan")),
                    result.aggregate_metrics.get("rmse", float("nan")),
                    result.aggregate_metrics.get("spearman_rho", float("nan")))

    return all_results


def _print_comparison(results: dict[str, dict], position: str) -> None:
    """Print formatted model comparison table.

    Args:
        results (dict[str, dict]): Model name -> metric dict.
        position (str): Position label for the header.
    """
    metrics = ["mae", "rmse", "mbe", "spearman_rho", "top12_accuracy", "pairwise_accuracy"]
    print(f"\n{'='*72}\nLightGBM vs Baselines — Position: {position}\n{'='*72}")
    print(f"{'Model':<20}" + "".join(f"{m:>12}" for m in metrics))
    print("-" * (20 + 12 * len(metrics)))
    for model_name, m in results.items():
        row = f"{model_name:<20}"
        for metric in metrics:
            val = m.get(metric, float("nan"))
            row += f"{val:>12.4f}"
        print(row)
    print("=" * 72)


@app.command()
def run(
    seasons: list[int] = typer.Option([2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023], "--seasons"),
    position: str = typer.Option("WR", "--position"),
    data_root: Path = typer.Option(Path("./data"), "--data-root"),
    output_csv: Path | None = typer.Option(None, "--output-csv"),
    min_train: int = typer.Option(3, "--min-train", help="Minimum training seasons"),
) -> None:
    """Train LightGBM and compare against baselines with walk-forward evaluation."""
    target_col = "fantasy_points_hppr"
    df, feature_cols = _load_and_build_features(list(seasons), position, data_root)

    if len(df) < 50:
        logger.error("Too few rows after filtering. Exiting.")
        raise typer.Exit(1)

    results = _run_lgbm_vs_baselines(
        df, feature_cols, list(seasons), target_col, position, min_train_seasons=min_train
    )
    _print_comparison(results, position)

    if output_csv:
        rows = [{"model": n, "position": position, **m} for n, m in results.items()]
        pl.DataFrame(rows).write_csv(output_csv)
        logger.info("Saved to {}", output_csv)

    logger.info("LightGBM pipeline complete.")


if __name__ == "__main__":
    app()
