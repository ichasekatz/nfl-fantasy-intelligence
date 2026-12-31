"""Multi-stat prediction pipeline.

Runs full prediction pipeline across all positions (QB, RB, WR, TE) and
all primary stat columns in parallel. Produces:
  - Per-position MAE/Spearman summary CSV
  - Full distribution predictions (p10/p50/p90 + threshold probs)
  - Predictability lab rankings CSV

Usage:
    uv run python scripts/run_multi_stat_pipeline.py \\
        --seasons 2019 2020 2021 2022 2023 \\
        --output reports/generated/multi_stat

Parallelism: runs up to 4 position-stat workers concurrently.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_repo_root = Path(__file__).parents[1]
sys.path.insert(0, str(_repo_root / "src"))

import pandas as pd
import polars as pl
from loguru import logger

from nfl_intelligence.calibration import ConformalQuantileCalibrator
from nfl_intelligence.ensembles import WeightedAverageEnsemble
from nfl_intelligence.evaluation.metrics import compute_mae, compute_spearman
from nfl_intelligence.forecasting.exponential_weighted import ExponentiallyWeightedBaseline
from nfl_intelligence.forecasting.lgbm_forecaster import LightGBMForecaster
from nfl_intelligence.ingestion.standardize import standardize_weekly_stats
from nfl_intelligence.opportunity.features import OpportunityFeatureEngine
from nfl_intelligence.player_models.stat_distributions import StatDistributionModel
from nfl_intelligence.player_models.predictability import PredictabilityLab

_POSITION_STATS: dict[str, list[str]] = {
    "QB": ["passing_yards", "passing_tds", "completions", "fantasy_points_hppr"],
    "RB": ["rushing_yards", "fantasy_points_hppr"],
    "WR": ["receiving_yards", "receptions", "fantasy_points_hppr"],
    "TE": ["receiving_yards", "receptions", "fantasy_points_hppr"],
}

_MIN_SNAP_THRESHOLD = 10  # min snaps/carry/target share to include player-week


def _load_standardized_stats(seasons: list[int]) -> pl.DataFrame:
    """Load cached standardized stats for given seasons.

    Args:
        seasons (list[int]): NFL seasons to load.

    Returns:
        Standardized polars DataFrame.
    """
    cache_path = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if cache_path.exists():
        df = pl.read_parquet(cache_path)
        return df.filter(pl.col("season").is_in(seasons))

    # Fallback: load raw from nflverse
    logger.info("No cache found — loading raw data for seasons {}", seasons)
    try:
        import nfl_data_py as nfl  # type: ignore[import]
        raw = nfl.import_weekly_data(seasons)
        return standardize_weekly_stats(pl.from_pandas(raw))
    except Exception as exc:
        logger.error("Failed to load data: {}", exc)
        sys.exit(1)


def _build_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add opportunity features to player-week data."""
    opp_engine = OpportunityFeatureEngine(df)
    return opp_engine.build_opportunity_dataset()


def _run_one_position_stat(
    df_full: pl.DataFrame,
    position: str,
    stat_col: str,
    seasons: list[int],
    output_dir: Path,
) -> dict:
    """Walk-forward train/eval for one (position, stat_col) pair.

    Args:
        df_full (pl.DataFrame): Full feature dataset.
        position (str): NFL position.
        stat_col (str): Target stat column.
        seasons (list[int]): All seasons (last is test).
        output_dir (Path): Directory for outputs.

    Returns:
        Dict with mae, spearman, position, stat_col.
    """
    task = f"{position}/{stat_col}"
    logger.info("Starting task: {}", task)

    pos_df = df_full.filter(
        (pl.col("position") == position) & pl.col(stat_col).is_not_null()
    )
    if len(pos_df) < 100:
        logger.warning("Insufficient data for {} — skipping", task)
        return {"position": position, "stat_col": stat_col, "mae": None, "spearman": None}

    # Walk-forward splits: all but last season for train, last for test
    test_season = max(seasons)
    train_seasons = [s for s in seasons if s < test_season]
    val_season = max(train_seasons) if len(train_seasons) > 1 else train_seasons[0]

    train_df = pos_df.filter(
        pl.col("season").is_in([s for s in train_seasons if s != val_season])
    )
    val_df = pos_df.filter(pl.col("season") == val_season)
    test_df = pos_df.filter(pl.col("season") == test_season)

    if len(train_df) < 50 or len(test_df) < 10:
        logger.warning("Skipping {} — not enough train/test rows", task)
        return {"position": position, "stat_col": stat_col, "mae": None, "spearman": None}

    # Feature columns
    exclude = {"gsis_id", "player_name", "season", "week", "team", "position",
               "opponent", "game_id", stat_col, "available_at"}
    feature_cols = [c for c in train_df.columns
                    if c not in exclude and train_df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)]

    def _arrays(frame: pl.DataFrame):
        X = frame.select(feature_cols).fill_null(0).to_numpy()
        y = frame[stat_col].fill_null(0).to_numpy()
        return X, y

    X_tr, y_tr = _arrays(train_df)
    X_val, y_val = _arrays(val_df)
    X_te, y_te = _arrays(test_df)

    # Train ensemble
    ewm = ExponentiallyWeightedBaseline()
    lgbm = LightGBMForecaster()
    ensemble = WeightedAverageEnsemble(base_models=[ewm, lgbm])
    ensemble.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)

    y_pred = ensemble.predict(X_te)
    mae = compute_mae(y_te, y_pred)
    spearman = compute_spearman(y_te, y_pred)

    # StatDistributionModel for full distributions
    dist_model = StatDistributionModel(stat_col=stat_col)
    dist_model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)
    dists = dist_model.predict_distribution(X_te)

    # Save distribution predictions
    pred_rows = []
    for i, (d, row) in enumerate(zip(dists, test_df.iter_rows(named=True))):
        pred_rows.append({
            "gsis_id": row.get("gsis_id"),
            "player_name": row.get("player_name"),
            "season": row.get("season"),
            "week": row.get("week"),
            "stat_col": stat_col,
            "actual": float(y_te[i]),
            "pred_mean": d.mean,
            "pred_p10": d.p10,
            "pred_p50": d.median,
            "pred_p90": d.p90,
        })

    pred_df = pd.DataFrame(pred_rows)
    pred_path = output_dir / f"{position}_{stat_col}_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    logger.info("Task {} done: MAE={:.2f}, Spearman={:.3f}", task, mae, spearman)
    return {
        "position": position,
        "stat_col": stat_col,
        "mae": mae,
        "spearman": spearman,
        "n_test": len(test_df),
    }


def main() -> None:
    """Run multi-stat pipeline."""
    parser = argparse.ArgumentParser(description="Multi-stat prediction pipeline")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2019, 2024)))
    parser.add_argument("--positions", nargs="+", default=list(_POSITION_STATS.keys()))
    parser.add_argument("--output", type=str, default="reports/generated/multi_stat")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    output_dir = _repo_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data for seasons: {}", args.seasons)
    df_raw = _load_standardized_stats(args.seasons)
    df_features = _build_features(df_raw)

    logger.info("Data shape: {} rows × {} cols", len(df_features), len(df_features.columns))

    # Build task list
    tasks = [
        (position, stat_col)
        for position in args.positions
        if position in _POSITION_STATS
        for stat_col in _POSITION_STATS[position]
        if stat_col in df_features.columns
    ]
    logger.info("Running {} position-stat tasks with {} workers", len(tasks), args.workers)

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_one_position_stat, df_features, pos, stat, args.seasons, output_dir): (pos, stat)
            for pos, stat in tasks
        }
        for future in as_completed(futures):
            pos, stat = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                logger.error("Task {}/{} failed: {}", pos, stat, exc)
                results.append({"position": pos, "stat_col": stat, "mae": None, "spearman": None})

    elapsed = time.time() - t0
    logger.info("All tasks complete in {:.1f}s", elapsed)

    # Summary report
    summary_df = pd.DataFrame(results).sort_values(["position", "stat_col"])
    summary_path = output_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Summary saved to {}", summary_path)

    # Print table
    print("\n" + "=" * 60)
    print("MULTI-STAT PIPELINE SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
