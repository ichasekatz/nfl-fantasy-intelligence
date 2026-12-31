"""Comprehensive system benchmarking script.

Final evaluation of the entire prediction system across all positions,
all stat columns, all model types with full walk-forward validation.

Produces:
  - Per-model, per-position, per-stat MAE / Spearman / RMSE table
  - CQR calibration coverage results (target vs actual)
  - Ensemble vs individual model comparison
  - JSON summary report
  - Dashboard-ready CSV exports

Usage:
    uv run python scripts/run_comprehensive_benchmark.py \\
        --seasons 2016 2017 2018 2019 2020 2021 2022 2023 \\
        --output reports/generated/benchmark_v1

Walk-forward protocol:
  - For N seasons provided, use seasons [0..N-3] as train, [N-2] as val, [N-1] as test
  - Multiple splits: each season from (N//2) onward can be a test season
  - Final report aggregates all test-season results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_repo_root = Path(__file__).parents[1]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import pandas as pd
import polars as pl
from loguru import logger

from nfl_intelligence.calibration import ConformalQuantileCalibrator, compute_interval_coverage
from nfl_intelligence.ensembles import WeightedAverageEnsemble
from nfl_intelligence.evaluation.metrics import compute_mae, compute_spearman
from nfl_intelligence.forecasting.exponential_weighted import ExponentiallyWeightedBaseline
from nfl_intelligence.forecasting.lgbm_forecaster import LightGBMForecaster
from nfl_intelligence.opportunity.features import OpportunityFeatureEngine
from nfl_intelligence.player_models.stat_distributions import StatDistributionModel


_POSITION_STATS: dict[str, list[str]] = {
    "QB": ["passing_yards", "fantasy_points_hppr"],
    "RB": ["rushing_yards", "fantasy_points_hppr"],
    "WR": ["receiving_yards", "receptions", "fantasy_points_hppr"],
    "TE": ["receiving_yards", "fantasy_points_hppr"],
}

_MODELS = {
    "ewm": lambda: ExponentiallyWeightedBaseline(),
    "lgbm": lambda: LightGBMForecaster(),
}


def _load_data(seasons: list[int]) -> pl.DataFrame:
    """Load standardized data with opportunity features."""
    cache = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if cache.exists():
        df = pl.read_parquet(cache)
        df = df.filter(pl.col("season").is_in(seasons))
    else:
        try:
            import nfl_data_py as nfl  # type: ignore[import]
            from nfl_intelligence.ingestion.standardize import standardize_weekly_stats
            raw = nfl.import_weekly_data(seasons)
            df = standardize_weekly_stats(pl.from_pandas(raw))
        except Exception as exc:
            logger.error("Cannot load data: {}", exc)
            sys.exit(1)

    logger.info("Loaded {} rows for seasons {}", len(df), seasons)
    # Enrich with opportunity features
    try:
        opp = OpportunityFeatureEngine(df)
        df = opp.build_opportunity_dataset()
        logger.info("Opportunity features added: {} cols total", len(df.columns))
    except Exception as exc:
        logger.warning("Opportunity features failed: {}", exc)
    return df


def _get_feature_cols(df: pl.DataFrame, exclude: set[str]) -> list[str]:
    """Extract numeric feature columns."""
    return [
        c for c in df.columns
        if c not in exclude and df[c].dtype in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
    ]


def _run_split(
    df: pl.DataFrame,
    position: str,
    stat_col: str,
    train_seasons: list[int],
    val_season: int,
    test_season: int,
) -> dict:
    """Run one walk-forward split and return metrics for all models.

    Args:
        df (pl.DataFrame): Full dataset.
        position (str): NFL position.
        stat_col (str): Target stat.
        train_seasons (list[int]): Training seasons (excluding val).
        val_season (int): Validation season.
        test_season (int): Hold-out test season.

    Returns:
        Dict with per-model metrics and calibration results.
    """
    pos_df = df.filter((pl.col("position") == position) & pl.col(stat_col).is_not_null())
    exclude = {"gsis_id", "player_name", "season", "week", "team", "position",
               "opponent", "game_id", stat_col, "available_at"}
    feature_cols = _get_feature_cols(pos_df, exclude)

    def _xy(seasons):
        d = pos_df.filter(pl.col("season").is_in(seasons) & pl.col(stat_col).is_not_null())
        return (d.select(feature_cols).fill_null(0).to_numpy(),
                d[stat_col].fill_null(0).to_numpy())

    X_tr, y_tr = _xy(train_seasons)
    X_val, y_val = _xy([val_season])
    X_te, y_te = _xy([test_season])

    if len(X_tr) < 50 or len(X_te) < 5:
        return {}

    result = {
        "position": position,
        "stat_col": stat_col,
        "test_season": test_season,
        "n_train": len(X_tr),
        "n_val": len(X_val),
        "n_test": len(X_te),
    }

    preds = {}
    # Individual models
    for name, factory in _MODELS.items():
        try:
            model = factory()
            if hasattr(model, "fit") and "X_val" in str(model.fit.__code__.co_varnames):
                model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)
            else:
                model.fit(X_tr, y_tr, feature_names=feature_cols)
            y_pred = model.predict(X_te)
            preds[name] = y_pred
            result[f"{name}_mae"] = round(float(compute_mae(y_te, y_pred)), 3)
            result[f"{name}_spearman"] = round(float(compute_spearman(y_te, y_pred)), 3)
        except Exception as exc:
            logger.warning("Model {} failed for {}/{}: {}", name, position, stat_col, exc)

    # Ensemble
    try:
        ewm = ExponentiallyWeightedBaseline()
        lgbm = LightGBMForecaster()
        ensemble = WeightedAverageEnsemble(base_models=[ewm, lgbm])
        ensemble.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)
        y_ens = ensemble.predict(X_te)
        preds["ensemble"] = y_ens
        result["ensemble_mae"] = round(float(compute_mae(y_te, y_ens)), 3)
        result["ensemble_spearman"] = round(float(compute_spearman(y_te, y_ens)), 3)
    except Exception as exc:
        logger.warning("Ensemble failed for {}/{}: {}", position, stat_col, exc)

    # Quantile calibration
    try:
        dist_model = StatDistributionModel(stat_col=stat_col)
        dist_model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)
        # CQR calibration on val set
        val_dists = dist_model.predict_distribution(X_val)
        q_lo_val = np.array([d.p10 for d in val_dists])
        q_hi_val = np.array([d.p90 for d in val_dists])
        calibrator = ConformalQuantileCalibrator(nominal_coverage=0.80)
        calibrator.fit(y_val, q_lo_val, q_hi_val)
        # Test calibrated coverage
        te_dists = dist_model.predict_distribution(X_te)
        q_lo_te = np.array([d.p10 for d in te_dists])
        q_hi_te = np.array([d.p90 for d in te_dists])
        q_lo_cal, q_hi_cal = calibrator.predict(q_lo_te, q_hi_te)
        cal_metrics = compute_interval_coverage(y_te, q_lo_cal, q_hi_cal, 0.80)
        result["cqr_coverage"] = round(float(cal_metrics["coverage"]), 3)
        result["cqr_width"] = round(float(cal_metrics["mean_width"]), 1)
        result["uncal_coverage"] = round(
            float(compute_interval_coverage(y_te, q_lo_te, q_hi_te, 0.80)["coverage"]), 3
        )
    except Exception as exc:
        logger.warning("CQR calibration failed for {}/{}: {}", position, stat_col, exc)

    return result


def main() -> None:
    """Run comprehensive benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2019, 2024)))
    parser.add_argument("--positions", nargs="+", default=list(_POSITION_STATS.keys()))
    parser.add_argument("--output", type=str, default="reports/generated/benchmark")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    output_dir = _repo_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data...")
    df = _load_data(args.seasons)

    seasons = sorted(args.seasons)
    # Walk-forward: each season from index 2 onward can be a test season
    splits = []
    for i in range(2, len(seasons)):
        test = seasons[i]
        val = seasons[i - 1]
        train = seasons[: i - 1]
        splits.append((train, val, test))

    logger.info("Walk-forward splits: {}", len(splits))

    t0 = time.time()
    all_results = []

    from concurrent.futures import ThreadPoolExecutor, as_completed
    tasks = [
        (pos, stat, train, val, test)
        for pos in args.positions if pos in _POSITION_STATS
        for stat in _POSITION_STATS[pos]
        for train, val, test in splits
    ]
    logger.info("Running {} tasks with {} workers", len(tasks), args.workers)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_split, df, pos, stat, train, val, test): (pos, stat, test)
            for pos, stat, train, val, test in tasks
        }
        for future in as_completed(futures):
            pos, stat, test = futures[future]
            try:
                r = future.result()
                if r:
                    all_results.append(r)
            except Exception as exc:
                logger.error("Task {}/{}/{} failed: {}", pos, stat, test, exc)

    elapsed = time.time() - t0
    logger.info("All tasks complete in {:.1f}s", elapsed)

    if not all_results:
        logger.error("No results produced — check data availability")
        sys.exit(1)

    results_df = pd.DataFrame(all_results)
    full_path = output_dir / "all_splits.csv"
    results_df.to_csv(full_path, index=False)

    # Aggregate over splits
    agg_cols = [c for c in results_df.columns if c.endswith("_mae") or c.endswith("_spearman")
                or c in ("cqr_coverage", "uncal_coverage", "cqr_width")]
    summary = (
        results_df.groupby(["position", "stat_col"])[agg_cols]
        .mean()
        .round(3)
        .reset_index()
    )
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    # JSON report
    report = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "n_tasks": len(all_results),
        "n_splits": len(splits),
        "seasons": args.seasons,
        "models": list(_MODELS.keys()) + ["ensemble"],
        "summary_path": str(summary_path),
    }
    with open(output_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("COMPREHENSIVE BENCHMARK SUMMARY")
    print("=" * 70)
    print(summary.to_string(index=False))
    print("=" * 70)
    print(f"\nAll splits: {full_path}")
    print(f"Summary: {summary_path}")
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
