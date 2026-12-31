"""Quantile prediction pipeline: p10/p90 intervals with calibration evaluation.

Trains LightGBM quantile models for p10 and p90 and evaluates:
- Prediction interval coverage (should be ~80% for 80% intervals)
- Mean interval width (sharpness)
- Winkler score (rewards narrow intervals that contain the actual value)

Usage:
    uv run python scripts/run_quantile_pipeline.py --position WR
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import polars as pl
from loguru import logger

from nfl_intelligence.calibration import compute_interval_coverage
from nfl_intelligence.evaluation import WalkForwardBacktester, generate_walk_forward_splits
from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster
from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
from nfl_intelligence.matchups.opponent_features import compute_points_allowed_rolling, join_opponent_features

app = typer.Typer(help="Quantile prediction pipeline with calibration evaluation")


def _build_all_features(
    std: pl.DataFrame, position: str
) -> tuple[pl.DataFrame, list[str]]:
    """Build temporal + opponent features for quantile evaluation.

    Args:
        std (pl.DataFrame): Standardized weekly stats.
        position (str): QB/RB/WR/TE.

    Returns:
        Tuple of (feature_df, feature_col_names).
    """
    pos_stats = std.filter(pl.col("position") == position)
    engine = TemporalFeatureEngine(pos_stats)
    df = engine.build_training_dataset()
    if "opponent_team" in std.columns:
        opp_feats = compute_points_allowed_rolling(std, position, windows=[3, 5])
        if len(opp_feats) > 0:
            df = join_opponent_features(df, opp_feats)
    feature_cols = [
        c for c in df.columns
        if any(s in c for s in ["_L1_mean", "_L3_mean", "_L5_mean", "_ewm_recent_mean", "pts_allowed_to_"])
    ]
    return df, feature_cols


def _run_quantile_backtest(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    min_train: int,
) -> list[dict]:
    """Walk-forward quantile evaluation across all splits.

    Args:
        df (pl.DataFrame): Feature DataFrame.
        feature_cols (list[str]): Feature column names.
        target_col (str): Target column name.
        min_train (int): Minimum training seasons.

    Returns:
        List of per-split calibration metric dicts.
    """
    all_seasons = sorted(df["season"].unique().to_list())
    splits = generate_walk_forward_splits(all_seasons, min_train_seasons=min_train)
    if not splits:
        return []

    split_results = []
    for split in splits:
        train = df.filter(pl.col("season").is_in(split.train_seasons))
        val = df.filter(pl.col("season") == split.val_season)
        test = df.filter(pl.col("season") == split.test_season)
        if len(train) < 50 or len(test) == 0:
            continue

        X_train = train.select(feature_cols).fill_null(0.0).to_numpy()
        y_train = train[target_col].fill_null(0.0).to_numpy()
        X_val = val.select(feature_cols).fill_null(0.0).to_numpy() if len(val) > 0 else None
        y_val = val[target_col].fill_null(0.0).to_numpy() if len(val) > 0 else None
        X_test = test.select(feature_cols).fill_null(0.0).to_numpy()
        y_test = test[target_col].fill_null(0.0).to_numpy()

        model = LightGBMForecaster(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            fit_quantile_models=True,
        )
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val, feature_names=feature_cols)
        mean_pred, p10, p90 = model.predict_quantiles(X_test)

        calib = compute_interval_coverage(y_test, p10, p90, nominal_coverage=0.80)
        calib["test_season"] = float(split.test_season)
        calib["n_test"] = float(len(y_test))
        split_results.append(calib)
        logger.info(
            "Split {} | coverage={:.3f} width={:.2f} winkler={:.2f}",
            split.label,
            calib["coverage"],
            calib["mean_width"],
            calib["winkler_score"],
        )

    return split_results


@app.command()
def run(
    positions: list[str] = typer.Option(["WR", "QB", "RB", "TE"], "--positions"),
    seasons: list[int] = typer.Option(
        [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023], "--seasons"
    ),
    data_root: Path = typer.Option(Path("./data"), "--data-root"),
    output_csv: Path | None = typer.Option(None, "--output-csv"),
    min_train: int = typer.Option(3, "--min-train"),
) -> None:
    """Evaluate LightGBM quantile prediction interval calibration."""
    target_col = "fantasy_points_hppr"

    ingester = NflverseIngester(data_root=data_root)
    std_obj = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(list(seasons))
    std = std_obj.standardize_weekly_stats(raw)

    all_rows: list[dict] = []
    for position in positions:
        logger.info("Running quantile backtest for {}", position)
        df, feature_cols = _build_all_features(std, position)
        if len(df) < 100:
            continue
        split_results = _run_quantile_backtest(df, feature_cols, target_col, min_train)
        for r in split_results:
            all_rows.append({"position": position, **r})

    if not all_rows:
        logger.error("No results produced.")
        raise typer.Exit(1)

    # Print summary
    summary_df = pl.DataFrame(all_rows)
    print(f"\n{'='*60}\nQuantile Calibration (target: 80% coverage)\n{'='*60}")
    for pos in positions:
        pos_rows = summary_df.filter(pl.col("position") == pos)
        if len(pos_rows) == 0:
            continue
        print(f"\n{pos}:")
        print(f"  Coverage:  {pos_rows['coverage'].mean():.3f} (target=0.800)")
        print(f"  Width:     {pos_rows['mean_width'].mean():.2f} pts")
        print(f"  Winkler:   {pos_rows['winkler_score'].mean():.2f}")

    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.write_csv(str(output_csv))
        logger.info("Saved to {}", output_csv)


if __name__ == "__main__":
    app()
