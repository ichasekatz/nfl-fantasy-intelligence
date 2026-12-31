"""Full prediction pipeline: opportunity features + LightGBM + all positions.

Loads weekly stats, builds temporal + opportunity features, runs LightGBM
and EWM baseline with walk-forward evaluation for each position.
Positions are evaluated in parallel using ThreadPoolExecutor.

Usage:
    uv run python scripts/run_full_pipeline.py
    uv run python scripts/run_full_pipeline.py --positions QB RB WR TE
    uv run python scripts/run_full_pipeline.py --positions WR --seasons 2016 2017 ... 2023
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl
from loguru import logger

from nfl_intelligence.ensembles import WeightedAverageEnsemble
from nfl_intelligence.evaluation import WalkForwardBacktester, generate_walk_forward_splits
from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
from nfl_intelligence.forecasting import ExponentiallyWeightedBaseline, HistoricalMeanBaseline
from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster
from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer

app = typer.Typer(help="Full NFL prediction pipeline with opportunity features")

# Target column to predict for each position
_position_targets: dict[str, str] = {
    "QB": "fantasy_points_hppr",
    "RB": "fantasy_points_hppr",
    "WR": "fantasy_points_hppr",
    "TE": "fantasy_points_hppr",
}

# Top-N thresholds meaningful per position
_position_top_ns: dict[str, list[int]] = {
    "QB": [5, 10, 12],
    "RB": [10, 20, 24],
    "WR": [10, 20, 24, 30],
    "TE": [5, 10, 12],
}


def _build_features(
    weekly_stats: pl.DataFrame,
    position: str,
    include_opponent_features: bool = True,
    include_schedule_features: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    """Build feature matrix for one position, including opponent and schedule context.

    Args:
        weekly_stats (pl.DataFrame): Full standardized multi-season stats (all positions).
        position (str): One of QB/RB/WR/TE.
        include_opponent_features (bool): Whether to add defensive matchup features.
        include_schedule_features (bool): Whether to add rest/home/spread/weather features.

    Returns:
        Tuple of (training_df, feature_col_names).
    """
    from nfl_intelligence.matchups.opponent_features import compute_points_allowed_rolling, join_opponent_features
    from nfl_intelligence.schedule.features import ScheduleFeatureEngine

    pos_stats = weekly_stats.filter(pl.col("position") == position)
    logger.info("Position {}: {} player-weeks before feature build", position, len(pos_stats))

    engine = TemporalFeatureEngine(pos_stats)
    df = engine.build_training_dataset()

    # Join opponent defensive strength features
    if include_opponent_features and "opponent_team" in weekly_stats.columns:
        opp_feats = compute_points_allowed_rolling(weekly_stats, position, windows=[3, 5, 8])
        if len(opp_feats) > 0:
            df = join_opponent_features(df, opp_feats)
            logger.info("Joined opponent features for {}", position)

    # Join schedule context features (rest days, home/away, spread, weather)
    if include_schedule_features:
        try:
            sched_engine = ScheduleFeatureEngine()
            df = sched_engine.join_to_players(df, team_col="team")
        except Exception as exc:
            logger.warning("Schedule feature join failed ({}); skipping", exc)

    feature_cols = [
        c for c in df.columns
        if any(
            suffix in c
            for suffix in [
                "_L1_mean", "_L3_mean", "_L5_mean", "_season_mean",
                "_ewm_recent_mean", "_ewm_moderate_mean", "_std_mean",
                "pts_allowed_to_",
            ]
        )
        or c in ("is_home", "rest_days", "spread_line", "total_line", "temp", "wind")
    ]
    logger.info("Feature matrix: {} rows × {} features", len(df), len(feature_cols))
    return df, feature_cols


def _run_position(
    df: pl.DataFrame,
    feature_cols: list[str],
    position: str,
    min_train: int = 3,
) -> dict[str, dict]:
    """Walk-forward evaluation of EWM baseline and LightGBM for one position.

    Args:
        df (pl.DataFrame): Training dataset with feature columns.
        feature_cols (list[str]): Names of feature columns.
        position (str): QB/RB/WR/TE.
        min_train (int): Minimum number of training seasons.

    Returns:
        Dict mapping model_name -> aggregate metric dict.
    """
    target = _position_targets[position]
    top_ns = _position_top_ns.get(position, [10, 12, 24])
    all_seasons = sorted(df["season"].unique().to_list())
    splits = generate_walk_forward_splits(all_seasons, min_train_seasons=min_train)
    logger.info("Position {}: {} splits over seasons {}", position, len(splits), all_seasons)

    if not splits:
        logger.warning("No valid splits for {}. Need at least {} training seasons.", position, min_train + 2)
        return {}

    backtester = WalkForwardBacktester(df, target_col=target)
    col_index = {col: i for i, col in enumerate(feature_cols)}
    ewm_col = f"{target}_ewm_recent_mean"

    lgbm = LightGBMForecaster(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        random_state=42,
        fit_quantile_models=False,
    )
    ewm = ExponentiallyWeightedBaseline(ewm_col_idx=col_index.get(ewm_col, 0))

    models: dict[str, object] = {
        "historical_mean": HistoricalMeanBaseline(),
        "ewm_recent": ExponentiallyWeightedBaseline(ewm_col_idx=col_index.get(ewm_col, 0)),
        "lightgbm": LightGBMForecaster(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=10,
            random_state=42,
            fit_quantile_models=False,
        ),
        "ensemble_ewm_lgbm": WeightedAverageEnsemble(
            models=[
                ExponentiallyWeightedBaseline(ewm_col_idx=col_index.get(ewm_col, 0)),
                LightGBMForecaster(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=10,
                    random_state=42,
                    fit_quantile_models=False,
                ),
            ],
            optimize_weights=True,
        ),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        logger.info("[{}] backtesting {}", position, name)
        result = backtester.evaluate(
            model=model,
            splits=splits,
            feature_cols=feature_cols,
            model_name=f"{position}_{name}",
            top_ns=top_ns,
        )
        results[name] = result.aggregate_metrics
        logger.info(
            "[{}] {}: MAE={:.3f} Spearman={:.3f}",
            position,
            name,
            result.aggregate_metrics.get("mae", float("nan")),
            result.aggregate_metrics.get("spearman_rho", float("nan")),
        )

    return results


def _print_all(all_results: dict[str, dict[str, dict]], positions: list[str]) -> None:
    """Print comparison table for all positions.

    Args:
        all_results (dict[str, dict[str, dict]]): position -> model -> metrics.
        positions (list[str]): Positions to show.
    """
    metrics = ["mae", "rmse", "spearman_rho", "pairwise_accuracy"]
    print(f"\n{'='*72}\nFull Pipeline Results (EWM vs LightGBM)\n{'='*72}")
    for pos in positions:
        if pos not in all_results:
            continue
        print(f"\n--- {pos} ---")
        print(f"{'Model':<20}" + "".join(f"{m:>14}" for m in metrics))
        print("-" * (20 + 14 * len(metrics)))
        for model_name, m in all_results[pos].items():
            row = f"{model_name:<20}"
            for metric in metrics:
                val = m.get(metric, float("nan"))
                row += f"{val:>14.4f}"
            print(row)
    print(f"\n{'='*72}")


@app.command()
def run(
    positions: list[str] = typer.Option(["QB", "RB", "WR", "TE"], "--positions"),
    seasons: list[int] = typer.Option(
        [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023], "--seasons"
    ),
    data_root: Path = typer.Option(Path("./data"), "--data-root"),
    output_dir: Path = typer.Option(Path("./reports/generated"), "--output-dir"),
    min_train: int = typer.Option(3, "--min-train"),
) -> None:
    """Train and evaluate models for all positions with temporal cross-validation."""
    output_dir.mkdir(parents=True, exist_ok=True)

    ingester = NflverseIngester(data_root=data_root)
    standardizer = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(list(seasons))
    std = standardizer.standardize_weekly_stats(raw)
    logger.info("Loaded {} total player-weeks across {} seasons", len(std), len(seasons))

    all_results: dict[str, dict[str, dict]] = {}
    all_rows: list[dict] = []

    # Prepare per-position DataFrames (feature building is fast; do sequentially)
    position_data: dict[str, tuple[pl.DataFrame, list[str]]] = {}
    for position in positions:
        df_pos, feature_cols = _build_features(std, position)
        if len(df_pos) < 100:
            logger.warning("Skipping {} — too few rows ({})", position, len(df_pos))
            continue
        position_data[position] = (df_pos, feature_cols)

    def _eval_position(pos: str) -> tuple[str, dict[str, dict]]:
        """Evaluate one position in a worker thread.

        Args:
            pos (str): Position to evaluate.

        Returns:
            Tuple of (position, results_dict).
        """
        df_p, feat_cols = position_data[pos]
        return pos, _run_position(df_p, feat_cols, pos, min_train=min_train)

    # Evaluate positions in parallel (LightGBM training is CPU-bound but releases GIL)
    max_workers = min(len(position_data), 4)
    logger.info("Evaluating {} positions with {} parallel workers", len(position_data), max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_eval_position, pos): pos for pos in position_data}
        for future in as_completed(futures):
            try:
                pos, results = future.result()
                all_results[pos] = results
                for model_name, m in results.items():
                    all_rows.append({"position": pos, "model": model_name, **m})
            except Exception as exc:
                logger.error("Position {} failed: {}", futures[future], exc)

    _print_all(all_results, list(positions))

    if all_rows:
        out_path = output_dir / "full_pipeline_results.csv"
        pl.DataFrame(all_rows).write_csv(out_path)
        logger.info("Saved results to {}", out_path)

    logger.info("Full pipeline complete.")


if __name__ == "__main__":
    app()
