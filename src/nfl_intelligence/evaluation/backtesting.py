"""Walk-forward temporal backtesting framework.

Implements time-aware train/validation/test splits that prevent any
future information from entering historical model evaluations. All
splits respect season boundaries — a game's stats cannot appear in
both the training set and the evaluation set for that game.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from loguru import logger

from nfl_intelligence.evaluation.metrics import compute_all_metrics

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class WalkForwardSplit:
    """A single train/validate/test split in a walk-forward evaluation.

    Attributes:
        train_seasons (list[int]): Seasons used for model training.
        val_season (int): Season used for hyperparameter selection.
        test_season (int): Held-out season for final evaluation.
    """

    train_seasons: list[int]
    val_season: int
    test_season: int

    @property
    def label(self) -> str:
        """Human-readable label for this split."""
        return f"train≤{max(self.train_seasons)}_val={self.val_season}_test={self.test_season}"


def generate_walk_forward_splits(
    seasons: list[int],
    min_train_seasons: int = 3,
    val_gap: int = 0,
) -> list[WalkForwardSplit]:
    """Generate all valid walk-forward splits for a list of seasons.

    For each test season, the validation season is test_season - 1
    and the training set is all seasons before validation.

    Args:
        seasons (list[int]): Sorted list of available seasons.
        min_train_seasons (int): Minimum seasons in the training set.
            Splits with fewer training seasons are excluded.
        val_gap (int): Number of seasons between training end and validation.
            0 means val immediately follows training (standard).

    Returns:
        List of WalkForwardSplit objects, one per test season.
    """
    seasons = sorted(seasons)
    splits = []

    for i, test_season in enumerate(seasons):
        val_season_idx = i - 1 - val_gap
        if val_season_idx < 0:
            continue
        val_season = seasons[val_season_idx]
        train_seasons = seasons[:val_season_idx]
        if len(train_seasons) < min_train_seasons:
            continue
        splits.append(
            WalkForwardSplit(
                train_seasons=train_seasons,
                val_season=val_season,
                test_season=test_season,
            )
        )

    logger.info(
        "Generated {} walk-forward splits for {} seasons",
        len(splits),
        len(seasons),
    )
    return splits


@dataclass
class BacktestResult:
    """Results from evaluating one model across all walk-forward splits.

    Attributes:
        model_name (str): Identifier of the evaluated model.
        position (str | None): Position filtered, or None for all.
        split_results (list[dict]): Per-split metric dicts with split metadata.
        aggregate_metrics (dict[str, float]): Mean metrics across all splits.
    """

    model_name: str
    position: str | None
    split_results: list[dict] = field(default_factory=list)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)

    def summarize(self) -> str:
        """Return a markdown-formatted summary table of aggregate metrics.

        Returns:
            Markdown table string with one row per metric.
        """
        if not self.aggregate_metrics:
            return "No results computed yet."

        lines = [
            f"## Backtest: {self.model_name}",
            f"Position: {self.position or 'all'} | Splits: {len(self.split_results)}",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ]
        for key, val in sorted(self.aggregate_metrics.items()):
            lines.append(f"| {key} | {val:.4f} |")
        return "\n".join(lines)


class WalkForwardBacktester:
    """Evaluate a model using walk-forward temporal cross-validation.

    Provides a consistent interface for evaluating any model that exposes
    `fit(X_train, y_train)` and `predict(X_test) -> np.ndarray` methods.

    Args:
        features (pl.DataFrame): Full feature DataFrame with 'season' and
            'week' columns identifying each row's time period.
        target_col (str): Name of the target column to predict.
        position_col (str): Name of the position column for filtering.
    """

    def __init__(
        self,
        features: pl.DataFrame,
        target_col: str = "fantasy_points_hppr",
        position_col: str = "position",
    ) -> None:
        """Initialize with feature data and column configuration."""
        self._features = features
        self._target_col = target_col
        self._position_col = position_col

    def _split_data(
        self, split: WalkForwardSplit, position: str | None
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Extract train, validation, and test DataFrames for a split.

        Args:
            split (WalkForwardSplit): The time-based split to apply.
            position (str | None): Filter to a specific position, or None for all.

        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        df = self._features
        if position is not None and self._position_col in df.columns:
            df = df.filter(pl.col(self._position_col) == position)

        train = df.filter(pl.col("season").is_in(split.train_seasons))
        val = df.filter(pl.col("season") == split.val_season)
        test = df.filter(pl.col("season") == split.test_season)
        return train, val, test

    def _get_xy(
        self, df: pl.DataFrame, feature_cols: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract feature matrix and target vector from a DataFrame.

        Args:
            df (pl.DataFrame): Data split with feature and target columns.
            feature_cols (list[str]): Columns to use as predictors.

        Returns:
            Tuple of (X, y) arrays.
        """
        y = df[self._target_col].to_numpy()
        X = df.select(feature_cols).fill_null(0.0).to_numpy()
        return X, y

    def evaluate(
        self,
        model,
        splits: list[WalkForwardSplit],
        feature_cols: list[str],
        model_name: str = "model",
        position: str | None = None,
        top_ns: list[int] | None = None,
    ) -> BacktestResult:
        """Run walk-forward evaluation of a model across all splits.

        Args:
            model: Scikit-learn-compatible model with fit/predict interface.
            splits (list[WalkForwardSplit]): Time splits to evaluate over.
            feature_cols (list[str]): Feature columns to use.
            model_name (str): Human-readable model identifier.
            position (str | None): Restrict evaluation to one position.
            top_ns (list[int] | None): Top-N thresholds for ranking metrics.

        Returns:
            BacktestResult with per-split and aggregate metrics.
        """
        result = BacktestResult(model_name=model_name, position=position)

        for split in splits:
            train_df, val_df, test_df = self._split_data(split, position)

            if len(train_df) == 0 or len(test_df) == 0:
                logger.warning("Empty split {}; skipping.", split.label)
                continue

            X_train, y_train = self._get_xy(train_df, feature_cols)
            X_test, y_test = self._get_xy(test_df, feature_cols)

            # Pass validation set to models that support early stopping
            import inspect
            fit_sig = inspect.signature(model.fit)
            if "X_val" in fit_sig.parameters and len(val_df) > 0:
                X_val, y_val = self._get_xy(val_df, feature_cols)
                if "feature_names" in fit_sig.parameters:
                    model.fit(X_train, y_train, X_val=X_val, y_val=y_val, feature_names=feature_cols)
                else:
                    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
            else:
                model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            split_metrics = compute_all_metrics(
                y_true=y_test, y_pred=y_pred, top_ns=top_ns
            )
            split_metrics["test_season"] = float(split.test_season)
            split_metrics["n_train"] = float(len(X_train))
            split_metrics["n_test"] = float(len(X_test))

            result.split_results.append(split_metrics)
            logger.info(
                "Split {}: MAE={:.2f} RMSE={:.2f} Spearman={:.3f}",
                split.label,
                split_metrics["mae"],
                split_metrics["rmse"],
                split_metrics["spearman_rho"],
            )

        # Aggregate across splits (mean of each metric)
        if result.split_results:
            all_keys = [k for k in result.split_results[0] if k not in ("test_season",)]
            result.aggregate_metrics = {
                key: float(np.mean([s[key] for s in result.split_results if key in s]))
                for key in all_keys
            }

        logger.info(
            "Backtest complete: {} | mean MAE={:.2f}",
            model_name,
            result.aggregate_metrics.get("mae", float("nan")),
        )
        return result
