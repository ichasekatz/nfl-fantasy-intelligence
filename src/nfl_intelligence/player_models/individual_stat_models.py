"""Per-player, per-stat individual model registry.

Maintains a fitted StatDistributionModel for each (position, stat_col) pair.
Supports serialization, versioning, and batch prediction.

Design:
  - One model per (position, stat_col) pair — never one-per-player
  - Walk-forward training enforced by caller (use BacktestFramework)
  - Models cached in memory; persist via save/load with model_version tag
  - Batch predict: returns list[PredictionDistribution] aligned with input rows
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from loguru import logger

from nfl_intelligence.player_models.stat_distributions import (
    PredictionDistribution,
    StatDistributionModel,
    StatFamily,
    _STAT_FAMILIES,
)


_MODEL_DIR = Path(__file__).parents[4] / "data" / "models"


@dataclass
class ModelSpec:
    """Specification for one (position, stat_col) model.

    Args:
        position (str): QB/RB/WR/TE.
        stat_col (str): Target column.
        min_rows (int): Minimum training rows required.
        family (StatFamily): Statistical family for this stat.
    """

    position: str
    stat_col: str
    min_rows: int = 100
    family: StatFamily = StatFamily.continuous

    @property
    def key(self) -> str:
        return f"{self.position}_{self.stat_col}"


_DEFAULT_SPECS: list[ModelSpec] = [
    ModelSpec("QB", "passing_yards", family=StatFamily.continuous),
    ModelSpec("QB", "passing_tds", family=StatFamily.zero_inflated_count),
    ModelSpec("QB", "completions", family=StatFamily.count),
    ModelSpec("QB", "fantasy_points_hppr", family=StatFamily.continuous),
    ModelSpec("RB", "rushing_yards", family=StatFamily.continuous),
    ModelSpec("RB", "rushing_tds", family=StatFamily.zero_inflated_count),
    ModelSpec("RB", "fantasy_points_hppr", family=StatFamily.continuous),
    ModelSpec("WR", "receiving_yards", family=StatFamily.continuous),
    ModelSpec("WR", "receptions", family=StatFamily.count),
    ModelSpec("WR", "fantasy_points_hppr", family=StatFamily.continuous),
    ModelSpec("TE", "receiving_yards", family=StatFamily.continuous),
    ModelSpec("TE", "receptions", family=StatFamily.count),
    ModelSpec("TE", "fantasy_points_hppr", family=StatFamily.continuous),
]


class IndividualStatModelRegistry:
    """Registry of fitted StatDistributionModels per (position, stat_col).

    Args:
        specs (list[ModelSpec] | None): Model specifications to manage.
            Defaults to _DEFAULT_SPECS.
        model_dir (Path | None): Directory for model persistence.
    """

    def __init__(
        self,
        specs: list[ModelSpec] | None = None,
        model_dir: Path | None = None,
    ) -> None:
        """Initialize registry with model specs."""
        self._specs: dict[str, ModelSpec] = {
            s.key: s for s in (specs or _DEFAULT_SPECS)
        }
        self._models: dict[str, StatDistributionModel] = {}
        self._model_dir = model_dir or _MODEL_DIR
        self._fitted_at: dict[str, datetime] = {}

    def fit_all(
        self,
        weekly_stats: pl.DataFrame,
        feature_cols: list[str],
        train_seasons: list[int],
        val_season: int,
    ) -> dict[str, str]:
        """Fit all registered (position, stat_col) models.

        Args:
            weekly_stats (pl.DataFrame): Full player-week stats.
            feature_cols (list[str]): Feature columns to use.
            train_seasons (list[int]): Training season list.
            val_season (int): Validation season (not in train_seasons).

        Returns:
            Dict of key → "fitted" | "skipped" status.
        """
        status = {}
        for key, spec in self._specs.items():
            pos_df = weekly_stats.filter(pl.col("position") == spec.position)
            train_df = pos_df.filter(pl.col("season").is_in(train_seasons))
            val_df = pos_df.filter(pl.col("season") == val_season)

            if spec.stat_col not in pos_df.columns:
                logger.warning("Stat {} not in data — skipping {}", spec.stat_col, key)
                status[key] = "no_column"
                continue

            train_df = train_df.filter(pl.col(spec.stat_col).is_not_null())
            val_df = val_df.filter(pl.col(spec.stat_col).is_not_null())

            if len(train_df) < spec.min_rows:
                logger.warning("Insufficient data for {} ({} rows)", key, len(train_df))
                status[key] = "insufficient_data"
                continue

            feat = [c for c in feature_cols if c in train_df.columns]
            X_tr = train_df.select(feat).fill_null(0).to_numpy()
            y_tr = train_df[spec.stat_col].fill_null(0).to_numpy()
            X_val = val_df.select(feat).fill_null(0).to_numpy() if len(val_df) > 0 else None
            y_val = val_df[spec.stat_col].fill_null(0).to_numpy() if len(val_df) > 0 else None

            model = StatDistributionModel(stat_col=spec.stat_col, family=spec.family)
            model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feat)
            self._models[key] = model
            self._fitted_at[key] = datetime.now(timezone.utc).replace(tzinfo=None)
            status[key] = "fitted"
            logger.info("Fitted model: {}", key)

        n_fitted = sum(1 for v in status.values() if v == "fitted")
        logger.info("Registry: {}/{} models fitted", n_fitted, len(self._specs))
        return status

    def predict(
        self,
        position: str,
        stat_col: str,
        X: "np.ndarray",  # type: ignore[name-defined]
        thresholds: list[float] | None = None,
    ) -> list[PredictionDistribution] | None:
        """Get distribution predictions for one (position, stat_col).

        Args:
            position (str): NFL position.
            stat_col (str): Target stat column.
            X (np.ndarray): Feature matrix for prediction rows.
            thresholds (list[float] | None): Optional threshold values.

        Returns:
            List of PredictionDistribution or None if model not fitted.
        """
        key = f"{position}_{stat_col}"
        if key not in self._models:
            logger.warning("No fitted model for {} — skipping", key)
            return None
        return self._models[key].predict_distribution(X, thresholds=thresholds)

    def save(self, name: str = "registry") -> Path:
        """Persist registry to disk.

        Args:
            name (str): Output filename stem.

        Returns:
            Path to saved file.
        """
        self._model_dir.mkdir(parents=True, exist_ok=True)
        path = self._model_dir / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"models": self._models, "fitted_at": self._fitted_at}, f)
        logger.info("Registry saved to {}", path)
        return path

    @classmethod
    def load(cls, path: Path, specs: list[ModelSpec] | None = None) -> "IndividualStatModelRegistry":
        """Load a saved registry from disk.

        Args:
            path (Path): Path to .pkl file.
            specs (list[ModelSpec] | None): Specs to use (uses defaults if None).

        Returns:
            Loaded IndividualStatModelRegistry.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)
        registry = cls(specs=specs)
        registry._models = data["models"]
        registry._fitted_at = data.get("fitted_at", {})
        logger.info("Registry loaded from {} ({} models)", path, len(registry._models))
        return registry

    @property
    def fitted_keys(self) -> list[str]:
        """Keys of all fitted models."""
        return list(self._models.keys())
