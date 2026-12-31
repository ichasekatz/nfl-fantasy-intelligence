"""Tests for IndividualStatModelRegistry."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.player_models.individual_stat_models import (
    IndividualStatModelRegistry,
    ModelSpec,
)
from nfl_intelligence.player_models.stat_distributions import StatFamily


def _make_weekly_stats() -> pl.DataFrame:
    """Minimal weekly stats for two seasons."""
    rng = np.random.default_rng(0)
    n = 200
    return pl.DataFrame({
        "gsis_id": [f"P{i%10}" for i in range(n)],
        "player_name": [f"Player {i%10}" for i in range(n)],
        "position": ["WR"] * n,
        "season": [2022 if i < 100 else 2023 for i in range(n)],
        "week": [(i % 17) + 1 for i in range(n)],
        "receiving_yards": rng.normal(60, 30, n).clip(0).tolist(),
        "receptions": rng.poisson(4, n).tolist(),
        "fantasy_points_hppr": rng.normal(10, 6, n).clip(0).tolist(),
        "feature_a": rng.normal(0, 1, n).tolist(),
        "feature_b": rng.normal(0, 1, n).tolist(),
    })


_WR_SPECS = [
    ModelSpec("WR", "receiving_yards", min_rows=20, family=StatFamily.continuous),
    ModelSpec("WR", "receptions", min_rows=20, family=StatFamily.count),
]


class TestIndividualStatModelRegistry:
    def test_fit_all_returns_status(self) -> None:
        """fit_all should return a status dict for each spec."""
        df = _make_weekly_stats()
        registry = IndividualStatModelRegistry(specs=_WR_SPECS)
        status = registry.fit_all(
            df,
            feature_cols=["feature_a", "feature_b"],
            train_seasons=[2022],
            val_season=2022,  # same as train for small test
        )
        assert set(status.keys()) == {"WR_receiving_yards", "WR_receptions"}

    def test_fitted_models_accessible(self) -> None:
        """After fit_all, models should be in fitted_keys."""
        df = _make_weekly_stats()
        registry = IndividualStatModelRegistry(specs=_WR_SPECS)
        registry.fit_all(
            df,
            feature_cols=["feature_a", "feature_b"],
            train_seasons=[2022],
            val_season=2022,
        )
        assert "WR_receiving_yards" in registry.fitted_keys

    def test_predict_returns_distributions(self) -> None:
        """predict() should return list of PredictionDistribution."""
        df = _make_weekly_stats()
        registry = IndividualStatModelRegistry(specs=_WR_SPECS)
        registry.fit_all(
            df,
            feature_cols=["feature_a", "feature_b"],
            train_seasons=[2022],
            val_season=2022,
        )
        X = np.random.randn(5, 2)
        dists = registry.predict("WR", "receiving_yards", X)
        assert dists is not None
        assert len(dists) == 5

    def test_predict_unknown_key_returns_none(self) -> None:
        """Predicting for unfitted position/stat should return None."""
        registry = IndividualStatModelRegistry(specs=_WR_SPECS)
        X = np.random.randn(3, 2)
        result = registry.predict("QB", "passing_yards", X)
        assert result is None

    def test_missing_column_skipped(self) -> None:
        """ModelSpec with nonexistent stat_col should be skipped, not raise."""
        df = _make_weekly_stats()
        specs = [ModelSpec("WR", "nonexistent_col", min_rows=20)]
        registry = IndividualStatModelRegistry(specs=specs)
        status = registry.fit_all(df, ["feature_a"], [2022], 2022)
        assert status["WR_nonexistent_col"] == "no_column"

    def test_save_and_load(self, tmp_path) -> None:
        """Registry should round-trip through save/load."""
        df = _make_weekly_stats()
        registry = IndividualStatModelRegistry(specs=_WR_SPECS, model_dir=tmp_path)
        registry.fit_all(df, ["feature_a", "feature_b"], [2022], 2022)
        path = registry.save("test_registry")
        loaded = IndividualStatModelRegistry.load(path, specs=_WR_SPECS)
        assert "WR_receiving_yards" in loaded.fitted_keys
