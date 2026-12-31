"""Tests for explainability and feature importance module."""

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.explainability import (
    FeatureContribution,
    PredictionExplanation,
    context_multiplier_attribution,
    linear_attribution,
    permutation_importance,
    rank_features_by_variance,
)


class TestLinearAttribution:
    def test_returns_contributions(self):
        features = {"snap_pct": 0.9, "targets": 8.0}
        coefs = {"snap_pct": 10.0, "targets": 2.5}
        baseline = {"snap_pct": 0.7, "targets": 5.0}
        contribs = linear_attribution(features, coefs, baseline)
        assert len(contribs) == 2
        assert all(isinstance(c, FeatureContribution) for c in contribs)

    def test_contributions_sum_to_delta(self):
        features = {"a": 3.0, "b": 2.0}
        coefs = {"a": 4.0, "b": -1.0}
        baseline = {"a": 1.0, "b": 1.0}
        contribs = linear_attribution(features, coefs, baseline)
        total = sum(c.contribution for c in contribs)
        expected = 4.0 * (3.0 - 1.0) + (-1.0) * (2.0 - 1.0)
        assert total == pytest.approx(expected)

    def test_sorted_by_abs_contribution(self):
        features = {"a": 5.0, "b": 2.0, "c": 10.0}
        coefs = {"a": 0.5, "b": 0.1, "c": 2.0}
        baseline = {"a": 0.0, "b": 0.0, "c": 0.0}
        contribs = linear_attribution(features, coefs, baseline)
        abs_vals = [abs(c.contribution) for c in contribs]
        assert abs_vals == sorted(abs_vals, reverse=True)

    def test_pct_sums_to_100(self):
        features = {"x": 3.0, "y": 7.0}
        coefs = {"x": 2.0, "y": -1.0}
        baseline = {"x": 0.0, "y": 0.0}
        contribs = linear_attribution(features, coefs, baseline)
        total_pct = sum(c.pct_of_total for c in contribs)
        assert total_pct == pytest.approx(100.0, abs=0.01)

    def test_zero_coefficient_feature(self):
        features = {"a": 5.0, "noise": 999.0}
        coefs = {"a": 2.0, "noise": 0.0}
        baseline = {"a": 0.0, "noise": 0.0}
        contribs = linear_attribution(features, coefs, baseline)
        noise_c = next(c for c in contribs if c.feature_name == "noise")
        assert noise_c.contribution == pytest.approx(0.0)


class TestPermutationImportance:
    def _make_linear_model(self, coefs: np.ndarray):
        def model_fn(X: np.ndarray) -> np.ndarray:
            return X @ coefs
        return model_fn

    def test_returns_dataframe(self):
        X = np.random.default_rng(0).normal(size=(50, 3))
        coefs = np.array([2.0, 0.1, -1.5])
        y = X @ coefs + np.random.default_rng(1).normal(scale=0.1, size=50)
        result = permutation_importance(self._make_linear_model(coefs), X, y, ["a", "b", "c"])
        assert isinstance(result, pl.DataFrame)
        assert "feature" in result.columns
        assert "mean_importance" in result.columns

    def test_important_feature_ranks_first(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 3))
        coefs = np.array([10.0, 0.01, 0.01])  # feature 0 dominates
        y = X @ coefs
        result = permutation_importance(self._make_linear_model(coefs), X, y, ["big", "small1", "small2"])
        assert result["feature"][0] == "big"

    def test_rmse_metric(self):
        X = np.random.default_rng(5).normal(size=(40, 2))
        coefs = np.array([1.0, 2.0])
        y = X @ coefs
        result = permutation_importance(
            self._make_linear_model(coefs), X, y, ["f1", "f2"], metric="rmse"
        )
        assert len(result) == 2


class TestRankFeaturesByVariance:
    def test_returns_dataframe(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 1.0, 2.0], "y": [1.1, 2.1, 3.1]})
        result = rank_features_by_variance(df, ["a", "b"], "y")
        assert isinstance(result, pl.DataFrame)
        assert "feature" in result.columns
        assert "pearson_r" in result.columns

    def test_high_correlation_ranks_first(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=50)
        df = pl.DataFrame({
            "perfect": y,
            "noise": rng.normal(size=50),
            "y": y,
        })
        result = rank_features_by_variance(df, ["perfect", "noise"], "y")
        assert result["feature"][0] == "perfect"

    def test_rank_column_starts_at_one(self):
        rng = np.random.default_rng(7)
        vals = rng.normal(size=20)
        df = pl.DataFrame({"a": vals, "b": -vals + rng.normal(scale=0.1, size=20), "y": vals})
        result = rank_features_by_variance(df, ["a", "b"], "y")
        assert result["rank"].min() == 1

    def test_missing_feature_col_skipped(self):
        df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
        result = rank_features_by_variance(df, ["a", "nonexistent"], "y")
        features = result["feature"].to_list()
        assert "nonexistent" not in features


class TestContextMultiplierAttribution:
    def test_returns_contributions(self):
        contribs = context_multiplier_attribution(20.0, {"game_script": 1.1, "weather": 0.9})
        assert len(contribs) == 2
        assert all(isinstance(c, FeatureContribution) for c in contribs)

    def test_contributions_nonzero(self):
        base = 20.0
        multipliers = {"game_script": 1.1, "weather": 0.95, "availability": 0.85}
        contribs = context_multiplier_attribution(base, multipliers)
        # All factors deviate from 1 → all contributions nonzero
        for c in contribs:
            assert c.contribution != 0.0

    def test_empty_multipliers(self):
        contribs = context_multiplier_attribution(20.0, {})
        assert contribs == []

    def test_negative_multiplier_attribution(self):
        # Multiplier < 1 should show negative contribution
        contribs = context_multiplier_attribution(20.0, {"availability": 0.5, "game_script": 1.0})
        avail = next(c for c in contribs if c.feature_name == "availability")
        assert avail.contribution < 0


class TestPredictionExplanation:
    def test_top_features(self):
        contribs = [
            FeatureContribution("small", 0.5, 0.0, 1.0),
            FeatureContribution("large", 5.0, 0.0, 1.0),
            FeatureContribution("medium", 2.0, 0.0, 1.0),
        ]
        exp = PredictionExplanation("P1", "receiving_yards", 15.0, 10.0, contribs)
        top = exp.top_features(2)
        assert top[0].feature_name == "large"
        assert top[1].feature_name == "medium"

    def test_to_dict(self):
        exp = PredictionExplanation("P1", "rushing_yards", 12.0, 10.0)
        d = exp.to_dict()
        assert d["player_id"] == "P1"
        assert d["prediction"] == 12.0
        assert isinstance(d["contributions"], list)
