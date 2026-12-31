"""Tests for QuantileForecaster and ModelConfidenceAssessor."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.forecasting.model_confidence import ModelConfidenceAssessor
from nfl_intelligence.forecasting.quantile_forecaster import QuantileForecaster


# ── QuantileForecaster ───────────────────────────────────────────────────────

class TestQuantileForecaster:
    """Unit tests for QuantileForecaster."""

    @pytest.fixture()
    def simple_data(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 4))
        y = 10 + 2 * X[:, 0] + rng.standard_normal(200)
        X_val = rng.standard_normal((50, 4))
        y_val = 10 + 2 * X_val[:, 0] + rng.standard_normal(50)
        return X, y, X_val, y_val

    def test_fit_predict_shape(self, simple_data):
        X, y, X_val, y_val = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y, X_val, y_val)
        preds = qf.predict(X_val)
        assert preds.shape == (50,)

    def test_distribution_shape(self, simple_data):
        X, y, X_val, y_val = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        qf.fit(X, y)
        dist = qf.predict_distribution(X_val)
        assert dist.quantile_values.shape == (50, 5)
        assert dist.mean.shape == (50,)
        assert dist.sigma.shape == (50,)

    def test_monotone_quantiles(self, simple_data):
        X, y, X_val, y_val = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        qf.fit(X, y)
        dist = qf.predict_distribution(X_val)
        # q10 <= q25 <= q50 <= q75 <= q90 for all obs
        vals = dist.quantile_values
        for j in range(1, vals.shape[1]):
            assert np.all(vals[:, j] >= vals[:, j - 1] - 1e-9)

    def test_non_negative_predictions(self, simple_data):
        X, y, _, _ = simple_data
        y_pos = np.abs(y)
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y_pos)
        dist = qf.predict_distribution(X)
        assert np.all(dist.quantile_values >= 0)

    def test_prob_exceed_range(self, simple_data):
        X, y, _, _ = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y)
        dist = qf.predict_distribution(X)
        prob = dist.prob_exceed(10.0)
        assert np.all(prob >= 0) and np.all(prob <= 1)

    def test_prob_exceed_extremes(self, simple_data):
        X, y, _, _ = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y)
        dist = qf.predict_distribution(X)
        # Very low threshold: should have high exceedance
        p_low = dist.prob_exceed(-1000.0).mean()
        p_high = dist.prob_exceed(1000.0).mean()
        assert p_low > p_high

    def test_to_dataframe(self, simple_data):
        X, y, _, _ = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y)
        dist = qf.predict_distribution(X)
        df = dist.to_dataframe()
        assert "q10" in df.columns
        assert "q50" in df.columns
        assert "q90" in df.columns
        assert "mean" in df.columns
        assert "sigma" in df.columns

    def test_feature_importance_df(self, simple_data):
        X, y, _, _ = simple_data
        qf = QuantileForecaster(quantiles=[0.25, 0.5, 0.75], lgbm_params={
            "objective": "quantile", "n_estimators": 20, "verbose": -1
        })
        qf.fit(X, y, feature_names=["a", "b", "c", "d"])
        df = qf.feature_importance_df()
        assert list(df.columns) == ["feature", "importance"]
        assert len(df) == 4
        assert df["importance"].iloc[0] >= df["importance"].iloc[-1]

    def test_calibration_report(self, simple_data):
        X, y, _, _ = simple_data
        qf = QuantileForecaster(quantiles=[0.1, 0.5, 0.9])
        qf.fit(X, y)
        report = qf.calibration_report(X, y)
        assert len(report) == 3
        assert "empirical" in report.columns
        # Empirical coverage for q50 should be roughly 0.5
        q50_row = report[report["quantile"] == 0.5].iloc[0]
        assert 0.3 < q50_row["empirical"] < 0.7

    def test_predict_before_fit_raises(self):
        qf = QuantileForecaster()
        with pytest.raises(Exception):
            qf.predict(np.ones((5, 3)))


# ── ModelConfidenceAssessor ──────────────────────────────────────────────────

class TestModelConfidenceAssessor:
    """Unit tests for ModelConfidenceAssessor."""

    @pytest.fixture()
    def assessor(self):
        return ModelConfidenceAssessor(abstain_threshold=0.35)

    def test_high_confidence_case(self, assessor):
        report = assessor.assess(
            predicted_mean=15.0,
            predicted_sigma=3.0,
            calibration_error=0.02,
            interval_width_80=8.0,
            training_sigma_ref=3.5,
            days_since_last_obs=4,
            role_share_std=0.03,
        )
        assert report.confidence > 0.5
        assert not report.should_abstain

    def test_low_confidence_abstain(self, assessor):
        report = assessor.assess(
            predicted_mean=15.0,
            predicted_sigma=20.0,  # very wide
            calibration_error=0.30,  # bad calibration
            interval_width_80=50.0,
            training_sigma_ref=3.5,
            days_since_last_obs=25,  # stale
            role_share_std=0.25,  # unstable role
        )
        assert report.confidence < 0.5
        assert report.should_abstain

    def test_score_range(self, assessor):
        report = assessor.assess(predicted_mean=10.0, predicted_sigma=5.0)
        assert 0.0 <= report.confidence <= 1.0

    def test_warnings_generated(self, assessor):
        report = assessor.assess(
            predicted_mean=10.0,
            predicted_sigma=5.0,
            calibration_error=0.20,
            days_since_last_obs=20,
            role_share_std=0.15,
        )
        assert len(report.warnings) > 0

    def test_ensemble_std_reduces_confidence(self, assessor):
        base = assessor.assess(predicted_mean=12.0, predicted_sigma=3.0)
        with_disagreement = assessor.assess(
            predicted_mean=12.0,
            predicted_sigma=3.0,
            ensemble_std=5.0,
        )
        assert with_disagreement.confidence <= base.confidence

    def test_batch_assess(self, assessor):
        predictions = [
            {"predicted_mean": 10.0, "predicted_sigma": 2.0},
            {"predicted_mean": 20.0, "predicted_sigma": 4.0, "calibration_error": 0.05},
        ]
        reports = assessor.assess_batch(predictions)
        assert len(reports) == 2
        for r in reports:
            assert 0.0 <= r.confidence <= 1.0

    def test_components_populated(self, assessor):
        report = assessor.assess(
            predicted_mean=12.0,
            predicted_sigma=3.0,
            training_sigma_ref=3.0,
            days_since_last_obs=5,
        )
        assert "composite" in report.components
        assert "calibration_error" in report.components

    def test_fresh_data_beats_stale(self, assessor):
        fresh = assessor.assess(predicted_mean=10.0, predicted_sigma=3.0, days_since_last_obs=1)
        stale = assessor.assess(predicted_mean=10.0, predicted_sigma=3.0, days_since_last_obs=21)
        assert fresh.freshness_score > stale.freshness_score
