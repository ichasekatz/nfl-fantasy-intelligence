"""Tests for XGBoost and CatBoost forecasters."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.forecasting.xgboost_forecaster import XGBoostForecaster
from nfl_intelligence.forecasting.catboost_forecaster import CatBoostForecaster


def _synthetic_data(n: int = 200, p: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, p))
    y = X[:, 0] * 10 + X[:, 1] * 5 + rng.normal(0, 2, n)
    return X, y


class TestXGBoostForecaster:
    def test_fit_predict_shape(self) -> None:
        X, y = _synthetic_data()
        model = XGBoostForecaster(n_estimators=50)
        model.fit(X[:160], y[:160])
        preds = model.predict(X[160:])
        assert preds.shape == (40,)

    def test_early_stopping_with_val(self) -> None:
        X, y = _synthetic_data()
        model = XGBoostForecaster(n_estimators=200, early_stopping_rounds=5)
        model.fit(X[:130], y[:130], X_val=X[130:160], y_val=y[130:160])
        preds = model.predict(X[160:])
        assert preds.shape == (40,)

    def test_feature_importances_set(self) -> None:
        X, y = _synthetic_data()
        model = XGBoostForecaster(n_estimators=50)
        model.fit(X, y)
        assert model.feature_importances_ is not None
        assert len(model.feature_importances_) == X.shape[1]

    def test_predict_before_fit_raises(self) -> None:
        model = XGBoostForecaster()
        with pytest.raises(RuntimeError):
            model.predict(np.zeros((5, 10)))

    def test_better_than_mean_on_signal(self) -> None:
        """XGBoost should beat naive mean on a signal-rich dataset."""
        X, y = _synthetic_data(n=500, seed=1)
        model = XGBoostForecaster(n_estimators=100)
        model.fit(X[:400], y[:400])
        preds = model.predict(X[400:])
        mae_model = np.abs(preds - y[400:]).mean()
        mae_mean = np.abs(y[:400].mean() - y[400:]).mean()
        assert mae_model < mae_mean


class TestCatBoostForecaster:
    def test_fit_predict_shape(self) -> None:
        X, y = _synthetic_data()
        model = CatBoostForecaster(n_estimators=50)
        model.fit(X[:160], y[:160])
        preds = model.predict(X[160:])
        assert preds.shape == (40,)

    def test_early_stopping_with_val(self) -> None:
        X, y = _synthetic_data()
        model = CatBoostForecaster(n_estimators=200, early_stopping_rounds=5)
        model.fit(X[:130], y[:130], X_val=X[130:160], y_val=y[130:160])
        preds = model.predict(X[160:])
        assert preds.shape == (40,)

    def test_feature_importances_set(self) -> None:
        X, y = _synthetic_data()
        model = CatBoostForecaster(n_estimators=50)
        model.fit(X, y)
        assert model.feature_importances_ is not None

    def test_predict_before_fit_raises(self) -> None:
        model = CatBoostForecaster()
        with pytest.raises(RuntimeError):
            model.predict(np.zeros((5, 10)))

    def test_better_than_mean_on_signal(self) -> None:
        """CatBoost should beat naive mean on signal-rich data."""
        X, y = _synthetic_data(n=500, seed=2)
        model = CatBoostForecaster(n_estimators=100)
        model.fit(X[:400], y[:400])
        preds = model.predict(X[400:])
        mae_model = np.abs(preds - y[400:]).mean()
        mae_mean = np.abs(y[:400].mean() - y[400:]).mean()
        assert mae_model < mae_mean
