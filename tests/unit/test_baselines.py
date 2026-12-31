"""Tests for simple baseline forecasting models."""

import numpy as np
import pytest

from nfl_intelligence.forecasting.baselines import (
    ExponentiallyWeightedBaseline,
    HistoricalMeanBaseline,
    LastGameBaseline,
    PositionMeanBaseline,
    RollingMeanBaseline,
)


def _xy(n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.random((n, 3))
    y = rng.uniform(5.0, 30.0, n)
    return X, y


class TestHistoricalMeanBaseline:
    def test_predict_constant(self):
        X, y = _xy()
        m = HistoricalMeanBaseline().fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, np.mean(y))

    def test_shape(self):
        X, y = _xy()
        m = HistoricalMeanBaseline().fit(X, y)
        assert m.predict(X).shape == (len(X),)


class TestLastGameBaseline:
    def test_uses_last_game_col(self):
        X, y = _xy(10)
        X[:, 0] = np.arange(10, dtype=float)
        m = LastGameBaseline(last_game_col_idx=0).fit(X, y)
        preds = m.predict(X)
        np.testing.assert_array_equal(preds, X[:, 0])

    def test_nan_fallback(self):
        X, y = _xy(10)
        X[:, 0] = np.nan
        m = LastGameBaseline(last_game_col_idx=0).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, np.nanmean(y))

    def test_partial_nan(self):
        X, y = _xy(10)
        X[:5, 0] = np.nan
        X[5:, 0] = 15.0
        m = LastGameBaseline(last_game_col_idx=0).fit(X, y)
        preds = m.predict(X)
        assert all(np.isfinite(preds))
        assert np.allclose(preds[5:], 15.0)


class TestRollingMeanBaseline:
    def test_uses_rolling_col(self):
        X, y = _xy(10)
        X[:, 1] = 12.5
        m = RollingMeanBaseline(rolling_col_idx=1).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, 12.5)

    def test_nan_fallback(self):
        X, y = _xy(10)
        X[:, 1] = np.nan
        m = RollingMeanBaseline(rolling_col_idx=1).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, np.nanmean(y))


class TestExponentiallyWeightedBaseline:
    def test_uses_ewm_col(self):
        X, y = _xy(10)
        X[:, 2] = 18.0
        m = ExponentiallyWeightedBaseline(ewm_col_idx=2).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, 18.0)

    def test_nan_fallback(self):
        X, y = _xy(10)
        X[:, 2] = np.nan
        m = ExponentiallyWeightedBaseline(ewm_col_idx=2).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds, np.nanmean(y))


class TestPositionMeanBaseline:
    def test_position_specific_means(self):
        # 3 positions encoded as 0, 1, 2
        X = np.zeros((9, 1))
        X[0:3, 0] = 0
        X[3:6, 0] = 1
        X[6:9, 0] = 2
        y = np.array([10, 10, 10, 20, 20, 20, 30, 30, 30], dtype=float)
        m = PositionMeanBaseline(position_col_idx=0).fit(X, y)
        preds = m.predict(X)
        assert np.allclose(preds[:3], 10.0)
        assert np.allclose(preds[3:6], 20.0)
        assert np.allclose(preds[6:9], 30.0)

    def test_unseen_position_uses_fallback(self):
        X_train = np.array([[0], [0], [0]], dtype=float)
        y_train = np.array([10, 10, 10], dtype=float)
        m = PositionMeanBaseline(position_col_idx=0).fit(X_train, y_train)
        X_test = np.array([[99]], dtype=float)  # unseen position
        preds = m.predict(X_test)
        assert preds[0] == pytest.approx(10.0)
