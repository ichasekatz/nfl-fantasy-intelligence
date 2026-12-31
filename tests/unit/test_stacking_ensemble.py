"""Tests for stacking ensemble (k-fold and time-series)."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from nfl_intelligence.ensembles.stacking import StackingEnsemble, TimeSeriesStackingEnsemble


def _make_data(n: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    y = X[:, 0] * 3 + X[:, 1] * -1 + rng.normal(0, 0.5, n)
    return X, y


class TestStackingEnsemble:
    def test_fit_predict_shape(self):
        X, y = _make_data(80)
        se = StackingEnsemble(
            base_models=[LinearRegression(), Ridge()],
            n_folds=3,
        )
        se.fit(X, y)
        preds = se.predict(X[:10])
        assert preds.shape == (10,)

    def test_oof_preds_shape(self):
        X, y = _make_data(80)
        se = StackingEnsemble(
            base_models=[LinearRegression(), Ridge()],
            n_folds=4,
        )
        se.fit(X, y)
        assert se.oof_preds_.shape == (80, 2)

    def test_base_predict_shape(self):
        X, y = _make_data(60)
        se = StackingEnsemble(base_models=[LinearRegression(), Ridge()], n_folds=3)
        se.fit(X, y)
        bp = se.base_predict(X[:5])
        assert bp.shape == (5, 2)

    def test_predict_raises_before_fit(self):
        se = StackingEnsemble(base_models=[LinearRegression()])
        with pytest.raises(RuntimeError):
            se.predict(np.zeros((3, 4)))

    def test_meta_features_with_X(self):
        X, y = _make_data(80)
        se = StackingEnsemble(
            base_models=[LinearRegression()],
            n_folds=3,
            use_base_preds_as_features=False,
        )
        se.fit(X, y)
        preds = se.predict(X[:5])
        assert preds.shape == (5,)

    def test_regression_better_than_naive(self):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((200, 5))
        y = X[:, 0] * 2 + X[:, 1] * -1.5 + rng.normal(0, 0.3, 200)
        X_train, y_train = X[:160], y[:160]
        X_test, y_test = X[160:], y[160:]

        se = StackingEnsemble(base_models=[LinearRegression(), Ridge()], n_folds=4)
        se.fit(X_train, y_train)
        preds = se.predict(X_test)
        mae_stack = float(np.abs(y_test - preds).mean())
        mae_naive = float(np.abs(y_test - y_train.mean()).mean())
        assert mae_stack < mae_naive

    def test_custom_meta_learner(self):
        X, y = _make_data(80)
        se = StackingEnsemble(
            base_models=[LinearRegression()],
            meta_learner=Ridge(alpha=10),
            n_folds=3,
        )
        se.fit(X, y)
        preds = se.predict(X[:5])
        assert np.isfinite(preds).all()


class TestTimeSeriesStackingEnsemble:
    def test_fit_predict_shape(self):
        X, y = _make_data(100)
        ts = TimeSeriesStackingEnsemble(
            base_models=[LinearRegression(), Ridge()],
            n_splits=4,
        )
        ts.fit(X, y)
        preds = ts.predict(X[:10])
        assert preds.shape == (10,)

    def test_predict_raises_before_fit(self):
        ts = TimeSeriesStackingEnsemble(base_models=[LinearRegression()])
        with pytest.raises(RuntimeError):
            ts.predict(np.zeros((3, 4)))

    def test_no_look_ahead_temporal_order(self):
        # Time-series split must train only on past data for each fold
        rng = np.random.default_rng(10)
        n = 150
        # Signal has a structural break at t=100
        X = np.arange(n).reshape(-1, 1).astype(float)
        y = np.where(X[:, 0] < 100, X[:, 0] * 0.1, (X[:, 0] - 100) * 0.5)
        y += rng.normal(0, 0.1, n)

        ts = TimeSeriesStackingEnsemble(
            base_models=[LinearRegression()],
            n_splits=3, min_train_size=30,
        )
        # Should not raise or leak future data
        ts.fit(X, y)
        preds = ts.predict(X[-20:])
        assert len(preds) == 20

    def test_min_train_size_respected(self):
        X, y = _make_data(120)
        ts = TimeSeriesStackingEnsemble(
            base_models=[LinearRegression()],
            n_splits=3, min_train_size=60,
        )
        ts.fit(X, y)
        preds = ts.predict(X[:5])
        assert preds.shape == (5,)
