"""Tests for WeightedAverageEnsemble."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from nfl_intelligence.ensembles import WeightedAverageEnsemble


def _make_data(n: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    y = X[:, 0] * 3.0 + X[:, 1] * -1.5 + rng.standard_normal(n) * 0.5
    return X, y


class TestWeightedAverageEnsemblePredict:
    def test_predict_shape(self) -> None:
        """Output shape matches input row count."""
        X, y = _make_data()
        ensemble = WeightedAverageEnsemble(models=[Ridge(), Ridge(alpha=10)])
        ensemble.fit(X, y)
        preds = ensemble.predict(X)
        assert preds.shape == (100,)

    def test_equal_weights_averages(self) -> None:
        """With identical models, ensemble == single model prediction."""
        X, y = _make_data()
        m1 = Ridge()
        m2 = Ridge()
        ensemble = WeightedAverageEnsemble(models=[m1, m2])
        ensemble.fit(X, y)
        preds = ensemble.predict(X)
        expected = (m1.predict(X) + m2.predict(X)) / 2
        np.testing.assert_allclose(preds, expected, rtol=1e-6)

    def test_explicit_weights_normalized(self) -> None:
        """Explicit weights [1, 3] should normalize to [0.25, 0.75]."""
        X, y = _make_data()
        m1, m2 = Ridge(alpha=0.1), Ridge(alpha=100)
        ensemble = WeightedAverageEnsemble(models=[m1, m2], weights=[1, 3])
        ensemble.fit(X, y)
        preds = ensemble.predict(X)
        expected = m1.predict(X) * 0.25 + m2.predict(X) * 0.75
        np.testing.assert_allclose(preds, expected, rtol=1e-6)


class TestWeightedAverageEnsembleFit:
    def test_optimize_weights_on_val(self) -> None:
        """With optimize_weights=True, fitted weights sum to ~1."""
        X, y = _make_data(200)
        X_train, y_train = X[:150], y[:150]
        X_val, y_val = X[150:], y[150:]
        ensemble = WeightedAverageEnsemble(
            models=[Ridge(), Ridge(alpha=100)], optimize_weights=True
        )
        ensemble.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        assert ensemble._fitted_weights is not None
        assert ensemble._fitted_weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert len(ensemble._fitted_weights) == 2

    def test_no_val_falls_back_to_equal(self) -> None:
        """optimize_weights=True but no val → equal weights."""
        X, y = _make_data()
        ensemble = WeightedAverageEnsemble(models=[Ridge(), Ridge()], optimize_weights=True)
        ensemble.fit(X, y)
        np.testing.assert_allclose(ensemble._fitted_weights, [0.5, 0.5], atol=1e-6)

    def test_returns_self(self) -> None:
        """fit() returns the ensemble instance."""
        X, y = _make_data()
        ensemble = WeightedAverageEnsemble(models=[Ridge()])
        result = ensemble.fit(X, y)
        assert result is ensemble
