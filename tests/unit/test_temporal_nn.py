"""Tests for LSTM-based temporal neural network."""

import numpy as np
import pytest

from nfl_intelligence.deep_learning.temporal_nn import (
    LSTMLayer,
    LinearHead,
    TemporalNeuralNet,
    TemporalNNResult,
    gaussian_nll,
)


# ---------------------------------------------------------------------------
# LSTM primitives
# ---------------------------------------------------------------------------


class TestLSTMLayer:
    def test_forward_shape(self):
        lstm = LSTMLayer(input_size=8, hidden_size=16, seed=0)
        X = np.random.default_rng(0).standard_normal((4, 6, 8))
        out, h, c = lstm.forward(X)
        assert out.shape == (4, 6, 16)
        assert h.shape == (4, 16)
        assert c.shape == (4, 16)

    def test_output_in_tanh_range(self):
        lstm = LSTMLayer(input_size=4, hidden_size=8, seed=1)
        X = np.random.default_rng(1).standard_normal((2, 3, 4))
        out, _, _ = lstm.forward(X)
        assert np.all(out >= -1) and np.all(out <= 1)

    def test_deterministic_with_same_seed(self):
        X = np.random.default_rng(42).standard_normal((2, 4, 6))
        lstm1 = LSTMLayer(input_size=6, hidden_size=12, seed=7)
        lstm2 = LSTMLayer(input_size=6, hidden_size=12, seed=7)
        o1, _, _ = lstm1.forward(X)
        o2, _, _ = lstm2.forward(X)
        np.testing.assert_array_equal(o1, o2)

    def test_different_seeds_differ(self):
        X = np.ones((1, 2, 4))
        lstm1 = LSTMLayer(input_size=4, hidden_size=8, seed=0)
        lstm2 = LSTMLayer(input_size=4, hidden_size=8, seed=99)
        o1, _, _ = lstm1.forward(X)
        o2, _, _ = lstm2.forward(X)
        assert not np.allclose(o1, o2)

    def test_adam_step_updates_weights(self):
        lstm = LSTMLayer(input_size=4, hidden_size=8, seed=0)
        W_before = lstm.W.copy()
        grads = [np.ones_like(lstm.W) * 0.1, np.ones_like(lstm.b) * 0.1]
        lstm.adam_step(grads, lr=1e-3)
        assert not np.allclose(lstm.W, W_before)


# ---------------------------------------------------------------------------
# LinearHead
# ---------------------------------------------------------------------------


class TestLinearHead:
    def test_forward_shapes(self):
        head = LinearHead(hidden_size=16)
        h = np.random.default_rng(0).standard_normal((5, 16))
        mean, log_var = head.forward(h)
        assert mean.shape == (5,)
        assert log_var.shape == (5,)

    def test_log_var_clamped(self):
        head = LinearHead(hidden_size=4)
        h = np.ones((2, 4)) * 1000  # Large input → would blow up without clamping
        _, log_var = head.forward(h)
        assert np.all(log_var <= 10) and np.all(log_var >= -10)


# ---------------------------------------------------------------------------
# gaussian_nll
# ---------------------------------------------------------------------------


class TestGaussianNLL:
    def test_perfect_prediction_low(self):
        y = np.array([5.0, 10.0, 15.0])
        mean = y.copy()
        log_var = np.zeros(3)  # variance=1
        nll = gaussian_nll(y, mean, log_var)
        assert nll < 1.0  # Should be small when prediction is exact

    def test_bad_prediction_higher(self):
        y = np.array([5.0, 10.0, 15.0])
        mean = y + 20.0  # Way off
        log_var = np.zeros(3)
        nll = gaussian_nll(y, mean, log_var)
        assert nll > 100.0  # Large error → high NLL

    def test_returns_scalar(self):
        y = np.ones(10)
        mean = np.ones(10)
        log_var = np.zeros(10)
        result = gaussian_nll(y, mean, log_var)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# TemporalNeuralNet
# ---------------------------------------------------------------------------


class TestTemporalNeuralNet:
    def _make_data(self, n=200, d=10, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, d))
        # Target: sum of first 2 features + noise
        y = X[:, 0] * 10 + X[:, 1] * 5 + rng.standard_normal(n) * 2
        return X, y

    def test_fit_returns_self(self):
        X, y = self._make_data()
        model = TemporalNeuralNet(hidden_size=16, seq_len=5, seed=0)
        result = model.fit(X, y, n_epochs=3)
        assert result is model

    def test_predict_length(self):
        X, y = self._make_data(n=100)
        model = TemporalNeuralNet(hidden_size=16, seq_len=5, seed=0)
        model.fit(X, y, n_epochs=3)
        preds = model.predict(X)
        assert len(preds) == len(X) - model.seq_len

    def test_predict_returns_result_objects(self):
        X, y = self._make_data(n=80)
        model = TemporalNeuralNet(hidden_size=8, seq_len=4, seed=1)
        model.fit(X, y, n_epochs=2)
        preds = model.predict(X)
        assert all(isinstance(p, TemporalNNResult) for p in preds)

    def test_predict_p10_lt_p90(self):
        X, y = self._make_data(n=80)
        model = TemporalNeuralNet(hidden_size=8, seq_len=4, seed=2)
        model.fit(X, y, n_epochs=2)
        preds = model.predict(X)
        for p in preds:
            assert p.p10 < p.p90

    def test_predict_std_positive(self):
        X, y = self._make_data(n=80)
        model = TemporalNeuralNet(hidden_size=8, seq_len=4, seed=3)
        model.fit(X, y, n_epochs=2)
        preds = model.predict(X)
        assert all(p.std > 0 for p in preds)

    def test_predict_one(self):
        X, y = self._make_data(n=80)
        model = TemporalNeuralNet(hidden_size=8, seq_len=4, seed=4)
        model.fit(X, y, n_epochs=2)
        result = model.predict_one(X[-8:])
        assert isinstance(result, TemporalNNResult)
        assert result.p10 < result.p90

    def test_predict_one_too_short(self):
        X, y = self._make_data(n=80)
        model = TemporalNeuralNet(hidden_size=8, seq_len=6, seed=5)
        model.fit(X, y, n_epochs=2)
        with pytest.raises(ValueError):
            model.predict_one(X[:3])  # Only 3 rows, need 6

    def test_early_stopping_with_validation(self):
        X, y = self._make_data(n=200)
        model = TemporalNeuralNet(hidden_size=16, seq_len=5, seed=0)
        model.fit(X[:160], y[:160], X_val=X[160:], y_val=y[160:], n_epochs=30, patience=3)
        # Should have run validation and recorded val losses
        assert len(model.val_losses_) > 0
        # Should not exceed n_epochs
        assert len(model.train_losses_) <= 30

    def test_too_little_data(self):
        X, y = self._make_data(n=4)
        model = TemporalNeuralNet(seq_len=5)
        with pytest.raises(ValueError):
            model.fit(X, y, n_epochs=1)


# ---------------------------------------------------------------------------
# TemporalNNResult
# ---------------------------------------------------------------------------


class TestTemporalNNResult:
    def test_prob_over(self):
        r = TemporalNNResult(mean=100.0, std=20.0, p10=74.0, p90=126.0)
        # P(X > 100) ≈ 0.5 for symmetric distribution
        assert abs(r.prob_over(100.0) - 0.5) < 0.01

    def test_prob_over_extremes(self):
        r = TemporalNNResult(mean=100.0, std=5.0, p10=90.0, p90=110.0)
        assert r.prob_over(50.0) > 0.99
        assert r.prob_over(200.0) < 0.01
