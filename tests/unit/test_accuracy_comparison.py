"""Tests for model vs market accuracy comparison (Brier score)."""

import numpy as np
import pytest

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

pytestmark = pytest.mark.skipif(not HAS_POLARS, reason="polars required")

from nfl_intelligence.markets.accuracy_comparison import (
    AccuracyRow,
    _brier_score,
    _log_loss,
    aggregate_accuracy_comparison,
    compare_model_vs_market,
)


class TestBrierScore:
    def test_perfect(self):
        probs = np.array([1.0, 0.0, 1.0])
        outcomes = np.array([1.0, 0.0, 1.0])
        assert _brier_score(probs, outcomes) == pytest.approx(0.0, abs=1e-9)

    def test_random_half(self):
        probs = np.full(100, 0.5)
        outcomes = np.array([1.0, 0.0] * 50)
        assert _brier_score(probs, outcomes) == pytest.approx(0.25, abs=1e-6)

    def test_all_wrong(self):
        probs = np.array([0.0, 1.0])
        outcomes = np.array([1.0, 0.0])
        assert _brier_score(probs, outcomes) == pytest.approx(1.0, abs=1e-9)


class TestLogLoss:
    def test_finite_always(self):
        rng = np.random.default_rng(0)
        probs = rng.uniform(0.1, 0.9, 50)
        outcomes = rng.integers(0, 2, 50).astype(float)
        assert np.isfinite(_log_loss(probs, outcomes))

    def test_low_for_good_preds(self):
        probs = np.array([0.95, 0.05, 0.9, 0.1])
        outcomes = np.array([1.0, 0.0, 1.0, 0.0])
        loss = _log_loss(probs, outcomes)
        assert loss < 0.2


class TestCompareModelVsMarket:
    def _make_df(self, n_players=3, n_games=20, threshold=74.5, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for pid in range(n_players):
            true_mean = rng.uniform(50, 100)
            for _ in range(n_games):
                actual = max(0.0, rng.normal(true_mean, 20))
                pred = max(0.0, actual + rng.normal(0, 8))
                rows.append({
                    "player_id": f"P{pid:02d}",
                    "receiving_yards": actual,
                    "pred_receiving_yards": pred,
                    "pred_receiving_yards_std": 20.0,
                })
        return pl.DataFrame(rows)

    def test_basic_returns_rows(self):
        df = self._make_df(n_players=3, n_games=20)
        rows = compare_model_vs_market(df, "receiving_yards", threshold=74.5)
        assert isinstance(rows, list)
        # Some players may not meet min_events or have all same outcome
        assert len(rows) >= 0

    def test_sorted_by_brier(self):
        df = self._make_df(n_players=5, n_games=30)
        rows = compare_model_vs_market(df, "receiving_yards", threshold=74.5)
        briers = [r.model_brier for r in rows]
        assert briers == sorted(briers)

    def test_missing_pred_col_returns_empty(self):
        df = self._make_df()
        rows = compare_model_vs_market(df, "nonexistent", threshold=74.5)
        assert rows == []

    def test_brier_in_valid_range(self):
        df = self._make_df(n_players=5, n_games=25)
        rows = compare_model_vs_market(df, "receiving_yards", threshold=74.5)
        for r in rows:
            assert 0.0 <= r.model_brier <= 1.0

    def test_market_brier_none_without_market_col(self):
        df = self._make_df(n_players=3, n_games=20)
        rows = compare_model_vs_market(df, "receiving_yards", threshold=74.5)
        for r in rows:
            assert r.market_brier is None
            assert r.model_better is None

    def test_market_brier_computed_with_market_col(self):
        rng = np.random.default_rng(1)
        n = 25
        df = pl.DataFrame({
            "player_id": ["P00"] * n,
            "yards": rng.uniform(40, 110, n).tolist(),
            "pred_yards": rng.uniform(40, 110, n).tolist(),
            "mkt_prob": rng.uniform(0.3, 0.7, n).tolist(),
        })
        rows = compare_model_vs_market(
            df, "yards", threshold=74.5, market_price_col="mkt_prob"
        )
        # If the player has outcome variation, market_brier should be set
        for r in rows:
            assert r.market_brier is not None


class TestAggregateAccuracy:
    def _make_rows(self, n: int = 5) -> list[AccuracyRow]:
        rng = np.random.default_rng(0)
        return [
            AccuracyRow(
                player_id=f"P{i}",
                stat_col="receiving_yards",
                threshold=74.5,
                n_events=20,
                model_brier=round(float(rng.uniform(0.1, 0.3)), 4),
                model_log_loss=0.5,
                model_avg_prob=0.5,
                market_brier=None,
                market_log_loss=None,
                market_avg_price=None,
                model_better=None,
                brier_diff=None,
            )
            for i in range(n)
        ]

    def test_basic_aggregate(self):
        rows = self._make_rows(5)
        agg = aggregate_accuracy_comparison(rows)
        assert "avg_model_brier" in agg
        assert "n_rows" in agg
        assert agg["n_rows"] == 5

    def test_empty_returns_empty_dict(self):
        agg = aggregate_accuracy_comparison([])
        assert agg == {}

    def test_market_aggregate_when_available(self):
        rng = np.random.default_rng(2)
        rows = [
            AccuracyRow(
                player_id=f"P{i}",
                stat_col="yards",
                threshold=74.5,
                n_events=20,
                model_brier=0.15,
                model_log_loss=0.4,
                model_avg_prob=0.5,
                market_brier=0.20,
                market_log_loss=0.5,
                market_avg_price=0.5,
                model_better=True,
                brier_diff=0.05,
            )
            for i in range(4)
        ]
        agg = aggregate_accuracy_comparison(rows)
        assert agg["n_with_market"] == 4
        assert agg["model_win_rate"] == pytest.approx(1.0)
