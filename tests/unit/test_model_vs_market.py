"""Tests for model vs market accuracy comparison module."""

import numpy as np
import pytest

from nfl_intelligence.evaluation.model_vs_market import (
    ComparisonReport,
    ModelMarketRecord,
    brier_score,
    brier_skill_score,
    compare_model_vs_market,
    log_loss,
)


def _make_records(
    n: int = 50,
    model_better: bool = True,
    seed: int = 42,
) -> list[ModelMarketRecord]:
    rng = np.random.default_rng(seed)
    outcomes = rng.integers(0, 2, n)
    if model_better:
        model_probs = np.clip(outcomes + rng.normal(0, 0.15, n), 0.05, 0.95)
        market_probs = np.clip(outcomes + rng.normal(0, 0.30, n), 0.05, 0.95)
    else:
        model_probs = np.full(n, 0.5)
        market_probs = np.clip(outcomes + rng.normal(0, 0.15, n), 0.05, 0.95)
    return [
        ModelMarketRecord(
            event_id=f"E{i:03d}",
            model_prob=float(model_probs[i]),
            market_prob=float(market_probs[i]),
            outcome=int(outcomes[i]),
            stat_col="passing_yards",
            player_id=f"P{i % 5:02d}",
            season=2023,
            week=(i % 17) + 1,
            threshold=250.0,
            direction="over",
            market_provider="kalshi",
        )
        for i in range(n)
    ]


class TestBrierScore:
    def test_perfect_brier(self):
        probs = np.array([1.0, 0.0, 1.0, 0.0])
        outcomes = np.array([1, 0, 1, 0])
        assert brier_score(probs, outcomes) == pytest.approx(0.0)

    def test_random_brier(self):
        probs = np.full(1000, 0.5)
        outcomes = np.array([1, 0] * 500)
        assert brier_score(probs, outcomes) == pytest.approx(0.25)

    def test_brier_in_range(self):
        rng = np.random.default_rng(1)
        probs = rng.uniform(0, 1, 100)
        outcomes = rng.integers(0, 2, 100)
        bs = brier_score(probs, outcomes)
        assert 0.0 <= bs <= 1.0


class TestLogLoss:
    def test_low_logloss_good_predictions(self):
        probs = np.array([0.95, 0.05, 0.95, 0.05])
        outcomes = np.array([1, 0, 1, 0])
        assert log_loss(probs, outcomes) < 0.1

    def test_high_logloss_bad_predictions(self):
        probs = np.array([0.05, 0.95, 0.05, 0.95])
        outcomes = np.array([1, 0, 1, 0])
        assert log_loss(probs, outcomes) > 2.0

    def test_logloss_clipping(self):
        probs = np.array([0.0, 1.0])
        outcomes = np.array([1, 0])
        result = log_loss(probs, outcomes)
        assert np.isfinite(result)


class TestBrierSkillScore:
    def test_perfect_bss_vs_market(self):
        probs = np.array([0.95, 0.05])
        market = np.full(2, 0.5)
        outcomes = np.array([1, 0])
        bss = brier_skill_score(probs, outcomes, baseline_probs=market)
        assert bss > 0

    def test_negative_bss_when_worse(self):
        probs = np.full(10, 0.5)
        market = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1])
        outcomes = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        bss = brier_skill_score(probs, outcomes, baseline_probs=market)
        assert bss < 0


class TestCompareModelVsMarket:
    def test_returns_report(self):
        records = _make_records(50)
        report = compare_model_vs_market(records, n_bootstrap=100)
        assert isinstance(report, ComparisonReport)

    def test_n_events_correct(self):
        records = _make_records(40)
        report = compare_model_vs_market(records, n_bootstrap=50)
        assert report.n_events == 40

    def test_model_better_has_positive_bss(self):
        records = _make_records(100, model_better=True, seed=0)
        report = compare_model_vs_market(records, n_bootstrap=100)
        assert report.brier_skill_score > 0

    def test_model_worse_has_negative_bss(self):
        records = _make_records(100, model_better=False, seed=0)
        report = compare_model_vs_market(records, n_bootstrap=100)
        assert report.brier_skill_score < 0

    def test_ci_ordered(self):
        records = _make_records(50)
        report = compare_model_vs_market(records, n_bootstrap=100)
        lo, hi = report.difference_ci
        assert lo <= hi

    def test_model_wins_fraction_in_range(self):
        records = _make_records(50)
        report = compare_model_vs_market(records, n_bootstrap=50)
        assert 0.0 <= report.model_wins_fraction <= 1.0

    def test_stat_col_filter(self):
        records = _make_records(50)
        report_all = compare_model_vs_market(records, n_bootstrap=50)
        report_filtered = compare_model_vs_market(records, n_bootstrap=50,
                                                   stat_col="passing_yards")
        assert report_filtered.n_events == report_all.n_events  # all same stat_col

    def test_provider_filter_no_match(self):
        records = _make_records(20)
        report = compare_model_vs_market(records, n_bootstrap=10,
                                          market_provider="polymarket")
        assert report.n_events == 0  # all records use "kalshi"

    def test_too_few_records(self):
        records = _make_records(1)
        report = compare_model_vs_market(records, n_bootstrap=10)
        assert report.n_events == 1
        assert np.isnan(report.model_brier)

    def test_seasons_populated(self):
        records = _make_records(30)
        report = compare_model_vs_market(records, n_bootstrap=20)
        assert 2023 in report.seasons
