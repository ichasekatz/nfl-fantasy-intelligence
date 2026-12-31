"""Tests for market-pricing discrepancy engine (roadmap section 10/11)."""

from datetime import datetime

import pytest

from nfl_intelligence.markets.base import MarketContract, MarketProvider, MarketQuote
from nfl_intelligence.markets.discrepancy import (
    DiscrepancyResult,
    compute_discrepancy,
    rank_discrepancies,
)
from nfl_intelligence.markets.matching import MatchedContract


def _make_contract(title: str = "Jefferson rec yds") -> MarketContract:
    return MarketContract(
        contract_id="c001",
        provider=MarketProvider.kalshi,
        title=title,
        player_name_raw="Jefferson",
        threshold_raw=74.5,
        direction_raw="over",
        retrieved_at=datetime(2024, 9, 1),
    )


def _make_matched(confidence: float = 0.9) -> MatchedContract:
    c = _make_contract()
    return MatchedContract(
        contract=c,
        gsis_id="ID001",
        player_name_matched="Justin Jefferson",
        stat_col="receiving_yards",
        threshold=74.5,
        direction="over",
        confidence=confidence,
    )


def _make_quote(
    yes_ask: float = 0.55,
    no_ask: float = 0.48,
    fee_rate: float = 0.07,
) -> MarketQuote:
    return MarketQuote(
        contract_id="c001",
        yes_bid=yes_ask - 0.03,
        yes_ask=yes_ask,
        no_bid=no_ask - 0.03,
        no_ask=no_ask,
        fee_rate=fee_rate,
        retrieved_at=datetime(2024, 9, 1),
    )


class TestComputeDiscrepancy:
    def test_basic_yes_direction(self):
        m = _make_matched()
        q = _make_quote(yes_ask=0.55)
        result = compute_discrepancy(m, model_prob=0.65, model_std=0.05, quote=q, direction="yes")
        assert isinstance(result, DiscrepancyResult)
        assert result.edge == pytest.approx(0.65 - 0.55 / (1 - 0.07), abs=1e-4)

    def test_no_direction(self):
        m = _make_matched()
        q = _make_quote(no_ask=0.40)
        result = compute_discrepancy(m, model_prob=0.3, model_std=0.05, quote=q, direction="no")
        # P(NO) = 0.7, buying NO at 0.40 — should be positive edge
        assert result.edge > 0

    def test_negative_edge_no_signal(self):
        m = _make_matched()
        q = _make_quote(yes_ask=0.80)
        # Model prob 0.65 vs ask 0.80 — negative edge
        result = compute_discrepancy(m, model_prob=0.65, model_std=0.05, quote=q)
        assert result.edge < 0
        assert not result.is_research_signal

    def test_positive_signal_when_confident_edge(self):
        m = _make_matched()
        q = _make_quote(yes_ask=0.45, fee_rate=0.0)
        # Model 0.70 vs ask 0.45 — large edge, low uncertainty
        result = compute_discrepancy(m, model_prob=0.70, model_std=0.02, quote=q)
        assert result.is_research_signal

    def test_low_uncertainty_wont_abstain(self):
        m = _make_matched()
        q = _make_quote(yes_ask=0.45, fee_rate=0.0)
        result = compute_discrepancy(m, model_prob=0.70, model_std=0.001, quote=q)
        assert result.conservative_edge > 0

    def test_high_uncertainty_suppresses_signal(self):
        m = _make_matched()
        q = _make_quote(yes_ask=0.50, fee_rate=0.0)
        # Edge is small but model is very uncertain
        result = compute_discrepancy(m, model_prob=0.55, model_std=0.30, quote=q)
        assert result.conservative_edge < 0

    def test_fee_reduces_net_ev(self):
        m = _make_matched()
        q0 = _make_quote(yes_ask=0.50, fee_rate=0.0)
        q7 = _make_quote(yes_ask=0.50, fee_rate=0.07)
        r0 = compute_discrepancy(m, model_prob=0.65, model_std=0.05, quote=q0)
        r7 = compute_discrepancy(m, model_prob=0.65, model_std=0.05, quote=q7)
        assert r0.net_ev > r7.net_ev


class TestRankDiscrepancies:
    def _make_result(self, net_ev: float, confidence: float, age_s: float = 0.0) -> DiscrepancyResult:
        m = _make_matched(confidence=confidence)
        q = _make_quote()
        r = compute_discrepancy(m, model_prob=0.65, model_std=0.05, quote=q)
        # Override fields for test control
        object.__setattr__(r, "net_ev", net_ev)
        object.__setattr__(r, "quote_age_seconds", age_s)
        return r

    def test_sorted_by_net_ev(self):
        results = [
            self._make_result(net_ev=0.10, confidence=0.9),
            self._make_result(net_ev=0.05, confidence=0.9),
            self._make_result(net_ev=0.15, confidence=0.9),
        ]
        ranked = rank_discrepancies(results)
        net_evs = [r.net_ev for r in ranked]
        assert net_evs == sorted(net_evs, reverse=True)

    def test_low_confidence_filtered(self):
        results = [
            self._make_result(net_ev=0.10, confidence=0.9),
            self._make_result(net_ev=0.20, confidence=0.3),  # low confidence
        ]
        ranked = rank_discrepancies(results, min_confidence=0.6)
        assert all(r.matched.confidence >= 0.6 for r in ranked)

    def test_stale_quotes_filtered(self):
        results = [
            self._make_result(net_ev=0.10, confidence=0.9, age_s=10),
            self._make_result(net_ev=0.20, confidence=0.9, age_s=600),  # stale
        ]
        ranked = rank_discrepancies(results, max_quote_age_seconds=300)
        assert all(r.quote_age_seconds <= 300 for r in ranked)
