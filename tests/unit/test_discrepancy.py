"""Tests for market-pricing discrepancy engine (Section 11)."""

from datetime import datetime, timezone, timedelta

import pytest

from nfl_intelligence.markets.base import MarketContract, MarketProvider, MarketQuote
from nfl_intelligence.markets.matching import MatchedContract
from nfl_intelligence.markets.discrepancy import (
    DiscrepancyResult,
    compute_discrepancy,
    rank_discrepancies,
)


def _make_contract() -> MarketContract:
    return MarketContract(
        contract_id="test-001",
        provider=MarketProvider.kalshi,
        title="Mahomes passing yards over 299.5",
        player_name_raw="Patrick Mahomes",
        stat_col_raw="passing yards",
        threshold_raw=299.5,
        direction_raw="over",
        status="open",
        retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )


def _make_matched(confidence: float = 0.9) -> MatchedContract:
    return MatchedContract(
        contract=_make_contract(),
        gsis_id="00-0033885",
        player_name_matched="Patrick Mahomes",
        stat_col="passing_yards",
        threshold=299.5,
        direction="over",
        confidence=confidence,
    )


def _make_quote(yes_ask: float = 0.55, age_seconds: float = 10) -> MarketQuote:
    return MarketQuote(
        contract_id="test-001",
        yes_bid=0.52,
        yes_ask=yes_ask,
        no_bid=0.42,
        no_ask=0.45,
        fee_rate=0.05,
        liquidity=5000.0,
        retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=age_seconds),
    )


class TestComputeDiscrepancy:
    def test_returns_discrepancy_result(self):
        result = compute_discrepancy(_make_matched(), 0.65, 0.05, _make_quote())
        assert isinstance(result, DiscrepancyResult)

    def test_positive_edge_when_model_above_breakeven(self):
        # yes_ask = 0.40, fee = 0.05 → breakeven = 0.40 / 0.95 ≈ 0.421
        # model_prob = 0.65 → edge = 0.65 - 0.421 > 0
        quote = _make_quote(yes_ask=0.40)
        result = compute_discrepancy(_make_matched(), 0.65, 0.03, quote)
        assert result.edge > 0

    def test_negative_edge_when_model_below_breakeven(self):
        # yes_ask = 0.70, fee = 0.05 → breakeven ≈ 0.737
        # model_prob = 0.50 → edge < 0
        quote = _make_quote(yes_ask=0.70)
        result = compute_discrepancy(_make_matched(), 0.50, 0.03, quote)
        assert result.edge < 0

    def test_research_signal_requires_positive_net_ev(self):
        quote = _make_quote(yes_ask=0.70)
        result = compute_discrepancy(_make_matched(), 0.50, 0.03, quote)
        assert not result.is_research_signal

    def test_research_signal_when_clearly_favorable(self):
        quote = _make_quote(yes_ask=0.30)
        result = compute_discrepancy(_make_matched(), 0.65, 0.02, quote)
        assert result.is_research_signal

    def test_conservative_edge_less_than_edge(self):
        quote = _make_quote(yes_ask=0.40)
        result = compute_discrepancy(_make_matched(), 0.65, 0.05, quote)
        assert result.conservative_edge < result.edge

    def test_no_direction_uses_p_no(self):
        result = compute_discrepancy(_make_matched(), 0.30, 0.05, _make_quote(), direction="no")
        # Buying NO with model_prob=0.30 → p_no = 0.70
        assert result.model_prob == pytest.approx(0.70)

    def test_quote_age_reported(self):
        quote = _make_quote(age_seconds=120)
        result = compute_discrepancy(_make_matched(), 0.60, 0.05, quote)
        assert result.quote_age_seconds >= 100  # approximately 120s


class TestRankDiscrepancies:
    def test_ranked_by_net_ev_descending(self):
        matched = _make_matched(confidence=0.95)
        quote_good = _make_quote(yes_ask=0.30)
        quote_bad = _make_quote(yes_ask=0.70)
        r1 = compute_discrepancy(matched, 0.65, 0.03, quote_good)
        r2 = compute_discrepancy(matched, 0.50, 0.03, quote_bad)
        ranked = rank_discrepancies([r2, r1])
        assert ranked[0].net_ev >= ranked[-1].net_ev

    def test_filters_low_confidence(self):
        matched_low = _make_matched(confidence=0.3)
        matched_high = _make_matched(confidence=0.95)
        quote = _make_quote()
        r1 = compute_discrepancy(matched_low, 0.65, 0.03, quote)
        r2 = compute_discrepancy(matched_high, 0.65, 0.03, quote)
        ranked = rank_discrepancies([r1, r2], min_confidence=0.6)
        assert all(r.matched.confidence >= 0.6 for r in ranked)

    def test_filters_stale_quotes(self):
        matched = _make_matched(confidence=0.9)
        fresh_quote = _make_quote(age_seconds=10)
        stale_quote = _make_quote(age_seconds=400)
        r_fresh = compute_discrepancy(matched, 0.65, 0.03, fresh_quote)
        r_stale = compute_discrepancy(matched, 0.65, 0.03, stale_quote)
        ranked = rank_discrepancies([r_fresh, r_stale], max_quote_age_seconds=300)
        assert all(r.quote_age_seconds <= 300 for r in ranked)

    def test_empty_input_returns_empty(self):
        ranked = rank_discrepancies([])
        assert ranked == []
