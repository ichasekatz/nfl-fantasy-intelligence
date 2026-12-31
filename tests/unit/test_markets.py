"""Tests for market matching, discrepancy, and base abstractions."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from nfl_intelligence.markets.base import MarketContract, MarketProvider, MarketQuote
from nfl_intelligence.markets.discrepancy import compute_discrepancy, rank_discrepancies
from nfl_intelligence.markets.kalshi import (
    _extract_player_from_title,
    _extract_stat_from_title,
    _parse_threshold_from_title,
)
from nfl_intelligence.markets.matching import (
    MarketMatchingEngine,
    MatchedContract,
    _name_similarity,
    _normalize_name,
)


def _make_contract(
    title: str = "Patrick Mahomes 299.5+ Pass Yds",
    player: str = "Patrick Mahomes",
    stat: str = "passing_yards",
    threshold: float = 299.5,
    provider: MarketProvider = MarketProvider.kalshi,
) -> MarketContract:
    return MarketContract(
        contract_id="TEST_MARKET_001",
        provider=provider,
        title=title,
        player_name_raw=player,
        stat_col_raw=stat,
        threshold_raw=threshold,
        direction_raw="over",
    )


def _make_quote(
    yes_ask: float = 0.55,
    yes_bid: float = 0.50,
    fee_rate: float = 0.07,
    age_seconds: float = 10.0,
) -> MarketQuote:
    return MarketQuote(
        contract_id="TEST_MARKET_001",
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=round(1 - yes_ask, 4),
        no_ask=round(1 - yes_bid, 4),
        fee_rate=fee_rate,
        retrieved_at=datetime.utcnow() - timedelta(seconds=age_seconds),
    )


class TestMarketQuote:
    def test_midpoint(self) -> None:
        """Midpoint should be (bid + ask) / 2."""
        q = _make_quote(yes_bid=0.50, yes_ask=0.60)
        assert q.midpoint == pytest.approx(0.55)

    def test_implied_prob_yes_buy(self) -> None:
        """Break-even prob for YES buy should be ask / (1 - fee)."""
        q = _make_quote(yes_ask=0.55, fee_rate=0.07)
        expected = 0.55 / (1 - 0.07)
        assert q.implied_probability_yes_buy() == pytest.approx(expected, rel=1e-4)

    def test_no_bid_complements_yes_ask(self) -> None:
        """no_bid + yes_ask should sum to ~1 (spread across both sides)."""
        q = _make_quote(yes_bid=0.52, yes_ask=0.58)
        assert abs(q.no_bid + q.yes_ask - 1.0) < 0.01


class TestKalshiParsing:
    def test_parse_threshold_over(self) -> None:
        """Should extract 299.5 and 'over' from '299.5+'."""
        t, d = _parse_threshold_from_title("Patrick Mahomes 299.5+ Pass Yds")
        assert t == pytest.approx(299.5)
        assert d == "over"

    def test_parse_threshold_under(self) -> None:
        """Should extract 49.5 and 'under'."""
        t, d = _parse_threshold_from_title("Josh Jacobs Under 49.5 Rush Yds")
        assert t == pytest.approx(49.5)
        assert d == "under"

    def test_extract_player_mahomes(self) -> None:
        """Should extract 'Patrick Mahomes' as player name."""
        player = _extract_player_from_title("Patrick Mahomes 299.5+ Pass Yds")
        assert "Mahomes" in player

    def test_extract_stat_passing_yards(self) -> None:
        """Should recognize 'Pass Yds' as passing_yards."""
        assert _extract_stat_from_title("Patrick Mahomes 299.5+ Pass Yds") == "passing_yards"

    def test_extract_stat_receptions(self) -> None:
        """Should recognize 'Receptions' as receptions."""
        assert _extract_stat_from_title("Davante Adams 6+ Receptions") == "receptions"


class TestNameNormalization:
    def test_strips_accents(self) -> None:
        assert _normalize_name("Señor García") == "senor garcia"

    def test_lowercases(self) -> None:
        assert _normalize_name("PATRICK MAHOMES") == "patrick mahomes"

    def test_similarity_exact(self) -> None:
        assert _name_similarity("patrick mahomes", "patrick mahomes") == pytest.approx(1.0)

    def test_similarity_partial(self) -> None:
        s = _name_similarity("patrick mahomes", "mahomes patrick")
        assert s == pytest.approx(1.0)  # same tokens

    def test_similarity_different(self) -> None:
        s = _name_similarity("patrick mahomes", "josh allen")
        assert s == pytest.approx(0.0)


class TestMarketMatchingEngine:
    def _registry(self) -> pl.DataFrame:
        return pl.DataFrame({
            "gsis_id": ["00-0033873", "00-0036442"],
            "player_name": ["Patrick Mahomes", "Josh Allen"],
            "position": ["QB", "QB"],
        })

    def test_match_known_player(self) -> None:
        """Should match Mahomes contract to known player."""
        engine = MarketMatchingEngine(player_registry=self._registry())
        contract = _make_contract(player="Patrick Mahomes", stat="passing_yards")
        result = engine.match(contract)
        assert "Mahomes" in result.player_name_matched
        assert result.stat_col == "passing_yards"

    def test_confidence_high_for_known_player(self) -> None:
        """Known player should have confidence >= 0.6."""
        engine = MarketMatchingEngine(player_registry=self._registry())
        result = engine.match(_make_contract())
        assert result.confidence >= 0.6

    def test_flag_on_unknown_player(self) -> None:
        """Unknown player should be flagged."""
        engine = MarketMatchingEngine(player_registry=self._registry())
        contract = _make_contract(player="Unknown Player XYZ")
        result = engine.match(contract)
        assert result.flag != ""

    def test_no_registry_accepts_name(self) -> None:
        """With no registry, name should be accepted with moderate confidence."""
        engine = MarketMatchingEngine(player_registry=None)
        result = engine.match(_make_contract())
        assert result.confidence > 0.0


class TestComputeDiscrepancy:
    def test_positive_edge_when_model_beats_market(self) -> None:
        """When model prob > ask price, edge should be positive."""
        contract = _make_contract()
        matched = MatchedContract(
            contract=contract,
            gsis_id="00-0033873",
            player_name_matched="Patrick Mahomes",
            stat_col="passing_yards",
            threshold=299.5,
            direction="over",
            confidence=0.9,
        )
        quote = _make_quote(yes_ask=0.45, fee_rate=0.07)
        result = compute_discrepancy(matched, model_prob=0.65, model_std=0.05, quote=quote)
        assert result.edge > 0

    def test_negative_edge_when_market_beats_model(self) -> None:
        """When model prob < breakeven, edge should be negative."""
        contract = _make_contract()
        matched = MatchedContract(
            contract=contract,
            gsis_id=None,
            player_name_matched="Patrick Mahomes",
            stat_col="passing_yards",
            threshold=299.5,
            direction="over",
            confidence=0.9,
        )
        quote = _make_quote(yes_ask=0.80, fee_rate=0.07)
        result = compute_discrepancy(matched, model_prob=0.40, model_std=0.05, quote=quote)
        assert result.edge < 0

    def test_probability_clamped_to_01(self) -> None:
        """model_prob inputs in [0,1] should produce valid edge."""
        contract = _make_contract()
        matched = MatchedContract(
            contract=contract, gsis_id=None, player_name_matched="Test", stat_col="passing_yards",
            threshold=100.0, direction="over", confidence=0.8,
        )
        quote = _make_quote(yes_ask=0.50, fee_rate=0.07)
        for prob in [0.0, 0.5, 1.0]:
            result = compute_discrepancy(matched, model_prob=prob, model_std=0.05, quote=quote)
            assert -2.0 < result.net_ev < 2.0


class TestRankDiscrepancies:
    def test_filters_low_confidence(self) -> None:
        """Results with confidence < min_confidence should be excluded."""
        contract = _make_contract()
        matched_low = MatchedContract(
            contract=contract, gsis_id=None, player_name_matched="?", stat_col="passing_yards",
            threshold=100.0, direction="over", confidence=0.3,
        )
        matched_high = MatchedContract(
            contract=contract, gsis_id=None, player_name_matched="Mahomes", stat_col="passing_yards",
            threshold=100.0, direction="over", confidence=0.9,
        )
        quote = _make_quote()
        low = compute_discrepancy(matched_low, 0.6, 0.05, quote)
        high = compute_discrepancy(matched_high, 0.6, 0.05, quote)
        ranked = rank_discrepancies([low, high], min_confidence=0.6)
        assert all(r.matched.confidence >= 0.6 for r in ranked)
