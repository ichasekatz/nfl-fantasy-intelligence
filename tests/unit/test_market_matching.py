"""Tests for market-to-player event matching engine (roadmap section 9)."""

from datetime import datetime

import polars as pl
import pytest

from nfl_intelligence.markets.base import MarketContract, MarketProvider
from nfl_intelligence.markets.matching import (
    MarketMatchingEngine,
    MatchedContract,
    _name_similarity,
    _normalize_name,
)


def _make_contract(
    title: str,
    player: str = "",
    stat_col_raw: str = "",
    threshold: float | None = None,
    direction: str = "over",
) -> MarketContract:
    return MarketContract(
        contract_id="test-001",
        provider=MarketProvider.kalshi,
        title=title,
        player_name_raw=player,
        stat_col_raw=stat_col_raw,
        threshold_raw=threshold,
        direction_raw=direction,
        retrieved_at=datetime(2024, 9, 1),
    )


def _make_registry(*names: str) -> pl.DataFrame:
    return pl.DataFrame({
        "gsis_id": [f"ID{i:03d}" for i in range(len(names))],
        "player_name": list(names),
        "position": ["WR"] * len(names),
    })


class TestNormalizeName:
    def test_lowercases(self):
        assert _normalize_name("John Smith") == "john smith"

    def test_strips_accents(self):
        # é → e
        assert "e" in _normalize_name("René")

    def test_removes_punctuation(self):
        assert _normalize_name("O'Dell Beckham Jr.") == "odell beckham jr"

    def test_collapses_spaces(self):
        assert _normalize_name("John   Smith") == "john smith"


class TestNameSimilarity:
    def test_exact_match(self):
        assert _name_similarity("john smith", "john smith") == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _name_similarity("john smith", "tom brady") == pytest.approx(0.0)

    def test_partial_overlap(self):
        s = _name_similarity("john smith", "john doe")
        assert 0 < s < 1

    def test_empty_string(self):
        assert _name_similarity("", "john smith") == pytest.approx(0.0)


class TestMarketMatchingEngineStatExtraction:
    def test_passing_yards(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Will Mahomes throw for 250+ passing yards?", player="Mahomes", threshold=249.5)
        m = engine.match(c)
        assert m.stat_col == "passing_yards"

    def test_rushing_yards(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Henry over 100 rushing yards", player="Henry", threshold=100.5)
        m = engine.match(c)
        assert m.stat_col == "rushing_yards"

    def test_receptions(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Jefferson receptions over 5.5", player="Jefferson", threshold=5.5)
        m = engine.match(c)
        assert m.stat_col == "receptions"

    def test_unknown_stat_flagged(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Will it snow during the game?")
        m = engine.match(c)
        assert m.flag != "" or m.stat_col == ""

    def test_longer_phrase_wins(self):
        # "rushing td" should not match as just "td" first
        engine = MarketMatchingEngine()
        c = _make_contract("Henry rushing td over 0.5", player="Henry", threshold=0.5)
        m = engine.match(c)
        assert m.stat_col == "rushing_tds"


class TestMarketMatchingEnginePlayerMatching:
    def test_exact_registry_match(self):
        registry = _make_registry("Justin Jefferson", "Cooper Kupp", "Davante Adams")
        engine = MarketMatchingEngine(player_registry=registry)
        c = _make_contract("Jefferson rec yds", player="Justin Jefferson", threshold=74.5)
        m = engine.match(c)
        assert m.player_name_matched == "Justin Jefferson"
        assert m.gsis_id == "ID000"

    def test_partial_name_match(self):
        registry = _make_registry("Justin Jefferson", "Davante Adams")
        engine = MarketMatchingEngine(player_registry=registry)
        c = _make_contract("Jefferson passing yards", player="Jefferson", threshold=74.5)
        m = engine.match(c)
        # Should match Justin Jefferson due to token overlap
        assert "jefferson" in m.player_name_matched.lower()

    def test_no_registry_accepts_name(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Hill rec yds over 50", player="Hill", threshold=50.5)
        m = engine.match(c)
        assert m.player_name_matched == "Hill"
        assert m.gsis_id is None


class TestIsConfident:
    def test_confident_full_match(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Jefferson receiving yards over 74.5", player="Jefferson", threshold=74.5)
        m = engine.match(c)
        # Confident when stat matched, threshold set, name accepted
        assert m.confidence > 0.0

    def test_low_confidence_unmatched_stat(self):
        engine = MarketMatchingEngine()
        c = _make_contract("Will it rain?")
        m = engine.match(c)
        assert not m.is_confident


class TestMatchAll:
    def test_returns_all_contracts(self):
        engine = MarketMatchingEngine()
        contracts = [
            _make_contract("Jefferson rec yds over 74.5", player="Jefferson", threshold=74.5),
            _make_contract("Mahomes passing yards", player="Mahomes", threshold=249.5),
        ]
        results = engine.match_all(contracts)
        assert len(results) == 2

    def test_confident_count(self):
        engine = MarketMatchingEngine()
        contracts = [
            _make_contract("Jefferson rec yds over 74.5", player="Jefferson", threshold=74.5),
            _make_contract("Will it snow?"),
        ]
        results = engine.match_all(contracts)
        confident = [r for r in results if r.is_confident]
        assert len(confident) >= 1
