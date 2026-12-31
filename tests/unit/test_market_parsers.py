"""Tests for Kalshi title parsing helpers (threshold, player, stat extraction)."""

import pytest

from nfl_intelligence.markets.kalshi import (
    _extract_player_from_title,
    _extract_stat_from_title,
    _parse_threshold_from_title,
)


class TestParseThreshold:
    def test_plus_suffix_over(self):
        threshold, direction = _parse_threshold_from_title("Mahomes 299.5+ Pass Yds")
        assert threshold == pytest.approx(299.5)
        assert direction == "over"

    def test_over_keyword(self):
        threshold, direction = _parse_threshold_from_title("Henry over 100 Rush Yds")
        assert threshold == pytest.approx(100.0)
        assert direction == "over"

    def test_under_keyword(self):
        threshold, direction = _parse_threshold_from_title("Under 74.5 Rec Yds")
        assert threshold == pytest.approx(74.5)
        assert direction == "under"

    def test_no_threshold(self):
        threshold, direction = _parse_threshold_from_title("Will it snow during the game?")
        assert threshold is None
        assert direction == "over"  # default

    def test_integer_threshold(self):
        threshold, _ = _parse_threshold_from_title("Henry 100+ Rush Yds")
        assert threshold == pytest.approx(100.0)


class TestExtractPlayerFromTitle:
    def test_two_word_name(self):
        name = _extract_player_from_title("Justin Jefferson Rec Yds 74.5+")
        assert "Justin" in name
        assert "Jefferson" in name

    def test_stops_at_lowercase(self):
        name = _extract_player_from_title("Patrick Mahomes pass yards")
        assert "Patrick" in name
        assert "Mahomes" in name
        assert "pass" not in name

    def test_stops_at_digits(self):
        name = _extract_player_from_title("Henry 100+ Rush Yds")
        assert name == "Henry"

    def test_empty_title(self):
        name = _extract_player_from_title("")
        assert name == ""


class TestExtractStatFromTitle:
    def test_passing_yards(self):
        stat = _extract_stat_from_title("Mahomes 299.5+ Pass Yds")
        assert stat == "passing_yards"

    def test_rushing_yards(self):
        stat = _extract_stat_from_title("Henry over 100 Rush Yards")
        assert stat == "rushing_yards"

    def test_receiving_yards(self):
        stat = _extract_stat_from_title("Jefferson 74.5+ Receiving Yards")
        assert stat == "receiving_yards"

    def test_receptions(self):
        stat = _extract_stat_from_title("Jefferson 5.5+ Receptions")
        assert stat == "receptions"

    def test_touchdowns(self):
        stat = _extract_stat_from_title("Henry rushing touchdown over 0.5")
        assert stat == "total_tds"

    def test_interceptions(self):
        stat = _extract_stat_from_title("Will Mahomes throw an interception?")
        assert stat == "interceptions"

    def test_unknown_returns_empty(self):
        stat = _extract_stat_from_title("Will it snow?")
        assert stat == ""
