"""Tests for game script modeling."""

import pytest

from nfl_intelligence.schedule.game_script import (
    GameScriptAdjustment,
    apply_game_script_to_projection,
    build_game_script_adjustment,
    spread_to_win_probability,
)


class TestSpreadToWinProbability:
    def test_even_spread_fifty_fifty(self):
        prob = spread_to_win_probability(0.0)
        assert prob == pytest.approx(0.5)

    def test_favorite_above_fifty(self):
        prob = spread_to_win_probability(-7.0)
        assert prob > 0.5

    def test_underdog_below_fifty(self):
        prob = spread_to_win_probability(7.0)
        assert prob < 0.5

    def test_in_range(self):
        for spread in [-21, -7, 0, 7, 21]:
            prob = spread_to_win_probability(float(spread))
            assert 0.0 < prob < 1.0

    def test_symmetry(self):
        prob_fav = spread_to_win_probability(-7.0)
        prob_dog = spread_to_win_probability(7.0)
        assert prob_fav + prob_dog == pytest.approx(1.0, abs=1e-6)

    def test_large_favorite(self):
        prob = spread_to_win_probability(-21.0)
        assert prob > 0.90


class TestBuildGameScriptAdjustment:
    def test_returns_adjustment(self):
        adj = build_game_script_adjustment("KC", "LV", -7.0)
        assert isinstance(adj, GameScriptAdjustment)

    def test_favorite_win_prob_above_fifty(self):
        adj = build_game_script_adjustment("KC", "LV", -7.0)
        assert adj.win_probability > 0.5

    def test_underdog_win_prob_below_fifty(self):
        adj = build_game_script_adjustment("LV", "KC", 7.0)
        assert adj.win_probability < 0.5

    def test_heavy_favorite_label(self):
        adj = build_game_script_adjustment("KC", "LV", -14.0)
        assert adj.expected_game_script == "heavy_favorite"

    def test_heavy_underdog_label(self):
        adj = build_game_script_adjustment("LV", "KC", 14.0)
        assert adj.expected_game_script == "heavy_underdog"

    def test_toss_up_label(self):
        adj = build_game_script_adjustment("NE", "MIA", 0.0)
        assert adj.expected_game_script == "toss_up"

    def test_favorite_rb_multiplier_above_one(self):
        adj = build_game_script_adjustment("KC", "LV", -14.0)
        assert adj.rb_opportunity_multiplier > 1.0

    def test_underdog_wr_multiplier_above_one(self):
        adj = build_game_script_adjustment("LV", "KC", 14.0)
        assert adj.wr_opportunity_multiplier > 1.0

    def test_favorite_wr_multiplier_below_one(self):
        adj = build_game_script_adjustment("KC", "LV", -14.0)
        assert adj.wr_opportunity_multiplier < 1.0

    def test_note_contains_spread(self):
        adj = build_game_script_adjustment("KC", "LV", -7.0)
        assert "-7.0" in adj.note or "7" in adj.note

    def test_team_opponent_stored(self):
        adj = build_game_script_adjustment("KC", "LV", -7.0)
        assert adj.team == "KC"
        assert adj.opponent == "LV"


class TestApplyGameScript:
    def _adj(self, spread: float) -> GameScriptAdjustment:
        return build_game_script_adjustment("KC", "LV", spread)

    def test_wr_benefits_from_underdog(self):
        adj = self._adj(14.0)
        base = 80.0
        adjusted = apply_game_script_to_projection(base, "WR", adj)
        assert adjusted > base

    def test_wr_hurt_by_heavy_favorite(self):
        adj = self._adj(-14.0)
        base = 80.0
        adjusted = apply_game_script_to_projection(base, "WR", adj)
        assert adjusted < base

    def test_rb_benefits_from_heavy_favorite(self):
        adj = self._adj(-14.0)
        base = 60.0
        adjusted = apply_game_script_to_projection(base, "RB", adj)
        assert adjusted > base

    def test_rb_hurt_by_heavy_underdog(self):
        adj = self._adj(14.0)
        base = 60.0
        adjusted = apply_game_script_to_projection(base, "RB", adj)
        assert adjusted < base

    def test_toss_up_no_change(self):
        adj = self._adj(0.0)
        for pos in ("WR", "RB", "QB"):
            base = 100.0
            adjusted = apply_game_script_to_projection(base, pos, adj)
            assert adjusted == pytest.approx(base, rel=0.01)

    def test_kicker_no_adjustment(self):
        adj = self._adj(-14.0)
        base = 10.0
        adjusted = apply_game_script_to_projection(base, "K", adj)
        assert adjusted == pytest.approx(base)

    def test_zero_base_stays_zero(self):
        adj = self._adj(-14.0)
        assert apply_game_script_to_projection(0.0, "WR", adj) == pytest.approx(0.0)

    def test_te_uses_wr_multiplier(self):
        adj = self._adj(14.0)
        base = 50.0
        adj_wr = apply_game_script_to_projection(base, "WR", adj)
        adj_te = apply_game_script_to_projection(base, "TE", adj)
        assert adj_wr == pytest.approx(adj_te)
