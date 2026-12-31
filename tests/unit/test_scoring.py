"""Unit tests for the fantasy scoring engine.

Verifies that ScoringRules presets and FantasyCalculator produce correct
fantasy points for known stat lines. These tests serve as regression checks
for the scoring validation step in the ingestion pipeline.
"""

from __future__ import annotations

import pytest

from nfl_intelligence.fantasy_scoring import FantasyCalculator, ScoringRules


class TestScoringRulesPresets:
    """Tests for ScoringRules factory methods."""

    def test_standard_has_zero_reception_points(self):
        """Standard scoring has 0 reception points."""
        rules = ScoringRules.standard()
        assert rules.reception_points == pytest.approx(0.0)

    def test_half_ppr_has_half_reception_points(self):
        """Half-PPR has 0.5 reception points."""
        rules = ScoringRules.half_ppr()
        assert rules.reception_points == pytest.approx(0.5)

    def test_full_ppr_has_one_reception_point(self):
        """Full PPR has 1.0 reception points."""
        rules = ScoringRules.full_ppr()
        assert rules.reception_points == pytest.approx(1.0)

    def test_six_point_passing_td(self):
        """Six-point passing TD variant has 6.0 TD points."""
        rules = ScoringRules.six_point_passing_td()
        assert rules.passing_td_points == pytest.approx(6.0)

    def test_te_premium_adds_bonus(self):
        """TE premium adds 0.5 to TE reception points by default."""
        base = ScoringRules.half_ppr()
        te = ScoringRules.te_premium(base, te_bonus=0.5)
        assert te.te_reception_bonus == pytest.approx(0.5)


class TestFantasyCalculatorKnownGames:
    """Tests against known fantasy-score benchmarks for real-game stat lines."""

    def test_qb_typical_game_half_ppr(self):
        """Verify QB scoring: 285 pass yards, 2 TD, 1 INT, 25 rush yards, 1 rush TD."""
        # Expected: 285*0.04 + 2*4 + 1*(-2) + 25*0.1 + 1*6
        #         = 11.4 + 8 - 2 + 2.5 + 6 = 25.9
        rules = ScoringRules.half_ppr()
        calc = FantasyCalculator(rules)
        pts = calc.calculate({
            "pass_yards": 285, "pass_tds": 2, "interceptions": 1,
            "rush_yards": 25, "rush_tds": 1,
        })
        assert pts == pytest.approx(25.9, abs=0.01)

    def test_wr_typical_game_half_ppr(self):
        """Verify WR scoring: 6 rec, 82 yards, 1 TD, half-PPR."""
        # Expected: 6*0.5 + 82*0.1 + 1*6 = 3 + 8.2 + 6 = 17.2
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({"receptions": 6, "recv_yards": 82, "recv_tds": 1})
        assert pts == pytest.approx(17.2, abs=0.01)

    def test_rb_workhorse_standard_scoring(self):
        """Verify RB scoring: 22 carries, 110 yards, 1 TD, 3 rec, 18 recv yards."""
        # Expected (standard): 110*0.1 + 1*6 + 0*3 + 18*0.1 = 11 + 6 + 0 + 1.8 = 18.8
        calc = FantasyCalculator(ScoringRules.standard())
        pts = calc.calculate({
            "rush_attempts": 22, "rush_yards": 110, "rush_tds": 1,
            "receptions": 3, "recv_yards": 18,
        })
        assert pts == pytest.approx(18.8, abs=0.01)

    def test_zero_stats_zero_points(self):
        """A player with no stats scores 0 fantasy points."""
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({})
        assert pts == pytest.approx(0.0)

    def test_fumble_lost_subtracts_points(self):
        """Fumble lost subtracts 2 points."""
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts_no_fumble = calc.calculate({"rush_yards": 100, "rush_tds": 1})
        pts_with_fumble = calc.calculate({"rush_yards": 100, "rush_tds": 1, "fumbles_lost": 1})
        assert pts_no_fumble - pts_with_fumble == pytest.approx(2.0, abs=0.01)

    def test_full_ppr_gives_more_points_than_standard(self):
        """Full PPR always gives >= points vs standard for a player with receptions."""
        stats = {"receptions": 5, "recv_yards": 60, "recv_tds": 0}
        pts_std = FantasyCalculator(ScoringRules.standard()).calculate(stats)
        pts_ppr = FantasyCalculator(ScoringRules.full_ppr()).calculate(stats)
        assert pts_ppr > pts_std

    def test_six_point_td_qb_vs_four_point(self):
        """Six-point passing TD variant gives 2 more points per passing TD than 4-pt."""
        stats = {"pass_yards": 250, "pass_tds": 2}
        pts_4pt = FantasyCalculator(ScoringRules.half_ppr()).calculate(stats)
        pts_6pt = FantasyCalculator(ScoringRules.six_point_passing_td()).calculate(stats)
        # 2 extra pts × 2 TDs = 4 extra points
        assert pts_6pt - pts_4pt == pytest.approx(4.0, abs=0.01)
