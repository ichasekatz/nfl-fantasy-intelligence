"""Tests for fantasy scoring rules and calculator."""

import tempfile
from pathlib import Path

import polars as pl
import pytest

from nfl_intelligence.fantasy_scoring.calculator import FantasyCalculator
from nfl_intelligence.fantasy_scoring.rules import ScoringConfigError, ScoringRules


# ── ScoringRules ─────────────────────────────────────────────────────────────

class TestScoringRulesPresets:
    def test_standard_zero_reception_points(self):
        rules = ScoringRules.standard()
        assert rules.reception_points == 0.0

    def test_half_ppr(self):
        rules = ScoringRules.half_ppr()
        assert rules.reception_points == 0.5

    def test_full_ppr(self):
        rules = ScoringRules.full_ppr()
        assert rules.reception_points == 1.0

    def test_te_premium_adds_bonus(self):
        rules = ScoringRules.te_premium(te_bonus=0.5)
        assert rules.te_reception_bonus == 0.5
        assert rules.reception_points == 0.5  # from half_ppr default

    def test_te_premium_with_explicit_base(self):
        base = ScoringRules.full_ppr()
        rules = ScoringRules.te_premium(base=base, te_bonus=1.0)
        assert rules.reception_points == 1.0
        assert rules.te_reception_bonus == 1.0

    def test_six_point_passing_td(self):
        rules = ScoringRules.six_point_passing_td()
        assert rules.passing_td_points == 6.0

    def test_to_dict_round_trip(self):
        rules = ScoringRules.half_ppr()
        d = rules.to_dict()
        assert d["reception_points"] == 0.5
        assert isinstance(d, dict)

    def test_from_yaml(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write("reception_points: 1.0\npassing_td_points: 6.0\n")
            path = Path(f.name)
        rules = ScoringRules.from_yaml(path)
        assert rules.reception_points == 1.0
        assert rules.passing_td_points == 6.0

    def test_from_yaml_missing_file(self):
        with pytest.raises(ScoringConfigError, match="not found"):
            ScoringRules.from_yaml(Path("/no/such/file.yaml"))

    def test_from_yaml_unknown_key(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write("bogus_field: 999\n")
            path = Path(f.name)
        with pytest.raises(ScoringConfigError, match="Unknown scoring fields"):
            ScoringRules.from_yaml(path)


# ── FantasyCalculator.calculate (dict) ───────────────────────────────────────

class TestFantasyCalculatorDict:
    def test_basic_qb_half_ppr(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({
            "pass_yards": 300,
            "pass_tds": 2,
            "receptions": 0,
        })
        # 300*0.04 + 2*4 = 12 + 8 = 20
        assert pts == pytest.approx(20.0)

    def test_negative_interception(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({"interceptions": 2})
        assert pts == pytest.approx(-4.0)

    def test_rb_rush_and_recv(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({
            "rush_yards": 100,
            "rush_tds": 1,
            "receptions": 4,
            "recv_yards": 30,
        })
        # 100*0.1 + 6 + 4*0.5 + 30*0.1 = 10 + 6 + 2 + 3 = 21
        assert pts == pytest.approx(21.0)

    def test_te_premium_applied(self):
        calc = FantasyCalculator(ScoringRules.te_premium(te_bonus=0.5))
        pts_te = calc.calculate({"receptions": 6, "position": "TE"})
        pts_wr = calc.calculate({"receptions": 6, "position": "WR"})
        # TE gets +6*0.5=3 bonus
        assert pts_te == pytest.approx(pts_wr + 3.0)

    def test_fumble_lost_negative(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({"fumbles_lost": 1})
        assert pts == pytest.approx(-2.0)

    def test_two_point_conversion(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({"two_point_conversions": 1})
        assert pts == pytest.approx(2.0)

    def test_missing_keys_treated_as_zero(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        pts = calc.calculate({})
        assert pts == pytest.approx(0.0)

    def test_passing_yard_bonus(self):
        rules = ScoringRules(
            passing_yards_bonus_threshold=300.0,
            passing_yards_bonus_points=3.0,
        )
        calc = FantasyCalculator(rules)
        pts_above = calc.calculate({"pass_yards": 350})
        pts_below = calc.calculate({"pass_yards": 299})
        assert pts_above - pts_below == pytest.approx(3.0 + 350 * rules.passing_yards_per_point - 299 * rules.passing_yards_per_point)


# ── FantasyCalculator.calculate_dataframe ────────────────────────────────────

class TestFantasyCalculatorDataFrame:
    def _make_df(self) -> pl.DataFrame:
        return pl.DataFrame({
            "rush_yards": [100.0, 50.0],
            "rush_tds": [1, 0],
            "receptions": [2, 5],
            "recv_yards": [20.0, 60.0],
            "position": ["RB", "WR"],
        })

    def test_adds_fantasy_points_column(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        result = calc.calculate_dataframe(self._make_df())
        assert "fantasy_points" in result.columns

    def test_correct_row_count(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        df = self._make_df()
        result = calc.calculate_dataframe(df)
        assert len(result) == 2

    def test_values_match_dict_calculator(self):
        rules = ScoringRules.half_ppr()
        calc = FantasyCalculator(rules)
        df = self._make_df()
        result = calc.calculate_dataframe(df)
        for i, row in enumerate(df.to_dicts()):
            expected = calc.calculate(row)
            actual = result["fantasy_points"][i]
            assert actual == pytest.approx(expected, abs=0.001)

    def test_missing_columns_treated_as_zero(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        df = pl.DataFrame({"receptions": [3]})
        result = calc.calculate_dataframe(df)
        # 3 * 0.5 = 1.5
        assert result["fantasy_points"][0] == pytest.approx(1.5)


# ── validate_against_known ────────────────────────────────────────────────────

class TestValidateAgainstKnown:
    def test_perfect_match(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        df = pl.DataFrame({
            "computed": [10.0, 20.0],
            "known": [10.0, 20.0],
        })
        metrics = calc.validate_against_known(df, "known", "computed")
        assert metrics["mae"] == pytest.approx(0.0)
        assert metrics["pct_within_tolerance"] == pytest.approx(1.0)

    def test_nonzero_error(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        df = pl.DataFrame({
            "computed": [10.0, 20.0],
            "known": [12.0, 20.0],
        })
        metrics = calc.validate_against_known(df, "known", "computed", tolerance=0.1)
        assert metrics["mae"] == pytest.approx(1.0)
        assert metrics["pct_within_tolerance"] == pytest.approx(0.5)

    def test_empty_df(self):
        calc = FantasyCalculator(ScoringRules.half_ppr())
        df = pl.DataFrame({"computed": pl.Series([], dtype=pl.Float64),
                           "known": pl.Series([], dtype=pl.Float64)})
        metrics = calc.validate_against_known(df, "known", "computed")
        assert metrics["n_rows"] == 0.0
