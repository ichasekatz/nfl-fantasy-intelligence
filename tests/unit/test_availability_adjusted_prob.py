"""Tests for availability-adjusted threshold probability module."""

import pytest

from nfl_intelligence.forecasting.availability import (
    AdjustedProbability,
    AvailabilityEstimate,
    adjust_multiple,
    adjust_threshold_probability,
)


class TestAvailabilityEstimate:
    def test_full_designation(self):
        est = AvailabilityEstimate.from_designation("full")
        assert est.play_probability == pytest.approx(1.0)
        assert est.opportunity_fraction == pytest.approx(1.0)

    def test_out_designation(self):
        est = AvailabilityEstimate.from_designation("out")
        assert est.play_probability == pytest.approx(0.0)
        assert est.opportunity_fraction == pytest.approx(0.0)

    def test_questionable_designation(self):
        est = AvailabilityEstimate.from_designation("questionable")
        assert 0.5 < est.play_probability < 0.9
        assert est.opportunity_fraction < 1.0

    def test_case_insensitive(self):
        est = AvailabilityEstimate.from_designation("Questionable")
        assert est.play_probability > 0.5

    def test_unknown_designation_defaults_full(self):
        est = AvailabilityEstimate.from_designation("some_unknown_status")
        assert est.play_probability == pytest.approx(1.0)

    def test_active_classmethod(self):
        est = AvailabilityEstimate.active(player_id="P001")
        assert est.play_probability == pytest.approx(1.0)
        assert est.player_id == "P001"


class TestAdjustThresholdProbability:
    def test_full_availability_no_adjustment(self):
        availability = AvailabilityEstimate.active()
        result = adjust_threshold_probability(0.65, availability, threshold=200.0)
        assert result.adjusted_prob == pytest.approx(0.65)
        assert not result.adjustment_applied

    def test_out_player_over_becomes_zero(self):
        availability = AvailabilityEstimate.from_designation("out")
        result = adjust_threshold_probability(0.65, availability, direction="over")
        assert result.adjusted_prob == pytest.approx(0.0)
        assert result.adjustment_applied

    def test_out_player_under_becomes_one(self):
        availability = AvailabilityEstimate.from_designation("out")
        result = adjust_threshold_probability(0.35, availability, direction="under", threshold=100.0)
        # Inactive player always goes under any positive threshold
        assert result.adjusted_prob == pytest.approx(1.0)

    def test_questionable_reduces_over_prob(self):
        availability = AvailabilityEstimate.from_designation("questionable")
        result_full = adjust_threshold_probability(0.65, AvailabilityEstimate.active(), threshold=200.0)
        result_q = adjust_threshold_probability(0.65, availability, threshold=200.0)
        assert result_q.adjusted_prob < result_full.adjusted_prob

    def test_adjusted_prob_in_range(self):
        for designation in ["out", "doubtful", "questionable", "probable", "full"]:
            est = AvailabilityEstimate.from_designation(designation)
            result = adjust_threshold_probability(0.70, est, threshold=150.0)
            assert 0.0 <= result.adjusted_prob <= 1.0

    def test_fields_populated(self):
        availability = AvailabilityEstimate.from_designation("questionable", player_id="P1")
        result = adjust_threshold_probability(
            0.60, availability, stat_col="passing_yards",
            threshold=249.5, direction="over"
        )
        assert result.stat_col == "passing_yards"
        assert result.threshold == pytest.approx(249.5)
        assert result.direction == "over"
        assert result.player_id == "P1"
        assert result.conditional_prob == pytest.approx(0.60)

    def test_no_opportunity_scale(self):
        availability = AvailabilityEstimate.from_designation("questionable")
        # Without opportunity scaling, only play_probability matters
        result = adjust_threshold_probability(0.65, availability, opportunity_scales_threshold=False)
        assert result.adjusted_prob == pytest.approx(
            availability.play_probability * 0.65, abs=0.01
        )


class TestAdjustMultiple:
    def test_returns_all_keys(self):
        availability = AvailabilityEstimate.active()
        probs = {"200.0": 0.70, "250.0": 0.55, "300.0": 0.35}
        result = adjust_multiple(probs, availability, stat_col="passing_yards")
        assert set(result.keys()) == {"200.0", "250.0", "300.0"}

    def test_all_values_adjusted_probability_type(self):
        availability = AvailabilityEstimate.from_designation("questionable")
        probs = {"100.0": 0.6, "150.0": 0.4}
        result = adjust_multiple(probs, availability)
        for v in result.values():
            assert isinstance(v, AdjustedProbability)

    def test_decreasing_probs_stay_monotone(self):
        # Higher threshold should have lower prob — verify after adjustment
        availability = AvailabilityEstimate.from_designation("questionable")
        probs = {"100.0": 0.80, "150.0": 0.60, "200.0": 0.35}
        result = adjust_multiple(probs, availability, direction="over")
        vals = [result[k].adjusted_prob for k in ["100.0", "150.0", "200.0"]]
        assert vals[0] > vals[1] > vals[2]
