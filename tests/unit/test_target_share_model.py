"""Tests for target share prediction model."""

import pytest

from nfl_intelligence.opportunity.target_share_model import (
    TargetShareForecast,
    forecast_multiple_players,
    forecast_target_share,
)


class TestForecastTargetShare:
    def test_returns_forecast(self):
        result = forecast_target_share([0.20, 0.25, 0.22, 0.18])
        assert isinstance(result, TargetShareForecast)

    def test_predicted_share_in_range(self):
        result = forecast_target_share([0.25, 0.28, 0.22, 0.30])
        assert 0.0 <= result.predicted_share <= 1.0

    def test_ci_ordered(self):
        result = forecast_target_share([0.25, 0.28, 0.22, 0.30])
        assert result.confidence_low <= result.predicted_share <= result.confidence_high

    def test_empty_history_returns_zero(self):
        result = forecast_target_share([])
        assert result.predicted_share == 0.0
        assert result.warning is not None

    def test_zero_availability_gives_zero_share(self):
        result = forecast_target_share([0.25, 0.30], availability_factor=0.0)
        assert result.predicted_share == pytest.approx(0.0)

    def test_full_availability_no_reduction(self):
        result_full = forecast_target_share([0.25, 0.30], availability_factor=1.0)
        result_limited = forecast_target_share([0.25, 0.30], availability_factor=0.7)
        assert result_full.predicted_share > result_limited.predicted_share

    def test_snap_pct_reduces_share(self):
        shares = [0.30, 0.28, 0.25]
        result_full = forecast_target_share(shares, historical_snaps=[1.0, 1.0, 1.0])
        result_limited = forecast_target_share(shares, historical_snaps=[0.5, 0.5, 0.5])
        assert result_full.predicted_share > result_limited.predicted_share

    def test_few_games_has_warning(self):
        result = forecast_target_share([0.25])
        assert result.warning is not None

    def test_enough_games_no_warning(self):
        result = forecast_target_share([0.25, 0.28, 0.22, 0.30])
        assert result.warning is None

    def test_player_id_in_forecast(self):
        result = forecast_target_share([0.25, 0.30], player_id="P001")
        assert result.player_id == "P001"

    def test_season_week_in_forecast(self):
        result = forecast_target_share([0.25, 0.30], season=2024, week=10)
        assert result.season == 2024
        assert result.week == 10

    def test_ewm_share_in_range(self):
        result = forecast_target_share([0.20, 0.30, 0.25])
        assert 0.0 <= result.ewm_share <= 1.0

    def test_model_identifier_set(self):
        result = forecast_target_share([0.25, 0.30])
        assert result.model == "ewm_snap_adjusted"

    def test_high_share_history_gives_high_pred(self):
        low = forecast_target_share([0.05, 0.08, 0.06])
        high = forecast_target_share([0.35, 0.38, 0.32])
        assert high.predicted_share > low.predicted_share

    def test_clamps_above_one(self):
        result = forecast_target_share([1.0, 1.0, 1.0])
        assert result.predicted_share <= 1.0

    def test_clamps_below_zero(self):
        result = forecast_target_share([0.0, 0.0, 0.0])
        assert result.predicted_share >= 0.0


class TestForecastMultiplePlayers:
    def test_returns_list(self):
        hists = {"P1": [0.20, 0.25], "P2": [0.15, 0.18]}
        result = forecast_multiple_players(hists)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_all_forecast_type(self):
        hists = {"P1": [0.20], "P2": [0.15]}
        result = forecast_multiple_players(hists)
        for fc in result:
            assert isinstance(fc, TargetShareForecast)

    def test_availability_applied(self):
        hists = {"P1": [0.30, 0.28, 0.32]}
        result_full = forecast_multiple_players(hists, availability={"P1": 1.0})
        result_q = forecast_multiple_players(hists, availability={"P1": 0.65})
        full_pred = result_full[0].predicted_share
        q_pred = result_q[0].predicted_share
        assert full_pred > q_pred

    def test_empty_histories_safe(self):
        result = forecast_multiple_players({})
        assert result == []

    def test_snap_histories_applied(self):
        hists = {"P1": [0.30, 0.28]}
        result_full = forecast_multiple_players(hists, snap_histories={"P1": [1.0, 1.0]})
        result_half = forecast_multiple_players(hists, snap_histories={"P1": [0.5, 0.5]})
        assert result_full[0].predicted_share > result_half[0].predicted_share
