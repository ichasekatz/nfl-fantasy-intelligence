"""Tests for the unified pre-game context adjustment pipeline (Phase D)."""

import pytest

from nfl_intelligence.forecasting.context_pipeline import (
    AdjustedProjection,
    ContextAdjustmentPipeline,
    GameContext,
    WeatherContext,
)


def _make_context(**kwargs) -> GameContext:
    defaults = {
        "team": "KC",
        "opponent": "LV",
        "point_spread": 0.0,
        "weather": WeatherContext(temperature_f=65, wind_mph=5),
        "injury_designation": "full",
        "season": 2023,
        "week": 10,
    }
    defaults.update(kwargs)
    return GameContext(**defaults)


class TestContextAdjustmentPipeline:
    def setup_method(self):
        self.pipeline = ContextAdjustmentPipeline()

    def test_returns_adjusted_projection(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 15.0, ctx)
        assert isinstance(result, AdjustedProjection)

    def test_base_proj_stored(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 15.0, ctx)
        assert result.base_projection == 15.0

    def test_adjusted_proj_non_negative(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 10.0, ctx)
        assert result.adjusted_projection >= 0.0

    def test_all_multiplier_keys_present(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 10.0, ctx)
        for key in ("game_script", "weather", "availability"):
            assert key in result.multipliers

    def test_full_designation_keeps_opportunity(self):
        ctx = _make_context(injury_designation="full")
        result = self.pipeline.adjust("P01", "WR", 10.0, ctx)
        assert result.play_probability == pytest.approx(1.0)

    def test_out_designation_zeroes_projection(self):
        ctx = _make_context(injury_designation="out")
        result = self.pipeline.adjust("P01", "WR", 10.0, ctx)
        assert result.adjusted_projection == pytest.approx(0.0, abs=0.01)

    def test_dome_weather_multiplier_one(self):
        ctx = _make_context(weather=WeatherContext(is_dome=True))
        result = self.pipeline.adjust("P01", "QB", 20.0, ctx)
        assert result.multipliers["weather"] == pytest.approx(1.0)

    def test_high_wind_reduces_qb(self):
        ctx_calm = _make_context(weather=WeatherContext(wind_mph=0))
        ctx_windy = _make_context(weather=WeatherContext(wind_mph=35))
        r_calm = self.pipeline.adjust("P01", "QB", 20.0, ctx_calm)
        r_windy = self.pipeline.adjust("P01", "QB", 20.0, ctx_windy)
        assert r_windy.adjusted_projection < r_calm.adjusted_projection

    def test_heavy_favorite_rb_gets_boost(self):
        ctx_fav = _make_context(point_spread=-14.0)
        ctx_even = _make_context(point_spread=0.0)
        r_fav = self.pipeline.adjust("P01", "RB", 10.0, ctx_fav)
        r_even = self.pipeline.adjust("P01", "RB", 10.0, ctx_even)
        assert r_fav.adjusted_projection > r_even.adjusted_projection

    def test_heavy_underdog_wr_gets_boost(self):
        ctx_dog = _make_context(point_spread=14.0)
        ctx_even = _make_context(point_spread=0.0)
        r_dog = self.pipeline.adjust("P01", "WR", 10.0, ctx_dog)
        r_even = self.pipeline.adjust("P01", "WR", 10.0, ctx_even)
        assert r_dog.adjusted_projection > r_even.adjusted_projection

    def test_total_multiplier_product_of_factors(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 10.0, ctx)
        expected = 1.0
        for v in result.multipliers.values():
            expected *= v
        assert result.total_multiplier() == pytest.approx(expected, rel=0.01)

    def test_adjust_multiple_returns_list(self):
        ctx = _make_context()
        players = [("P01", "WR", 15.0), ("P02", "RB", 10.0), ("P03", "QB", 22.0)]
        results = self.pipeline.adjust_multiple(players, ctx)
        assert len(results) == 3

    def test_adjust_multiple_preserves_order(self):
        ctx = _make_context()
        players = [("P01", "WR", 15.0), ("P02", "K", 7.0)]
        results = self.pipeline.adjust_multiple(players, ctx)
        assert results[0].player_id == "P01"
        assert results[1].player_id == "P02"

    def test_kicker_passthrough_on_neutral(self):
        ctx = _make_context(point_spread=0.0, weather=WeatherContext(is_dome=True))
        result = self.pipeline.adjust("P01", "K", 7.0, ctx)
        # With toss-up and dome, all multipliers ~1.0 → adjusted ≈ base
        assert result.adjusted_projection == pytest.approx(7.0, rel=0.05)

    def test_zero_base_projection_stays_zero(self):
        ctx = _make_context()
        result = self.pipeline.adjust("P01", "WR", 0.0, ctx)
        assert result.adjusted_projection == pytest.approx(0.0, abs=1e-6)
