"""Tests for weather impact modeling."""

import pytest

from nfl_intelligence.weather.impact import (
    WeatherAdjustment,
    WeatherConditions,
    apply_weather_to_projection,
    compute_weather_adjustment,
)


class TestWeatherConditions:
    def test_dome_classmethod(self):
        cond = WeatherConditions.dome()
        assert cond.is_dome
        assert cond.wind_mph == 0.0

    def test_from_dict(self):
        cond = WeatherConditions.from_dict({"temp": 55, "wind": 20, "rain": True})
        assert cond.temperature_f == 55.0
        assert cond.wind_mph == 20.0
        assert cond.is_raining

    def test_from_dict_defaults(self):
        cond = WeatherConditions.from_dict({})
        assert cond.temperature_f == 70.0
        assert not cond.is_dome


class TestComputeWeatherAdjustment:
    def test_dome_no_impact(self):
        adj = compute_weather_adjustment(WeatherConditions.dome())
        assert adj.passing_multiplier == pytest.approx(1.0)
        assert adj.kicking_multiplier == pytest.approx(1.0)
        assert adj.rushing_multiplier == pytest.approx(1.0)
        assert adj.is_dome

    def test_mild_outdoor_no_impact(self):
        cond = WeatherConditions(temperature_f=70.0, wind_mph=5.0, is_dome=False)
        adj = compute_weather_adjustment(cond)
        assert adj.passing_multiplier == pytest.approx(1.0)
        assert adj.impact_level == "none"

    def test_high_wind_reduces_passing(self):
        mild = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=5))
        windy = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=30))
        assert windy.passing_multiplier < mild.passing_multiplier

    def test_high_wind_reduces_kicking_most(self):
        adj = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=30))
        assert adj.kicking_multiplier < adj.passing_multiplier < 1.0

    def test_high_wind_increases_rushing_slightly(self):
        mild = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=5))
        windy = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=20))
        assert windy.rushing_multiplier >= mild.rushing_multiplier

    def test_cold_reduces_all(self):
        warm = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=5))
        cold = compute_weather_adjustment(WeatherConditions(temperature_f=15, wind_mph=5))
        assert cold.passing_multiplier < warm.passing_multiplier
        assert cold.rushing_multiplier < warm.rushing_multiplier

    def test_rain_reduces_passing(self):
        dry = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=5))
        rain = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=5, is_raining=True))
        assert rain.passing_multiplier < dry.passing_multiplier

    def test_snow_reduces_more_than_rain(self):
        rain = compute_weather_adjustment(WeatherConditions(temperature_f=35, wind_mph=5, is_raining=True))
        snow = compute_weather_adjustment(WeatherConditions(temperature_f=30, wind_mph=5, is_snowing=True))
        assert snow.passing_multiplier < rain.passing_multiplier

    def test_multipliers_in_valid_range(self):
        for wind in [0, 10, 20, 30, 40]:
            for temp in [0, 32, 65, 85, 100]:
                adj = compute_weather_adjustment(WeatherConditions(
                    temperature_f=float(temp), wind_mph=float(wind)
                ))
                assert 0.5 <= adj.passing_multiplier <= 1.0
                assert 0.5 <= adj.kicking_multiplier <= 1.0
                assert 0.8 <= adj.rushing_multiplier <= 1.1

    def test_impact_level_dome_none(self):
        adj = compute_weather_adjustment(WeatherConditions.dome())
        assert adj.impact_level == "none"

    def test_impact_level_severe_high_wind(self):
        adj = compute_weather_adjustment(WeatherConditions(temperature_f=20, wind_mph=40, is_snowing=True))
        assert adj.impact_level in {"moderate", "severe"}

    def test_note_contains_condition(self):
        adj = compute_weather_adjustment(WeatherConditions(temperature_f=65, wind_mph=25))
        assert "wind" in adj.note.lower()

    def test_snow_in_note(self):
        adj = compute_weather_adjustment(WeatherConditions(temperature_f=28, wind_mph=10, is_snowing=True))
        assert "snow" in adj.note.lower()

    def test_returns_weather_adjustment_type(self):
        adj = compute_weather_adjustment(WeatherConditions())
        assert isinstance(adj, WeatherAdjustment)


class TestApplyWeather:
    def _windy_adj(self) -> WeatherAdjustment:
        return compute_weather_adjustment(WeatherConditions(temperature_f=50, wind_mph=30))

    def test_qb_passes_reduced_in_wind(self):
        adj = self._windy_adj()
        base = 300.0
        result = apply_weather_to_projection(base, "QB", adj)
        assert result < base

    def test_wr_reduced_in_wind(self):
        adj = self._windy_adj()
        base = 80.0
        result = apply_weather_to_projection(base, "WR", adj)
        assert result < base

    def test_rb_less_affected_than_wr(self):
        adj = self._windy_adj()
        base = 80.0
        rb_result = apply_weather_to_projection(base, "RB", adj)
        wr_result = apply_weather_to_projection(base, "WR", adj)
        assert rb_result >= wr_result

    def test_kicker_most_affected(self):
        adj = self._windy_adj()
        base = 10.0
        k_result = apply_weather_to_projection(base, "K", adj)
        wr_result = apply_weather_to_projection(base, "WR", adj)
        assert k_result <= wr_result

    def test_dome_no_change(self):
        adj = compute_weather_adjustment(WeatherConditions.dome())
        for pos in ("QB", "WR", "TE", "RB", "K"):
            assert apply_weather_to_projection(100.0, pos, adj) == pytest.approx(100.0)

    def test_zero_base_stays_zero(self):
        adj = self._windy_adj()
        assert apply_weather_to_projection(0.0, "WR", adj) == pytest.approx(0.0)

    def test_te_uses_passing_multiplier(self):
        adj = self._windy_adj()
        base = 50.0
        te_result = apply_weather_to_projection(base, "TE", adj)
        qb_result = apply_weather_to_projection(base, "QB", adj)
        assert te_result == pytest.approx(qb_result)
