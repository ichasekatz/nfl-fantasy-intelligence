"""Weather context features and impact modeling."""

from nfl_intelligence.weather.impact import (
    WeatherAdjustment,
    WeatherConditions,
    apply_weather_to_projection,
    compute_weather_adjustment,
)

__all__ = [
    "WeatherAdjustment",
    "WeatherConditions",
    "apply_weather_to_projection",
    "compute_weather_adjustment",
]
