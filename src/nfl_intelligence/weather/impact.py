"""Weather impact modeling for NFL player projections.

Adjusts player projections based on pregame weather conditions:
- Wind: reduces passing game, slightly benefits run game
- Precipitation: reduces passing/kicking accuracy
- Temperature: extreme cold reduces efficiency
- Dome: no weather impact (indoor stadium)

Sources: Based on literature review of weather effects in NFL outcomes.
Nfl.com stadium data used for indoor/outdoor classification.
No look-ahead bias: weather is known before kickoff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class WeatherConditions:
    """Pre-game weather conditions.

    Args:
        temperature_f: Temperature in Fahrenheit.
        wind_mph: Wind speed in mph.
        is_raining: Whether significant precipitation is expected.
        is_snowing: Whether snow is expected.
        is_dome: Whether the game is played indoors.
        humidity_pct: Relative humidity (0-100). Optional.
        note: Human-readable weather summary.
    """

    temperature_f: float = 70.0
    wind_mph: float = 0.0
    is_raining: bool = False
    is_snowing: bool = False
    is_dome: bool = False
    humidity_pct: float = 50.0
    note: str = ""

    @classmethod
    def dome(cls) -> "WeatherConditions":
        return cls(temperature_f=72.0, wind_mph=0.0, is_dome=True, note="Indoor dome game.")

    @classmethod
    def from_dict(cls, data: dict) -> "WeatherConditions":
        return cls(
            temperature_f=float(data.get("temp", 70)),
            wind_mph=float(data.get("wind", 0)),
            is_raining=bool(data.get("rain", False)),
            is_snowing=bool(data.get("snow", False)),
            is_dome=bool(data.get("dome", False)),
            humidity_pct=float(data.get("humidity", 50)),
            note=str(data.get("note", "")),
        )


@dataclass
class WeatherAdjustment:
    """Projected weather impact on player performance.

    Args:
        weather: Input weather conditions.
        passing_multiplier: Scaling factor for passing stats (yards, TDs, completions).
        kicking_multiplier: Scaling factor for kicker production.
        rushing_multiplier: Scaling factor for rushing stats.
        total_points_multiplier: Overall game scoring multiplier.
        is_dome: Whether this is an indoor game.
        impact_level: "none" / "minor" / "moderate" / "severe".
        note: Explanation of adjustments.
    """

    weather: WeatherConditions
    passing_multiplier: float = 1.0
    kicking_multiplier: float = 1.0
    rushing_multiplier: float = 1.0
    total_points_multiplier: float = 1.0
    is_dome: bool = False
    impact_level: str = "none"
    note: str = ""


def _wind_pass_factor(wind_mph: float) -> float:
    """Passing game multiplier from wind speed."""
    if wind_mph < 10:
        return 1.0
    if wind_mph < 20:
        return 0.97
    if wind_mph < 30:
        return 0.92
    return max(0.80, 1.0 - 0.012 * wind_mph)


def _wind_rush_factor(wind_mph: float) -> float:
    """Rushing game multiplier from wind — slight positive in high wind."""
    if wind_mph < 15:
        return 1.0
    return min(1.04, 1.0 + 0.002 * wind_mph)


def _wind_kick_factor(wind_mph: float) -> float:
    """Kicking multiplier from wind — most affected."""
    if wind_mph < 10:
        return 1.0
    if wind_mph < 20:
        return 0.95
    if wind_mph < 30:
        return 0.87
    return max(0.70, 1.0 - 0.015 * wind_mph)


def _temperature_factor(temp_f: float) -> float:
    """Overall efficiency multiplier from temperature.

    Below 32°F: notable drops. Above 95°F: mild fatigue effect.
    """
    if 32.0 <= temp_f <= 90.0:
        return 1.0
    if temp_f < 32.0:
        cold_factor = 1.0 - 0.004 * (32.0 - temp_f)
        return max(0.85, cold_factor)
    # Hot weather mild effect
    hot_factor = 1.0 - 0.002 * (temp_f - 90.0)
    return max(0.95, hot_factor)


def _precip_factor(is_raining: bool, is_snowing: bool) -> float:
    """Passing/kicking reduction from precipitation."""
    if is_snowing:
        return 0.88
    if is_raining:
        return 0.94
    return 1.0


def _impact_level(pass_mult: float) -> str:
    """Classify impact level from passing multiplier."""
    if pass_mult >= 0.99:
        return "none"
    if pass_mult >= 0.95:
        return "minor"
    if pass_mult >= 0.90:
        return "moderate"
    return "severe"


def compute_weather_adjustment(conditions: WeatherConditions) -> WeatherAdjustment:
    """Compute weather impact multipliers for all position groups.

    Args:
        conditions: Pre-game weather conditions.

    Returns:
        WeatherAdjustment with per-position multipliers and impact summary.
    """
    if conditions.is_dome:
        return WeatherAdjustment(
            weather=conditions,
            passing_multiplier=1.0,
            kicking_multiplier=1.0,
            rushing_multiplier=1.0,
            total_points_multiplier=1.0,
            is_dome=True,
            impact_level="none",
            note="Indoor dome — no weather impact.",
        )

    wind = max(0.0, conditions.wind_mph)
    temp = conditions.temperature_f

    wind_pass = _wind_pass_factor(wind)
    wind_rush = _wind_rush_factor(wind)
    wind_kick = _wind_kick_factor(wind)
    temp_factor = _temperature_factor(temp)
    precip_pass = _precip_factor(conditions.is_raining, conditions.is_snowing)

    passing = wind_pass * temp_factor * precip_pass
    kicking = wind_kick * temp_factor * precip_pass
    rushing = wind_rush * temp_factor
    total_pts = (passing * 0.6 + rushing * 0.3 + kicking * 0.1)

    passing = round(float(math.floor(passing * 100) / 100), 4)
    kicking = round(float(math.floor(kicking * 100) / 100), 4)
    rushing = round(float(math.floor(rushing * 100) / 100), 4)
    total_pts = round(float(total_pts), 4)

    parts = []
    if wind >= 20:
        parts.append(f"wind {wind:.0f}mph")
    if temp < 32:
        parts.append(f"cold {temp:.0f}°F")
    if conditions.is_snowing:
        parts.append("snow")
    elif conditions.is_raining:
        parts.append("rain")
    note = "Weather: " + (", ".join(parts) if parts else "mild outdoor conditions") + "."

    return WeatherAdjustment(
        weather=conditions,
        passing_multiplier=passing,
        kicking_multiplier=kicking,
        rushing_multiplier=rushing,
        total_points_multiplier=total_pts,
        is_dome=False,
        impact_level=_impact_level(passing),
        note=note,
    )


def apply_weather_to_projection(
    base_projection: float,
    position: str,
    adjustment: WeatherAdjustment,
) -> float:
    """Scale a base projection by weather impact for the given position.

    Args:
        base_projection: Player's projection without weather.
        position: Player position ("QB", "WR", "TE", "RB", "K", "DEF").
        adjustment: Weather adjustment for this game.

    Returns:
        Weather-adjusted projection, clamped to [0, ∞).
    """
    if position in ("QB", "WR", "TE"):
        multiplier = adjustment.passing_multiplier
    elif position == "RB":
        multiplier = adjustment.rushing_multiplier
    elif position == "K":
        multiplier = adjustment.kicking_multiplier
    else:
        multiplier = adjustment.total_points_multiplier

    return max(0.0, base_projection * multiplier)
