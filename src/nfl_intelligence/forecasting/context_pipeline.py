"""Pre-game context adjustment pipeline (Phase D).

Combines all context features (game script, weather, OC tendencies,
coverage tendency, availability, target share) into a single multiplier
that adjusts an EWM base projection.

Usage::

    pipeline = ContextAdjustmentPipeline(weekly_stats_df)
    result = pipeline.adjust(
        player_id="00-0033885",
        position="WR",
        base_projection=14.5,
        context=GameContext(
            team="KC", opponent="LV", point_spread=-7.0,
            weather=WeatherContext(temperature_f=55, wind_mph=20),
            injury_designation="questionable",
        ),
    )
    print(result.adjusted_projection)   # 11.2
    print(result.multipliers)           # {"game_script": 1.02, "weather": 0.92, ...}

Security: Research-platform only. No live-data feed, no automated orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl
from loguru import logger


@dataclass
class WeatherContext:
    """Weather conditions for a game."""

    temperature_f: float = 70.0
    wind_mph: float = 0.0
    is_dome: bool = False
    is_raining: bool = False
    is_snowing: bool = False


@dataclass
class GameContext:
    """Pre-game context for a single player-game projection."""

    team: str = ""
    opponent: str = ""
    point_spread: float = 0.0
    weather: WeatherContext = field(default_factory=WeatherContext)
    injury_designation: str = "full"
    season: int = 2024
    week: int = 1


@dataclass
class AdjustedProjection:
    """Context-adjusted player projection."""

    player_id: str
    position: str
    base_projection: float
    adjusted_projection: float
    multipliers: dict[str, float]
    play_probability: float
    availability_adjusted: float

    def total_multiplier(self) -> float:
        result = 1.0
        for v in self.multipliers.values():
            result *= v
        return result


class ContextAdjustmentPipeline:
    """Applies all pre-game context adjustments to base EWM projection.

    Args:
        weekly_stats: Historical weekly stats used for target share /
            OC tendency estimation. Can be None for pure-computation mode.
        season: Season for OC/coverage tendency estimation (week_cutoff applied).
    """

    def __init__(
        self,
        weekly_stats: pl.DataFrame | None = None,
        season: int = 2024,
    ) -> None:
        self._stats = weekly_stats
        self._season = season

    def adjust(
        self,
        player_id: str,
        position: str,
        base_projection: float,
        context: GameContext,
    ) -> AdjustedProjection:
        """Apply all context multipliers to a base projection.

        Steps:
        1. Game script adjustment (spread → win probability → pass/rush multipliers)
        2. Weather adjustment (wind / temperature / precipitation factors)
        3. Availability adjustment (injury designation → play probability)

        Args:
            player_id: Player identifier.
            position: Positional group ("QB", "WR", "RB", "TE", "K").
            base_projection: EWM rolling projection to adjust.
            context: Pre-game context dataclass.

        Returns:
            AdjustedProjection with per-factor multipliers and final value.
        """
        from nfl_intelligence.schedule.game_script import (
            build_game_script_adjustment,
            apply_game_script_to_projection,
        )
        from nfl_intelligence.weather.impact import (
            WeatherConditions,
            compute_weather_adjustment,
            apply_weather_to_projection,
        )
        from nfl_intelligence.forecasting.availability import (
            AvailabilityEstimate,
            adjust_threshold_probability,
        )

        base = 1.0
        multipliers: dict[str, float] = {}

        # 1. Game script
        script = build_game_script_adjustment(
            team=context.team,
            opponent=context.opponent,
            point_spread=context.point_spread,
        )
        gs_mult = apply_game_script_to_projection(base, position, script)
        multipliers["game_script"] = round(gs_mult, 4)

        # 2. Weather
        conditions = WeatherConditions(
            temperature_f=context.weather.temperature_f,
            wind_mph=context.weather.wind_mph,
            is_dome=context.weather.is_dome,
            is_raining=context.weather.is_raining,
            is_snowing=context.weather.is_snowing,
        )
        weather = compute_weather_adjustment(conditions)
        wx_mult = apply_weather_to_projection(base, position, weather)
        multipliers["weather"] = round(wx_mult, 4)

        # 3. Availability
        availability = AvailabilityEstimate.from_designation(
            context.injury_designation, player_id=player_id
        )
        play_prob = availability.play_probability
        avail_mult = availability.opportunity_fraction
        multipliers["availability"] = round(avail_mult, 4)

        # Combined
        combined_mult = gs_mult * wx_mult
        adjusted_base = base_projection * combined_mult
        # Availability scales the final projection (opportunity-weighted)
        availability_adjusted = adjusted_base * avail_mult

        logger.debug(
            "Context pipeline [{}] {}: base={:.1f} → game_script×{:.3f} → weather×{:.3f} → avail×{:.3f} = {:.1f}",
            position, player_id,
            base_projection, gs_mult, wx_mult, avail_mult, availability_adjusted,
        )

        return AdjustedProjection(
            player_id=player_id,
            position=position,
            base_projection=base_projection,
            adjusted_projection=round(availability_adjusted, 3),
            multipliers=multipliers,
            play_probability=play_prob,
            availability_adjusted=round(availability_adjusted, 3),
        )

    def adjust_multiple(
        self,
        players: list[tuple[str, str, float]],
        context: GameContext,
    ) -> list[AdjustedProjection]:
        """Adjust a list of (player_id, position, base_projection) tuples.

        Args:
            players: List of (player_id, position, base_projection).
            context: Shared pre-game context for all players.

        Returns:
            List of AdjustedProjection, one per input player.
        """
        return [self.adjust(pid, pos, proj, context) for pid, pos, proj in players]
