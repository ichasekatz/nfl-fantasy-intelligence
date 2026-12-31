"""Availability-adjusted threshold probability calculations.

Adjusts model probability estimates for a player exceeding a statistical
threshold to account for the player's probability of being active/available.

P(stat > threshold) = P(stat > threshold | active) * P(active)
                    + P(stat > threshold | inactive) * P(inactive)

Since P(stat > threshold | inactive) = 0 for most statistical markets:
P(stat > threshold) = P(active) * P(stat > threshold | active)

This module also handles partial-game availability scenarios (e.g., limited
carries or routes when questionable vs. a full game projection).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# Maps injury report designation to estimated play probability
_DESIGNATION_PLAY_PROB: dict[str, float] = {
    "out": 0.0,
    "did not participate": 0.02,
    "doubtful": 0.08,
    "questionable": 0.65,
    "probable": 0.92,
    "limited": 0.80,
    "full": 1.0,
    "active": 1.0,
}

# Maps injury designation to estimated opportunity fraction when active
# (e.g., questionable player may play but see fewer snaps)
_DESIGNATION_OPPORTUNITY_FRACTION: dict[str, float] = {
    "out": 0.0,
    "did not participate": 0.0,
    "doubtful": 0.50,
    "questionable": 0.75,
    "probable": 0.95,
    "limited": 0.85,
    "full": 1.0,
    "active": 1.0,
}


@dataclass
class AvailabilityEstimate:
    """Injury-adjusted player availability estimate.

    Args:
        player_id: GSIS player identifier.
        designation: Official injury report designation.
        play_probability: P(player appears in game).
        opportunity_fraction: Expected opportunity multiplier when active
            (e.g., 0.75 for a questionable player who plays but is limited).
        source: Where the designation came from (e.g., "injury_report", "default").
    """

    player_id: str = ""
    designation: str = "full"
    play_probability: float = 1.0
    opportunity_fraction: float = 1.0
    source: str = "default"

    @classmethod
    def from_designation(
        cls,
        designation: str,
        player_id: str = "",
        source: str = "injury_report",
    ) -> "AvailabilityEstimate":
        """Build estimate from an official injury designation string.

        Args:
            designation: Injury report status (case-insensitive).
            player_id: GSIS player identifier.
            source: Provenance label.

        Returns:
            AvailabilityEstimate with calibrated probabilities.
        """
        key = designation.lower().strip()
        play_prob = _DESIGNATION_PLAY_PROB.get(key, 1.0)
        opp_frac = _DESIGNATION_OPPORTUNITY_FRACTION.get(key, 1.0)
        return cls(
            player_id=player_id,
            designation=key,
            play_probability=play_prob,
            opportunity_fraction=opp_frac,
            source=source,
        )

    @classmethod
    def active(cls, player_id: str = "") -> "AvailabilityEstimate":
        """Return full-availability estimate (no injury concern)."""
        return cls(player_id=player_id, designation="active",
                   play_probability=1.0, opportunity_fraction=1.0,
                   source="default")


@dataclass
class AdjustedProbability:
    """Availability-adjusted probability for a threshold event.

    Args:
        player_id: GSIS player identifier.
        stat_col: Stat column (e.g., "passing_yards").
        threshold: Market threshold value.
        direction: "over" or "under".
        conditional_prob: P(stat > threshold | player active, full opp).
        adjusted_prob: P(stat > threshold) after availability adjustment.
        play_probability: P(player appears in game).
        opportunity_fraction: Expected opportunity multiplier.
        adjustment_applied: Whether adjustment changed the probability.
    """

    player_id: str = ""
    stat_col: str = ""
    threshold: float = 0.0
    direction: str = "over"
    conditional_prob: float = 0.0
    adjusted_prob: float = 0.0
    play_probability: float = 1.0
    opportunity_fraction: float = 1.0
    adjustment_applied: bool = False


def adjust_threshold_probability(
    conditional_prob: float,
    availability: AvailabilityEstimate,
    stat_col: str = "",
    threshold: float = 0.0,
    direction: str = "over",
    opportunity_scales_threshold: bool = True,
) -> AdjustedProbability:
    """Compute availability-adjusted probability for a threshold event.

    For a binary "over threshold" market:
        P(over | available, full opp) = conditional_prob
        P(over) = P(active) * P(over | active)

    When opportunity_scales_threshold=True, a player with limited opportunity
    has their expected stat scaled down. This shifts the effective threshold:
        effective_threshold = threshold / opportunity_fraction

    Args:
        conditional_prob: P(over threshold | full availability), in [0, 1].
        availability: Availability estimate for this player/week.
        stat_col: Target stat column name.
        threshold: Numeric threshold from the market.
        direction: "over" or "under".
        opportunity_scales_threshold: If True, scale threshold by 1/opp_fraction
            to model limited opportunity. If False, use conditional_prob directly.

    Returns:
        AdjustedProbability with the availability-corrected estimate.
    """
    p_active = float(np.clip(availability.play_probability, 0.0, 1.0))
    opp = float(np.clip(availability.opportunity_fraction, 0.0, 1.0))

    if p_active >= 0.999 and opp >= 0.999:
        # No adjustment needed
        return AdjustedProbability(
            player_id=availability.player_id,
            stat_col=stat_col,
            threshold=threshold,
            direction=direction,
            conditional_prob=conditional_prob,
            adjusted_prob=conditional_prob,
            play_probability=p_active,
            opportunity_fraction=opp,
            adjustment_applied=False,
        )

    if opportunity_scales_threshold and opp > 0.0 and opp < 1.0:
        # With reduced opportunity, expected production scales down.
        # Equivalent to asking: P(full_opp_stat > threshold / opp)?
        # This is an approximation — a more rigorous approach requires
        # the full distributional model.
        effective_threshold = threshold / opp if opp > 0.0 else float("inf")
        # We cannot directly evaluate the shifted threshold without the full
        # distribution, so approximate by scaling the probability symmetrically:
        # If opp < 1 and direction is "over", probability decreases roughly
        # proportional to how much the threshold increases relative to expected value.
        # For now, scale the conditional prob by the opportunity fraction.
        p_over_given_active = float(np.clip(conditional_prob * opp, 0.0, 1.0))
    else:
        p_over_given_active = float(np.clip(conditional_prob, 0.0, 1.0))

    if direction == "over":
        # P(stat > threshold) = P(active) * P(stat > threshold | active)
        adjusted = p_active * p_over_given_active
    else:
        # P(stat < threshold) = P(inactive) + P(active) * P(stat < threshold | active)
        # When inactive, stat is effectively 0 — which is usually under any positive threshold.
        p_under_given_active = float(np.clip(1.0 - p_over_given_active, 0.0, 1.0))
        adjusted = (1.0 - p_active) + p_active * p_under_given_active

    return AdjustedProbability(
        player_id=availability.player_id,
        stat_col=stat_col,
        threshold=threshold,
        direction=direction,
        conditional_prob=conditional_prob,
        adjusted_prob=float(np.clip(adjusted, 0.0, 1.0)),
        play_probability=p_active,
        opportunity_fraction=opp,
        adjustment_applied=True,
    )


def adjust_multiple(
    conditional_probs: dict[str, float],
    availability: AvailabilityEstimate,
    stat_col: str = "",
    direction: str = "over",
) -> dict[str, AdjustedProbability]:
    """Adjust a set of threshold probabilities for the same player/week.

    Args:
        conditional_probs: Mapping of threshold value (as string) → P(over).
        availability: Player availability estimate.
        stat_col: Target stat column.
        direction: "over" or "under".

    Returns:
        Mapping of threshold string → AdjustedProbability.
    """
    return {
        k: adjust_threshold_probability(
            v, availability,
            stat_col=stat_col,
            threshold=float(k),
            direction=direction,
        )
        for k, v in conditional_probs.items()
    }
