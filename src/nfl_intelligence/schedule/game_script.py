"""Game script modeling for NFL player projections.

Adjusts player projections based on expected game environment:
- Teams trailing → higher pass rate → more WR/TE opportunities
- Teams leading → higher run rate → more RB opportunities
- Close games → closer to base projection

Inputs: pre-game win probability (from point spread / moneyline / or
historical home/away factors). No real-money trading. No look-ahead.

Point spread to win probability conversion uses logistic model calibrated
to NFL outcomes. Source: Stern (1991) with modern calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# Average NFL game standard deviation of final score differential
# Used for spread → win probability conversion
_NFL_SCORE_STD = 13.45


@dataclass
class GameScriptAdjustment:
    """Pre-game game script projection for one team.

    Args:
        team: Team abbreviation.
        opponent: Opponent abbreviation.
        point_spread: Team's point spread (negative = favored).
        win_probability: Pre-game win probability for this team.
        expected_game_script: "heavy_favorite" / "slight_favorite" / "toss_up"
            / "slight_underdog" / "heavy_underdog".
        pass_rate_multiplier: Multiplier on base pass rate for this game script.
        rb_opportunity_multiplier: Multiplier on base RB opportunity.
        wr_opportunity_multiplier: Multiplier on base WR/TE opportunity.
        note: Optional explanation.
    """

    team: str = ""
    opponent: str = ""
    point_spread: float = 0.0
    win_probability: float = 0.5
    expected_game_script: str = "toss_up"
    pass_rate_multiplier: float = 1.0
    rb_opportunity_multiplier: float = 1.0
    wr_opportunity_multiplier: float = 1.0
    note: str = ""


def spread_to_win_probability(point_spread: float, score_std: float = _NFL_SCORE_STD) -> float:
    """Convert point spread to pre-game win probability.

    Uses normal CDF approximation. Negative spread = favorite.

    Args:
        point_spread: Team's point spread (negative = team is favored).
        score_std: Standard deviation of NFL score differentials.

    Returns:
        Win probability in (0, 1).
    """
    z = -point_spread / score_std
    return float(0.5 * (1 + math.erf(z / math.sqrt(2))))


def _classify_game_script(win_prob: float) -> str:
    """Classify expected game script from pre-game win probability."""
    if win_prob >= 0.70:
        return "heavy_favorite"
    if win_prob >= 0.57:
        return "slight_favorite"
    if win_prob >= 0.43:
        return "toss_up"
    if win_prob >= 0.30:
        return "slight_underdog"
    return "heavy_underdog"


# Opportunity multipliers per game script bucket
# Source: based on historical pass rate tendencies from leading/trailing situations
# Heavy favorites often lead → run → RB gets more, WR less in 2H
# Heavy underdogs often trail → pass → WR/TE get more, RB less
_MULTIPLIERS: dict[str, dict[str, float]] = {
    "heavy_favorite": {
        "pass_rate": 0.93,
        "rb_opportunity": 1.12,
        "wr_opportunity": 0.94,
    },
    "slight_favorite": {
        "pass_rate": 0.97,
        "rb_opportunity": 1.05,
        "wr_opportunity": 0.98,
    },
    "toss_up": {
        "pass_rate": 1.00,
        "rb_opportunity": 1.00,
        "wr_opportunity": 1.00,
    },
    "slight_underdog": {
        "pass_rate": 1.03,
        "rb_opportunity": 0.95,
        "wr_opportunity": 1.02,
    },
    "heavy_underdog": {
        "pass_rate": 1.08,
        "rb_opportunity": 0.88,
        "wr_opportunity": 1.06,
    },
}


def build_game_script_adjustment(
    team: str,
    opponent: str,
    point_spread: float,
    score_std: float = _NFL_SCORE_STD,
) -> GameScriptAdjustment:
    """Build a game script adjustment from a pre-game point spread.

    Args:
        team: Team abbreviation.
        opponent: Opponent abbreviation.
        point_spread: Team's spread (negative = favored).
        score_std: NFL score standard deviation.

    Returns:
        GameScriptAdjustment with opportunity multipliers.
    """
    win_prob = spread_to_win_probability(point_spread, score_std)
    script = _classify_game_script(win_prob)
    mults = _MULTIPLIERS[script]

    return GameScriptAdjustment(
        team=team,
        opponent=opponent,
        point_spread=point_spread,
        win_probability=round(win_prob, 4),
        expected_game_script=script,
        pass_rate_multiplier=mults["pass_rate"],
        rb_opportunity_multiplier=mults["rb_opportunity"],
        wr_opportunity_multiplier=mults["wr_opportunity"],
        note=f"Based on {point_spread:+.1f} spread → {win_prob:.1%} win prob.",
    )


def apply_game_script_to_projection(
    base_projection: float,
    position: str,
    adjustment: GameScriptAdjustment,
) -> float:
    """Scale a base projection by game-script opportunity multiplier.

    Args:
        base_projection: Player's projection without game script.
        position: Player position ("QB", "WR", "TE", "RB", "K", "DEF").
        adjustment: Game script adjustment for this player's team.

    Returns:
        Adjusted projection, clamped to [0, ∞).
    """
    if position in ("WR", "TE"):
        multiplier = adjustment.wr_opportunity_multiplier
    elif position == "RB":
        multiplier = adjustment.rb_opportunity_multiplier
    elif position == "QB":
        multiplier = adjustment.pass_rate_multiplier
    else:
        multiplier = 1.0

    return max(0.0, base_projection * multiplier)
