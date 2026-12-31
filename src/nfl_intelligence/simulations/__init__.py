"""Probabilistic game-level simulation."""

from nfl_intelligence.simulations.correlation import (
    CorrelationEstimate,
    build_team_correlation_matrix,
    estimate_player_correlations,
)
from nfl_intelligence.simulations.game_sim import (
    SimulatedPlayer,
    lineup_total_distribution,
    simulate_lineup,
    simulate_lineup_correlated,
    simulate_player,
)

__all__ = [
    "CorrelationEstimate",
    "SimulatedPlayer",
    "build_team_correlation_matrix",
    "estimate_player_correlations",
    "lineup_total_distribution",
    "simulate_lineup",
    "simulate_lineup_correlated",
    "simulate_player",
]
