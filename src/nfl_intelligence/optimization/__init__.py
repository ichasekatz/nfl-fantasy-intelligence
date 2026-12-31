"""DFS lineup optimization — research and simulation only."""

from nfl_intelligence.optimization.lineup_optimizer import (
    LineupResult,
    PlayerSlate,
    build_lineup_greedy,
    slate_summary,
    validate_lineup,
)

__all__ = [
    "LineupResult",
    "PlayerSlate",
    "build_lineup_greedy",
    "slate_summary",
    "validate_lineup",
]
