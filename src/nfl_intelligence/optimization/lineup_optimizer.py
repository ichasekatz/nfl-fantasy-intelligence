"""DFS lineup optimizer — research and educational use only.

Generates optimal fantasy lineups from a slate of projected players
using a simple greedy salary-cap approach.

IMPORTANT:
  - Research / simulation tool only. Not for real-money DFS play.
  - No claim that model projections produce winning lineups.
  - Projections must come from out-of-sample, bias-free models.
  - See context_pipeline.py for context-adjusted base projections.

Lineup format: DraftKings Classic
  QB × 1, RB × 2, WR × 3, TE × 1, FLEX (RB/WR/TE) × 1, DST × 1
  Salary cap: $50,000
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from loguru import logger


SALARY_CAP = 50_000
POSITION_SLOTS: dict[str, int] = {
    "QB": 1,
    "RB": 2,
    "WR": 3,
    "TE": 1,
    "FLEX": 1,
    "DST": 1,
}
FLEX_POSITIONS = {"RB", "WR", "TE"}


@dataclass
class PlayerSlate:
    """Player available for DFS selection."""

    player_id: str
    player_name: str
    position: str  # QB, RB, WR, TE, DST
    team: str
    salary: int
    projected_points: float
    ownership_pct: float = 0.0
    is_locked: bool = False
    is_excluded: bool = False


@dataclass
class LineupResult:
    """One generated DFS lineup."""

    players: list[PlayerSlate] = field(default_factory=list)
    total_salary: int = 0
    total_projected_points: float = 0.0
    is_valid: bool = False
    validation_error: str = ""

    def add_player(self, player: PlayerSlate) -> None:
        self.players.append(player)
        self.total_salary += player.salary
        self.total_projected_points += player.projected_points


def _value_per_dollar(player: PlayerSlate) -> float:
    """Points per $1,000 of salary (classic DFS value metric)."""
    if player.salary <= 0:
        return 0.0
    return player.projected_points / (player.salary / 1000.0)


def validate_lineup(lineup: LineupResult, salary_cap: int = SALARY_CAP) -> LineupResult:
    """Check lineup validity against DraftKings Classic rules.

    Args:
        lineup: Lineup to validate.
        salary_cap: Salary cap in dollars.

    Returns:
        Same lineup with is_valid and validation_error updated.
    """
    if lineup.total_salary > salary_cap:
        lineup.is_valid = False
        lineup.validation_error = f"Over salary cap: ${lineup.total_salary:,} > ${salary_cap:,}"
        return lineup

    pos_counts: dict[str, int] = {}
    for p in lineup.players:
        pos_counts[p.position] = pos_counts.get(p.position, 0) + 1

    # Check QB
    if pos_counts.get("QB", 0) != 1:
        lineup.is_valid = False
        lineup.validation_error = f"Need exactly 1 QB, got {pos_counts.get('QB', 0)}"
        return lineup

    # Total players = 9
    if len(lineup.players) != 9:
        lineup.is_valid = False
        lineup.validation_error = f"Need 9 players, got {len(lineup.players)}"
        return lineup

    lineup.is_valid = True
    lineup.validation_error = ""
    return lineup


def build_lineup_greedy(
    slate: list[PlayerSlate],
    salary_cap: int = SALARY_CAP,
    lock_players: list[str] | None = None,
    exclude_players: list[str] | None = None,
    max_from_same_team: int = 8,
) -> LineupResult:
    """Build lineup by greedy value selection (points per $1k salary).

    Greedy algorithm: highest value player per slot, respecting salary cap.
    Not guaranteed optimal — use as a research baseline, not an optimizer.

    Args:
        slate: Available players.
        salary_cap: Salary cap in dollars.
        lock_players: Player IDs to force into lineup.
        exclude_players: Player IDs to exclude from consideration.
        max_from_same_team: Maximum players from one team (stacking cap).

    Returns:
        LineupResult with best greedy lineup found.
    """
    lock_players = lock_players or []
    exclude_players = exclude_players or []

    # Filter exclusions
    available = [p for p in slate if p.player_id not in exclude_players and not p.is_excluded]

    # Sort by value
    available_sorted = sorted(available, key=_value_per_dollar, reverse=True)

    lineup = LineupResult()
    team_counts: dict[str, int] = {}
    used_ids: set[str] = set()

    def _try_add(player: PlayerSlate, slot: str) -> bool:
        if player.player_id in used_ids:
            return False
        if lineup.total_salary + player.salary > salary_cap:
            return False
        tc = team_counts.get(player.team, 0)
        if tc >= max_from_same_team:
            return False
        lineup.add_player(player)
        used_ids.add(player.player_id)
        team_counts[player.team] = tc + 1
        return True

    # Add locked players first
    for pid in lock_players:
        for p in available_sorted:
            if p.player_id == pid:
                _try_add(p, p.position)
                break

    # Fill each slot
    slots_to_fill = {
        "QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1, "DST": 1,
    }

    # Count already filled from locked players
    filled: dict[str, int] = {}
    for p in lineup.players:
        filled[p.position] = filled.get(p.position, 0) + 1

    for pos in ["QB", "DST", "TE", "RB", "WR"]:
        need = slots_to_fill[pos] - filled.get(pos, 0)
        for player in [x for x in available_sorted if x.position == pos]:
            if need <= 0:
                break
            if _try_add(player, pos):
                need -= 1

    # FLEX: best remaining FLEX-eligible player
    flex_needed = 1 - filled.get("FLEX", 0)
    if flex_needed > 0:
        for player in [x for x in available_sorted if x.position in FLEX_POSITIONS]:
            if _try_add(player, "FLEX"):
                break

    return validate_lineup(lineup, salary_cap)


def slate_summary(slate: list[PlayerSlate]) -> dict:
    """Summarize a slate by position and value distribution.

    Args:
        slate: Player slate.

    Returns:
        Dict with per-position counts and value stats.
    """
    import numpy as np

    summary: dict = {"total_players": len(slate)}
    for pos in ["QB", "RB", "WR", "TE", "DST"]:
        players = [p for p in slate if p.position == pos]
        if not players:
            summary[pos] = {"count": 0}
            continue
        vals = [_value_per_dollar(p) for p in players]
        summary[pos] = {
            "count": len(players),
            "avg_salary": int(np.mean([p.salary for p in players])),
            "avg_projected": round(float(np.mean([p.projected_points for p in players])), 2),
            "avg_value": round(float(np.mean(vals)), 3),
        }
    return summary
