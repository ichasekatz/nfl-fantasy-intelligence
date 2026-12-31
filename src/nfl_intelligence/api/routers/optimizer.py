"""DFS lineup optimizer endpoint — research/simulation use only."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter(prefix="/optimizer", tags=["optimizer"])


class PlayerSlateInput(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str
    salary: int
    projected_points: float
    ownership_pct: float = 0.0


class OptimizedLineupResponse(BaseModel):
    players: list[PlayerSlateInput]
    total_salary: int
    total_projected_points: float
    is_valid: bool
    validation_error: str
    disclaimer: str


class SlateSummaryResponse(BaseModel):
    total_players: int
    by_position: dict[str, dict]


@router.post("/lineup", response_model=OptimizedLineupResponse)
async def optimize_lineup(
    slate: list[PlayerSlateInput],
    salary_cap: Annotated[int, Query(ge=1000, le=100_000)] = 50_000,
    lock_players: Annotated[str, Query(description="Comma-separated player IDs to lock")] = "",
    exclude_players: Annotated[str, Query(description="Comma-separated player IDs to exclude")] = "",
) -> OptimizedLineupResponse:
    """Generate an optimal DFS lineup from a submitted slate.

    Uses greedy value-per-dollar selection respecting the salary cap
    and DraftKings Classic position rules. Research/simulation only.

    Args:
        slate: List of available players with projections and salaries.
        salary_cap: Salary cap in dollars (default 50,000).
        lock_players: Comma-separated player IDs to force into lineup.
        exclude_players: Comma-separated player IDs to exclude.
    """
    from nfl_intelligence.optimization.lineup_optimizer import (
        PlayerSlate,
        build_lineup_greedy,
    )

    lock_list = [p.strip() for p in lock_players.split(",") if p.strip()]
    exclude_list = [p.strip() for p in exclude_players.split(",") if p.strip()]

    slate_objs = [
        PlayerSlate(
            player_id=p.player_id,
            player_name=p.player_name,
            position=p.position,
            team=p.team,
            salary=p.salary,
            projected_points=p.projected_points,
            ownership_pct=p.ownership_pct,
        )
        for p in slate
    ]

    result = build_lineup_greedy(
        slate_objs,
        salary_cap=salary_cap,
        lock_players=lock_list,
        exclude_players=exclude_list,
    )

    return OptimizedLineupResponse(
        players=[
            PlayerSlateInput(
                player_id=p.player_id,
                player_name=p.player_name,
                position=p.position,
                team=p.team,
                salary=p.salary,
                projected_points=p.projected_points,
                ownership_pct=p.ownership_pct,
            )
            for p in result.players
        ],
        total_salary=result.total_salary,
        total_projected_points=round(result.total_projected_points, 2),
        is_valid=result.is_valid,
        validation_error=result.validation_error,
        disclaimer="Research/simulation only. This is not financial or DFS strategy advice.",
    )


@router.post("/slate-summary", response_model=SlateSummaryResponse)
async def summarize_slate(slate: list[PlayerSlateInput]) -> SlateSummaryResponse:
    """Summarize a slate by position and value distribution.

    Args:
        slate: List of available players.
    """
    from nfl_intelligence.optimization.lineup_optimizer import PlayerSlate, slate_summary

    objs = [
        PlayerSlate(
            player_id=p.player_id,
            player_name=p.player_name,
            position=p.position,
            team=p.team,
            salary=p.salary,
            projected_points=p.projected_points,
        )
        for p in slate
    ]
    summary = slate_summary(objs)
    total = summary.pop("total_players")
    return SlateSummaryResponse(total_players=total, by_position=summary)
