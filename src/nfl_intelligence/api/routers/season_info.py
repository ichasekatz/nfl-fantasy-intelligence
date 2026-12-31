"""Season info router — returns current NFL season and week."""

from __future__ import annotations

import datetime

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/season", tags=["season"])

# NFL season runs Sep–Jan. Regular season weeks 1-18.
# Week 1 starts the Thursday after Labor Day (first Mon in Sep).
_SEASON_START_DATES: dict[int, datetime.date] = {
    2020: datetime.date(2020, 9, 10),
    2021: datetime.date(2021, 9, 9),
    2022: datetime.date(2022, 9, 8),
    2023: datetime.date(2023, 9, 7),
    2024: datetime.date(2024, 9, 5),
    2025: datetime.date(2025, 9, 4),
    2026: datetime.date(2026, 9, 3),
}
_PLAYOFF_WEEK_CUTOFF = 18


class CurrentSeasonResponse(BaseModel):
    season: int
    week: int
    is_playoffs: bool
    is_offseason: bool
    week_start: str
    week_end: str


def _current_nfl_week() -> tuple[int, int, bool, bool]:
    """Return (season, week, is_playoffs, is_offseason) based on today's date."""
    today = datetime.date.today()

    # Find the most recent season
    for season in sorted(_SEASON_START_DATES.keys(), reverse=True):
        start = _SEASON_START_DATES[season]
        if today < start:
            continue
        days_since_start = (today - start).days
        week = min(days_since_start // 7 + 1, 22)
        is_playoffs = week > _PLAYOFF_WEEK_CUTOFF
        # Offseason: before Week 1 of next season but after Super Bowl (~week 22)
        is_offseason = week > 22
        if is_offseason:
            week = 1
            season += 1
        return season, week, is_playoffs, is_offseason

    # Pre-history: return earliest season week 1
    earliest = min(_SEASON_START_DATES.keys())
    return earliest, 1, False, True


@router.get("/current", response_model=CurrentSeasonResponse)
async def get_current_season() -> CurrentSeasonResponse:
    """Return current NFL season and week derived from today's date."""
    season, week, is_playoffs, is_offseason = _current_nfl_week()

    # Compute week boundaries
    start_date = _SEASON_START_DATES.get(season)
    if start_date and not is_offseason:
        week_start = start_date + datetime.timedelta(weeks=week - 1)
        week_end = week_start + datetime.timedelta(days=6)
    else:
        week_start = datetime.date.today()
        week_end = week_start + datetime.timedelta(days=6)

    return CurrentSeasonResponse(
        season=season,
        week=week,
        is_playoffs=is_playoffs,
        is_offseason=is_offseason,
        week_start=str(week_start),
        week_end=str(week_end),
    )
