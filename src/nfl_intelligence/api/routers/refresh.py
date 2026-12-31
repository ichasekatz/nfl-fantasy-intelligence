"""Data refresh router — trigger incremental data updates.

Endpoints:
  POST /refresh/weekly-stats  — fetch and cache latest weekly stats for current season
  GET  /refresh/status        — return last refresh timestamps

This runs ingestion on demand. For scheduled updates, pair with:
  - A Render cron job hitting POST /refresh/weekly-stats
  - A GitHub Actions workflow that pushes updated parquet files

No model retraining is triggered here — only data ingestion.
Expensive training runs locally and uploads the resulting parquet files.
"""

from __future__ import annotations

import datetime
from datetime import timezone as _tz
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir, raw_dir

router = APIRouter(prefix="/refresh", tags=["refresh"])

_STATUS_FILE = processed_dir / "refresh_status.json"


class RefreshStatus(BaseModel):
    weekly_stats_last_updated: str | None
    n_seasons_cached: int
    latest_season: int | None
    latest_week: int | None
    in_progress: bool
    message: str


class RefreshRequest(BaseModel):
    seasons: list[int] | None = None
    force: bool = False


class RefreshResult(BaseModel):
    success: bool
    n_rows: int
    seasons_fetched: list[int]
    elapsed_seconds: float
    message: str


def _read_status() -> dict[str, Any]:
    if _STATUS_FILE.exists():
        try:
            return json.loads(_STATUS_FILE.read_text())
        except Exception:
            pass
    return {
        "weekly_stats_last_updated": None,
        "n_seasons_cached": 0,
        "latest_season": None,
        "latest_week": None,
        "in_progress": False,
        "message": "No refresh run yet.",
    }


def _write_status(status: dict[str, Any]) -> None:
    try:
        _STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _STATUS_FILE.write_text(json.dumps(status))
    except Exception:
        pass


@router.get("/status", response_model=RefreshStatus)
async def get_refresh_status() -> RefreshStatus:
    """Return last refresh timestamps and cached data coverage."""
    st = _read_status()
    return RefreshStatus(
        weekly_stats_last_updated=st.get("weekly_stats_last_updated"),
        n_seasons_cached=st.get("n_seasons_cached", 0),
        latest_season=st.get("latest_season"),
        latest_week=st.get("latest_week"),
        in_progress=bool(st.get("in_progress", False)),
        message=st.get("message", ""),
    )


def _run_weekly_refresh(seasons: list[int] | None, force: bool) -> RefreshResult:
    """Blocking refresh — runs in a background task."""
    import time
    import polars as pl

    _write_status({**_read_status(), "in_progress": True, "message": "Refresh in progress..."})
    t0 = time.time()

    try:
        # Determine target seasons
        current_year = datetime.date.today().year
        if seasons is None:
            # Always refresh current and prior season
            seasons = [current_year - 1, current_year]

        import nfl_data_py as nfl

        df_pd = nfl.import_weekly_data(seasons, downcast=False)
        if df_pd is None or len(df_pd) == 0:
            msg = "nfl_data_py returned empty DataFrame — no data available yet."
            _write_status({
                **_read_status(), "in_progress": False,
                "message": msg,
                "weekly_stats_last_updated": datetime.datetime.now(_tz.utc).isoformat(),
            })
            return RefreshResult(success=False, n_rows=0, seasons_fetched=seasons, elapsed_seconds=time.time() - t0, message=msg)

        df = pl.from_pandas(df_pd)

        # Save to raw
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / "weekly_stats_raw.parquet"
        if not force and raw_path.exists():
            existing = pl.read_parquet(str(raw_path))
            df = pl.concat([existing, df]).unique(maintain_order=True)

        df.write_parquet(str(raw_path))

        season_col = "season" if "season" in df.columns else None
        week_col = "week" if "week" in df.columns else None
        latest_season = int(df[season_col].max()) if season_col else None
        latest_week = int(df.filter(pl.col(season_col) == latest_season)[week_col].max()) if (season_col and week_col) else None
        n_seasons = int(df[season_col].n_unique()) if season_col else 0

        status = {
            "weekly_stats_last_updated": datetime.datetime.now(_tz.utc).isoformat(),
            "n_seasons_cached": n_seasons,
            "latest_season": latest_season,
            "latest_week": latest_week,
            "in_progress": False,
            "message": f"Refresh complete: {len(df):,} rows, {n_seasons} seasons, through week {latest_week} of {latest_season}.",
        }
        _write_status(status)

        return RefreshResult(
            success=True,
            n_rows=len(df),
            seasons_fetched=seasons,
            elapsed_seconds=round(time.time() - t0, 2),
            message=status["message"],
        )

    except Exception as exc:
        msg = f"Refresh failed: {exc!s}"[:500]
        _write_status({**_read_status(), "in_progress": False, "message": msg})
        return RefreshResult(success=False, n_rows=0, seasons_fetched=seasons or [], elapsed_seconds=time.time() - t0, message=msg)


@router.post("/weekly-stats", response_model=RefreshResult)
async def refresh_weekly_stats(
    req: RefreshRequest,
    background_tasks: BackgroundTasks,
) -> RefreshResult:
    """Fetch latest weekly stats from nfl_data_py and cache to raw/ parquet.

    Runs asynchronously in a background task. Query /refresh/status to monitor.
    Set force=True to overwrite existing cached data instead of merging.

    Args:
        req: Optional seasons list and force flag.
    """
    st = _read_status()
    if st.get("in_progress"):
        raise HTTPException(409, detail="A refresh is already in progress.")

    # Run synchronously here so the response is useful (not fire-and-forget).
    # For long jobs, callers can poll /refresh/status.
    result = _run_weekly_refresh(req.seasons, req.force)
    return result
